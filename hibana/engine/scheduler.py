"""Continuous-batching scheduler around the executor.

One `step()` does, in order: release finished or cancelled requests, admit
queued requests while there is room (FCFS, bounded by max_running, max_queued
and the pools), run prefill chunks for the requests still prefilling (shortest
remaining prompt first, so a short prompt does not wait behind a long one), and
run one decode step for every running request. Prefill chunks and decode
steps are separate forwards; interleaving them bounds the decode stall to one
chunk and keeps the CUDA-graph decode path. Retraction under memory pressure
frees the newest running request back to the queue.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace

from hibana.engine.request import Request
from hibana.engine.contracts import ExecutionBackend
from hibana.engine.sampler import SamplingParams


class QueueFull(Exception):
    pass


@dataclass
class SchedulerConfig:
    max_running: int = 4
    max_queued: int = 16
    chunk_size: int = 2048  # most prompt tokens one request prefills per step
    prefill_budget: int = 4096  # most prompt tokens one step spends across requests (oldest first)
    solo_chunk_size: int = 0  # chunk and budget when one request prefills and none decodes (0: chunk_size)
    prefill_max_waits: int = 4  # prefill steps a request may be passed over before it goes first (bounds its wait)
    decode_steps_per_chunk: int = 1  # decode steps run after each prefill step
    reserve_tokens: int = 64  # pages kept spare per admitted request for decoding
    # OS-level priority preemption knobs (no-op when all requests share the same priority)
    priority_preempt_cycle: int = 4  # 3 of every 4 decode steps go exclusively to top-priority (>0) requests
    bg_prefill_chunk_cap: int = 512  # cap lower-priority prefill chunks while higher-priority (>0) requests decode
    prefill_stall_budget_ms: float = 45.0  # wall-clock stall ceiling for bg prefill while foreground/voice decodes
    bg_prefill_chunk_min: int = 128  # floor for dynamic stall-budgeted bg prefill chunk

    def __post_init__(self) -> None:
        for name in ("max_running", "max_queued", "chunk_size", "prefill_budget", "decode_steps_per_chunk"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.reserve_tokens) is not int or self.reserve_tokens < 0:
            raise ValueError("reserve_tokens must be a non-negative integer")
        if type(self.solo_chunk_size) is not int or self.solo_chunk_size < 0:
            raise ValueError("solo_chunk_size must be a non-negative integer")
        if type(self.prefill_max_waits) is not int or self.prefill_max_waits < 1:
            raise ValueError("prefill_max_waits must be a positive integer")
        if type(self.priority_preempt_cycle) is not int or self.priority_preempt_cycle < 1:
            raise ValueError("priority_preempt_cycle must be a positive integer")
        if type(self.bg_prefill_chunk_cap) is not int or self.bg_prefill_chunk_cap < 1:
            raise ValueError("bg_prefill_chunk_cap must be a positive integer")
        if type(self.prefill_stall_budget_ms) not in (int, float) or self.prefill_stall_budget_ms <= 0:
            raise ValueError("prefill_stall_budget_ms must be positive")
        if type(self.bg_prefill_chunk_min) is not int or self.bg_prefill_chunk_min < 1:
            raise ValueError("bg_prefill_chunk_min must be a positive integer")


@dataclass
class Metrics:
    admitted: int = 0
    finished: int = 0
    cancelled: int = 0
    retractions: int = 0
    rejected: int = 0
    prefill_chunks: int = 0
    prefill_tokens: int = 0
    decode_steps: int = 0
    decode_tokens: int = 0
    preempt_decode_steps: int = 0
    throttled_prefill_steps: int = 0
    stall_budget_clamps: int = 0
    prefill_ms_per_tok: float = 0.0
    steps: int = 0
    step_seconds: float = 0.0
    # A long-lived local server must not retain/sort its entire request history.
    ttfts: deque[float] = field(default_factory=lambda: deque(maxlen=2048))

    @staticmethod
    def latency_summary(values, capacity: int = 2048) -> dict:
        ttfts = sorted(t for t in values if t == t)  # drop NaN
        p = lambda q: ttfts[min(len(ttfts) - 1, int(q * len(ttfts)))] if ttfts else None  # noqa: E731
        return {"ttft_p50": p(0.5), "ttft_p95": p(0.95),
                "ttft_window_count": len(ttfts), "ttft_window_capacity": capacity}

    def summary(self, *, include_latencies: bool = True) -> dict:
        return {
            "admitted": self.admitted, "finished": self.finished, "cancelled": self.cancelled,
            "retractions": self.retractions, "rejected": self.rejected,
            "prefill_chunks": self.prefill_chunks, "prefill_tokens": self.prefill_tokens,
            "decode_steps": self.decode_steps, "decode_tokens": self.decode_tokens,
            "preempt_decode_steps": self.preempt_decode_steps,
            "throttled_prefill_steps": self.throttled_prefill_steps,
            "stall_budget_clamps": self.stall_budget_clamps,
            "prefill_ms_per_tok": round(self.prefill_ms_per_tok, 5),
            "steps": self.steps, "avg_step_ms": 1000 * self.step_seconds / max(1, self.steps),
            **(self.latency_summary(self.ttfts, self.ttfts.maxlen) if include_latencies else {}),
        }


class Scheduler:
    def __init__(self, executor: ExecutionBackend, cfg: SchedulerConfig | None = None, on_progress=None):
        self.ex = executor
        self.cfg = cfg or SchedulerConfig()
        if self.cfg.max_running > getattr(executor, "max_batch", self.cfg.max_running):
            raise ValueError("max_running exceeds executor batch capacity")
        # Called after every prefill step and every decode step, so a server
        # can deliver first tokens without waiting for the rest of the step,
        # and hand over requests that arrived meanwhile (they are admitted and
        # prefilled before the decode step, like the reference's prefill-first
        # policy, bounded by one extra prefill step).
        self.on_progress = on_progress
        # Optional engine/traces.py sink; recording is decided per request at submission.
        self.sink = None
        self.queue: list[Request] = []
        self._prefill_waits: dict[int, int] = {}  # request id -> prefill steps passed over in a row
        self.prefilling: list[Request] = []
        self.running: list[Request] = []
        self.metrics = Metrics()
        self._next_id = 1
        self._prio_decode_tick = 0


    # ---- API ----
    def submit(self, prompt_ids: list[int], params: SamplingParams, media: tuple = ()) -> Request:
        self.ex.validate_request(prompt_ids, params, media)
        if len(self.queue) >= self.cfg.max_queued:
            self.metrics.rejected += 1
            raise QueueFull(f"{len(self.queue)} requests queued")
        req = Request(prompt_ids=list(prompt_ids), params=params, request_id=self._next_id,
                      media=tuple(replace(m) for m in media))  # each request's own encode state
        if params.enable_thinking:
            from hibana.engine import thinking_budget as _tb
            budget = _tb.resolve(params.max_new_tokens, params.thinking_budget, params.enable_thinking)
            if budget is not None:
                req.thinking = _tb.ThinkingState(budget=budget)
        self._next_id += 1
        if self.sink is not None and params.trace:
            req.trace_rounds = []
        self.queue.append(req)
        return req

    def cancel(self, req: Request) -> None:
        if req.finished:
            return
        req.cancel()
        if req in self.queue:
            self.queue.remove(req)
            forget = getattr(self.ex, "forget", None)  # not in ExecutionBackend: test executors lack it
            if forget is not None:
                forget(req)  # a restore may hold its path
            req._finish("cancelled")
            req.released = True  # queued requests own no resources
            self.metrics.cancelled += 1

    @property
    def active(self) -> int:
        return len(self.queue) + len(self.prefilling) + len(self.running)

    def stats(self, *, include_latencies: bool = True) -> dict:
        d = self.metrics.summary(include_latencies=include_latencies)
        d.update({"queued": len(self.queue), "prefilling": len(self.prefilling), "running": len(self.running),
                  "floor_holds": getattr(self.ex, "floor_holds", 0)})
        cache = self.ex.cache_stats()
        if cache is not None:
            d["cache"] = cache
        if self.sink is not None:
            d["traces"] = self.sink.stats()
        return d

    # ---- loop ----
    def idle(self) -> None:
        """The executor's background cache work, run by every step() and by the engine loop while idle."""
        cache_step = getattr(self.ex, "cache_step", None)  # not in ExecutionBackend: test executors lack it
        if cache_step is not None:
            cache_step(bool(self.prefilling))

    def step(self) -> None:
        t0 = time.perf_counter()
        self.idle()
        self._reap()
        self._admit()
        if self.prefilling:
            self._prefill_step()
            if self.on_progress:
                self.on_progress()
            self._admit()
            # When a foreground/realtime (>0) request is decoding and only lower-priority requests are
            # prefilling, skip the second consecutive prefill chunk so interactive decode is never stalled twice.
            hi_run = max((r.params.priority for r in self.running), default=0)
            hi_pre = max((r.params.priority for r in self.prefilling), default=-1)
            if self.prefilling and not (hi_pre < 0 or (hi_run > 0 and hi_pre < hi_run)):
                self._prefill_step()
                if self.on_progress:
                    self.on_progress()
            for _ in range(self.cfg.decode_steps_per_chunk):
                self._decode()
        else:
            self._decode()
        if self.on_progress:
            self.on_progress()
        self._reap()
        if self.queue and not self.prefilling and not self.running:
            wait = getattr(self.ex, "await_restore", None)  # not in ExecutionBackend: test executors lack it
            if wait is not None:
                wait()  # the head waits for an SSD restore and nothing else runs: no busy loop meanwhile
        self.metrics.steps += 1
        self.metrics.step_seconds += time.perf_counter() - t0

    def run_until_idle(self) -> None:
        while self.active:
            self.step()

    # ---- internals ----
    def _reap(self) -> None:
        for lst in (self.prefilling, self.running):
            for req in list(lst):
                if req.finished or req.cancel_requested:
                    if req.cancel_requested and not req.finished:
                        req._finish("cancelled")
                    self.ex.release(req)
                    lst.remove(req)
                    if req.trace_rounds is not None and self.sink is not None and req.output_ids:
                        self.sink.record(req)
                    if req.finish_reason == "cancelled":
                        self.metrics.cancelled += 1
                    else:
                        self.metrics.finished += 1
                        self.metrics.ttfts.append(req.ttft)

    def _admit(self) -> None:
        """Admit from the queue head, one request at a time (FIFO): its SSD restore first (`prefetch`, where the
        executor has one), then the pure check, then admission. The check budgets the head's own decode reserve and every
        admitted request's outstanding one (SGLang's PrefillAdder: each may still generate up to `reserve_tokens`), so
        a new request does not take the pages the running ones are about to decode into."""
        prefetch = getattr(self.ex, "prefetch", None)  # not in ExecutionBackend: test executors lack it
        while self.queue and len(self.prefilling) + len(self.running) < self.cfg.max_running:
            # Highest priority first; FIFO within the same priority tier.
            best_idx = min(range(len(self.queue)), key=lambda i: (-self.queue[i].params.priority, i))
            req = self.queue[best_idx]
            limit = self.cfg.reserve_tokens
            reserve = self.ex.admission_reserve(req, limit) + sum(
                self.ex.admission_reserve(r, limit) for r in (*self.prefilling, *self.running) if not r.finished)
            if prefetch is not None and not prefetch(req.prefill_ids, reserve):
                break  # its stored prefix is still coming back from the SSD
            if not self.ex.can_admit(req.prefill_ids, reserve):
                break
            self.ex.admit(req.prompt_ids, req.params, req)
            self.queue.pop(best_idx)
            self.prefilling.append(req)
            self.metrics.admitted += 1

    def _prefill_step(self) -> None:
        """Spend up to prefill_budget prompt tokens (at most chunk_size each) on
        the prefilling requests in one forward: the fewest remaining prompt
        tokens first (shortest-remaining-first minimizes the mean time to first
        token; ties keep admission order), except that a request passed over
        prefill_max_waits steps in a row goes first. A request prefilling
        alone, with nothing decoding, takes solo_chunk_size: no other request's
        decode waits on the longer step. While requests decode, a chunk ends
        before an image whose encode is still running (`prefill_ready`), so
        their rounds go on beside the encode instead of waiting for it."""
        # on_progress may cancel an admitted request between the two chunks.
        # Remove it before reserving the next prefill chunk.
        self._reap()
        budget, chunk = self.cfg.prefill_budget, self.cfg.chunk_size
        hi_run = max((r.params.priority for r in self.running), default=0)
        hi_pre = max((r.params.priority for r in self.prefilling), default=-1)
        if len(self.prefilling) == 1 and not self.running and self.cfg.solo_chunk_size > chunk and hi_pre >= 0:
            budget = chunk = self.cfg.solo_chunk_size
        if hi_pre < 0 and not self.running:
            # Never let solo background prefill grab multi-second chunks that head-of-line block arriving voice
            cap = min(chunk, self.cfg.bg_prefill_chunk_cap)
            budget, chunk = min(budget, cap), cap
            self.metrics.throttled_prefill_steps += 1
        elif hi_run > 0 and hi_pre < hi_run:
            cap = min(chunk, self.cfg.bg_prefill_chunk_cap)
            if self.metrics.prefill_ms_per_tok > 0:
                dyn = int(self.cfg.prefill_stall_budget_ms / self.metrics.prefill_ms_per_tok)
                dyn_cap = max(self.cfg.bg_prefill_chunk_min, min(cap, dyn))
                if dyn_cap < cap:
                    cap = dyn_cap
                    self.metrics.stall_budget_clamps += 1
            budget, chunk = min(budget, cap), cap
            self.metrics.throttled_prefill_steps += 1
        chunks: list[tuple[Request, int]] = []
        waits = self._prefill_waits
        order = sorted(
            self.prefilling,
            key=lambda r: (
                -r.params.priority,
                waits.get(r.request_id, 0) < self.cfg.prefill_max_waits,
                r.prefill_len - r.prefill_pos,
            ),
        )
        ready = getattr(self.ex, "prefill_ready", None)  # not in ExecutionBackend: test executors lack it
        for req in order:
            if budget <= 0:
                break
            if chunks and req.params.priority < chunks[0][0].params.priority:
                break
            n = min(budget, chunk, req.prefill_len - req.prefill_pos)
            if req.params.priority < 0:
                n = min(n, self.cfg.bg_prefill_chunk_cap)
            if req.media and n > 0 and ready is not None:
                n = ready(req, n, wait=not self.running)
            if n > 0:
                chunks.append((req, n))
                budget -= n
        served = {r.request_id for r, _ in chunks}
        self._prefill_waits = {r.request_id: 0 if r.request_id in served else waits.get(r.request_id, 0) + 1 for r in self.prefilling}
        if not chunks:
            return
        t_pf0 = time.perf_counter()
        try:
            self.ex.prefill_batch(chunks)
        except MemoryError:
            self._retract(chunks[-1][0])
            return
        pf_ms = (time.perf_counter() - t_pf0) * 1000.0
        n_tok = sum(n for _, n in chunks)
        if n_tok >= 256 and pf_ms > 0:
            rate = pf_ms / n_tok
            prev = self.metrics.prefill_ms_per_tok
            self.metrics.prefill_ms_per_tok = rate if prev <= 0 else (0.75 * prev + 0.25 * rate)
        self.metrics.prefill_chunks += 1
        self.metrics.prefill_tokens += n_tok
        for req, _ in chunks:
            if req.prefill_done:
                self.prefilling.remove(req)
                self.running.append(req)  # terminal requests still need to be reaped
        self._reap()

    def _decode(self) -> None:
        self._reap()
        if not self.running:
            return
        batch = list(self.running)
        hi_prio = max(r.params.priority for r in batch)
        if hi_prio > 0 and any(r.params.priority < hi_prio for r in batch):
            cycle = self.cfg.priority_preempt_cycle
            if cycle > 1 and (self._prio_decode_tick % cycle) != (cycle - 1):
                batch = [r for r in batch if r.params.priority == hi_prio]
                self.metrics.preempt_decode_steps += 1
            self._prio_decode_tick += 1
        before = {r.request_id: len(r.output_ids) for r in batch}
        while batch:
            try:
                self.ex.decode_step(batch)
                break
            except MemoryError:
                # Always evict lowest-priority (newest within that tier) first so voice/foreground stay resident.
                victim = min(batch, key=lambda r: (r.params.priority, -r.request_id))
                self._retract(victim)
                batch = [r for r in batch if r is not victim]
        self.metrics.decode_steps += 1
        self.metrics.decode_tokens += sum(len(r.output_ids) - before[r.request_id] for r in batch)

    def _retract(self, req: Request) -> None:
        for lst in (self.prefilling, self.running):
            if req in lst:
                lst.remove(req)
        self.ex.retract(req)
        self.queue.insert(0, req)
        self.metrics.retractions += 1
