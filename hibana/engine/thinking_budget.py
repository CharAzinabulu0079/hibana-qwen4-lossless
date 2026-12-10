"""Thinking budget controller: soft close, hard close, and planning-loop circuit breaker.

Why this exists
---------------
Batch 9A measured the failure precisely. On open-ended "design / analyse" prompts with
`enable_thinking=true`, the model never leaves the thinking block: it keeps enumerating
"Need maybe mention X" until `max_tokens` runs out, so `content` comes back empty. Raising the
budget to 8192 did not help (one run produced 27178 characters of reasoning and zero answer), and
v2 fails the same way, so it is not a regression from any particular checkpoint -- it is what the
model does when nothing tells it to stop.

This module is that "something". It is a per-request state machine that watches the thinking
block and, in three stages, makes the model close it:

  stage 1  think_tokens < grace_start        no intervention at all
  stage 2  grace_start <= t < budget         at a newline / sentence end, bias </think> upward,
                                             ramping +2.0 -> +6.0 as the budget is approached
  stage 3  t >= budget                       force the close: newline (if needed), </think>, newline

and independently of the budget, a circuit breaker (toggleable via `HIBANA_THINKING_LOOP_BREAKER`)
that fires when the thinking block genuinely loops:

  * verbatim contiguous cycle at the tail (8-gram x3, or any period 4..48 repeating contiguously
    for >=32 tokens / >=3-5 repeats with >=2 distinct tokens), or
  * the same 6-token line/sentence opener (strictly anchored after a newline or CJK/non-dot
    sentence boundary, never mid-identifier / mid-IP / mid-URL) repeated 8+ non-overlapping times
    within 256 tokens.

Design constraints
------------------
* **`enable_thinking=false` must cost nothing.** `resolve()` returns None and every call site
  short-circuits on `if state is None`, so a no-think request never touches this code beyond one
  attribute read.
* **No GPU dependency.** Everything here is plain Python over token ids and an optional logits
  row, so the unit tests run without a device.
* **The bias is additive on the logits row**, applied before the sampler's argmax/softmax, so it
  works identically on the plain decode path and on the speculative verify path (both funnel
  through `Sampler.sample`).
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field

# Qwen3.8-Flash-Next token ids, read from the served tokenizer (vocab 248077).
THINK_END_ID = 248069      # "</think>"
NEWLINE_ID = 198           # "\n"
DOUBLE_NEWLINE_ID = 271    # "\n\n"
IM_END_ID = 248046         # "<|im_end|>"

NEWLINE_IDS = frozenset({NEWLINE_ID, DOUBLE_NEWLINE_ID})

# Sentence-ending punctuation, as token ids of the served tokenizer. A close is only offered at a
# natural boundary; biasing mid-clause would cut the model off in the middle of a word.
SENTENCE_END_IDS = frozenset({
    13,      # "."
    1710,    # "。"
    30,      # "?"
    10992,   # "？"
    25,      # ":"
    4960,    # "："
    0,       # "!"
    6115,    # "！"
    26,      # ";"
    24178,   # "；"
    NEWLINE_ID,
    DOUBLE_NEWLINE_ID,
})

# Strict line/sentence opener boundaries for `_head_loop()`. Deliberately excludes ASCII ".",
# ":" and ";" so IP addresses (10.0.x.y), URLs (/api.php/provide/vod), version numbers
# (8.0.1), filenames (`saa-agi-vc205.apk`), JSON keys, and hex dumps never masquerade as
# sentence openers.
LOOP_BOUNDARY_IDS = frozenset({
    NEWLINE_ID,
    DOUBLE_NEWLINE_ID,
    1710,    # "。"
    10992,   # "？"
    6115,    # "！"
    30,      # "?"
    0,       # "!"
})

GRACE_FRACTION = 0.90
GRACE_BIAS_START = 2.0
GRACE_BIAS_END = 6.0
DEFAULT_BUDGET_FRACTION = 0.72
ANSWER_RESERVE_CAP = 512
ANSWER_RESERVE_FLOOR = 128

LOOP_WINDOW = 384
LOOP_NGRAM = 8
LOOP_NGRAM_REPEATS = 3
LOOP_CONTIG_MIN_PERIOD = 4
LOOP_CONTIG_MAX_PERIOD = 48
LOOP_HEAD_LEN = 6
LOOP_HEAD_WINDOW = 256
LOOP_HEAD_REPEATS = 8

# Counters, module level so /get_server_info can read them without holding a request.
COUNTERS = {"grace_closes": 0, "hard_closes": 0, "loop_breaks": 0}
DETAIL_COUNTERS = {"loop_breaks_ngram": 0, "loop_breaks_head": 0}


def _loop_breaker_enabled() -> bool:
    from hibana.engine.config import current

    return current().thinking_loop_breaker


def _loop_head_repeats() -> int:
    from hibana.engine.config import current

    v = current().thinking_loop_head_repeats
    return v if v >= 2 else LOOP_HEAD_REPEATS


def counters() -> dict:
    return dict(COUNTERS)


def detail_counters() -> dict:
    return {
        **DETAIL_COUNTERS,
        "loop_breaker_enabled": _loop_breaker_enabled(),
        "loop_head_repeats": _loop_head_repeats(),
    }


def reset_counters() -> None:
    for k in COUNTERS:
        COUNTERS[k] = 0
    for k in DETAIL_COUNTERS:
        DETAIL_COUNTERS[k] = 0


@dataclass(frozen=True)
class ThinkingBudget:
    """The resolved budget for one request."""
    budget: int
    grace_start: int
    max_tokens: int

    @property
    def answer_reserve(self) -> int:
        return max(0, self.max_tokens - self.budget)


def answer_reserve(max_tokens: int) -> int:
    """Tokens held back for the answer: min(512, max(128, max_tokens // 4))."""
    return min(ANSWER_RESERVE_CAP, max(ANSWER_RESERVE_FLOOR, max_tokens // 4))


def resolve(max_tokens: int, thinking_budget: int | None, enable_thinking: bool) -> ThinkingBudget | None:
    """The budget for this request, or None when the controller must stay out of the way.

    * `enable_thinking` false            -> None (O(1) bypass, the whole point of the contract)
    * `thinking_budget == -1`            -> None (explicit opt-out of the automatic guard)
    * `thinking_budget > 0`              -> min(that, max_tokens - answer_reserve)
    * `thinking_budget` None             -> int(max_tokens * 0.72), same cap
    """
    if not enable_thinking:
        return None
    if thinking_budget is not None and thinking_budget < 0:
        return None
    reserve = answer_reserve(max_tokens)
    ceiling = max(1, max_tokens - reserve)
    if thinking_budget is not None and thinking_budget > 0:
        budget = min(int(thinking_budget), ceiling)
    else:
        frac_env = os.environ.get("HIBANA_THINKING_BUDGET_FRACTION", "")
        try:
            frac = float(frac_env) if frac_env else DEFAULT_BUDGET_FRACTION
            if not (0.1 <= frac <= 0.95):
                frac = DEFAULT_BUDGET_FRACTION
        except ValueError:
            frac = DEFAULT_BUDGET_FRACTION
        budget = min(int(max_tokens * frac), ceiling)
    budget = max(1, budget)
    return ThinkingBudget(budget=budget, grace_start=max(1, int(budget * GRACE_FRACTION)),
                          max_tokens=max_tokens)


@dataclass
class ThinkingState:
    """Per-request state. Attached to the Request only when the controller is active."""
    budget: ThinkingBudget
    in_thinking: bool = True
    think_tokens: int = 0
    phase: str = "normal"          # normal | grace | force
    pending_close: int = 0         # steps left in the forced close sequence
    recent: deque = field(default_factory=lambda: deque(maxlen=LOOP_WINDOW))
    closed_by: str = ""            # "" | "natural" | "grace" | "hard" | "loop"

    # ---- observation -------------------------------------------------------
    def observe(self, token: int) -> None:
        """Feed one emitted token. Leaves the thinking block on </think>."""
        if not self.in_thinking:
            return
        if token == THINK_END_ID:
            self.in_thinking = False
            if not self.closed_by:
                self.closed_by = "natural"
            self.phase = "done"
            self.pending_close = 0
            return
        self.think_tokens += 1
        self.recent.append(int(token))

    # ---- loop detection ----------------------------------------------------
    def _ngram_loop(self) -> bool:
        buf = list(self.recent)
        L = len(buf)
        # Preserve exact 8-gram x 3 contiguous contract (skipping degenerate 1-token dividers)
        n = LOOP_NGRAM
        if L >= n * LOOP_NGRAM_REPEATS and buf[-1] == buf[-1 - n]:
            tail = buf[-n * LOOP_NGRAM_REPEATS:]
            first = tail[:n]
            if len(set(first)) >= 2 and all(
                tail[i * n:(i + 1) * n] == first for i in range(1, LOOP_NGRAM_REPEATS)
            ):
                return True
        # General contiguous repeating-cycle check for periods 4..48
        # (e.g. 4-token "Writing shell commands..." or 12-48 token repeating sentences)
        for p in range(LOOP_CONTIG_MIN_PERIOD, LOOP_CONTIG_MAX_PERIOD + 1):
            reps = 3 if p >= 12 else (4 if p >= 8 else max(5, (32 + p - 1) // p))
            need = p * reps
            if L < need or buf[-1] != buf[-1 - p]:
                continue
            tail = buf[-need:]
            first = tail[:p]
            if len(set(first)) < 2:
                continue
            if all(tail[k * p:(k + 1) * p] == first for k in range(1, reps)):
                return True
        return False

    def _head_loop(self) -> bool:
        n = LOOP_HEAD_LEN
        min_rep = _loop_head_repeats()
        if len(self.recent) < n * min_rep:
            return False
        window = list(self.recent)[-LOOP_HEAD_WINDOW:]
        win_len = len(window)
        at_start_of_think = self.think_tokens == win_len
        heads: dict[tuple, int] = {}
        last_pos: dict[tuple, int] = {}
        for i in range(0, win_len - n + 1):
            if i == 0:
                if not at_start_of_think:
                    continue
            elif window[i - 1] not in LOOP_BOUNDARY_IDS:
                continue
            h = tuple(window[i:i + n])
            if len(set(h)) < 2:
                continue
            prev_i = last_pos.get(h)
            if prev_i is not None and i < prev_i + n:
                continue
            last_pos[h] = i
            cnt = heads.get(h, 0) + 1
            heads[h] = cnt
            if cnt >= min_rep:
                return True
        return False

    def loop_kind(self) -> str:
        if not _loop_breaker_enabled():
            return ""
        if self._ngram_loop():
            return "ngram"
        if self._head_loop():
            return "head"
        return ""

    def loop_detected(self) -> bool:
        return bool(self.loop_kind())

    # ---- the decision for the next step ------------------------------------
    def wants_spec_off(self) -> bool:
        """True while the controller is steering: the draft head must not run ahead of it."""
        return self.in_thinking and (self.phase in ("grace", "force") or self.pending_close > 0)

    def bias(self, last_token: int | None) -> float:
        """Additive logit bias for </think> at this step (0.0 when not steering)."""
        if not self.in_thinking or self.pending_close > 0:
            return 0.0
        if self.phase == "force":
            return GRACE_BIAS_END
        if self.phase == "grace" and last_token is not None and last_token in SENTENCE_END_IDS:
            span = max(1, self.budget.budget - self.budget.grace_start)
            progress = min(1.0, max(0.0, (self.think_tokens - self.budget.grace_start) / span))
            return GRACE_BIAS_START + (GRACE_BIAS_END - GRACE_BIAS_START) * progress
        return 0.0

    def forced_token(self, last_token: int | None) -> int | None:
        """The token the close sequence must emit next, or None when free to sample."""
        if not self.in_thinking:
            return None
        if self.pending_close > 0:
            # newline (only if the previous token was not already a newline) -> </think> -> newline
            if self.pending_close == 3:
                if last_token in NEWLINE_IDS:
                    # Collapse pending_close 3->2 so advance() transitions 2->1 and
                    # THINK_END_ID is guaranteed to be emitted exactly once.
                    self.pending_close = 2
                    return THINK_END_ID
                return NEWLINE_ID
            if self.pending_close == 2:
                return THINK_END_ID
            return NEWLINE_ID
        return None

    def advance(self, token: int | None = None) -> None:
        """Called after a forced token was emitted."""
        if self.pending_close <= 0:
            return
        if token == THINK_END_ID:
            self.pending_close = min(self.pending_close - 1, 1)
        else:
            self.pending_close -= 1
        if self.pending_close <= 0:
            self.pending_close = 0
            self.in_thinking = False
            self.phase = "done"

    def begin_close(self, reason: str, last_token: int | None = None, loop_kind: str = "") -> None:
        """Enter the forced close sequence."""
        if not self.in_thinking or self.pending_close > 0:
            return
        self.phase = "force"
        self.closed_by = reason
        self.pending_close = 2 if (last_token in NEWLINE_IDS) else 3
        if reason == "hard":
            COUNTERS["hard_closes"] += 1
        elif reason == "loop":
            COUNTERS["loop_breaks"] += 1
            if loop_kind == "ngram":
                DETAIL_COUNTERS["loop_breaks_ngram"] += 1
            elif loop_kind == "head":
                DETAIL_COUNTERS["loop_breaks_head"] += 1
        elif reason == "grace":
            COUNTERS["grace_closes"] += 1

    def step_phase(self, last_token: int | None) -> None:
        """Advance the stage machine before sampling the next token."""
        if not self.in_thinking or self.pending_close > 0:
            return
        if self.think_tokens >= self.budget.budget:
            self.begin_close("hard", last_token=last_token)
            return
        kind = self.loop_kind()
        if kind:
            self.begin_close("loop", last_token=last_token, loop_kind=kind)
            return
        if self.think_tokens >= self.budget.grace_start:
            if self.phase != "grace":
                self.phase = "grace"
            if last_token is not None and last_token in SENTENCE_END_IDS:
                # the bias alone may not be enough at temperature 0; nudge deterministically
                self.begin_close("grace", last_token=last_token)


def apply_bias(logits_row, bias: float, think_end_id: int = THINK_END_ID) -> None:
    """Add `bias` to the </think> logit in place. No-op when bias is 0."""
    if not bias:
        return
    logits_row[think_end_id] = logits_row[think_end_id] + bias
