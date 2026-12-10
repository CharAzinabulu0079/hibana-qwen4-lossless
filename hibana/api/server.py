"""HTTP server: OpenAI-compatible chat/completions, the Anthropic Messages
API on the same chat path, and the SGLang-style /generate the benchmark
harness speaks.

The scheduler runs in one background thread (`EngineLoop`); request handlers
enqueue work and await per-request asyncio queues that the loop fills after
every step. All GPU work stays on the engine thread.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import dataclasses
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request as HttpRequest
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from jinja2 import TemplateError

from hibana import target as targets
from hibana.cache.ledger import after_plan_bytes
from hibana.distributed import get_tp_info
from hibana.api import media
from hibana.api import messages as messages_api
from hibana.api import refusal_guard
from hibana.api.chat_template import ChatTemplate
from hibana.api.detok import Detokenizer
from hibana.api.parsers.reasoning import ReasoningParser
from hibana.api.parsers.tools import (IncrementalToolCallParser, TOOL_CALL_START, bare_tool_hold_len, bare_tool_start, fast_close_tool_tail,
                                   has_tool_call, parse_tool_calls)
from hibana.api.validation import _output_spec, _sampling_from, _stops, _template_kwargs
from hibana.engine.loop import EngineUnavailable, Ticket, EngineLoop
from hibana.engine.grammar import Grammars
from hibana.engine.sampler import InvalidRequest
from hibana.engine.scheduler import QueueFull, Scheduler
from hibana.tokenizer import SnapshotTokenizer



MAX_CHOICES = 16  # n per chat request: the scheduler queues what exceeds four running


def _rescue_stray_tool_calls(text: str) -> tuple[str, int]:
    """Mia-style Stray-call Rescue: when a request has NO tools attached, if the model
    still wraps code or text inside <tool_call>...</tool_call>, unwrap the payload
    so usable output is preserved instead of leaked XML or empty content."""
    if TOOL_CALL_START not in text:
        return text, 0
    import re
    rescued = 0

    def _unwrap(match: re.Match) -> str:
        nonlocal rescued
        inner = match.group(1).strip()
        # 1) Qwen XML style: <function=name><parameter=code>...</parameter></function>
        params = re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", inner, flags=re.S)
        if params:
            rescued += 1
            preferred = [v.strip() for k, v in params if k.strip().lower() in ("code", "content", "script", "command", "text", "body") and v.strip()]
            if preferred:
                return "\n".join(preferred)
            vals = [v.strip() for _, v in params if v.strip()]
            return "\n".join(vals) if vals else inner
        # 2) JSON style: {"name": ..., "arguments": {"code": ...}}
        try:
            obj = json.loads(inner)
            if isinstance(obj, dict):
                args = obj.get("arguments", obj)
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                if isinstance(args, dict):
                    for key in ("code", "content", "script", "command", "text", "body"):
                        if isinstance(args.get(key), str) and args[key].strip():
                            rescued += 1
                            return args[key].strip()
                    str_vals = [v.strip() for v in args.values() if isinstance(v, str) and v.strip()]
                    if str_vals:
                        rescued += 1
                        return "\n".join(str_vals)
        except Exception:
            pass
        return match.group(0)

    out = re.sub(r"<tool_call>(.*?)</tool_call>", _unwrap, text, flags=re.S)
    return out, rescued


def _unclosed_tool_block(text: str) -> bool:
    """True when the buffered tool text opens a <function=...> it never closed.

    The model can sample EOS in the middle of a tool call (measured 2026-11-20: a
    browser_use call cut off inside <parameter=sessionId>). The parser then finds no
    call, the partial XML is flushed back as plain content, and a harness that reads
    "text, no tool call" as a finished turn replays the same prompt forever.
    """
    return text.count("<function=") > text.count("</function>")


def _memory_gib() -> dict:
    """What the process holds beyond the ledger's pools: PyTorch's allocated and reserved bytes, now and at their peak
    (reserved only grows: freed blocks stay cached), and the process's resident host memory."""
    import os
    import torch
    gib = lambda v: round(v / 2**30, 2)  # noqa: E731
    with open("/proc/self/statm") as f:
        rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return {"allocated": gib(torch.cuda.memory_allocated()), "reserved": gib(torch.cuda.memory_reserved()),
            "max_allocated": gib(torch.cuda.max_memory_allocated()), "max_reserved": gib(torch.cuda.max_memory_reserved()),
            "rss": gib(rss)}


def create_app(engine: EngineLoop, tok: SnapshotTokenizer, tmpl: ChatTemplate, describe: dict, grammars: Grammars | None = None,
               vision=None) -> FastAPI:
    """`vision`: the target's vision encoder (`model.vision`, engine/contracts.VisionEncoder) when it serves image
    input, else None."""
    MODEL_ID = describe.get("model_path", targets.DEFAULT_TARGET.model_id)  # the served checkpoint id, reported as the model name
    markers = media.Markers(tok, vision) if vision is not None else None
    @asynccontextmanager
    async def lifespan(app):
        yield
        # Uvicorn drains HTTP connections first, then runs ASGI shutdown.
        # Its restored SIGTERM can terminate the process before the caller's
        # Python finally block executes, so engine cleanup belongs here.
        engine.drain(5)
        await asyncio.to_thread(engine.thread.join, 6)

    app = FastAPI(title="hibana", lifespan=lifespan)
    started = time.time()
    # Messages API requests this server declines or reduces, to see what harnesses send.
    messages_stats = {"server_tools_ignored": 0}
    # Requests with constrained output, by kind.
    constrained_stats = {"json_schema": 0, "json_object": 0, "tool_call": 0}
    # Turns the refusal guard changed: a reminder added after repeated refusals, or the turn ended by the server.
    guard_stats = {"refusal_reminders": 0, "refusal_stops": 0}
    # Enumerated read-only stop & EOS recovery telemetry (zero content/credential logging).
    stop_stats = {
        "thinking_eos_attempted": 0,
        "thinking_eos_succeeded": 0,
        "tool_eos_attempted": 0,
        "tool_eos_parsed": 0,
        "tool_eos_failed": 0,
        "tool_eos_fast_closed": 0,
        "stop_trigger_eos_token": 0,
        "stop_trigger_detok_stop": 0,
        "stop_trigger_length": 0,
        "stop_trigger_other": 0,
        "in_thinking_at_final_stop": 0,
        "stray_call_rescued": 0,
        "sanitizing_tags_stripped": 0,
        "bare_tool_holds": 0,
    }

    def _guard(messages: list[dict], body: dict) -> tuple[list[dict], refusal_guard.Refusals | None]:
        """The messages to render (with a reminder after repeated refusals) and, when the server ends the turn
        itself, the refusals that made it (api/refusal_guard.py)."""
        action, found = refusal_guard.decide(messages, body)
        if action == "nudge":
            guard_stats["refusal_reminders"] += 1
            return [*messages, refusal_guard.reminder(found)], None
        if action == "stop":
            guard_stats["refusal_stops"] += 1
            return messages, found
        return messages, None
    grammar_builder = [grammars]  # made from the tokenizer on the first constrained request

    def _constraint(spec: tuple[str, object], tools: list | None, in_reasoning: bool):
        """The request's Constraint (engine/grammar.py); compiling runs off the event loop."""
        if grammar_builder[0] is None:  # the served target's vocabulary: the masks cover its logits rows
            served = targets.get(describe.get("target"))
            grammar_builder[0] = Grammars.from_tokenizer(tok._tok, served.vocab_size, served.stop_token_ids)
        g, (kind, arg), armed = grammar_builder[0], spec, not in_reasoning
        try:
            constraint = (g.tool_call(tools or [], arg, armed) if kind == "tool_call" else
                          g.json_object(armed) if kind == "json_object" else g.json_schema(arg, armed))
        except ValueError as exc:
            raise InvalidRequest(str(exc))
        constrained_stats[kind] += 1
        return constraint

    @app.exception_handler(InvalidRequest)
    async def invalid_request(http, exc):
        return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)

    @app.exception_handler(EngineUnavailable)
    async def engine_unavailable(http, exc):
        return JSONResponse({"error": {"message": "engine unavailable", "type": "server_error"}}, status_code=503)

    async def _stream(events, ticket):
        try:
            async for event in events:
                yield event
        finally:
            cur = ticket[0] if isinstance(ticket, list) else ticket
            if cur is not None:
                engine.cancel(cur)

    async def _collect(ticket: Ticket, detok: Detokenizer, http: HttpRequest | None) -> tuple[list[int], str, str]:
        """Drain a ticket to completion. Returns (ids, text, finish_reason)."""
        ids: list[int] = []
        reason = ""
        while True:
            if http is not None and await http.is_disconnected():
                engine.cancel(ticket)
                return ids, detok.text, "cancelled"
            try:
                new, finished, reason = await asyncio.wait_for(ticket.queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                engine.cancel(ticket)
                raise
            if reason == "error":
                raise EngineUnavailable("engine unavailable")
            ids += new
            detok.update(ids)
            if detok.stopped:
                engine.cancel(ticket)
                return ids, detok.text, "stop"
            if finished:
                return ids, detok.text, reason

    async def _chat_prompt(messages: list[dict], tools: list | None, thinking: bool, kwargs: dict,
                           boundary: bool = True, decode: bool = True) -> tuple[list[int], bool, int, tuple]:
        """Render and encode a chat. Returns (ids, whether the output starts inside a thinking block, with
        `boundary` the token position where its last message starts: `SamplingParams.message_boundary`, 0 if unknown,
        and the prompt's images for the engine: api/media.py, which with `decode` also checks that new ones decode).
        The boundary costs one more render, of the conversation without its last message, and no second encode."""
        folded = fold_system_messages(_tool_arguments_as_objects(_mirror_reasoning(messages)))
        images = []
        if vision is not None:
            folded, images = await asyncio.to_thread(media.prepare, folded, vision, decode)
            folded, tools = media.escape(folded), media.escape(tools)
        head = ""  # rendered before the full prompt: the template's last render is the one tests and logs look at
        if boundary and len(folded) > 1:
            with contextlib.suppress(Exception):  # a template that rejects a partial conversation: no boundary
                head = tmpl.render(folded[:-1], add_generation_prompt=False, enable_thinking=thinking, tools=tools, **kwargs)
        rendered = tmpl.render(folded, enable_thinking=thinking, tools=tools, **kwargs)
        ids, at = _message_boundary(markers or tok, rendered, head)
        _count_boundary_fallback(len(folded) > 1, at, head)
        ids, at, prompt_media = media.expand(ids, at, images, vision) if images else (ids, at, ())
        return ids, thinking and rendered.rstrip().endswith("<think>"), at, prompt_media

    async def _submit(ids: list[int], params, prompt_media: tuple = ()) -> Ticket:
        try:
            return await engine.submit(ids, params, prompt_media)
        except QueueFull as exc:
            raise HTTPException(429, str(exc))

    async def _chat_steps(ticket: Ticket, detok: Detokenizer, http: HttpRequest, in_reasoning: bool, tools: list | None,
                          recover_ctx: dict | None = None, stream_tool_calls: bool = False,
                          active_ticket: list[Ticket] | None = None):
        """Streamed chat output, one step per engine update: yields
        (reasoning_delta, content_delta, tool_calls, finished, reason, n_out).
        Content is held back once a tool call starts; the final step carries
        the parsed calls, with reason "tool_calls" when there are any. Unparsed
        tool buffers are flushed back to content instead of being swallowed.
        If the model hits EOS inside an unclosed <think> (e.g. quoting <|im_end|>),
        performs at most one seamless continuation closing </think>."""
        rp = ReasoningParser(in_reasoning, tools=bool(tools))
        out: list[int] = []
        total_out_prev = 0
        buffered_tool = ""
        buffered_stray = ""
        emitted_content_len = 0
        from hibana.engine.config import current as _current

        _cfg = _current()
        tool_streamer = (
            IncrementalToolCallParser(tools)
            if (stream_tool_calls and tools and _cfg.stream_tool_calls)
            else None
        )
        tool_stream_cursor = 0
        recovered = False
        thinking_recovered = False
        tool_recovered = False
        detok_stopped_hit = False
        while True:
            if await http.is_disconnected():
                engine.cancel(ticket)
                return
            try:
                new, finished, reason = await asyncio.wait_for(ticket.queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                engine.cancel(ticket)
                raise
            if reason == "error":
                engine.cancel(ticket)
                raise EngineUnavailable("engine unavailable")
            out += new
            delta_text = detok.update(out)
            if detok.stopped:
                detok_stopped_hit = True
                engine.cancel(ticket)
                finished, reason = True, "stop"
            r_delta, c_delta = rp.feed(delta_text)
            # One-shot seamless recovery when model samples EOS while still inside <think>
            _stop_ids = getattr(getattr(ticket, "req", None), "params", None)
            _stop_ids = getattr(_stop_ids, "stop_token_ids", None) or ()
            if (finished and reason == "stop" and not recovered and recover_ctx is not None
                    and rp.in_reasoning and not rp.content.strip() and not buffered_tool
                    and out and out[-1] in _stop_ids):
                rem_budget = recover_ctx["params"].max_new_tokens - (total_out_prev + len(out))
                if rem_budget >= 64:
                    bridge = " [EOS]\n</think>\n"
                    bridge_ids = list(tok.encode(bridge))
                    new_ids = list(recover_ctx["ids"]) + list(out[:-1]) + bridge_ids
                    from dataclasses import replace as _dc_replace
                    new_params = _dc_replace(recover_ctx["params"], max_new_tokens=rem_budget)
                    try:
                        new_ticket = await _submit(new_ids, new_params, recover_ctx.get("prompt_media"))
                    except (QueueFull, HTTPException):
                        new_ticket = None
                    if new_ticket is not None:
                        recovered = True
                        thinking_recovered = True
                        stop_stats["thinking_eos_attempted"] += 1
                        print(
                            f"[hibana] thinking-EOS recovery: tokens_in={len(out)} rem_budget={rem_budget}",
                            flush=True,
                        )
                        if r_delta:
                            yield r_delta, "", [], False, None, total_out_prev + len(out)
                        ticket = new_ticket
                        if active_ticket is not None:
                            active_ticket[0] = ticket
                        total_out_prev += len(out)
                        out = []
                        detok = Detokenizer(tok, recover_ctx.get("stop") or [])
                        rp.in_reasoning = False
                        rp._pending = ""
                        continue
            # One-shot seamless recovery when the model samples EOS inside an unclosed
            # <tool_call>. Without this the partial XML is flushed back as plain content,
            # the harness sees a turn with no tool call, and the same prompt is replayed
            # until the goal round limit (measured 2026-11-20: 52 identical turns).
            # E1: Fast-close post-parameter closing tags (`</parameter>\n</`, `\n</parameter`) without a GPU round-trip.
            # Inspect `rp.content` (already updated by `rp.feed(delta_text)`) so closing tags arriving in the
            # final speculative step are caught instead of reading stale `buffered_tool` from step N-1.
            _fast_closed_now = False
            _latest_tool = (rp.content if (tools and has_tool_call(rp.content)) else buffered_tool) if (finished and reason == "stop") else buffered_tool
            if (finished and reason == "stop" and not recovered
                    and tools and out and out[-1] in _stop_ids
                    and _cfg.fast_close_tool_eos):
                if (_latest_tool and _unclosed_tool_block(_latest_tool)
                        and not parse_tool_calls(_latest_tool, tools)[1]):
                    _fc = fast_close_tool_tail(_latest_tool, tools)
                    if _fc is not None:
                        if not buffered_tool:
                            keep = max(0, rp.content.find(TOOL_CALL_START) - (len(rp.content) - len(c_delta)))
                            c_delta = c_delta[:keep]
                            if tool_streamer is not None and not tool_streamer.fallback:
                                tool_stream_cursor = rp.content.find(TOOL_CALL_START)
                        else:
                            c_delta = ""
                        buffered_tool = _fc[0]
                        stop_stats["tool_eos_fast_closed"] += 1
                        _fast_closed_now = True
            # Check `_latest_tool` (already updated with the final speculative round's `delta_text`) instead of
            # stale `buffered_tool` from step N-1, eliminating false GPU recovery when `</function></tool_call>`
            # arrived together with EOS in the final speculative step.
            if (finished and reason == "stop" and not recovered and not _fast_closed_now and recover_ctx is not None
                    and _latest_tool and out and out[-1] in _stop_ids
                    and _unclosed_tool_block(_latest_tool)
                    and not parse_tool_calls(_latest_tool, tools)[1]):
                rem_budget = recover_ctx["params"].max_new_tokens - (total_out_prev + len(out))
                if rem_budget >= 32:
                    new_ids = list(recover_ctx["ids"]) + list(out[:-1])
                    from dataclasses import replace as _dc_replace
                    new_params = _dc_replace(recover_ctx["params"],
                                             max_new_tokens=min(rem_budget, 128),
                                             ignore_eos=True)
                    try:
                        new_ticket = await _submit(new_ids, new_params, recover_ctx.get("prompt_media"))
                    except (QueueFull, HTTPException):
                        new_ticket = None
                    if new_ticket is not None:
                        recovered = True
                        tool_recovered = True
                        stop_stats["tool_eos_attempted"] += 1
                        if r_delta:
                            yield r_delta, "", [], False, None, total_out_prev + len(out)
                        # Continue the same block: no bridge text (it would land inside the
                        # parameter value), and EOS is suppressed so the model has to finish
                        # the call instead of stopping in the same place. The budget is
                        # capped because ignore_eos cannot stop on its own.
                        print(f"[hibana] tool-call EOS recovery: {len(out)} tokens in, "
                              f"{rem_budget} left, tail={buffered_tool[-60:]!r}", flush=True)
                        ticket = new_ticket
                        if active_ticket is not None:
                            active_ticket[0] = ticket
                        total_out_prev += len(out)
                        out = []
                        detok = Detokenizer(tok, recover_ctx.get("stop") or [])
                        continue
            if finished:
                r2, c2 = rp.finish()
                r_delta += r2
                c_delta += c2
            calls: list[dict] = []
            # A call written without the <tool_call> envelope (Qwen4-35B-A3B) still starts a buffered tool block:
            # the incremental streamer keeps its envelope-only state machine, and `parse_tool_calls` reads the
            # bare block once the buffer is whole, so the wrapped path 3.8fn uses is untouched.
            if _cfg.strip_sanitizing_tag:
                if "<sanitizing_process/>" in rp.content:
                    _n_san = rp.content.count("<sanitizing_process/>")
                    rp.content = rp.content.replace("<sanitizing_process/>", "")
                    c_delta = c_delta.replace("<sanitizing_process/>", "")
                    emitted_content_len = min(emitted_content_len, len(rp.content))
                    stop_stats["sanitizing_tags_stripped"] += _n_san
                if "<sanitizing_process/>" in r_delta:
                    stop_stats["sanitizing_tags_stripped"] += r_delta.count("<sanitizing_process/>")
                    r_delta = r_delta.replace("<sanitizing_process/>", "")
            bare_at = bare_tool_start(rp.content, tools) if (tools and not has_tool_call(rp.content)) else None
            if not _fast_closed_now and tools and (buffered_tool or has_tool_call(rp.content) or bare_at is not None):
                # Content before a call that starts within this update is still content; slice from
                # emitted_content_len so any previously held `<function=name` prefix never leaks.
                first_hit = not buffered_tool
                start_at = rp.content.find(TOOL_CALL_START) if has_tool_call(rp.content) else (bare_at or 0)
                if buffered_tool:
                    c_delta = ""
                else:
                    emit_to = max(emitted_content_len, start_at)
                    c_delta = rp.content[emitted_content_len:emit_to]
                buffered_tool = rp.content
                if tool_streamer is not None and not tool_streamer.fallback and has_tool_call(rp.content):
                    if first_hit:
                        tool_stream_cursor = rp.content.find(TOOL_CALL_START)
                    if len(buffered_tool) > tool_stream_cursor:
                        calls.extend(tool_streamer.feed(buffered_tool[tool_stream_cursor:]))
                        tool_stream_cursor = len(buffered_tool)
            elif not _fast_closed_now and tools and not buffered_tool:
                if finished:
                    c_delta = rp.content[emitted_content_len:]
                else:
                    _hold = bare_tool_hold_len(rp.content, tools)
                    if _hold > 0:
                        stop_stats["bare_tool_holds"] += 1
                    _emit_to = max(emitted_content_len, len(rp.content) - _hold)
                    c_delta = rp.content[emitted_content_len:_emit_to]
            elif c_delta and not tools and (buffered_stray or TOOL_CALL_START in rp.content):
                # Zero-latency passthrough until <tool_call> appears; hold only stray block for clean unwrap
                keep = 0 if buffered_stray else max(0, rp.content.find(TOOL_CALL_START) - (len(rp.content) - len(c_delta)))
                buffered_stray = rp.content
                c_delta = c_delta[:keep]
            # Early stop during ignore_eos tool-call recovery once the block closes cleanly
            if (tool_recovered and not finished and buffered_tool
                    and not _unclosed_tool_block(buffered_tool)
                    and parse_tool_calls(buffered_tool, tools)[1]):
                engine.cancel(ticket)
                finished, reason = True, "stop"
            emitted_content_len += len(c_delta)
            if finished and buffered_tool:
                if tool_streamer is not None and tool_streamer.has_emitted and not tool_streamer.fallback:
                    if len(buffered_tool) > tool_stream_cursor:
                        calls.extend(tool_streamer.feed(buffered_tool[tool_stream_cursor:]))
                        tool_stream_cursor = len(buffered_tool)
                    calls.extend(tool_streamer.finish())
                    if tool_recovered:
                        print(
                            f"[hibana] tool-call EOS recovery result: parsed={tool_streamer.call_idx} "
                            f"total_tokens={total_out_prev + len(out)} "
                            f"recovery_tokens={len(out)}",
                            flush=True,
                        )
                    reason = "tool_calls"
                else:
                    _, parsed_calls = parse_tool_calls(buffered_tool, tools)
                    calls = parsed_calls
                    if tool_recovered:
                        print(
                            f"[hibana] tool-call EOS recovery result: parsed={len(calls)} "
                            f"total_tokens={total_out_prev + len(out)} "
                            f"recovery_tokens={len(out)}",
                            flush=True,
                        )
                    if calls:
                        reason = "tool_calls"
                    else:
                        # Never silently swallow buffered text when no tool call was parsed
                        c_delta += buffered_tool[emitted_content_len:]
                    emitted_content_len = len(buffered_tool)
            if finished and buffered_stray:
                rescued_text, rescued_n = _rescue_stray_tool_calls(buffered_stray)
                if rescued_n > 0 and TOOL_CALL_START not in rescued_text:
                    stop_stats["stray_call_rescued"] += 1
                c_delta += rescued_text[emitted_content_len:]
                emitted_content_len = len(rescued_text)
            if finished:
                if detok_stopped_hit:
                    stop_stats["stop_trigger_detok_stop"] += 1
                elif reason == "length":
                    stop_stats["stop_trigger_length"] += 1
                elif out and out[-1] in _stop_ids:
                    stop_stats["stop_trigger_eos_token"] += 1
                else:
                    stop_stats["stop_trigger_other"] += 1
                if rp.in_reasoning:
                    stop_stats["in_thinking_at_final_stop"] += 1
                if thinking_recovered and not rp.in_reasoning and (bool(rp.content.strip()) or bool(calls)):
                    stop_stats["thinking_eos_succeeded"] += 1
                if tool_recovered:
                    if calls:
                        stop_stats["tool_eos_parsed"] += 1
                    else:
                        stop_stats["tool_eos_failed"] += 1
            yield r_delta, c_delta, calls, finished, reason, total_out_prev + len(out)
            if finished:
                return

    # ---- plumbing ----
    @app.get("/health")
    @app.get("/ready")
    async def health():
        return JSONResponse({"status": "ok" if engine.healthy else "unavailable", "uptime_seconds": time.time() - started}, status_code=200 if engine.healthy else 503)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "hibana", "root": MODEL_ID}]}

    @app.get("/get_server_info")
    @app.get("/describe")
    async def server_info():
        from hibana.engine.config import current
        info = {**describe, "config": current().describe(), "scheduler": engine.stats()}
        if engine.sched.ex.spec is not None:
            info["spec_stats"] = engine.sched.ex.spec.stats()
        info["messages_api"] = dict(messages_stats)
        info["constrained"] = dict(constrained_stats)
        info["refusal_guard"] = dict(guard_stats)
        info["stop_telemetry"] = dict(stop_stats)
        from hibana.engine import thinking_budget as _tb
        info["thinking_budget"] = _tb.counters()
        info["thinking_budget_detail"] = _tb.detail_counters()
        from hibana.proposers import context_copy as _cc
        info["context_copy"] = _cc.counters()
        from hibana.kernels import fp8_gemv_cuda as _v6_gemv
        info["v6_opt"] = _v6_gemv.counters()
        _model = getattr(engine.sched.ex, "model", None)
        _ple_mod = getattr(_model, "ple", None)
        if _ple_mod is not None and getattr(_ple_mod, "cache", None) is not None:
            info["ple_cache"] = _ple_mod.cache.stats()
        _vis_mod = getattr(_model, "vision", None)
        if _vis_mod is not None and getattr(_vis_mod, "video_trace", None) is not None:
            info["vision_video_trace"] = dict(_vis_mod.video_trace)
        return info

    @app.get("/metrics")
    async def metrics():
        st = engine.stats()
        lines = [f"hibana_{k} {v}" for k, v in st.items() if isinstance(v, (int, float))]
        lines += [f"hibana_messages_{k} {v}" for k, v in messages_stats.items()]
        lines += [f"hibana_stop_{k} {v}" for k, v in stop_stats.items()]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/cache_stats")
    async def cache_stats():
        """Read-only prefix-cache + SSD-tier counters (SARIA admission, Tutti read-priority, restore bandwidth)."""
        st = engine.sched.ex.cache_stats()
        if st is None:
            return JSONResponse({"error": "prefix cache disabled"}, status_code=404)
        # OPT-1B: renders whose last-message boundary could not be located (0 = unknown). A rising count is
        # prefix-cache pressure no admission policy can see: the boundary is what a conversation resumes at.
        st["boundary_fallback_count"] = _boundary_fallbacks["count"]
        return st

    @app.post("/flush_cache")
    async def flush_cache(http: HttpRequest):
        """OPT-1B: audited. A flush drops every cached prefix, so the next turn of every conversation prefills
        again; the caller that issues them is what has to be found, and nothing recorded who did. The line
        carries the client, the user agent and the state being dropped. The ghost table survives it
        (`RadixCache.flush(keep_ghost=True)`), so SARIA admission history is not lost with the KV."""
        before = engine.sched.ex.cache_stats() or {}
        client = http.client.host if http.client is not None else "?"
        agent = (http.headers.get("user-agent") or "-")[:120]
        ssd = before.get("ssd") or {}
        print(f"[hibana] FLUSH_CACHE from {client} ua={agent!r} before: cached_tokens={before.get('cached_tokens')} "
              f"hits={before.get('hits')} misses={before.get('misses')} ghost_entries={before.get('ghost_entries')} "
              f"ssd_prefixes={ssd.get('prefixes')} ssd_used_gib={ssd.get('used_gib')}", flush=True)
        await engine.flush_cache()
        return PlainTextResponse("Cache invalidated; active readers release pinned entries on completion.\n")

    @app.post("/v1/tokenize")
    @app.post("/tokenize")
    async def tokenize(body: dict):
        text = body.get("prompt") if body.get("prompt") is not None else body.get("text", "")
        ids = tok.encode(text)
        return {"tokens": ids, "count": len(ids), "max_model_len": describe.get("context_length", targets.DEFAULT_TARGET.context_length)}

    # ---- /generate (SGLang style) ----
    @app.post("/generate")
    async def generate(body: dict, http: HttpRequest):
        if body.get("input_ids") is not None:
            ids = body["input_ids"]
        else:
            if not isinstance(body.get("text", ""), str):
                raise InvalidRequest("text must be a string")
            ids = tok.encode(body.get("text", ""))
        if not ids:
            raise HTTPException(400, "empty prompt")
        params = _sampling_from(body, max_default=128)
        stop = _stops(body)
        try:
            ticket = await engine.submit(ids, params)
        except QueueFull as exc:
            raise HTTPException(429, str(exc))
        t0 = time.perf_counter()

        def meta(n_out: int, reason: str | None) -> dict:
            req = ticket.req
            info = {
                "id": body.get("rid") or uuid.uuid4().hex,
                "prompt_tokens": len(ids),
                "completion_tokens": n_out,
                "cached_tokens": req.prefix_len,
                "finish_reason": {"type": reason} if reason else None,
                "e2e_latency": time.perf_counter() - t0,
            }
            if req.spec_rounds:
                info["spec_verify_ct"] = req.spec_rounds
                # SGLang's per-request field includes the prefill output.
                info["spec_accept_length"] = n_out / req.spec_rounds
                info["spec_tokens_per_round"] = req.spec_emitted / req.spec_rounds
                info["spec_accept_rate"] = req.spec_accepted / max(1, req.spec_proposed)
                if req.params.relaxed:
                    info["spec_relaxed_tokens"] = req.spec_relaxed
            return info

        if body.get("stream"):
            async def events():
                detok = Detokenizer(tok, stop)
                out: list[int] = []
                while True:
                    if await http.is_disconnected():
                        engine.cancel(ticket)
                        break
                    try:
                        new, finished, reason = await asyncio.wait_for(ticket.queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if reason == "error":
                        yield 'data: {"error": {"message": "engine unavailable", "type": "server_error"}}\n\n'
                        break
                    out += new
                    detok.update(out)
                    if detok.stopped:
                        engine.cancel(ticket)
                        finished, reason = True, "stop"
                    yield f"data: {json.dumps({'text': detok.text, 'output_ids': out, 'meta_info': meta(len(out), reason if finished else None)})}\n\n"
                    if finished:
                        break
                yield "data: [DONE]\n\n"
            return StreamingResponse(_stream(events(), ticket), media_type="text/event-stream")
        out, text, reason = await _collect(ticket, Detokenizer(tok, stop), http)
        return {"text": text, "output_ids": out, "meta_info": meta(len(out), reason)}

    # ---- OpenAI completions ----
    @app.post("/v1/completions")
    async def completions(body: dict, http: HttpRequest):
        prompt = body.get("prompt", "")
        if isinstance(prompt, str):
            ids = tok.encode(prompt)
        elif isinstance(prompt, list) and all(type(t) is int for t in prompt):
            ids = prompt
        else:
            raise InvalidRequest("prompt must be a string or one token ID list")
        params = _sampling_from(body, max_default=16)
        stop = _stops(body)
        try:
            ticket = await engine.submit(ids, params)
        except QueueFull as exc:
            raise HTTPException(429, str(exc))
        cid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return_token_ids = bool(body.get("return_token_ids"))

        def usage(n_out: int) -> dict:
            return {"prompt_tokens": len(ids), "completion_tokens": n_out,
                    "total_tokens": len(ids) + n_out,
                    "prompt_tokens_details": {"cached_tokens": ticket.req.prefix_len}}

        if body.get("stream"):
            async def events():
                detok = Detokenizer(tok, stop)
                out: list[int] = []
                sent_prompt_ids = False
                while True:
                    if await http.is_disconnected():
                        engine.cancel(ticket)
                        break
                    try:
                        new, finished, reason = await asyncio.wait_for(ticket.queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if reason == "error":
                        yield 'data: {"error": {"message": "engine unavailable", "type": "server_error"}}\n\n'
                        break
                    out += new
                    delta = detok.update(out)
                    if detok.stopped:
                        engine.cancel(ticket)
                        finished, reason = True, "stop"
                    chunk = {"id": cid, "object": "text_completion", "created": created, "model": MODEL_ID,
                             "choices": [{"index": 0, "text": delta, "finish_reason": reason if finished else None}]}
                    if return_token_ids:
                        chunk["choices"][0]["token_ids"] = new
                        if not sent_prompt_ids:
                            chunk["choices"][0]["prompt_token_ids"] = ids
                            sent_prompt_ids = True
                    yield f"data: {json.dumps(chunk)}\n\n"
                    if finished:
                        if include_usage:
                            yield f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': MODEL_ID, 'choices': [], 'usage': usage(len(out))})}\n\n"
                        break
                yield "data: [DONE]\n\n"
            return StreamingResponse(_stream(events(), ticket), media_type="text/event-stream")
        out, text, reason = await _collect(ticket, Detokenizer(tok, stop), http)
        choice = {"index": 0, "text": text, "finish_reason": reason}
        if return_token_ids:
            choice.update(token_ids=out, prompt_token_ids=ids)
        return {"id": cid, "object": "text_completion", "created": created, "model": MODEL_ID,
                "choices": [choice], "usage": usage(len(out))}

    # ---- OpenAI chat ----
    @app.post("/v1/chat/completions")
    async def chat(body: dict, http: HttpRequest):
        spec = _output_spec(body)
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(400, "messages required")
        messages = _text_only(messages, images=vision is not None,
                              videos=vision is not None and getattr(vision, "video_token", None) is not None)
        kwargs, thinking = _template_kwargs(body)
        tools = None if body.get("tool_choice") == "none" else body.get("tools")  # "none": generate without tool schemas
        messages, stopped = _guard(messages, body)
        if stopped is not None:
            return _chat_stopped(body, refusal_guard.stop_message(stopped))
        ids, in_reasoning, boundary, prompt_media = await _chat_prompt(messages, tools, thinking, kwargs)
        # Without max_tokens (or max_completion_tokens) a reply may run to the end of the context window, as in the
        # OpenAI API, vLLM and SGLang: a fixed default cut off clients that leave it unset (Aider) mid-thought.
        limit = describe.get("context_length", targets.DEFAULT_TARGET.context_length)
        if "temperature" not in body and "temperature" not in (body.get("sampling_params") or {}):
            # OpenAI's default temperature, and both targets' generation_config (top_p 0.95 and top_k 20 are the
            # defaults). OpenCode sends no sampling fields; greedy thinking looped to max_tokens in its runs.
            body = {**body, "temperature": 1.0}
        _hdr_prio = http.headers.get("x-hibana-priority")
        if _hdr_prio and "priority" not in body and "priority" not in (body.get("sampling_params") or {}):
            body = {**body, "priority": _hdr_prio}
        params = _sampling_from(body, max_default=max(1, limit - len(ids)))
        params.enable_thinking = bool(in_reasoning)
        from hibana.engine.config import current as _chat_cfg
        _min_tk = _chat_cfg().min_thinking_max_tokens
        if _min_tk > 0 and in_reasoning and params.max_new_tokens < _min_tk:
            params.max_new_tokens = min(_min_tk, max(1, limit - len(ids)))
        params.message_boundary = boundary
        if spec is not None:
            params.constraint = await asyncio.to_thread(_constraint, spec, tools, in_reasoning)
        stop = _stops(body)
        n = body.get("n", 1)
        if type(n) is not int or not 1 <= n <= MAX_CHOICES:
            raise InvalidRequest(f"n must be an integer in [1, {MAX_CHOICES}]")
        if n > 1:
            if body.get("stream"):
                raise InvalidRequest("n > 1 requires stream: false")
            return await _chat_choices(ids, params, stop, in_reasoning, tools, n, http, prompt_media)
        ticket = await _submit(ids, params, prompt_media)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def usage(n_out: int, reasoning_tokens: int | None = None) -> dict:
            u = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out,
                 "prompt_tokens_details": {"cached_tokens": ticket.req.prefix_len}}
            if reasoning_tokens is not None:
                u["reasoning_tokens"] = reasoning_tokens
            return u

        if body.get("stream"):
            active_ticket = [ticket]
            async def events():
                sent_role = False
                try:
                    _rctx = {"ids": ids, "params": params, "stop": stop, "prompt_media": prompt_media}
                    async for r_delta, c_delta, calls, finished, reason, n_out in _chat_steps(
                            ticket, Detokenizer(tok, stop), http, in_reasoning, tools, recover_ctx=_rctx,
                            stream_tool_calls=True, active_ticket=active_ticket):
                        delta: dict[str, Any] = {}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        if r_delta:
                            delta["reasoning_content"] = r_delta
                        if c_delta:
                            delta["content"] = c_delta
                        if calls:
                            delta["tool_calls"] = [c if "index" in c else {"index": i, **c} for i, c in enumerate(calls)]
                        if delta or finished:
                            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                                     "choices": [{"index": 0, "delta": delta, "finish_reason": reason if finished else None}]}
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        if finished and include_usage:
                            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [], 'usage': usage(n_out)})}\n\n"
                except EngineUnavailable:
                    yield 'data: {"error": {"message": "engine unavailable", "type": "server_error"}}\n\n'
                yield "data: [DONE]\n\n"
            return StreamingResponse(_stream(events(), active_ticket), media_type="text/event-stream")

        out, text, reason = await _collect(ticket, Detokenizer(tok, stop), http)
        reasoning, content, calls = _split_chat(text, in_reasoning, tools)
        if not tools and TOOL_CALL_START in text and TOOL_CALL_START not in content:
            stop_stats["stray_call_rescued"] += 1
        _stop_ids = getattr(getattr(ticket, "req", None), "params", None)
        _stop_ids = getattr(_stop_ids, "stop_token_ids", None) or ()
        if (in_reasoning and reason == "stop" and not content.strip() and not calls
                and out and out[-1] in _stop_ids and "</think>" not in text):
            rem_budget = params.max_new_tokens - len(out)
            if rem_budget >= 64:
                from dataclasses import replace as _dc_replace
                bridge_ids = list(tok.encode(" [EOS]\n</think>\n"))
                t2 = await _submit(list(ids) + list(out[:-1]) + bridge_ids, _dc_replace(params, max_new_tokens=rem_budget), prompt_media)
                out2, text2, reason = await _collect(t2, Detokenizer(tok, stop), http)
                _, content, calls = _split_chat(text2, False, tools)
                out = out + out2
        message: dict[str, Any] = {"role": "assistant", "content": content if content or not calls else None}
        if reasoning:
            message["reasoning_content"] = reasoning
        if calls:
            message["tool_calls"] = calls
            reason = "tool_calls"
        reasoning_tokens = len(tok.encode(reasoning)) if reasoning else 0
        return {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                "usage": usage(len(out), reasoning_tokens)}

    def _chat_stopped(body: dict, text: str):
        """A chat turn the server ends itself (the refusal guard): the text as the reply, no generation."""
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if body.get("stream"):
            def chunk(delta, finish):
                return f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n"
            events = [chunk({"role": "assistant", "content": text}, None), chunk({}, "stop")]
            if (body.get("stream_options") or {}).get("include_usage"):
                events.append(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [], 'usage': usage})}\n\n")
            return StreamingResponse(iter(events + ["data: [DONE]\n\n"]), media_type="text/event-stream")
        return {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": usage}

    async def _chat_choices(ids, params, stop, in_reasoning, tools, n, http, prompt_media=()):
        """n choices from one prefill. A one-token primer prefills the prompt
        and, when the engine reaps it at the start of its next step, publishes
        it to the prefix cache; the n samples are admitted after that reap, so
        each resumes from the cached prompt (at most 64 tokens re-prefilled)
        and they decode side by side. Seeds are seed + i when a seed is given."""
        primer = await _submit(ids, dataclasses.replace(params, max_new_tokens=1, trace=False, seed=None), prompt_media)
        await _collect(primer, Detokenizer(tok, []), http)
        base = params.seed
        tickets = [await _submit(ids, dataclasses.replace(params, seed=None if base is None else base + i), prompt_media)
                   for i in range(n)]
        results = await asyncio.gather(*[_collect(t, Detokenizer(tok, stop), http) for t in tickets])
        choices, completion, reasoning_total = [], 0, 0
        for i, (out, text, reason) in enumerate(results):
            reasoning, content, calls = _split_chat(text, in_reasoning, tools)
            message: dict[str, Any] = {"role": "assistant", "content": content if content or not calls else None}
            if reasoning:
                message["reasoning_content"] = reasoning
                reasoning_total += len(tok.encode(reasoning))
            if calls:
                message["tool_calls"] = calls
                reason = "tool_calls"
            choices.append({"index": i, "message": message, "finish_reason": reason})
            completion += len(out)
        usage = {"prompt_tokens": len(ids), "completion_tokens": completion, "total_tokens": len(ids) + completion,
                 "prompt_tokens_details": {"cached_tokens": primer.req.prefix_len}, "reasoning_tokens": reasoning_total}
        return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
                "model": MODEL_ID, "choices": choices, "usage": usage}

    # ---- Anthropic Messages ----
    async def _messages_errors(handler, http: HttpRequest):
        """Run a Messages handler, reporting failures in Anthropic's error shape."""
        def error(status: int, kind: str, message: str) -> JSONResponse:
            return JSONResponse(messages_api.error_body(kind, message), status_code=status)
        try:
            body = await http.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return error(400, "invalid_request_error", "request body must be a JSON object")
        try:
            return await handler(body, http)
        except InvalidRequest as exc:
            return error(400, "invalid_request_error", str(exc))
        except HTTPException as exc:
            return error(exc.status_code, "rate_limit_error" if exc.status_code == 429 else "invalid_request_error", str(exc.detail))
        except EngineUnavailable:
            return error(503, "overloaded_error", "engine unavailable")

    async def _messages_prompt(body: dict, choice: str, boundary: bool = True, decode: bool = True) -> tuple[messages_api.MessagesRequest, list[dict] | None,
                                                                                    list[int], bool, int, tuple]:
        req = messages_api.parse_request(body, images=vision is not None)
        req.messages, req.stopped = _guard(req.messages, body)
        kwargs, thinking = _template_kwargs(body)
        if req.thinking is not None:
            thinking = req.thinking
        tools = None if choice == "none" else req.tools
        try:
            ids, in_reasoning, at, prompt_media = await _chat_prompt(req.messages, tools, thinking, kwargs, boundary, decode)
        except TemplateError as exc:
            raise InvalidRequest(f"the conversation cannot be rendered: {exc}")
        return req, tools, ids, in_reasoning, at, prompt_media

    @app.post("/v1/messages")
    async def messages(http: HttpRequest):
        return await _messages_errors(_messages, http)

    async def _messages(body: dict, http: HttpRequest):
        choice = messages_api.tool_choice(body)
        forced = None
        if choice in ("any", "tool"):
            name = body["tool_choice"].get("name") if choice == "tool" else None
            if choice == "tool" and (not isinstance(name, str) or not name):
                raise InvalidRequest("tool_choice of type 'tool' needs a name")
            forced = ("tool_call", name)
        model = body.get("model", MODEL_ID)
        if not isinstance(model, str):
            raise InvalidRequest("model must be a string")
        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            raise InvalidRequest("max_tokens is required")
        req, tools, ids, in_reasoning, boundary, prompt_media = await _messages_prompt(body, choice)
        messages_stats["server_tools_ignored"] += req.ignored_tools
        if req.stopped is not None:
            return _messages_stopped(body, model, refusal_guard.stop_message(req.stopped))
        limit = describe.get("context_length", targets.DEFAULT_TARGET.context_length)
        if len(ids) >= limit:
            raise InvalidRequest(f"prompt is too long: {len(ids)} tokens > {limit - 1} maximum")
        if isinstance(max_tokens, (int, float)) and not isinstance(max_tokens, bool):
            max_tokens = min(max_tokens, limit - len(ids))  # clients size max_tokens for a larger window
        sampling = {k: body[k] for k in ("temperature", "top_p", "top_k", "trace", "accept_top_k", "accept_margin", "accept_soft") if k in body}
        # Anthropic's default temperature, and both targets' generation_config (top_p 0.95 and top_k 20 are the
        # chat defaults). Claude Code sends no sampling fields; greedy thinking looped to max_tokens in its sessions.
        sampling.setdefault("temperature", 1.0)
        params = _sampling_from({**sampling, "max_tokens": max_tokens})
        params.message_boundary = boundary
        if forced is not None:
            if not tools:
                raise InvalidRequest("a tool_choice that requires a call needs tools")
            params.constraint = await asyncio.to_thread(_constraint, forced, tools, in_reasoning)
        stop = _stops({"stop": body.get("stop_sequences")})
        ticket = await _submit(ids, params, prompt_media)
        mid = messages_api.new_id("msg")

        def usage(n_out: int) -> dict:
            cached = ticket.req.prefix_len
            return {"input_tokens": len(ids) - cached, "output_tokens": n_out,
                    "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached}

        detok = Detokenizer(tok, stop)
        if body.get("stream"):
            sse = messages_api.sse
            active_ticket = [ticket]

            async def events():
                # The prefix match is not known before admission; message_delta reports the final split.
                yield sse("message_start", {"type": "message_start", "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": model, "content": [],
                    "stop_reason": None, "stop_sequence": None, "usage": {
                        "input_tokens": len(ids), "output_tokens": 0,
                        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}})
                yield sse("ping", {"type": "ping"})
                writer = messages_api.EventWriter()
                try:
                    async for r_delta, c_delta, calls, finished, reason, n_out in _chat_steps(
                            ticket, detok, http, in_reasoning, tools, stream_tool_calls=True, active_ticket=active_ticket):
                        for event in writer.delta("thinking", r_delta) + writer.delta("text", c_delta):
                            yield event
                        if calls and not finished:
                            for event in writer.tool_deltas(calls):
                                yield event
                        if finished:
                            for event in writer.finish(calls):
                                yield event
                            stop_reason, stop_sequence = messages_api.stop_reason(reason, detok.stop_hit)
                            yield sse("message_delta", {"type": "message_delta", "delta": {
                                "stop_reason": stop_reason, "stop_sequence": stop_sequence}, "usage": usage(n_out)})
                            yield sse("message_stop", {"type": "message_stop"})
                except EngineUnavailable:
                    yield sse("error", messages_api.error_body("overloaded_error", "engine unavailable"))
            return StreamingResponse(_stream(events(), active_ticket), media_type="text/event-stream")

        out, text, reason = await _collect(ticket, detok, http)
        reasoning, content, calls = _split_chat(text, in_reasoning, tools)
        stop_reason, stop_sequence = messages_api.stop_reason("tool_calls" if calls else reason, detok.stop_hit)
        return {"id": mid, "type": "message", "role": "assistant", "model": model,
                "content": messages_api.content_blocks(reasoning, content, calls),
                "stop_reason": stop_reason, "stop_sequence": stop_sequence, "usage": usage(len(out))}

    def _messages_stopped(body: dict, model: str, text: str):
        """A Messages turn the server ends itself (the refusal guard): one text block, end_turn, no generation."""
        mid = messages_api.new_id("msg")
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        if body.get("stream"):
            sse = messages_api.sse
            writer = messages_api.EventWriter()
            events = [sse("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "model": model, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": usage}})]
            events += writer.delta("text", text) + writer.finish([])
            events += [sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": usage}),
                       sse("message_stop", {"type": "message_stop"})]
            return StreamingResponse(iter(events), media_type="text/event-stream")
        return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": usage}

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(http: HttpRequest):
        async def count(body: dict, http: HttpRequest):
            # A forced tool_choice does not change the prompt; an image's count needs only its header.
            _, _, ids, _, _, _ = await _messages_prompt(body, messages_api.tool_choice(body), boundary=False, decode=False)
            return {"input_tokens": len(ids)}
        return await _messages_errors(count, http)

    return app


_OPENAI_MEDIA = ("image_url", "input_image", "image", "input_audio", "file", "video_url", "input_video", "video")


def _text_only(messages: list, images: bool = False, videos: bool = False) -> list:
    """Media parts the model cannot read (all of them, or with `images`/`videos` all but those: api/media.py). One a
    tool returned becomes the note the Messages API uses (an agent reading a PNG keeps going); one anywhere else is a
    400, not a reply about content the model never saw."""
    readable = (media.IMAGE_PARTS if images else ()) + (media.VIDEO_PARTS if videos else ())
    unreadable = tuple(k for k in _OPENAI_MEDIA if k not in readable)
    out = []
    for i, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list) or not any(isinstance(p, dict) and p.get("type") in unreadable for p in content):
            out.append(message)
            continue
        if message.get("role") != "tool":
            kind = next(p["type"] for p in content if isinstance(p, dict) and p.get("type") in unreadable)
            raise messages_api.unsupported(kind, f"messages[{i}]", images)
        content = [{"type": "text", "text": messages_api.media_note("image" if "image" in p["type"] else p["type"], images)}
                   if isinstance(p, dict) and p.get("type") in unreadable else p for p in content]
        out.append({**message, "content": content})
    return out


def _text_of(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


# OPT-1B: renders whose last-message boundary could not be located, exposed as /cache_stats.boundary_fallback_count.
_boundary_fallbacks = {"count": 0}


def _count_boundary_fallback(multi_turn: bool, at: int, head: str = "") -> None:
    """Count a render whose last-message boundary could not be located (Batch 6C + 6D narrowing).

    Three conditions, all of them "was there a boundary to find at all":

    * `multi_turn` -- `_chat_prompt` renders `head` only when the conversation has more than one
      message, so a single-turn request always comes back with 0 and is not a failure. Counting
      those made the metric an upper bound dominated by ordinary one-shot traffic.
    * `head` -- the prefix render actually produced text. The served template raises "No user query
      found in messages." for a conversation whose only earlier message is a system message, which
      is the first turn of every conversation that opens with one; `_chat_prompt` suppresses that
      and leaves `head` empty. That is a structural non-case, not a boundary that went missing, and
      counting it moved the counter on every first turn (measured in Batch 6C: shape A +1, shape B
      +0). Batch 6D closes it.

    Narrowed this way, a rising count means real multi-turn prefix pressure: a prefix that rendered
    but whose boundary could not be located."""
    if multi_turn and head and not at:
        _boundary_fallbacks["count"] += 1


def _message_boundary(tok, rendered: str, head: str) -> tuple[list[int], int]:
    """Encode `rendered` and find where its last message starts: the token at which `head` (the render of the
    conversation without its last message) ends. With a tokenizer that reports offsets (`encode_with_offsets`), the token
    that starts exactly where the head ends, from the one encode; otherwise the head encoded on its own, if
    its tokens are a prefix of the prompt's. 0 when the head is not a prefix of the rendered text or no token starts
    where it ends."""
    with_offsets = getattr(tok, "encode_with_offsets", None)
    if not head or len(head) >= len(rendered) or not rendered.startswith(head):
        return tok.encode(rendered), 0
    if with_offsets is not None:
        ids, offsets = with_offsets(rendered)
        i = bisect.bisect_left([start for start, _ in offsets], len(head))
        return ids, i if 0 < i < len(ids) and offsets[i][0] == len(head) else 0
    ids, prefix = tok.encode(rendered), list(tok.encode(head))
    return ids, len(prefix) if 0 < len(prefix) < len(ids) and list(ids[:len(prefix)]) == prefix else 0


def _mirror_reasoning(messages: list[dict]) -> list[dict]:
    """OPT-1B: the template reads an assistant turn's reasoning from `reasoning_content` only. A client that
    names the field `reasoning` therefore renders the same conversation as a different prompt (an empty
    ` thinking` block) and misses the prefix cache. Mirror the one name onto the other on assistant turns that
    carry only one of them; a turn that carries both is left exactly as the client wrote it."""
    out = []
    for message in messages:
        if (isinstance(message, dict) and message.get("role") == "assistant"
                and "reasoning" in message and "reasoning_content" not in message):
            message = {**message, "reasoning_content": message["reasoning"]}
        out.append(message)
    return out


def fold_system_messages(messages: list[dict]) -> list[dict]:
    """The template accepts one system message, first. Clients send more:
    several leading ones (OpenCode) and instructions later in the
    conversation (Claude Code). Merge the leading run; render a later one in
    place as a user turn in <system-reminder> tags, which keeps the prefix
    before it (and its cache) unchanged. Developer messages have the same
    semantics as system messages."""
    messages = [{**message, "role": "system"} if isinstance(message, dict) and message.get("role") == "developer" else message
                for message in messages]
    lead = 0
    while lead < len(messages) and isinstance(messages[lead], dict) and messages[lead].get("role") == "system":
        lead += 1
    out = []
    if lead > 1:
        out.append({"role": "system", "content": "\n\n".join(t for t in (_text_of(m.get("content")) for m in messages[:lead]) if t)})
    else:
        out += messages[:lead]
    for message in messages[lead:]:
        if isinstance(message, dict) and message.get("role") == "system":
            message = {"role": "user", "content": f"<system-reminder>\n{_text_of(message.get('content'))}\n</system-reminder>"}
        out.append(message)
    return out


def _sorted_keys(value):
    """`value` with every mapping rebuilt in key order, recursively (OPT-1B: deterministic tool-argument render)."""
    if isinstance(value, dict):
        return {k: _sorted_keys(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_sorted_keys(v) for v in value]
    return value


def _tool_arguments_as_objects(messages: list[dict]) -> list[dict]:
    """OpenAI clients send earlier tool calls' arguments as a JSON string; the
    template iterates them as a mapping. Returns messages with parsed copies."""
    out = []
    for message in messages:
        calls = message.get("tool_calls") if isinstance(message, dict) else None
        if isinstance(calls, list) and any(isinstance((c or {}).get("function", {}).get("arguments"), str) for c in calls):
            parsed = []
            for c in calls:
                args = (c or {}).get("function", {}).get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        raise InvalidRequest(f"tool call arguments must be a JSON object, got {args[:80]!r}")
                    if not isinstance(args, dict):
                        raise InvalidRequest("tool call arguments must be a JSON object")
                    # OPT-1B: the same arguments written in a different key order are the same call, but the
                    # template iterates the mapping, so they render as a different prompt and miss the prefix
                    # cache. Rebuild every mapping in key order: the render is then canonical.
                    c = {**c, "function": {**c["function"], "arguments": _sorted_keys(args)}}
                parsed.append(c)
            message = {**message, "tool_calls": parsed}
        out.append(message)
    return out


def _split_chat(text: str, in_reasoning: bool, tools: list | None) -> tuple[str, str, list[dict]]:
    """Complete chat output as (reasoning, content, tool_calls)."""
    rp = ReasoningParser(in_reasoning, tools=bool(tools))
    rp.feed(text)
    rp.finish()
    if tools:
        content, calls = parse_tool_calls(rp.content, tools)
    else:
        content, _ = _rescue_stray_tool_calls(rp.content)
        calls = []
    from hibana.engine.config import current as _split_cfg
    if _split_cfg().strip_sanitizing_tag:
        if "<sanitizing_process/>" in content:
            content = content.replace("<sanitizing_process/>", "")
        if "<sanitizing_process/>" in rp.reasoning:
            rp.reasoning = rp.reasoning.replace("<sanitizing_process/>", "")
    return rp.reasoning, content, calls


def _serve_http(app, host: str, port: int) -> None:
    """uvicorn.run, except that a handled SIGTERM ends here instead of being raised again once the server stops: in
    a container the server is PID 1 and ignores it, but run directly (from the venv, as the launchers do) it would end
    the process before the engine drains and its cached prefixes persist."""
    import contextlib

    import uvicorn

    class Server(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):
            with super().capture_signals():
                yield
                self._captured_signals.clear()

    Server(uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=30)).run()


def _persist_prefixes(ex, engine, log) -> None:
    """Once the engine has stopped, write the cached prefixes to the SSD tier for the next run: on every
    tensor-parallel rank or on none (the ranks first agree that every engine stopped)."""
    from hibana.distributed import all_reduce_min
    if all_reduce_min(int(not engine.thread.is_alive()))[0]:
        ex.persist_prefixes(log)


def _reclaim_after_load(log=print) -> None:
    """OPT-3A: once the last weight is resident on the device, hand back what loading left in host memory.

    GB10 has one unified pool, so the read-only page cache of the weight files competes with cudaMalloc for
    the same bytes; `ExecStartPre` drops it before the load, and this drops what the load itself re-read.
    `malloc_trim(0)` returns the allocator's free arenas to the kernel. Both are best effort: a failure here
    must never keep the server from coming up."""
    import ctypes
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "tools" / "drop_weight_cache.py"
    try:
        if script.is_file():
            done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600)
            log(f"  page cache: {(done.stdout or done.stderr).strip() or f'exit {done.returncode}'}")
    except Exception as exc:  # noqa: BLE001 - a reclaim that fails is not a reason to refuse to serve
        log(f"  page cache reclaim skipped: {type(exc).__name__}: {exc}")
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        log("  malloc_trim(0) done")
    except Exception as exc:  # noqa: BLE001
        log(f"  malloc_trim skipped: {type(exc).__name__}: {exc}")


def serve(host: str, port: int, log=print, spec: int = 0, proposer: str = "mtp", state_strategy: str = "snapshots", draft_precision: str = 'bf16',
          traces: str | None = None, traces_max_mib: int = 32768, draft_dir: str | None = None,
          accept_default: tuple[int, float] = (1, 0.0), target: str | None = None, max_context: int | None = None,
          max_batch: int = 4, accept_soft: float = 0.0) -> None:
    from hibana.cache.spec_budget import SpecConfig
    from hibana.api.validation import set_accept_default

    if (accept_default != (1, 0.0) or accept_soft) and not spec:
        raise ValueError('a relaxed acceptance default requires speculation')
    set_accept_default(*accept_default, soft=accept_soft)

    if not spec and draft_precision != 'bf16':
        raise ValueError('draft precision requires speculation')
    if draft_dir is not None and not spec:
        raise ValueError('a draft directory requires speculation')
    served = targets.get(target)
    spec_config = SpecConfig(proposer, spec, state_strategy, draft_precision, draft_dir) if spec else None
    if spec_config is not None:
        from hibana.proposers.factory import draft_snapshot
        if proposer == 'dflash2':  # fail before loading the target
            draft = json.loads((draft_snapshot(proposer, draft_dir, served) / 'config.json').read_text())
            if draft['hidden_size'] != served.hidden_size or max(draft['dflash_config']['target_layer_ids']) >= served.num_layers:
                raise ValueError(f"the DFlash2 draft (hidden {draft['hidden_size']}, taps {draft['dflash_config']['target_layer_ids']}) "
                                 f"was not trained on {served.name} (hidden {served.hidden_size}, {served.num_layers} layers)")

    from hibana.engine.executor import Executor
    from hibana.engine.scheduler import SchedulerConfig
    snap = served.snapshot_dir()
    tok = SnapshotTokenizer(snap)
    tmpl = ChatTemplate(snap, served.template_defaults)
    log(f"loading {served.name}: {served.model_id}@{served.model_revision[:8]}")
    model = targets.load_model(served, snap, log=log)
    from hibana.engine.config import current
    pool_tokens = current().kv_pool_tokens  # HIBANA_KV_POOL_TOKENS: a fixed pool, else planned
    if pool_tokens and max_context and pool_tokens < max_context:  # a longer request could never be admitted
        log(f"  context length {max_context} -> {pool_tokens}: HIBANA_KV_POOL_TOKENS fixes a smaller KV pool")
        max_context = pool_tokens
    ex = Executor(model, log=log, spec_config=spec_config, max_context=max_context, max_batch=max_batch, num_pages=pool_tokens,
                  num_slots=current().state_slots)
    ex.capture_graphs(log=log)
    ex.warmup(log=log)
    ex.enable_ssd_tier(log=log)
    _reclaim_after_load(log=log)
    # a burst as wide as the batch must queue, not be refused: the queue holds at least two batches
    cfg = SchedulerConfig(max_running=ex.profile.max_batch, max_queued=max(ex.profile.max_queued, 2 * ex.profile.max_batch),
                          chunk_size=ex.profile.chunk_size, prefill_budget=ex.profile.prefill_budget,
                          solo_chunk_size=ex.profile.solo_chunk_size)
    sched = Scheduler(ex, cfg)
    if not get_tp_info().is_primary():
        log(f"tensor-parallel rank {get_tp_info().rank}: serving the primary rank's requests")
        engine = EngineLoop(sched, Grammars.from_tokenizer(tok._tok, served.vocab_size, served.stop_token_ids))
        engine.start()
        engine.thread.join()
        _persist_prefixes(ex, engine, log)
        return
    sink = None
    if traces:
        from hibana.engine.traces import TraceSink

        sink = TraceSink(traces, max_bytes=traces_max_mib * 2**20)
        sched.sink = sink
        log(f"recording opt-in request traces under {sink.directory} (cap {traces_max_mib} MiB)")
    if current().w3_warning:
        log(f"WARNING: {current().w3_warning}")
    describe = {
        "engine": "hibana",
        "target": served.name,
        "model_path": served.model_id,
        "revision": served.model_revision,
        "w3_target_identity": getattr(model, "w3_identity", None),
        "w3_warning": current().w3_warning,
        "context_length": ex.max_context,
        "tp_size": get_tp_info().size,
        "max_running_requests": cfg.max_running,
        "max_queued_requests": cfg.max_queued,
        "chunked_prefill_size": cfg.chunk_size,
        "prefill_budget": cfg.prefill_budget,
        "solo_prefill_chunk": cfg.solo_chunk_size,
        "kv_pages": ex.kv_pool.num_pages,
        "state_slots": ex.state_pool.num_slots,
        "ledger_gib": {k: round(v / 2**30, 2) for k, v in ex.ledger.entries.items()},
        "memory_gib": _memory_gib(),
        "after_plan_gib": {k: round(v / 2**30, 2) for k, v in after_plan_bytes(ex.max_batch).items()},
        "speculative": {"algorithm": ex.spec.proposer.requirements.name, "num_draft_tokens": spec,
                        "depths_by_batch": ex.spec.depth_policy.depths,
                        "adaptive_step_cost": getattr(ex.spec.depth_policy, "step_cost", None),  # None: fixed depth
                        "draft_precision": draft_precision,
                        "draft": (getattr(getattr(ex.spec.proposer, "model", None), "source", None)
                                  or getattr(getattr(ex.spec.proposer, "head", None), "weights_source", None)),
                        "accept_default": {"accept_top_k": accept_default[0], "accept_margin": accept_default[1],
                                           "accept_soft": accept_soft}} if spec else None,
        "attention_backend": "flashinfer",
        # the chunked GDN prefill (kernels/gdn_prefill.backend): CuTe on SM12x for the FP32 state, else Triton
        "gdn_backend": current().gdn_prefill if current().gdn_prefill != "auto" else
                       "triton" if ex.ssm_format.quantized or current().stable_numerics else "cute",
        "kv_cache_dtype": "nvfp4" if getattr(ex.kv_pool, "nvfp4", False) else str(ex.kv_pool.dtype).removeprefix("torch."),
        "mamba_ssm_dtype": "float32" if ex.ssm_format.kind == "fp32" else ex.ssm_format.describe(),
        "traces": {"dir": str(sink.directory), "max_mib": traces_max_mib} if sink is not None else None,
        "vision": getattr(model, "vision", None) is not None,  # image input (HIBANA_VISION)
        "ple_resident": bool(getattr(getattr(model, "ple", None), "resident", None) is not None),
    }
    engine = EngineLoop(sched)
    engine.start()
    app = create_app(engine, tok, tmpl, describe, vision=getattr(model, "vision", None))
    log(f"serving on http://{host}:{port}")
    try:
        _serve_http(app, host, port)
    finally:
        engine.drain(timeout=5)
        engine.thread.join(timeout=6)
        _persist_prefixes(ex, engine, log)
        if sink is not None:
            sink.close()
