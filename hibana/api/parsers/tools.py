"""Qwen3.8 tool calls: XML-style blocks (plus JSON-in-XML & unclosed fallback).

Native Qwen3.8 format:
  <tool_call>
  <function=name>
  <parameter=arg>
  value (may span lines)
  </parameter>
  </function>
  </tool_call>

Also accepts JSON-in-<tool_call> blocks (<tool_call>{"name": ..., "arguments": {...}}</tool_call>)
and unclosed trailing <tool_call> blocks so valid tool calls are never silently dropped.
"""

from __future__ import annotations

import json
import logging
import re
import uuid

BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
UNCLOSED_TAIL = re.compile(r"<tool_call>\s*(.*)\Z", re.DOTALL)
FUNC = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
# The closing tag ends the value only when a structural tag or the end of the text follows it, so
# a literal `</parameter>` inside a value (model-written HTML/XML, or a document about this
# protocol) stays part of the argument instead of silently truncating it (Batch 26 P1-3).
PARAM = re.compile(
    r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|</function>|</tool_call>|\Z))",
    re.DOTALL,
)
TOOL_CALL_START = "<tool_call>"
# Duplicate <parameter=k> occurrences still resolve last-wins (the wire format does not forbid
# them), but they are counted and logged instead of vanishing silently (Batch 26 P2-4).
DUPLICATE_PARAM_KEYS = {"count": 0}


def has_tool_call(text: str) -> bool:
    return TOOL_CALL_START in text


def _types(schema: dict) -> list[str]:
    """The JSON types a parameter schema allows: `type` as a string or a list, or the branches of anyOf/oneOf
    (Pydantic writes Optional[list[str]] as anyOf [array, null])."""
    t = schema.get("type")
    if isinstance(t, str):
        return [t]
    if isinstance(t, list):
        return [x for x in t if isinstance(x, str)]
    out = []
    for branch in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        if isinstance(branch, dict):
            out += [x for x in _types(branch) if x not in out]
    return out


def _cast(value: str, schema: dict | None):
    if not schema:
        return value
    types = _types(schema)
    v = value.strip()
    if "null" in types and v == "null":
        return None
    for t in types:
        try:
            if t == "integer":
                return int(v)
            if t == "number":
                return float(v)
            if t == "boolean":
                if v.lower() in ("true", "false", "1", "0", "yes", "no"):
                    return v.lower() in ("true", "1", "yes")
                continue
            if t in ("object", "array"):
                parsed = json.loads(v)
                if isinstance(parsed, dict if t == "object" else list):
                    return parsed
        except (ValueError, json.JSONDecodeError):
            continue
    return value


def _parse_block_body(body: str, schemas: dict[str, dict]) -> dict | None:
    body_s = body.strip()
    if not body_s:
        return None
    m = FUNC.search(body_s)
    if m:
        name = m.group(1).strip()
        args = {}
        for pm in PARAM.finditer(m.group(2)):
            k = pm.group(1).strip()
            if k in args:
                DUPLICATE_PARAM_KEYS["count"] += 1
                logging.getLogger(__name__).warning(
                    "[hibana] duplicate <parameter=%s> in %s: the later value wins over %r", k, name, args[k])
            args[k] = _cast(pm.group(2), schemas.get(name, {}).get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }
    if body_s.startswith("{"):
        try:
            obj = json.loads(body_s)
        except json.JSONDecodeError:
            # Try trimming trailing non-JSON text after last '}'
            rbrace = body_s.rfind("}")
            if rbrace <= 0:
                return None
            try:
                obj = json.loads(body_s[: rbrace + 1])
            except json.JSONDecodeError:
                return None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            name = obj["name"].strip()
            raw_args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {"raw": raw_args}
            if not isinstance(raw_args, dict):
                raw_args = {}
            cast_args = {}
            tool_schema = schemas.get(name, {})
            for k, v in raw_args.items():
                if isinstance(v, str) and k in tool_schema:
                    cast_args[k] = _cast(v, tool_schema.get(k))
                else:
                    cast_args[k] = v
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(cast_args, ensure_ascii=False)},
            }
    return None


def _blocks(text: str):
    """Yield ``(start, end, body)`` for each `<tool_call>` block that is closed in `text`.

    A block ends at the `</tool_call>` that structurally closes it -- the one preceded (whitespace
    aside) by `</function>`, by `}` for the JSON-in-XML form, or, for a body carrying neither a
    function nor a JSON payload, the first `</tool_call>`. A `</tool_call>` written inside a
    parameter value therefore stays content instead of truncating the block, which used to lose
    the whole call (Batch 26 P1-4). A trailing block with no closing tag at all is left to
    ``UNCLOSED_TAIL``.
    """
    pos = 0
    while True:
        start = text.find(TOOL_CALL_START, pos)
        if start < 0:
            return
        body_start = start + len(TOOL_CALL_START)
        scan = body_start
        close = -1
        end = -1
        while True:
            close = text.find(_TOOL_CLOSE, scan)
            if close < 0:
                break
            head = text[body_start:close].rstrip()
            if head.endswith(_FUNC_CLOSE) or head.endswith("}") or "<function=" not in head:
                end = close + len(_TOOL_CLOSE)
                break
            scan = close + 1
        if end < 0:
            return
        yield start, end, text[body_start:close]
        pos = end


BARE_TAG_PREFIX = "<function="
BARE_BLOCK = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
BARE_OPEN = re.compile(r"<function=([^>\n]+)>")  # the same open tag while its block is still streaming


def _schemas(tools: list[dict] | None) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        params = (fn.get("parameters") or {}).get("properties") or {}
        schemas[fn.get("name", "")] = params
    return schemas


def bare_tool_start(text: str, tools: list[dict] | None) -> int | None:
    """Where an envelope-less call on one of this request's tools begins, or None.

    The streaming path needs the offset of the call, not just its presence: everything before it is content. A
    name the request does not offer never counts, for the same reason `parse_bare_tool_calls` ignores it."""
    schemas = _schemas(tools)
    if not schemas:
        return None
    for m in BARE_OPEN.finditer(text):
        if m.group(1).strip() in schemas:
            return m.start()
    return None


def _trailing_tag_prefix_len(text: str, tag: str) -> int:
    """Length of the longest non-empty proper suffix of `text` that is a prefix of `tag`."""
    limit = min(len(tag) - 1, len(text))
    for n in range(limit, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


def bare_tool_hold_len(text: str, tools: list[dict] | None) -> int:
    """Trailing characters to hold back while streaming content with `tools` offered so neither a split
    `<tool_call>` nor an envelope-less `<function=known_tool` prefix leaks into visible content_delta.

    - An incomplete `<function=<partial>` (no `>` or newline yet) is held only while `<partial>` matches
      a prefix of at least one offered tool name (bounded by the longest tool name + 8 chars).
    - Otherwise holds only a proper prefix of `<function=` (<= 9 chars) or `<tool_call>` (<= 10 chars).
    """
    if not text or not tools:
        return 0
    schemas = _schemas(tools)
    if not schemas:
        return 0
    pos = text.rfind(BARE_TAG_PREFIX)
    if pos >= 0:
        after = text[pos + len(BARE_TAG_PREFIX):]
        if ">" not in after and "\n" not in after:
            max_name = max((len(n) for n in schemas), default=0)
            stripped = after.lstrip()
            if len(after) <= max_name + 8 and any(n.startswith(stripped) for n in schemas):
                return len(text) - pos
    return max(
        _trailing_tag_prefix_len(text, BARE_TAG_PREFIX),
        _trailing_tag_prefix_len(text, TOOL_CALL_START),
    )


def parse_bare_tool_calls(text: str, tools: list[dict] | None) -> tuple[str, list[dict]]:
    """(content_before_the_first_call, openai_tool_calls) for calls written WITHOUT the `<tool_call>` envelope.

    Qwen4-35B-A3B's template documents `<tool_call><function=name>...` (see `BLOCK`), but the checkpoint emits the
    inner grammar alone: `<function=search_flights>\n<parameter=origin>\n...` straight into the message. Only a
    block whose name this request actually offers counts -- a name it never mentions is prose about the syntax,
    not a call -- so the envelope-less form cannot turn an explanation into a tool call."""
    schemas = _schemas(tools)
    calls, first = [], None
    for m in BARE_BLOCK.finditer(text):
        if m.group(1).strip() not in schemas:
            continue
        parsed = _parse_block_body(m.group(0), schemas)
        if parsed:
            calls.append(parsed)
            first = m.start() if first is None else first
    if not calls:
        return text, []
    return text[:first].rstrip(), calls


def parse_tool_calls(text: str, tools: list[dict] | None) -> tuple[str, list[dict]]:
    """Returns (content_before_calls, openai_tool_calls)."""
    if not has_tool_call(text):
        return parse_bare_tool_calls(text, tools)
    schemas = _schemas(tools)
    calls = []
    last_end = 0
    for _start, block_end, body in _blocks(text):
        last_end = block_end
        parsed = _parse_block_body(body, schemas)
        if parsed:
            calls.append(parsed)
    # Recover an unclosed trailing <tool_call> if model hit EOS before </tool_call>
    rem = text[last_end:]
    if TOOL_CALL_START in rem:
        um = UNCLOSED_TAIL.search(rem)
        if um:
            parsed = _parse_block_body(um.group(1), schemas)
            if parsed:
                calls.append(parsed)
                last_end = len(text)  # the recovery consumed the rest of the message
    if not calls:
        return text, []
    content = text[: text.find(TOOL_CALL_START)].rstrip()
    # Prose after the last call is the model's own words, not garbage: dropping it silently lost
    # everything it said after a call in the same message (Batch 26 P2-1).
    tail = text[last_end:].strip()
    if tail:
        content = f"{content}\n{tail}" if content else tail
    return content, calls


_FUNC_OPEN_RE = re.compile(r"<function=([^>\n]+)>")
_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\n]+)>")
_PARAM_CLOSE = "</parameter>"
_FUNC_CLOSE = "</function>"
_TOOL_CLOSE = "</tool_call>"
_STR_PARAM_HOLD = len("\n" + _PARAM_CLOSE)  # 13 chars: protects optional trailing '\n' + '</parameter>'


def _build_schemas(tools: list[dict] | None) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        params = (fn.get("parameters") or {}).get("properties") or {}
        schemas[fn.get("name", "")] = params
    return schemas


def _is_streamable_string_schema(schema: dict | None) -> bool:
    if not schema:
        return True
    types = _types(schema)
    return not types or types == ["string"]


def fast_close_tool_tail(text: str, tools: list[dict] | None) -> tuple[str, list[dict]] | None:
    """Conservatively close an unclosed Qwen3.8 <tool_call> block when the model sampled EOS
    after all parameter values were already emitted (e.g. ending at `</parameter>\n</` or
    `\n</parameter`), avoiding an expensive secondary GPU ignore_eos recovery round-trip.

    Returns `(closed_text, parsed_calls)` ONLY when the trailing fragment is unambiguously a
    closing tag boundary and `parse_tool_calls(closed_text, tools)` succeeds with valid JSON
    arguments. Returns None whenever a parameter value itself was truncated mid-content so
    original GPU tool-call EOS recovery still handles mid-value truncation.
    """
    if not text or not tools:
        return None
    start = text.rfind(TOOL_CALL_START)
    if start < 0:
        return None
    block = text[start:]
    if _TOOL_CLOSE in block:
        return None
    if not _FUNC_OPEN_RE.search(block):
        return None

    rstripped = block.rstrip()
    last_param_open = block.rfind("<parameter=")
    last_param_close = block.rfind(_PARAM_CLOSE)
    last_func_close = block.rfind(_FUNC_CLOSE)

    suffix: str | None = None
    if last_func_close >= 0 and last_func_close > last_param_open:
        # </function> already closed; only </tool_call> (or prefix) missing
        tail = block[last_func_close + len(_FUNC_CLOSE):].strip()
        if tail == "" or _TOOL_CLOSE.startswith(tail):
            suffix = _TOOL_CLOSE[len(tail):]
    elif last_param_open < 0 or (last_param_close >= 0 and last_param_close > last_param_open):
        # Zero parameters or last parameter already closed by </parameter>
        after_pos = (last_param_close + len(_PARAM_CLOSE)) if last_param_close >= 0 else block.find(">", block.find("<function=")) + 1
        tail = block[after_pos:].strip()
        # Accept empty tail or strict prefix of `</function></tool_call>` / `</function>\n</tool_call>` / `</tool_call>`
        if tail == "":
            suffix = "\n</function>\n</tool_call>"
        elif _FUNC_CLOSE.startswith(tail):
            suffix = _FUNC_CLOSE[len(tail):] + "\n</tool_call>"
        elif _TOOL_CLOSE.startswith(tail):
            suffix = _TOOL_CLOSE[len(tail):]
    else:
        # Inside last parameter: ONLY fast-close when EOS hit literally inside `</parameter>`
        # (at least `</param` = 7 chars so it cannot collide with user code/HTML)
        for k in range(len(_PARAM_CLOSE) - 1, 6, -1):
            pref = _PARAM_CLOSE[:k]
            if rstripped.endswith(pref):
                # Trim trailing whitespace after the partial tag before completing it
                base = block[: len(rstripped)]
                closed = text[:start] + base + _PARAM_CLOSE[k:] + "\n</function>\n</tool_call>"
                _, calls = parse_tool_calls(closed, tools)
                if calls:
                    try:
                        for c in calls:
                            json.loads(c["function"]["arguments"])
                        return closed, calls
                    except Exception:
                        return None
                return None
        return None

    if suffix is None:
        return None
    closed = text[:start] + block.rstrip() + suffix
    _, calls = parse_tool_calls(closed, tools)
    if not calls:
        return None
    try:
        for c in calls:
            json.loads(c["function"]["arguments"])
    except Exception:
        return None
    return closed, calls


class IncrementalToolCallParser:
    """Zero-buffering incremental Qwen3.8 XML <tool_call> -> OpenAI streaming delta.tool_calls parser.

    Emits tool header as soon as `<function=name>` completes, streams pure-string parameter values
    token-by-token as valid RFC 8259 JSON string fragments (holding only a 13-char rolling tail for
    `\n</parameter>`), and casts typed non-string parameters identically to `parse_tool_calls()`.
    Falls back cleanly (`fallback=True`) for JSON-in-`<tool_call>` syntax so nothing is ever lost.
    """

    def __init__(self, tools: list[dict] | None):
        self.schemas = _build_schemas(tools)
        self.state = "IDLE"
        self.buf = ""
        self.call_idx = 0
        self.cur_name = ""
        self.param_count = 0
        self.cur_param_key = ""
        self.cur_param_schema: dict | None = None
        self.skip_leading_nl = False
        self.has_emitted = False
        self.fallback = False
        self.finished = False
        self.dropped_bytes = 0

    @staticmethod
    def _coalesce(deltas: list[dict]) -> list[dict]:
        if len(deltas) <= 1:
            return deltas
        merged: list[dict] = []
        for d in deltas:
            if merged and merged[-1].get("index") == d.get("index"):
                merged[-1]["function"]["arguments"] += d["function"]["arguments"]
            else:
                merged.append(d)
        return merged

    def _param_close_index(self) -> int:
        """Index of the `</parameter>` that really closes the value, or -1 while it is undecided.

        A literal `</parameter>` inside a value is followed by ordinary text; the real close is
        followed by a structural tag or the end of the stream (Batch 26 P1-3). A candidate sitting
        at the very end of the buffer stays undecided until one more byte arrives, so a literal can
        never be mistaken for the end of the argument.
        """
        search = 0
        while True:
            i = self.buf.find(_PARAM_CLOSE, search)
            if i < 0:
                return -1
            nxt = self.buf[i + len(_PARAM_CLOSE): i + len(_PARAM_CLOSE) + 1]
            if not nxt:
                return -1
            if nxt in "\r\n\t <":
                return i
            search = i + 1

    def _discard_to_tag_prefix(self) -> None:
        """Drop buffered bytes that can never begin `<parameter=`, `</function>` or `</tool_call>`."""
        while self.buf:
            if (self.buf.startswith("<parameter=") or "<parameter=".startswith(self.buf)
                    or _FUNC_CLOSE.startswith(self.buf) or _TOOL_CLOSE.startswith(self.buf)):
                return
            cut = self.buf.find("<", 1)
            if cut < 0:
                self.dropped_bytes += len(self.buf)
                self.buf = ""
                return
            self.dropped_bytes += cut
            self.buf = self.buf[cut:]

    def feed(self, text: str) -> list[dict]:
        if not text or self.fallback or self.finished:
            return []
        self.buf += text
        deltas: list[dict] = []
        self._pump(deltas)
        return self._coalesce(deltas)

    def _emit_arg(self, deltas: list[dict], chunk: str) -> None:
        if not chunk:
            return
        if deltas and deltas[-1].get("index") == self.call_idx and "id" not in deltas[-1]:
            deltas[-1]["function"]["arguments"] += chunk
        else:
            deltas.append({"index": self.call_idx, "function": {"arguments": chunk}})

    def _pump(self, deltas: list[dict]) -> None:
        while True:
            if self.state == "IDLE":
                pos = self.buf.find(TOOL_CALL_START)
                if pos == -1:
                    keep = len(TOOL_CALL_START) - 1
                    if len(self.buf) > keep:
                        self.buf = self.buf[-keep:]
                    return
                self.buf = self.buf[pos + len(TOOL_CALL_START):]
                self.state = "WAIT_FUNC"

            elif self.state == "WAIT_FUNC":
                stripped = self.buf.lstrip()
                if not stripped:
                    self.buf = ""
                    return
                self.buf = stripped
                if self.buf.startswith("{"):
                    if not self.has_emitted:
                        self.fallback = True
                        self.state = "FALLBACK"
                    return
                m = _FUNC_OPEN_RE.match(self.buf)
                if m:
                    self.cur_name = m.group(1).strip()
                    self.buf = self.buf[m.end():]
                    self.param_count = 0
                    self.has_emitted = True
                    deltas.append({
                        "index": self.call_idx,
                        "id": f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {"name": self.cur_name, "arguments": "{"},
                    })
                    self.state = "IN_FUNC"
                    continue
                if self.buf.startswith("<function=") or "<function=".startswith(self.buf):
                    return
                if not self.has_emitted:
                    self.fallback = True
                    self.state = "FALLBACK"
                return

            elif self.state == "IN_FUNC":
                stripped = self.buf.lstrip()
                if not stripped:
                    self.buf = ""
                    return
                self.buf = stripped
                if self.buf.startswith(_FUNC_CLOSE):
                    self.buf = self.buf[len(_FUNC_CLOSE):]
                    self._emit_arg(deltas, "}")
                    self.call_idx += 1
                    self.state = "WAIT_TOOL_CLOSE"
                    continue
                if self.buf.startswith(_TOOL_CLOSE):
                    self.buf = self.buf[len(_TOOL_CLOSE):]
                    self._emit_arg(deltas, "}")
                    self.call_idx += 1
                    self.state = "IDLE"
                    continue
                m = _PARAM_OPEN_RE.match(self.buf)
                if m:
                    key = m.group(1).strip()
                    self.buf = self.buf[m.end():]
                    schema = self.schemas.get(self.cur_name, {}).get(key)
                    self.cur_param_key = key
                    self.cur_param_schema = schema
                    if _is_streamable_string_schema(schema):
                        prefix = ("," if self.param_count > 0 else "") + json.dumps(key, ensure_ascii=False) + ': "'
                        self._emit_arg(deltas, prefix)
                        self.skip_leading_nl = True
                        self.state = "IN_STR_PARAM"
                    else:
                        self.state = "IN_TYPED_PARAM"
                    continue
                if (self.buf.startswith("<parameter=") or "<parameter=".startswith(self.buf)
                        or _FUNC_CLOSE.startswith(self.buf) or _TOOL_CLOSE.startswith(self.buf)):
                    return
                self._discard_to_tag_prefix()
                return

            elif self.state == "IN_STR_PARAM":
                if self.skip_leading_nl:
                    if not self.buf:
                        return
                    if self.buf[0] == "\n":
                        self.buf = self.buf[1:]
                    self.skip_leading_nl = False
                end_idx = self._param_close_index()
                if end_idx >= 0:
                    val_tail = self.buf[:end_idx]
                    if val_tail.endswith("\n"):
                        val_tail = val_tail[:-1]
                    self.buf = self.buf[end_idx + len(_PARAM_CLOSE):]
                    self._emit_arg(deltas, json.dumps(val_tail, ensure_ascii=False)[1:-1] + '"')
                    self.param_count += 1
                    self.state = "IN_FUNC"
                    continue
                if len(self.buf) > _STR_PARAM_HOLD:
                    safe = self.buf[:-_STR_PARAM_HOLD]
                    self.buf = self.buf[-_STR_PARAM_HOLD:]
                    self._emit_arg(deltas, json.dumps(safe, ensure_ascii=False)[1:-1])
                return

            elif self.state == "IN_TYPED_PARAM":
                end_idx = self.buf.find(_PARAM_CLOSE)
                if end_idx == -1:
                    return
                raw = self.buf[:end_idx]
                if raw.startswith("\n"):
                    raw = raw[1:]
                if raw.endswith("\n"):
                    raw = raw[:-1]
                self.buf = self.buf[end_idx + len(_PARAM_CLOSE):]
                cast_val = _cast(raw, self.cur_param_schema)
                frag = ("," if self.param_count > 0 else "") + json.dumps(self.cur_param_key, ensure_ascii=False) + ": " + json.dumps(cast_val, ensure_ascii=False)
                self._emit_arg(deltas, frag)
                self.param_count += 1
                self.state = "IN_FUNC"
                continue

            elif self.state == "WAIT_TOOL_CLOSE":
                stripped = self.buf.lstrip()
                if not stripped:
                    self.buf = ""
                    return
                self.buf = stripped
                if self.buf.startswith(_TOOL_CLOSE):
                    self.buf = self.buf[len(_TOOL_CLOSE):]
                    self.state = "IDLE"
                    continue
                if self.buf.startswith(TOOL_CALL_START):
                    self.state = "IDLE"
                    continue
                if _TOOL_CLOSE.startswith(self.buf) or TOOL_CALL_START.startswith(self.buf):
                    return
                self.state = "IDLE"
                continue
            else:
                return

    def finish(self) -> list[dict]:
        """Finalize any open call gracefully so emitted JSON arguments stay syntactically valid."""
        if self.fallback or self.finished:
            return []
        self.finished = True
        deltas: list[dict] = []
        self._pump(deltas)
        if self.state == "IN_STR_PARAM":
            rem = self.buf
            if rem.endswith(_PARAM_CLOSE):  # undecided trailing close: it ends the value
                rem = rem[: -len(_PARAM_CLOSE)]
            if rem.endswith("\n"):
                rem = rem[:-1]
            self.buf = ""
            self._emit_arg(deltas, json.dumps(rem, ensure_ascii=False)[1:-1] + '"}')
            self.call_idx += 1
            self.state = "IDLE"
        elif self.state == "IN_TYPED_PARAM":
            raw = self.buf
            if raw.startswith("\n"):
                raw = raw[1:]
            if raw.endswith("\n"):
                raw = raw[:-1]
            self.buf = ""
            cast_val = _cast(raw, self.cur_param_schema)
            frag = ("," if self.param_count > 0 else "") + json.dumps(self.cur_param_key, ensure_ascii=False) + ": " + json.dumps(cast_val, ensure_ascii=False) + "}"
            self._emit_arg(deltas, frag)
            self.call_idx += 1
            self.state = "IDLE"
        elif self.state == "IN_FUNC":
            self._emit_arg(deltas, "}")
            self.call_idx += 1
            self.state = "IDLE"
        return self._coalesce(deltas)
