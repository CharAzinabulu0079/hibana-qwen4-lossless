"""Tokenizer for the pinned snapshot, via the `tokenizers` library (no transformers)."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

# Structural chat protocol delimiters parsed downstream by ReasoningParser and tools.py.
# Qwen3.8-Flash-Next ships these with special=false; Qwen4-35B-A3B marks them special=true in
# tokenizer.json, which caused decode(..., skip_special_tokens=True) to strip </think>, <tool_call>
# and </tool_call> silently (triggering 100% false thinking-EOS / tool-call EOS recovery and bare
# <function= output). Keeping them visible during skip_special_tokens=True decode leaves encode()
# and all other special tokens (<|im_start|>, <|im_end|>, <|endoftext|>, vision/audio pads) exact.
_PROTOCOL_DELIMITERS = frozenset({"<think>", "</think>", "<tool_call>", "</tool_call>"})


def _make_decode_tokenizer(raw_json: str, base: Tokenizer) -> Tokenizer:
    try:
        spec = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return base
    changed = False
    for tok in spec.get("added_tokens") or ():
        if isinstance(tok, dict) and tok.get("special") and tok.get("content") in _PROTOCOL_DELIMITERS:
            tok["special"] = False
            changed = True
    return Tokenizer.from_str(json.dumps(spec)) if changed else base


class SnapshotTokenizer:
    def __init__(self, snap: Path):
        raw = (snap / "tokenizer.json").read_text(encoding="utf-8")
        self._tok = Tokenizer.from_str(raw)
        self._decode_tok = _make_decode_tokenizer(raw, self._tok)
        self.preserved_protocol_specials = self._decode_tok is not self._tok

    def encode(self, text: str) -> list[int]:
        # The chat template already carries every special token, so never add any.
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """`encode`, and each token's (start, end) character span in `text`."""
        enc = self._tok.encode(text, add_special_tokens=False)
        return enc.ids, enc.offsets

    def without_specials(self, ids: set[int]) -> SnapshotTokenizer:
        """This tokenizer with the added tokens `ids` matched in text no more: their strings encode as text."""
        spec = json.loads(self._tok.to_str())
        spec["added_tokens"] = [t for t in spec["added_tokens"] if t["id"] not in ids]
        raw = json.dumps(spec)
        out = SnapshotTokenizer.__new__(SnapshotTokenizer)
        out._tok = Tokenizer.from_str(raw)
        out._decode_tok = _make_decode_tokenizer(raw, out._tok)
        out.preserved_protocol_specials = out._decode_tok is not out._tok
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        tok = self._decode_tok if skip_special_tokens else self._tok
        return tok.decode(ids, skip_special_tokens=skip_special_tokens)
