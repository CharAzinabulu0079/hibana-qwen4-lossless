"""Reduced draft vocabulary: the ids a draft head may propose.

The MTP head reads the whole lm_head every draft step (248K rows); drafting over
the most likely N ids reads N rows instead. The target still verifies over the
full vocabulary, so this changes speed, never output: a token the draft cannot
propose is one the target emits on its own. Ranking: every special/added token,
then ids in the tokenizer's construction order (byte-level BPE assigns ids in
merge order, a frequency ranking over its training corpus).

With ``bilingual=True`` (HIBANA_DRAFT_VOCAB_BILINGUAL=1), CJK tokens located in
higher merge bands (65K-196K in Qwen3.8's vocabulary) are preserved alongside the
first 65,536 base tokens so Chinese prose keeps full draft coverage.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def _unicode_to_byte() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _has_cjk(text: str) -> bool:
    return any(("\u4e00" <= c <= "\u9fff") or ("\u3000" <= c <= "\u303f") or ("\uff00" <= c <= "\uffef") for c in text)


def draft_vocab(snapshot: Path, size: int, vocab_size: int, *, bilingual: bool = False) -> torch.Tensor:
    tok = json.loads((Path(snapshot) / "tokenizer.json").read_text())
    specials = [a["id"] for a in tok.get("added_tokens", []) if a["id"] < vocab_size]
    if bilingual and isinstance(tok.get("model"), dict) and isinstance(tok["model"].get("vocab"), dict):
        u2b = _unicode_to_byte()
        vocab = tok["model"]["vocab"]
        cjk_ids = []
        for token_str, tid in vocab.items():
            if 65536 <= tid < min(vocab_size, 196608):
                raw = bytes(u2b[ch] for ch in token_str if ch in u2b)
                if _has_cjk(raw.decode("utf-8", errors="ignore")):
                    cjk_ids.append(tid)
        ranked = list(dict.fromkeys(specials + list(range(min(65536, vocab_size))) + sorted(cjk_ids) + list(range(65536, vocab_size))))
        return torch.tensor(sorted(ranked[:size]), dtype=torch.int64)
    ranked = list(dict.fromkeys(specials + list(range(vocab_size))))
    return torch.tensor(sorted(ranked[:size]), dtype=torch.int64)
