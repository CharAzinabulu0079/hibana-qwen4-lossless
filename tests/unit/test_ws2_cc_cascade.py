# SPDX-License-Identifier: Apache-2.0
"""Unit tests for WS2 Context-Copy 8-gram cascade depth (8..16) and MTP seamless fallback."""
from __future__ import annotations

from hibana.engine import config as ecfg
from hibana.proposers import context_copy as cc


def test_cc_max_depth_config():
    cfg = ecfg.EngineConfig.from_env({"HIBANA_CONTEXT_COPY_MAX_DEPTH": "16"})
    assert cfg.context_copy_max_depth == 16
    with ecfg.using(cfg):
        assert cc.max_depth_limit() == 16
        assert cc.counters()["max_depth"] == 16
    cfg0 = ecfg.EngineConfig.from_env({})
    assert cfg0.context_copy_max_depth == 0


def test_cc_8gram_matches_depth_16_and_12():
    cc.reset_counters()
    prompt = list(range(100, 300))
    # Last 8 tokens match prompt[50:58], followed by >= 16 tokens in prompt[58:74]
    output = [999, 998] + prompt[50:58]
    m16 = cc.match_context_copy(prompt, output, depth=16, max_ngram=8, use_cursor=False)
    assert m16 == prompt[58:74]
    m12 = cc.match_context_copy(prompt, output, depth=12, max_ngram=8, use_cursor=False)
    assert m12 == prompt[58:70]
    # Near end of buffer: match ends at index 195 of prompt (5 prompt tokens + 9 output tokens = 14 < 16, >= 12)
    output_near_end = [999] + prompt[-13:-5]
    assert cc.match_context_copy(prompt, output_near_end, depth=16, max_ngram=8, use_cursor=False) is None
    m12_end = cc.match_context_copy(prompt, output_near_end, depth=12, max_ngram=8, use_cursor=False)
    assert m12_end is not None and len(m12_end) == 12
    # Completely novel output: both miss -> seamless fallback to MTP
    assert cc.match_context_copy(prompt, [700, 701, 702, 703, 704, 705, 706, 707], depth=16, max_ngram=8, use_cursor=False) is None
