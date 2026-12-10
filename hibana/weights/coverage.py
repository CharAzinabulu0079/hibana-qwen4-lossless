# SPDX-License-Identifier: Apache-2.0
"""The checkpoint contract of a `flashnext`-family target: every tensor the loader reads, and every tensor's shape.

The Flash-Next loader (`model/flashnext/`) names its tensors by rule, not by table: `DecoderLayer.__init__` builds
`model.language_model.layers.{i}.{attn_hyper_connection,mlp_hyper_connection,mixer,mlp,ple}` from the index, and each
module reads the leaves below. This module restates those rules as one enumerator, so a new geometry (Qwen4-35B-A3B: 40
layers, 2048 wide, 256 experts) can be checked against a download before a GPU is ever touched:

    report = coverage(snap, target)
    report.missing      # 0: every name the loader asks for exists in the snapshot
    report.unexpected   # 0: the snapshot holds nothing the loader would ignore
    report.bad_shape    # 0: every hidden/expert-shaped tensor has the shape this geometry implies

The shapes are computed, never copied per model: `expected_shapes` derives them from the `Target`, and the same code
reproduces Flash-Next's 2560-wide and Qwen4's 2048-wide snapshot byte for byte.
Reading shapes costs one header parse per shard and no tensor data.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

PREFIX = "model.language_model"
MTP = "mtp"
VISUAL = "model.visual"
EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_PARTS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
HC_PARTS = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
HC_PARTS_LAYER = HC_PARTS + ("block_inject_weight.weight",)

# A shape: () for a scalar, one entry per dimension. ANY is a dimension the checkpoint fixes (the PLE shards' row
# counts), which the check only requires to be positive.
ANY = -1
Shape = tuple[int, ...]


def expert_names(prefix: str, experts: int) -> list[str]:
    """Every tensor `load_nvfp4_experts` reads for the layer at `prefix`."""
    return [f"{prefix}.experts.{e}.{proj}.{kind}" for e in range(experts) for proj in EXPERT_PROJECTIONS
            for kind in EXPERT_PARTS]


def expert_shapes(prefix: str, experts: int, hidden: int, inter: int, group: int) -> dict[str, Shape]:
    """The routed experts as stored: `{prefix}.experts.{e}.{proj}.{kind}` -> shape.

    NVFP4 packs two E2M1 values a byte (`weight`: [rows, k/2]), keeps one E4M3 scale a group of `group` input
    elements (`weight_scale`: [rows, k/group]), and one global scale and one input scale an expert (`weight_scale_2`,
    `input_scale`: scalars).
    """
    out: dict[str, Shape] = {}
    for e in range(experts):
        for proj in EXPERT_PROJECTIONS:
            rows, k = (hidden, inter) if proj == "down_proj" else (inter, hidden)
            p = f"{prefix}.experts.{e}.{proj}"
            out[f"{p}.weight"] = (rows, k // 2)
            out[f"{p}.weight_scale"] = (rows, k // group)
            out[f"{p}.weight_scale_2"] = ()
            out[f"{p}.input_scale"] = ()
    return out


def hyper_names(prefix: str, *, layer: bool) -> list[str]:
    return [f"{prefix}.{part}" for part in (HC_PARTS_LAYER if layer else HC_PARTS)]


def hyper_shapes(prefix: str, hidden: int, hc: int, rank: int, *, layer: bool) -> dict[str, Shape]:
    """A hyper-connection block (`model/flashnext/hyper.py`): a GEMM-RMS norm over `hc * hidden`, a low-rank pair and,
    per decoder layer, the inject matrix that writes the block's output back into all `hc` streams."""
    out = {f"{prefix}.hc_norm.weight": (hc * hidden,),
           f"{prefix}.input_mix_weight_down.weight": (rank, hc * hidden),
           f"{prefix}.input_mix_weight_up.weight": (hc * hidden, rank)}
    if layer:
        out[f"{prefix}.block_inject_weight.weight"] = (hc, hc * hidden)
    return out


def linear_attn_shapes(prefix: str, t) -> dict[str, Shape]:
    """The Gated DeltaNet (`model/flashnext/gdn.py`): [q | k | v] head-first, the gate projection, the two SSM-gate
    rows, the conv window, the per-head decay and the output projection."""
    key_dim, value_dim = t.linear_num_key_heads * t.linear_key_head_dim, t.linear_num_value_heads * t.linear_value_head_dim
    out_dim = 2 * key_dim + value_dim
    kernel = t.linear_conv_kernel
    return {f"{prefix}.in_proj_qkv.weight": (out_dim, t.hidden_size),
            f"{prefix}.in_proj_z.weight": (value_dim, t.hidden_size),
            f"{prefix}.in_proj_b.weight": (t.linear_num_value_heads, t.hidden_size),
            f"{prefix}.in_proj_a.weight": (t.linear_num_value_heads, t.hidden_size),
            f"{prefix}.conv1d.weight": (out_dim, 1, kernel),
            f"{prefix}.A_log": (t.linear_num_value_heads,),
            f"{prefix}.dt_bias": (t.linear_num_value_heads,),
            f"{prefix}.norm.weight": (t.linear_value_head_dim,),
            f"{prefix}.out_proj.weight": (t.hidden_size, value_dim)}


def self_attn_shapes(prefix: str, t) -> dict[str, Shape]:
    """Sparse attention (`model/flashnext/attention.py`): the query projection carries the head gate (twice the query
    rows), the indexer projects `n_heads + kv_heads` 128-wide queries and keys."""
    q_dim = t.num_attention_heads * t.head_dim
    kv_dim = t.num_kv_heads * t.head_dim
    indexer_rows = (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim
    return {f"{prefix}.q_proj.weight": (2 * q_dim, t.hidden_size),
            f"{prefix}.k_proj.weight": (kv_dim, t.hidden_size),
            f"{prefix}.v_proj.weight": (kv_dim, t.hidden_size),
            f"{prefix}.o_proj.weight": (t.hidden_size, q_dim),
            f"{prefix}.q_norm.weight": (t.head_dim,),
            f"{prefix}.k_norm.weight": (t.head_dim,),
            f"{prefix}.indexer.index_qk_proj.weight": (indexer_rows, t.hidden_size),
            f"{prefix}.indexer.q_layernorm.weight": (t.indexer_head_dim,),
            f"{prefix}.indexer.k_layernorm.weight": (t.indexer_head_dim,)}


def moe_shapes(prefix: str, t) -> dict[str, Shape]:
    """The block's MoE (`model/flashnext/moe.py`): the router over every expert, a dense shared expert, its gate, and
    the NVFP4 routed experts."""
    out = {f"{prefix}.gate.weight": (t.num_experts, t.hidden_size),
           f"{prefix}.shared_expert.gate_proj.weight": (t.shared_expert_intermediate_size, t.hidden_size),
           f"{prefix}.shared_expert.up_proj.weight": (t.shared_expert_intermediate_size, t.hidden_size),
           f"{prefix}.shared_expert.down_proj.weight": (t.hidden_size, t.shared_expert_intermediate_size),
           f"{prefix}.shared_expert_gate.weight": (1, t.hidden_size)}
    out.update(expert_shapes(prefix, t.num_experts, t.hidden_size, t.moe_intermediate_size, t.nvfp4_group_size))
    return out


def ple_shapes(prefix: str, t, shards: int = 128) -> dict[str, Shape]:
    """The prefix-lookup n-gram embedding (`model/flashnext/ple.py`): per-head key/value/conv rows over the `hc * hidden`
    stream, and the FP8 table's 128 shards (`split_ngram_parts`) with one block scale a `group` columns."""
    heads = (t.ple_ngram - 1) * t.ple_heads_per_ngram
    dim = t.ple_embed_dim
    out = {f"{prefix}.key_proj.weight": (t.hc_count * t.hidden_size, dim),
           f"{prefix}.value_proj.weight": (t.hidden_size, dim),
           f"{prefix}.norm_key.weight": (t.hc_count * t.hidden_size,),
           f"{prefix}.norm_query.weight": (t.hc_count * t.hidden_size,),
           f"{prefix}.norm_conv.weight": (t.hc_count * t.hidden_size,),
           f"{prefix}.conv1d.weight": (t.hc_count * t.hidden_size, 1, t.ple_conv_kernel),
           f"{prefix}.ple_embedding.layer_multipliers": (t.ple_ngram,),
           f"{prefix}.ple_embedding.ngram_heads_vocab_sizes": (heads,),
           f"{prefix}.ple_embedding.ngram_heads_offsets": (heads,),
           f"{prefix}.ple_embedding.ngram_embedding.weight_scale": (1,)}
    # The FP8 table's rows are one n-gram each: the checkpoint's own vocabulary split (`ngram_vocab_size_base` rounded
    # up to `make_ngram_vocab_size_divisible_by`), not geometry, so only the width is checked.
    width = dim // t.nvfp4_group_size
    for i in range(shards):
        out[f"{prefix}.ple_embedding.ngram_embedding.shard_{i}.weight"] = (ANY, width)
    return out


def mtp_shapes(t) -> dict[str, Shape]:
    """The MTP block (`model/flashnext/mtp.py`): its own mixer, its own hyper-connections, a full dense/MoE block and
    the routed experts stored per expert as [E, 2I, H] / [E, H, I]."""
    out = {f"{MTP}.fc_embedding.weight": (t.hidden_size, t.hidden_size),
           f"{MTP}.fc_hidden.weight": (t.hidden_size, t.hidden_size),
           f"{MTP}.pre_fc_norm_embedding.weight": (t.hidden_size,),
           # the hidden-state stream is the hyper-connected one: `hc * hidden`
           f"{MTP}.pre_fc_norm_hidden.weight": (t.hc_count * t.hidden_size,)}
    out.update(hyper_shapes(f"{MTP}.hyper_connection_mixer", t.hidden_size, t.hc_count, t.hc_lowrank, layer=False))
    for i in range(t.mtp_layers):
        p = f"{MTP}.layers.{i}"
        out.update(hyper_shapes(f"{p}.attn_hyper_connection", t.hidden_size, t.hc_count, t.hc_lowrank, layer=True))
        out.update(hyper_shapes(f"{p}.mlp_hyper_connection", t.hidden_size, t.hc_count, t.hc_lowrank, layer=True))
        out.update(self_attn_shapes(f"{p}.self_attn", t))
        out.update({f"{p}.mlp.gate.weight": (t.num_experts, t.hidden_size),
                    f"{p}.mlp.shared_expert.gate_proj.weight": (t.shared_expert_intermediate_size, t.hidden_size),
                    f"{p}.mlp.shared_expert.up_proj.weight": (t.shared_expert_intermediate_size, t.hidden_size),
                    f"{p}.mlp.shared_expert.down_proj.weight": (t.hidden_size, t.shared_expert_intermediate_size),
                    f"{p}.mlp.shared_expert_gate.weight": (1, t.hidden_size),
                    f"{p}.mlp.experts.gate_up_proj": (t.num_experts, 2 * t.moe_intermediate_size, t.hidden_size),
                    f"{p}.mlp.experts.down_proj": (t.num_experts, t.hidden_size, t.moe_intermediate_size)})
    return out


# The ViT (`model/flashnext/vision.py`): the tower is the same block in both checkpoints; only the merger's output
# width follows the trunk (`out_hidden_size`).
VISION_DEPTH = 27
VISION_HIDDEN = 1152
VISION_INTERMEDIATE = 4304
VISION_HEADS = 16
VISION_PATCH = 16
VISION_MERGE = 2
VISION_TEMPORAL = 2
VISION_POSITIONS = 2304


def vision_shapes(t) -> dict[str, Shape]:
    out = {f"{VISUAL}.patch_embed.proj.weight": (VISION_HIDDEN, 3, VISION_TEMPORAL, VISION_PATCH, VISION_PATCH),
           f"{VISUAL}.patch_embed.proj.bias": (VISION_HIDDEN,),
           f"{VISUAL}.pos_embed.weight": (VISION_POSITIONS, VISION_HIDDEN),
           f"{VISUAL}.merger.norm.weight": (VISION_HIDDEN,),
           f"{VISUAL}.merger.norm.bias": (VISION_HIDDEN,),
           f"{VISUAL}.merger.linear_fc1.weight": (VISION_HIDDEN * VISION_MERGE**2, VISION_HIDDEN * VISION_MERGE**2),
           f"{VISUAL}.merger.linear_fc1.bias": (VISION_HIDDEN * VISION_MERGE**2,),
           f"{VISUAL}.merger.linear_fc2.weight": (t.hidden_size, VISION_HIDDEN * VISION_MERGE**2),
           f"{VISUAL}.merger.linear_fc2.bias": (t.hidden_size,)}
    for i in range(VISION_DEPTH):
        p = f"{VISUAL}.blocks.{i}"
        out.update({f"{p}.attn.qkv.weight": (3 * VISION_HIDDEN, VISION_HIDDEN),
                    f"{p}.attn.qkv.bias": (3 * VISION_HIDDEN,),
                    f"{p}.attn.proj.weight": (VISION_HIDDEN, VISION_HIDDEN),
                    f"{p}.attn.proj.bias": (VISION_HIDDEN,),
                    f"{p}.mlp.linear_fc1.weight": (VISION_INTERMEDIATE, VISION_HIDDEN),
                    f"{p}.mlp.linear_fc1.bias": (VISION_INTERMEDIATE,),
                    f"{p}.mlp.linear_fc2.weight": (VISION_HIDDEN, VISION_INTERMEDIATE),
                    f"{p}.mlp.linear_fc2.bias": (VISION_HIDDEN,),
                    f"{p}.norm1.weight": (VISION_HIDDEN,), f"{p}.norm1.bias": (VISION_HIDDEN,),
                    f"{p}.norm2.weight": (VISION_HIDDEN,), f"{p}.norm2.bias": (VISION_HIDDEN,)})
    return out


def expected_shapes(t, shards: int = 128) -> dict[str, Shape]:
    """Every tensor the Flash-Next loader reads for `t`, with the shape this geometry implies.

    `shards` is the PLE's `split_ngram_parts`; the shard tables' row counts come from the checkpoint (one row per
    n-gram in that shard), so they are checked by width only."""
    out: dict[str, Shape] = {f"{PREFIX}.embed_tokens.weight": (t.vocab_size, t.hidden_size),
                             "lm_head.weight": (t.vocab_size, t.hidden_size)}
    out.update(hyper_shapes(f"{PREFIX}.hyper_connection_mixer", t.hidden_size, t.hc_count, t.hc_lowrank, layer=False))
    for i, kind in enumerate(t.layer_types):
        p = f"{PREFIX}.layers.{i}"
        out.update(hyper_shapes(f"{p}.attn_hyper_connection", t.hidden_size, t.hc_count, t.hc_lowrank, layer=True))
        out.update(hyper_shapes(f"{p}.mlp_hyper_connection", t.hidden_size, t.hc_count, t.hc_lowrank, layer=True))
        out.update(self_attn_shapes(f"{p}.self_attn", t) if kind == "full_attention" else linear_attn_shapes(f"{p}.linear_attn", t))
        out.update(moe_shapes(f"{p}.mlp", t))
        if (i + 1) in t.ple_layer_ids:
            out.update(ple_shapes(f"{p}.ple", t, shards))
    out.update(mtp_shapes(t))
    return out


def read_index(snap: Path) -> dict[str, str]:
    """The snapshot's `weight_map`: tensor name -> shard file."""
    return json.loads((Path(snap) / "model.safetensors.index.json").read_text())["weight_map"]


def shard_headers(path: Path) -> dict[str, Shape]:
    """Every tensor in one safetensors file, name -> shape, from its header alone (no tensor data read)."""
    with Path(path).open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}


@dataclass
class Coverage:
    """What a snapshot holds against what a target's loader asks for."""
    target: str
    snapshot: str
    expected: int = 0
    observed: int = 0
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    bad_shape: list[tuple[str, Shape, Shape]] = field(default_factory=list)  # (name, expected, found)
    shards: int = 0
    unread: int = 0  # tensors whose shard file is absent (a partial download): not shape-checked

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.bad_shape)

    def as_dict(self) -> dict:
        return {"target": self.target, "snapshot": self.snapshot, "expected": self.expected,
                "observed": self.observed, "shards": self.shards, "unread": self.unread,
                "missing": len(self.missing),
                "unexpected": len(self.unexpected), "bad_shape": len(self.bad_shape), "ok": self.ok,
                "missing_sample": self.missing[:10], "unexpected_sample": self.unexpected[:10],
                "bad_shape_sample": [[n, list(e), list(f)] for n, e, f in self.bad_shape[:10]]}


def shape_matches(want: Shape, found: Shape | None) -> bool:
    """`found` against `want`, with `ANY` dimensions read as "whatever the checkpoint holds"."""
    if found is None or len(found) != len(want):
        return False
    return all(w == f if w != ANY else f > 0 for w, f in zip(want, found))


def coverage(snap: Path, t, shards: int = 128, check_shapes: bool = True, vision: bool = True) -> Coverage:
    """Compare a snapshot's tensors against `t`'s loader: 0 missing, 0 unexpected, 0 mis-shaped.

    The vision tower and the MTP block are part of the checkpoint's contract (`HIBANA_VISION=1` reads the first, the
    drafter the second), so both are checked; a target that ships neither would still match, an empty difference."""
    snap = Path(snap)
    weight_map = read_index(snap)
    expected = expected_shapes(t, shards)
    if vision:
        expected.update(vision_shapes(t))
    report = Coverage(target=t.name, snapshot=str(snap), expected=len(expected), observed=len(weight_map),
                      shards=len(set(weight_map.values())))
    report.missing = sorted(set(expected) - set(weight_map))
    report.unexpected = sorted(set(weight_map) - set(expected))
    if not check_shapes:
        return report
    headers: dict[str, dict[str, Shape]] = {}
    for name, want in expected.items():
        shard = weight_map.get(name)
        if shard is None:
            continue  # already counted as missing
        if not (snap / shard).is_file():
            report.unread += 1  # a partial download: the name and its shard are known, the file is not here yet
            continue
        if shard not in headers:
            headers[shard] = shard_headers(snap / shard)
        found = headers[shard].get(name)
        if not shape_matches(want, found):
            report.bad_shape.append((name, want, found if found is not None else ()))
    return report


def ple_shard_names(t, shards: int = 128) -> list[str]:
    """The PLE's sharded FP8 tables, whose row counts the loader takes from the checkpoint rather than from geometry."""
    return [n for n in expected_shapes(t, shards) if ".ngram_embedding.shard_" in n]
