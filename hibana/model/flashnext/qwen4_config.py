# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen4-35B-A3B checkpoint and geometry (RadixArk's NVFP4 export of Qwen/Qwen4-35B-A3B).

The sibling of `config.py` (Qwen3.8-Flash-Next): the same family, the same tensor namespace and the same modules, with
a narrower, shorter trunk. Every value here is read off the checkpoint's own `config.json` (revision
`7d83fac3`), which `Target.load_model_config` re-checks at load, so a drift between this pin and the download fails
loudly instead of serving a mis-shaped trunk.

    field                        Flash-Next (v5.3.2-cc)   Qwen4-35B-A3B
    architectures                Qwen4ExpForConditional…  Qwen4MoeForConditionalGeneration
    hidden_size                  2560                     2048
    num_hidden_layers            48                       40
    num_attention_heads          24                       16
    linear_num_value_heads       48                       32
    num_experts                  512                      256
    num_experts_per_tok          10                       8
    moe_intermediate_size        640                      512
    hc_lowrank                   320                      256
    ple_embed_dim                2560                     2048
    max_position_embeddings      262144                   1048576
    ngram_vocab_size_base        20000000                 10000000

Unchanged: 2 KV heads of 256 with a 0.25 partial rotary, 16 GDN key heads of 128/128, 4 hyper-connection streams,
one PLE at layer 2 (one-based) over 128 FP8 shards, a 4-head 128-wide indexer every fourth layer, one MTP layer,
vocabulary 248320 and the NVFP4 group size 16.
"""

MODEL_ID = "RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
MODEL_CACHE_KEY = "models--RadixArk--Qwen4-35B-A3B-NVFP4"
MODEL_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"

HIDDEN_SIZE = 2048
NUM_LAYERS = 40
# Three Gated DeltaNet layers then one sparse-attention layer, ten times (`full_attention_interval`).
FULL_ATTENTION_INTERVAL = 4
LAYER_TYPES = tuple("full_attention" if (i + 1) % FULL_ATTENTION_INTERVAL == 0 else "linear_attention" for i in range(NUM_LAYERS))
NUM_ATTENTION_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
PARTIAL_ROTARY_FACTOR = 0.25
ROPE_THETA = 10_000_000.0
LINEAR_NUM_KEY_HEADS = 16
LINEAR_NUM_VALUE_HEADS = 32
LINEAR_KEY_HEAD_DIM = 128
LINEAR_VALUE_HEAD_DIM = 128
LINEAR_CONV_KERNEL = 4
VOCAB_SIZE = 248_320
RMS_NORM_EPS = 1e-6
MAX_POSITION_EMBEDDINGS = 1_048_576
NVFP4_GROUP_SIZE = 16

NUM_EXPERTS = 256
EXPERTS_PER_TOKEN = 8
MOE_INTERMEDIATE_SIZE = 512
SHARED_EXPERT_INTERMEDIATE_SIZE = 512
HC_COUNT = 4
HC_LOWRANK = 256
PLE_LAYER_IDS = (2,)  # one-based as in the config: the PLE sits before decoder layer index 1
PLE_NGRAM = 3
PLE_HEADS_PER_NGRAM = 8
PLE_EMBED_DIM = 2048
PLE_CONV_KERNEL = 4
# `split_ngram_parts`: the FP8 n-gram table ships as `ple_embedding.ngram_embedding.shard_{i}.weight`, i < 128.
PLE_SHARDS = 128
NGRAM_VOCAB_SIZE_BASE = 10_000_000
NGRAM_VOCAB_DIVISIBLE_BY = 512
INDEXER_BUDGET = 2048
INDEXER_COMPRESS_RATIO = 4
INDEXER_N_HEADS = 4
INDEXER_HEAD_DIM = 128
INDEXER_KV_HEADS = 1
MTP_LAYERS = 1
MTP_USE_DEDICATED_EMBEDDINGS = False
# `output_gate_type`: the Gated DeltaNet's output gate is silu(z), as on Flash-Next.
OUTPUT_GATE = "sigmoid"
# The checkpoint carries its own MTP layer (`mtp.layers.0.*`), but no block drafter is published for this trunk yet:
# the current line either reads that layer straight from the snapshot or trains one. Until then `fast`/`throughput` must be
# given an HIBANA_MTP_WEIGHTS or run without speculation.
DRAFT_PINS: dict[str, tuple[str, str]] = {}

# The routed experts dominate: 43.7 GiB resident, plus the staging of one layer's expert shards during the load
# (256 experts x 3 projections x 512 x 2048 / 2 packed bytes ~ 0.4 GiB).
WEIGHT_LOAD_PEAK_BYTES = 48 * 2**30
PREFILL_CHUNK = 4096  # prompt tokens a request prefills per step (target.py)
# A request prefilling alone with nothing decoding streams every expert's weights per chunk: 4K chunks against 8K.
SOLO_PREFILL_CHUNK = 8192
