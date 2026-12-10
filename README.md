# Hibana — Qwen4-35B-A3B Lossless Serving on Single NVIDIA DGX Spark (GB10)

A **100% mathematically lossless** (`exact=True`, Full Top-8 NVFP4) serving build and configuration for **Qwen4-35B-A3B** on a **single NVIDIA DGX Spark (GB10, 128 GB UMA)**, built on top of [`sharar-project/hibana`](https://github.com/sharar-project/hibana).

> **Scope & Maintenance Policy**: Tested **only** on a single NVIDIA DGX Spark (GB10, `sm_121a`, CUDA 13, Python 3.12). Provided **as-is** with minimal maintenance—no support for other GPUs, consumer cards, or custom OS setups.

## Why This Build?

Most high-speed Qwen4 recipes on GB10 rely on **3-bit routed experts**, **expert budget pruning** (`MOE_BUDGET`), or **relaxed speculative acceptance**, which silently degrade long-chain reasoning and agentic reliability.

This build locks every quality invariant to **exact lossless** while cutting memory footprint by **~18 GiB** via a bit-exact **1 GiB GPU 8-Way LRU PLE Cache** (`HIBANA_PLE_CACHE_MB=1024`, `max_abs_diff == 0.0` vs. 19 GiB resident PLE), leaving **~46–49 GiB** of free unified memory on a single Spark for co-located voice, vision, or agent services.

## Strict Lossless Invariants

- **Full Top-8 NVFP4 Routed Experts**: Zero 3-bit / W3 degradation (`HIBANA_W3_CHECKPOINT=""`), zero expert dropping (`HIBANA_MOE_BUDGET=0`).
- **Exact Speculative Verification**: `HIBANA_ACCEPT_DEFAULT=off`, `HIBANA_ACCEPT_SOFT=0` (`relaxed_accepts == 0`).
- **Bit-Exact 1 GiB PLE LRU Cache**: C++ zero-GIL 8-way LRU directory + on-GPU overflow slots (`max_abs_diff == 0.0` verified inside CUDA Graphs).
- **Full-Precision Indexer & Context**: QSA Indexer kept in BF16; 262K context window backed by a 1M-token NVFP4 KV pool.

## Verified Benchmarks (Single DGX Spark, `exact=True`)

Measured on a single DGX Spark (GB10) serving [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with `relaxed_accepts == 0` and `HIBANA_PLE_CACHE_MB=1024`:

| Workload | Accuracy / Pass | Decode Speed | Notes |
| --- | --- | --- | --- |
| Prose (CN/EN long-form & technical) | 95.3% – 98.4% | **90.8 – 92.3 tok/s** | Warm single-stream up to **111.3 tok/s**, TTFT ~108–115 ms |
| Code Generation (NL2Repo) | 3/3 (100%) | **118.9 – 123.6 tok/s** | Exact verification |
| 64K Long Context | 2/2 (100%) | **152.9 tok/s** | 262K context enabled |
| 38K Context Rewrite / RAG | 2/2 (100%) | **228.3 tok/s** | Strict 8-gram CC16 peak **342 – 371 tok/s** |
| Multimodal Vision + Tool Use | 4/4 (100%) | **154.4 tok/s** | TTFT ~261 ms |
| VRAM Footprint (`reserved`) | — | **40.79 GiB** | Leaves **45.7 – 49.7 GiB** `MemAvailable` |

**Drafter & Host Memory Note**: The speeds above were measured on an idle single DGX Spark (leaving ample host page cache for the 1 GiB PLE LRU) using a multi-step distilled MTP draft head (`HIBANA_MTP_WEIGHTS`, not bundled since this repo ships no weights). Out of the box with the checkpoint's stock 1-step MTP head, exact lossless decoding is typically ~20–30% slower (~70–95 tok/s when host page cache is uncontended). Because `--exact` verifies every token strictly, you can drop in your own distilled MTP head (`HIBANA_MTP_WEIGHTS`) or a public Qwen4 DFlash2 drafter (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2` or `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` via `HIBANA_PROPOSER=dflash2`, `HIBANA_DRAFT=<dir>`, `HIBANA_SPEC=7`) for higher speed with zero output change.

## Quick Start

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv if needed
cp examples/gb10-lossless.env config/gb10.env
uv sync                                              # set up Python 3.12 env
uv run hibana serve qwen4-35b --exact                # OpenAI & Anthropic API on :30004
```

The first launch downloads `RadixArk/Qwen4-35B-A3B-NVFP4` and compiles the GB10 extensions (cold start ~115s). In a second terminal:

```bash
uv run hibana chat
uv run hibana launch claude
```

Any OpenAI client works against `http://127.0.0.1:30004/v1`; Anthropic clients against `http://127.0.0.1:30004` (see [`docs/api.md`](docs/api.md)).

> **GB10 UMA Note**: When loading sharded weights from standalone Python scripts on GB10 UMA, always call `torch.cuda.init()` before `safetensors.safe_open` mmap to avoid false `cuDevicePrimaryCtxRetain` OOM errors.

## Acknowledgments & License

Built directly upon [`sharar-project/hibana`](https://github.com/sharar-project/hibana) and the upstream Qwen4 architecture. All upstream licenses and third-party attributions are preserved in [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). No model weights are distributed in this repository.
