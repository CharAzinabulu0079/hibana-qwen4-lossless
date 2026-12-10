"""EngineConfig: every engine setting in one frozen value.

The launcher and the CLI pass settings as `HIBANA_*` environment variables;
`EngineConfig.from_env()` reads them once. The field defaults are the library's
baseline (no lossy option, no SSD tier) that tests and benchmarks build on; a
served engine's defaults are the target's and the profile's
(`hibana/launch/settings.py`), which `hibana engine` resolves beneath the
environment as `hibana serve` does. `hibana serve` and the benchmark loader install the result
before building the model; modules read `current()` where they construct
things (a model, a linear, a proposer, a graph set), never at import, and the
few per-call checks read one attribute of the installed value. Tests and
benchmarks build their own with `EngineConfig(...)` or `current().replace(...)`
and `install()` it (or use `using()`).
"""

from __future__ import annotations

import dataclasses
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from hibana.hardware.gb10 import HOST_FLOOR_KIB
from hibana.launch.guard import floor_kib


def _flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    value = env.get(name)
    return default if value is None else value == "1"


def _int(env: Mapping[str, str], name: str, default: int | None) -> int | None:
    value = env.get(name)
    return default if value in (None, "") else int(value)


def _off_flag(env: Mapping[str, str], name: str, default: bool = True) -> bool:
    """A default-on switch: unset keeps `default`; 0/false/no/off turns it off.

    The spelling the API and proposer layers accepted while they read these variables themselves
    (v1.0.0 P2-5 moved the reads here)."""
    value = env.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _clamped_int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    """`_int` that keeps the default on a malformed value instead of failing the whole config."""
    value = env.get(name)
    if value in (None, ""):
        return default
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


def _budget(env: Mapping[str, str]) -> tuple[int, int]:
    """HIBANA_MOE_BUDGET as (per request, cap): "64" -> (0, 64), "12:64" -> (12, 64), unset -> (0, 0)."""
    value = env.get("HIBANA_MOE_BUDGET") or "0"
    per, sep, cap = value.partition(":")
    if not sep:
        per, cap = "0", per
    if not per.strip().isdigit() or not cap.strip().isdigit():
        raise ValueError(f"HIBANA_MOE_BUDGET must be B or P:B (experts), got {value!r}")
    return int(per), int(cap)


SSD_DIR = str(Path.home() / ".local" / "share" / "hibana" / "ssd")  # the engine's default; the launcher passes $HIBANA_RESULTS/ssd/<target>


def _ssd_block(tokens: int) -> int:
    if tokens < 1 or 2048 % tokens:
        raise ValueError(f"HIBANA_SSD_BLOCK_TOKENS must divide 2048, got {tokens}")
    return tokens


def _positive(env: Mapping[str, str], name: str, default: int) -> int:
    n = _int(env, name, default)
    if n < 1:
        raise ValueError(f"{name} must be at least 1, got {n}")
    return n


def _nonneg(env: Mapping[str, str], name: str, default: int) -> int:
    n = _int(env, name, default)
    if n < 0:
        raise ValueError(f"{name} must be >= 0, got {n}")
    return n


def _accept_soft(env: Mapping[str, str]) -> float:
    value = env.get("HIBANA_ACCEPT_SOFT") or "0"
    try:
        s = float(value)
    except ValueError:
        s = math.nan
    if not math.isfinite(s) or s < 0:
        raise ValueError(f"HIBANA_ACCEPT_SOFT must be a finite number >= 0 (0: exact), got {value!r}")
    return s


def _str(env: Mapping[str, str], name: str, default: str | None = None) -> str | None:
    value = env.get(name)
    return default if value in (None, "") else value


@dataclass(frozen=True)
class EngineConfig:
    # --- target and files
    profile: str = "fast"                     # HIBANA_PROFILE: exact / fast / throughput (resolved by the launcher, reported here)
    target: str | None = None                 # HIBANA_TARGET: qwen38 (default) or flashnext
    hf_cache: str | None = None               # HIBANA_HF_CACHE, else HF_HOME: the 27B's model cache
    flashnext_cache: str | None = None        # HIBANA_FLASHNEXT_CACHE: Flash-Next's model cache
    qwen4_cache: str | None = None            # HIBANA_QWEN4_CACHE: Qwen4-35B-A3B's model cache
    max_context: int | None = None            # HIBANA_MAX_CONTEXT (0/unset: the target's)
    max_batch: int = 4                        # HIBANA_MAX_BATCH: most requests decoded together, 1-128 (the throughput profile: 16)
    cuda_arch: str = "12.1a"                  # HIBANA_CUDA_ARCH for the JIT-built CUDA kernels
    tp_allreduce: str = "rdma"                # HIBANA_TP_ALLREDUCE: rdma (the one-shot for decode-sized all-reduces between two ranks) or nccl (every one on NCCL, as vLLM)
    # --- weights and numerics
    w3_decode: bool = False                   # HIBANA_W3_DECODE: 3-bit decode copies for calls of <= 128 rows (the 27B's layers and FP8 draft; Flash-Next's trunk <= 64)
    w3_checkpoint: str | None = None          # HIBANA_W3_CHECKPOINT: the target's calibrated copies (required on Flash-Next; the 27B rounds to nearest without)
    w3_warning: str | None = None             # HIBANA_W3_WARNING: why the launcher serves without the profile's calibrated copies
    stable_numerics: bool = False             # HIBANA_STABLE_NUMERICS: M-invariant prefill kernels
    gdn_prefill: str = "auto"                 # HIBANA_GDN_PREFILL: auto (CuTe on SM12x), cute, triton
    ssm_state: str = "fp32"                   # HIBANA_SSM_STATE: fp32 | int8, int4 (per-window, lossy) | fp16_sr (Mamba-2); cache/ssm_format.py
    ssm_window: int = 16                      # HIBANA_SSM_WINDOW: committed tokens per requantization (8, 16, 32)
    ssm_compensators: int | None = None       # HIBANA_SSM_COMPENSATORS: FP16 rank-one outlier terms kept beside the quantized state (0-16; unset: 4, or 8 for int4)
    flashnext_trunk: str = "fp8"              # HIBANA_FLASHNEXT_TRUNK: bf16 | fp8
    trunk_keep_bf16: str | None = None        # HIBANA_TRUNK_KEEP_BF16: regex of Flash-Next projections kept BF16
    flashnext_experts: str = "w3"             # HIBANA_FLASHNEXT_EXPERTS: w3 (the W3 checkpoint's 3-bit routed experts when it carries them) | nvfp4
    bolt_experts: str = "b12x"                # HIBANA_BOLT_EXPERTS: b12x fused MoE (BF16 activations) | fp8 grouped native IQ2 | bf16 Triton weight-only
    vision: bool = False                      # HIBANA_VISION: load the checkpoint's vision encoder for image input (Nemotron Super and Bolt; about 1.7 GiB)
    # --- feature switches and knobs the API / proposer / model layers used to read from os.environ
    # (Batch 26 P2-5: one place to default, validate and report them; tests/unit/test_engine_config.py
    # enforces that no other module reads HIBANA_*).
    stream_tool_calls: bool = True            # HIBANA_STREAM_TOOL_CALLS: emit tool-call arguments as they stream
    fast_close_tool_eos: bool = True          # HIBANA_FAST_CLOSE_TOOL_EOS: close a half-finished tool block without a GPU round-trip
    context_copy: bool = True                 # HIBANA_CONTEXT_COPY: the n-gram Context-Copy proposer
    context_copy_sampled: bool = True         # HIBANA_CONTEXT_COPY_SAMPLED: Context-Copy drafts for sampled requests
    context_copy_full_depth: bool = True      # HIBANA_CONTEXT_COPY_FULL_DEPTH: full-batch copy at the adaptive cap
    context_copy_hybrid: bool = True          # HIBANA_CONTEXT_COPY_HYBRID: hybrid B>=2 partial-copy rows
    context_copy_prebuild: bool = True        # HIBANA_CONTEXT_COPY_PREBUILD: async n-gram index prebuild
    context_copy_max_window: int = 131072     # HIBANA_CONTEXT_COPY_MAX_WINDOW: prompt tokens kept in the index window (>= 64)
    context_copy_max_depth: int = 0           # HIBANA_CONTEXT_COPY_MAX_DEPTH: max 8-gram CC verify cascade depth (0: proposer k, up to 16)
    thinking_loop_breaker: bool = True        # HIBANA_THINKING_LOOP_BREAKER: close a repeating thinking loop
    thinking_loop_head_repeats: int = 0       # HIBANA_THINKING_LOOP_HEAD_REPEATS (0: the detector's default)
    ssd_scan_workers: int = 16                # HIBANA_SSD_SCAN_WORKERS: threads scanning the SSD KV directory
    # v1.0.0 single-switch optimization & safety knobs:
    strip_sanitizing_tag: bool = False        # HIBANA_STRIP_SANITIZING_TAG: strip stray <sanitizing_process/> tag from outputs
    min_thinking_max_tokens: int = 0          # HIBANA_MIN_THINKING_MAX_TOKENS: optional floor for thinking max_tokens when > 0
    fp8_gemv_ext: bool = True                 # HIBANA_FP8_GEMV_EXT: extended M<=9 / K=256 / dual-scale GDN qkvz CUDA FP8 GEMV
    flashnext_b12x: bool = False              # HIBANA_FLASHNEXT_B12X: zero-copy FlashInfer b12x SM120 MoE for 4<=M<=8 NVFP4
    spec_per_pos: bool = False                # HIBANA_SPEC_PER_POS: per-position survival AcceptanceDepth (for 1-step native MTP)
    # --- speculation
    spec: str | None = None                   # HIBANA_SPEC as given ("auto"/unset: the proposer's default depth)
    spec_depths: str | None = None            # HIBANA_SPEC_DEPTHS: verify depth per batch bucket, "8:1,16:0" (0: plain decode; unset: HIBANA_SPEC everywhere)
    spec_step_cost: float = 0.0               # HIBANA_SPEC_STEP_COST: a drafted token's cost against a depth-1 round, for adaptive depth (engine/depth.py; 0: fixed)
    spec_policy: str = "fixed"                # HIBANA_SPEC_POLICY: fixed | budget (engine/depth.RowBudget: verified drafts from scores and measured costs)
    draft_dir: str | None = None              # HIBANA_DRAFT
    mtp_weights: str | None = None            # HIBANA_MTP_WEIGHTS: optional safetensors overlay for FlashNext MTP weights
    sft_lora: str | None = None               # HIBANA_SFT_LORA: optional BF16 LoRA safetensors merged into TrunkLinear & router on load
    host_floor_gib: float = HOST_FLOOR_KIB / 2**20  # HIBANA_HOST_FLOOR_GIB: MemAvailable the pools leave for the OS and other programs; admission holds and the guard acts under half of it
    draft_vocab: int = 0                      # HIBANA_DRAFT_VOCAB: reduced MTP draft vocabulary rows (0: full)
    draft_vocab_bilingual: bool = False       # HIBANA_DRAFT_VOCAB_BILINGUAL: keep CJK tokens when reducing draft vocabulary
    draft_head: str = "fp8"                   # HIBANA_DRAFT_HEAD: fp8 (the target's head), w3 or w2
    draft_head_rescore: int = 8               # HIBANA_DRAFT_HEAD_RESCORE (default 8, 16 for w2)
    device_accept: bool = False               # HIBANA_DEVICE_ACCEPT
    mtp_sample: bool = False                  # HIBANA_MTP_SAMPLE: sampled requests draft from the MTP head's law on its rescored candidates instead of its argmax, verified against that law
    accept_default: str = "off"               # HIBANA_ACCEPT_DEFAULT: K:M for greedy requests that set neither field (off: exact)
    accept_soft: float = 0.0                  # HIBANA_ACCEPT_SOFT: accept_soft s for sampled requests that do not set it (0: exact)
    qsa_sparse_graphs: bool = True            # HIBANA_QSA_SPARSE_GRAPHS=0: rows past the indexer budget run eagerly
    qsa_prefill_backend: str = "original"    # HIBANA_QSA_PREFILL_BACKEND: original, auto, optimized (SM121 TP1/TP2, <=32K)
    ple_resident: str = "auto"                 # HIBANA_PLE_RESIDENT: Flash-Next's PLE table in device memory, each tensor-parallel rank its share of the heads; auto: on two Sparks, 0: off
    ple_cache_mb: int = 0                      # HIBANA_PLE_CACHE_MB: SlackTier GPU row-level LRU cache budget in MiB (0: off)
    # --- the SSD tier (cache/ssd.py) under the GPU prefix cache
    ssd: bool = False                         # HIBANA_SSD
    ssd_gib: float = 200.0                    # HIBANA_SSD_GIB: its capacity
    ssd_dir: str = SSD_DIR                    # HIBANA_SSD_DIR: where it stores
    # the SSD tier's tuning
    ssd_block_tokens: int = 256               # HIBANA_SSD_BLOCK_TOKENS: tokens per SSD KV block (divides the 2048-token prefill chunk)
    ssd_trace: bool = False                   # HIBANA_SSD_TRACE: one line per restore in <ssd dir>/v2/restores.jsonl
    ssd_writers: int = 4                      # HIBANA_SSD_WRITERS: the store's writer threads (at least 1)
    ssd_staging_mib: int = 512                # HIBANA_SSD_STAGING_MIB: backup copies in flight to the writers
    ssd_chunk_mib: int = 256                  # HIBANA_SSD_CHUNK_MIB: each half of the restore staging buffer
    ssd_admission: str = "eager"              # HIBANA_SSD_ADMISSION: eager (default) | saria (persistence-aware selective admission)
    ssd_admit_evict: int = 1                  # HIBANA_SSD_ADMIT_EVICT: SARIA eviction threshold theta_E (0 disables)
    ssd_admit_reuse: int = 2                  # HIBANA_SSD_ADMIT_REUSE: SARIA reuse threshold theta_R (0 disables)
    ssd_read_priority: bool = True            # HIBANA_SSD_READ_PRIORITY: pause background writes during async restore (Tutti §3.3)
    verify_attention: str = "auto"            # HIBANA_VERIFY_ATTENTION: auto (kernels/csrc/verify_attn.cu where the 27B's NVFP4 cache qualifies) | fa2 (FlashInfer)
    kv_format: str = "fp8"                    # HIBANA_KV_FORMAT: fp8 | nvfp4 (4.5 bits a value) | sim-fp4, sim-k8v4, sim-bf16 (accuracy screens; kernels/kv_fp4.py)
    kv_pool_tokens: int | None = None         # HIBANA_KV_POOL_TOKENS: a fixed KV pool size, e.g. to compare the SSD tier on and off; unset: planned
    state_slots: int | None = None            # HIBANA_STATE_SLOTS: a fixed recurrent-state slot count (unset: planned, which fills the spare)
    # --- traces
    traces: str | None = None                 # HIBANA_TRACES
    traces_max_mib: int = 32768               # HIBANA_TRACES_MAX_MIB
    trace_confidence: bool = False            # HIBANA_TRACE_CONFIDENCE: the MTP draft's confidence per drafted position in trace rounds (read when the proposer is built)
    # --- diagnostics and benchmark loader
    debug_sync: bool = False                  # HIBANA_DEBUG_SYNC
    exit_on_failure: bool = False             # HIBANA_EXIT_ON_FAILURE: end the process when the engine fails, so a supervisor can restart it
    bench_verify_state: str = "snapshots"     # HIBANA_BENCH_VERIFY_STATE
    moe_keep: int = 0                         # HIBANA_MOE_KEEP=k: top experts a token is guaranteed in decode and verify (0, or k >= the top-k: all)
    moe_budget: int = 0                       # HIBANA_MOE_BUDGET=[P:]B: distinct experts a decode or verify forward reads, min(B, P x requests); 0: off (moe.py route_budget)
    moe_budget_per_request: int = 0           # the P of HIBANA_MOE_BUDGET=P:B

    def __post_init__(self) -> None:
        if self.bolt_experts not in ("bf16", "fp8", "b12x"):
            raise ValueError(f"HIBANA_BOLT_EXPERTS must be bf16, fp8 or b12x; got {self.bolt_experts!r}")
        if self.qsa_prefill_backend not in ("original", "auto", "optimized"):
            raise ValueError("HIBANA_QSA_PREFILL_BACKEND must be original, auto, or optimized; "
                             f"got {self.qsa_prefill_backend!r}")
        if self.verify_attention not in ("auto", "fa2"):
            raise ValueError(f"HIBANA_VERIFY_ATTENTION must be auto or fa2; got {self.verify_attention!r}")
        if self.ssd_admission not in ("eager", "saria"):
            raise ValueError(f"HIBANA_SSD_ADMISSION must be eager or saria; got {self.ssd_admission!r}")
        for name, v in (("HIBANA_SSD_ADMIT_EVICT", self.ssd_admit_evict), ("HIBANA_SSD_ADMIT_REUSE", self.ssd_admit_reuse)):
            if v < 0:
                raise ValueError(f"{name} must be >= 0, got {v}")
        for name, v in (("HIBANA_MOE_KEEP", self.moe_keep), ("HIBANA_MOE_BUDGET", self.moe_budget)):
            if v < 0:
                raise ValueError(f"{name}={v}: a count of experts, or 0 (off)")

    @property
    def ssd_buffers(self) -> dict[str, int]:
        """The SSD tier's staging sizes in bytes: the pool plan reserves exactly what the tier pins."""
        return {"staging_bytes": self.ssd_staging_mib << 20, "chunk_bytes": self.ssd_chunk_mib << 20}

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> EngineConfig:
        e = os.environ if env is None else env
        budget = _budget(e)  # (per request, cap)
        return cls(
            profile=_str(e, "HIBANA_PROFILE", "fast"),
            target=_str(e, "HIBANA_TARGET"),
            hf_cache=_str(e, "HIBANA_HF_CACHE") or _str(e, "HF_HOME"),
            flashnext_cache=_str(e, "HIBANA_FLASHNEXT_CACHE"),
            qwen4_cache=_str(e, "HIBANA_QWEN4_CACHE"),
            max_context=_int(e, "HIBANA_MAX_CONTEXT", 0) or None,
            max_batch=_int(e, "HIBANA_MAX_BATCH", 4),
            cuda_arch=_str(e, "HIBANA_CUDA_ARCH", "12.1a"),
            tp_allreduce=_str(e, "HIBANA_TP_ALLREDUCE", "rdma"),
            w3_decode=_flag(e, "HIBANA_W3_DECODE"),
            w3_checkpoint=_str(e, "HIBANA_W3_CHECKPOINT"),
            w3_warning=_str(e, "HIBANA_W3_WARNING"),
            stable_numerics=_flag(e, "HIBANA_STABLE_NUMERICS"),
            gdn_prefill=_str(e, "HIBANA_GDN_PREFILL", "auto"),
            ssm_state=_str(e, "HIBANA_SSM_STATE", "fp32"),
            ssm_window=_int(e, "HIBANA_SSM_WINDOW", 16),
            ssm_compensators=_int(e, "HIBANA_SSM_COMPENSATORS", None),
            flashnext_trunk=_str(e, "HIBANA_FLASHNEXT_TRUNK", "fp8"),
            trunk_keep_bf16=_str(e, "HIBANA_TRUNK_KEEP_BF16"),
            flashnext_experts=_str(e, "HIBANA_FLASHNEXT_EXPERTS", "w3"),
            bolt_experts=_str(e, "HIBANA_BOLT_EXPERTS", "b12x"),
            vision=_flag(e, "HIBANA_VISION"),
            stream_tool_calls=_off_flag(e, "HIBANA_STREAM_TOOL_CALLS"),
            fast_close_tool_eos=_off_flag(e, "HIBANA_FAST_CLOSE_TOOL_EOS"),
            context_copy=_off_flag(e, "HIBANA_CONTEXT_COPY"),
            context_copy_sampled=_off_flag(e, "HIBANA_CONTEXT_COPY_SAMPLED"),
            context_copy_full_depth=_off_flag(e, "HIBANA_CONTEXT_COPY_FULL_DEPTH"),
            context_copy_hybrid=_off_flag(e, "HIBANA_CONTEXT_COPY_HYBRID"),
            context_copy_prebuild=_off_flag(e, "HIBANA_CONTEXT_COPY_PREBUILD"),
            context_copy_max_window=_clamped_int(e, "HIBANA_CONTEXT_COPY_MAX_WINDOW", 131072, 64),
            context_copy_max_depth=_clamped_int(e, "HIBANA_CONTEXT_COPY_MAX_DEPTH", 0, 0),
            thinking_loop_breaker=_off_flag(e, "HIBANA_THINKING_LOOP_BREAKER"),
            thinking_loop_head_repeats=_clamped_int(e, "HIBANA_THINKING_LOOP_HEAD_REPEATS", 0, 0),
            ssd_scan_workers=_clamped_int(e, "HIBANA_SSD_SCAN_WORKERS", 16, 1),
            strip_sanitizing_tag=_flag(e, "HIBANA_STRIP_SANITIZING_TAG"),
            min_thinking_max_tokens=_clamped_int(e, "HIBANA_MIN_THINKING_MAX_TOKENS", 0, 0),
            fp8_gemv_ext=_off_flag(e, "HIBANA_FP8_GEMV_EXT", True),
            flashnext_b12x=_flag(e, "HIBANA_FLASHNEXT_B12X"),
            spec_per_pos=_flag(e, "HIBANA_SPEC_PER_POS"),
            spec=_str(e, "HIBANA_SPEC"),
            spec_depths=_str(e, "HIBANA_SPEC_DEPTHS"),
            spec_step_cost=float(_str(e, "HIBANA_SPEC_STEP_COST") or 0.0),
            spec_policy=_str(e, "HIBANA_SPEC_POLICY", "fixed"),
            draft_dir=_str(e, "HIBANA_DRAFT"),
            mtp_weights=_str(e, "HIBANA_MTP_WEIGHTS"),
            sft_lora=_str(e, "HIBANA_SFT_LORA"),
            host_floor_gib=floor_kib(e) / 2**20,
            draft_vocab=_int(e, "HIBANA_DRAFT_VOCAB", 0),
            draft_vocab_bilingual=_flag(e, "HIBANA_DRAFT_VOCAB_BILINGUAL"),
            draft_head=_str(e, "HIBANA_DRAFT_HEAD", "fp8"),
            draft_head_rescore=_int(e, "HIBANA_DRAFT_HEAD_RESCORE", 16 if e.get("HIBANA_DRAFT_HEAD") == "w2" else 8),
            device_accept=_flag(e, "HIBANA_DEVICE_ACCEPT"),
            mtp_sample=_flag(e, "HIBANA_MTP_SAMPLE"),
            accept_default=e.get("HIBANA_ACCEPT_DEFAULT", "off"),
            accept_soft=_accept_soft(e),
            qsa_sparse_graphs=e.get("HIBANA_QSA_SPARSE_GRAPHS", "1") != "0",
            qsa_prefill_backend=_str(e, "HIBANA_QSA_PREFILL_BACKEND", "original"),
            ple_resident=e.get("HIBANA_PLE_RESIDENT", "auto"),
            ple_cache_mb=_int(e, "HIBANA_PLE_CACHE_MB", 0),
            ssd=_flag(e, "HIBANA_SSD"),
            ssd_gib=float(e.get("HIBANA_SSD_GIB") or "200"),
            ssd_dir=_str(e, "HIBANA_SSD_DIR", SSD_DIR),
            ssd_block_tokens=_ssd_block(_int(e, "HIBANA_SSD_BLOCK_TOKENS", 256)),
            ssd_trace=_flag(e, "HIBANA_SSD_TRACE"),
            ssd_writers=_positive(e, "HIBANA_SSD_WRITERS", 4),
            ssd_staging_mib=_positive(e, "HIBANA_SSD_STAGING_MIB", 512),
            ssd_chunk_mib=_positive(e, "HIBANA_SSD_CHUNK_MIB", 256),
            ssd_admission=_str(e, "HIBANA_SSD_ADMISSION", "eager"),
            ssd_admit_evict=_nonneg(e, "HIBANA_SSD_ADMIT_EVICT", 1),
            ssd_admit_reuse=_nonneg(e, "HIBANA_SSD_ADMIT_REUSE", 2),
            ssd_read_priority=_flag(e, "HIBANA_SSD_READ_PRIORITY", True),
            kv_format=_str(e, "HIBANA_KV_FORMAT", "fp8"),
            verify_attention=_str(e, "HIBANA_VERIFY_ATTENTION", "auto"),
            kv_pool_tokens=_int(e, "HIBANA_KV_POOL_TOKENS", 0) or None,
            state_slots=_int(e, "HIBANA_STATE_SLOTS", 0) or None,
            traces=_str(e, "HIBANA_TRACES"),
            traces_max_mib=_int(e, "HIBANA_TRACES_MAX_MIB", 32768),
            trace_confidence=_flag(e, "HIBANA_TRACE_CONFIDENCE"),
            debug_sync=_flag(e, "HIBANA_DEBUG_SYNC"),
            exit_on_failure=_flag(e, "HIBANA_EXIT_ON_FAILURE"),
            bench_verify_state=e.get("HIBANA_BENCH_VERIFY_STATE", "snapshots"),
            moe_keep=_int(e, "HIBANA_MOE_KEEP", 0),
            moe_budget=budget[1],
            moe_budget_per_request=budget[0],
        )

    def replace(self, **changes) -> EngineConfig:
        return dataclasses.replace(self, **changes)

    def describe(self) -> dict:
        """Every field, for `/get_server_info` and run records."""
        return dataclasses.asdict(self)

    def model_cache(self, env_name: str | None) -> str | None:
        """The cache a target names by its variable (`Target.cache_env`)."""
        if env_name == "HIBANA_FLASHNEXT_CACHE":
            return self.flashnext_cache
        if env_name == "HIBANA_QWEN4_CACHE":
            return self.qwen4_cache
        return None


_installed: EngineConfig | None = None
_pinned = False  # an explicit install()/using(): the environment stops invalidating it
_fingerprint: tuple[int, int] | None = None


def _environment_fingerprint() -> tuple[int, int]:
    """A cheap digest of every HIBANA_* value.

    A value changed after install rebuilds the configuration instead of being ignored, which keeps
    `current()` the single source of truth for the switches `v1` used to read from `os.environ`
    themselves (Batch 26 P2-5) while a test -- or a launcher that re-execs itself -- flips one.
    """
    count = 0
    digest = 0
    env = os.environ
    for key in env.keys():
        if key.startswith("HIBANA_"):
            count += 1
            digest ^= hash((key, env[key]))
    return count, digest


def current() -> EngineConfig:
    """The installed configuration; the first call without one installs `from_env()`."""
    global _installed, _fingerprint
    if _installed is not None and _pinned:
        return _installed
    fingerprint = _environment_fingerprint()
    if _installed is None or fingerprint != _fingerprint:
        _installed = EngineConfig.from_env()
        _fingerprint = fingerprint
    return _installed


def install(config: EngineConfig) -> EngineConfig:
    global _installed, _pinned
    _installed = config
    _pinned = True
    return config


def reset() -> None:
    """Forget the installed value (tests): the next `current()` reads the environment again."""
    global _installed, _pinned, _fingerprint
    _installed = None
    _pinned = False
    _fingerprint = None


@contextmanager
def using(config: EngineConfig):
    global _installed, _pinned
    previous, was_pinned = _installed, _pinned
    _installed, _pinned = config, True
    try:
        yield config
    finally:
        _installed, _pinned = previous, was_pinned
