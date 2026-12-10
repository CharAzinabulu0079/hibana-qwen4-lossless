# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next's image path: the checkpoint's 27-block ViT (width 1152, 16 heads of 72, patch 16,
temporal 2) and its 2 x 2 patch merger into the language model's 2560-wide embedding space.

`preprocess` sizes each image the way the checkpoint's `preprocessor_config.json` says
(`Qwen2VLImageProcessorFast`: sides multiples of `patch_size * merge_size` = 32, between 65,536 and 16,777,216
pixels, mean and std 0.5) and lays the patches out in spatial-merge-block order, which is the order the tower's
interpolated positions and its rotary positions assume. `FlashNextVision.encode` runs the tower and merger and
returns one 2560-wide embedding per 2 x 2 patch block: an image of (h x w) patches becomes h * w / 4 embeddings,
replacing the `<image>` placeholders the API inserts (`vision_start` + that many `image_token` + `vision_end`).

The tower itself is `transformers`' `Qwen3VLVisionModel` (`transformers` is already a serving dependency, and the
checkpoint's 333 `model.visual.*` tensors load into it with no missing or unexpected key); this module owns the
preprocessing, the patch layout and the adapter to `engine/contracts.VisionEncoder`.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

TOWER = "model.visual"
PATCH = 16
TEMPORAL = 2
MERGE = 2
FACTOR = PATCH * MERGE
MIN_PIXELS, MAX_PIXELS = 65536, 16777216
NORM_MEAN, NORM_STD = 0.5, 0.5

# config.json: vision_start_token_id / vision_end_token_id / image_token_id
IMAGE_START, IMAGE_END, IMAGE_TOKEN = 248053, 248054, 248056
VIDEO_TOKEN = 248057
IDENTITY = (b"flashnext qwen3-vl vit: 27x1152, patch 16, temporal 2, merge 2, sides multiple of 32, "
            b"65536-16777216 pixels, mean/std 0.5, bicubic antialiased\n")
# The tower and merger in BF16, for the load's headroom check.
VISION_BYTES = 800_000_000
# One encode's device memory beyond its output: a 16-million-pixel tile's activations, with room for the allocator.
ENCODE_BYTES = 1_400 * 2**20

# The checkpoint's vision_config, minus its `model_type` (the config calls the family `qwen4_exp`). The tower is the
# same in Qwen4-35B-A3B (`qwen4_moe_vision`): only the merger's output width follows the trunk.
OUT_HIDDEN = 2560
CONFIG = {"depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16, "in_channels": 3,
          "patch_size": PATCH, "spatial_merge_size": MERGE, "temporal_patch_size": TEMPORAL,
          "out_hidden_size": OUT_HIDDEN, "num_position_embeddings": 2304, "hidden_act": "gelu_pytorch_tanh",
          "deepstack_visual_indexes": []}


def vision_config(hidden: int = OUT_HIDDEN) -> dict:
    """`CONFIG` with the merger projecting into a `hidden`-wide stream (2560 Flash-Next, 2048 Qwen4-35B-A3B)."""
    return CONFIG if hidden == OUT_HIDDEN else {**CONFIG, "out_hidden_size": hidden}


def _round_by(x: int, f: int) -> int:
    return max(f, round(x / f) * f)


def target_size(width: int, height: int) -> tuple[int, int]:
    """(w, h) a `width` x `height` image is resized to: the reference's `smart_resize`, sides multiples of 32."""
    if width < FACTOR or height < FACTOR:
        raise ValueError(f"a {width} x {height} image is too small: each side needs {FACTOR} pixels")
    h = _round_by(height, FACTOR)
    w = _round_by(width, FACTOR)
    if h * w > MAX_PIXELS:
        beta = math.sqrt((height * width) / MAX_PIXELS)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = max(FACTOR, math.ceil(height * beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.ceil(width * beta / FACTOR) * FACTOR)
    return w, h


def image_tokens(width: int, height: int) -> int:
    """The embeddings `encode` makes of a `width` x `height` image (raises as `target_size` does)."""
    w, h = target_size(width, height)
    return (h // PATCH // MERGE) * (w // PATCH // MERGE)


def preprocess(rgb: np.ndarray) -> torch.Tensor:
    """An RGB image [H, W, 3] uint8 -> [3, h, w] float32 on the CPU, normalized to the reference's range."""
    w, h = target_size(rgb.shape[1], rgb.shape[0])
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
    if t.shape[-2:] != (h, w):
        t = F.interpolate(t, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    return ((t / 255.0 - NORM_MEAN) / NORM_STD)[0]


def layout(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """[3, h, w] -> ([rows * cols, 3 * TEMPORAL * PATCH * PATCH], (rows, cols)) in spatial-merge-block order.

    For each (rows // 2, cols // 2) block its 2 x 2 patches row-major, which is the order `get_vision_position_ids`
    and the interpolated position table assume; a still image duplicates its frame on the temporal axis.
    """
    rows, cols = x.shape[1] // PATCH, x.shape[2] // PATCH
    u = F.unfold(x.float().unsqueeze(0), kernel_size=PATCH, stride=PATCH)[0]  # [3*256, rows*cols]
    u = u.transpose(0, 1).reshape(rows, cols, 3, PATCH, PATCH)
    u = u.reshape(rows // MERGE, MERGE, cols // MERGE, MERGE, 3, PATCH, PATCH).permute(0, 2, 1, 3, 4, 5, 6)
    patches = u.reshape(-1, 3, PATCH, PATCH)
    return patches[:, :, None, :, :].expand(-1, -1, TEMPORAL, -1, -1).reshape(-1, 3 * TEMPORAL * PATCH * PATCH), (rows, cols)


VIDEO_FPS = 2.0  # frames sampled a second (Qwen3-VL's processor)
VIDEO_MAX_FRAMES = 256
VIDEO_MIN_FRAMES = 4
VIDEO_MAX_BYTES = 16 * 2**20
VIDEO_MAX_DIMENSION = 8192
VIDEO_TOKENS_BUDGET = 16384  # the whole clip, as TENSORFOLD_VIDEO_TOKENS defaults to
ENCODE_PATCH_BUDGET = 4096  # patches one tower call sees: 16 MiB of bf16 rows, ~0.5 GiB of activations


def sample_indices(total: int, fps: float, max_frames: int = VIDEO_MAX_FRAMES,
                   min_frames: int = VIDEO_MIN_FRAMES, rate: float = VIDEO_FPS) -> list[int]:
    """Qwen3-VL's frame choice: `rate` frames a second, at least `min_frames`, at most `max_frames`, spread evenly."""
    count = int(total / fps * rate) if fps > 0 else 0
    count = min(max(count, min_frames), max_frames, total)
    return [int(round(x)) for x in np.linspace(0, total - 1, count)]


def video_size(frames: int, width: int, height: int) -> tuple[int, int]:
    """(w, h) a video is decoded to: Qwen3-VL's per-frame cap (at most 768 tokens a frame group, at least ~134) with
    the whole clip inside VIDEO_TOKENS_BUDGET tokens, sides multiples of 32."""
    factor = FACTOR
    budget = VIDEO_TOKENS_BUDGET
    shortest = 128 * factor**2
    longest = budget * TEMPORAL * factor**2
    per_frame = max(min(768 * factor**2, longest // max(1, frames)), int(shortest * 1.05))
    max_pixels = per_frame * frames
    if frames < TEMPORAL:
        raise ValueError(f"a video needs at least {TEMPORAL} frames")
    if width < factor or height < factor:
        scale = max(factor / width, factor / height)
        width, height = int(width * scale), int(height * scale)
    h_bar, w_bar = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    t_bar = max(TEMPORAL, round(frames / TEMPORAL) * TEMPORAL)
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((frames * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < shortest:
        beta = math.sqrt(shortest / (frames * height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return w_bar, h_bar


def video_plan(width: int, height: int, total: int, fps: float,
               max_frames: int = VIDEO_MAX_FRAMES) -> tuple[int, int, list[int]]:
    """(w, h, the source index of each sampled frame) for a clip of `total` frames at `fps`: the one plan both the
    token count and the decode use, so a prompt's placeholders always match the frames the tower sees."""
    wanted = sample_indices(total, fps, max_frames=max_frames)
    w, h = video_size(len(wanted), width, height)
    return w, h, wanted


def video_tokens(width: int, height: int, total: int, fps: float) -> int:
    """The embeddings a clip becomes: one per 2 x 2 patches of its own (ceil(frames / 2), h / 16, w / 16) grid."""
    w, h, wanted = video_plan(width, height, total, fps)
    groups = (len(wanted) + TEMPORAL - 1) // TEMPORAL
    return groups * (h // PATCH // MERGE) * (w // PATCH // MERGE)


def decode_video(raw: bytes, width: int | None = None, height: int | None = None,
                 max_frames: int = VIDEO_MAX_FRAMES) -> tuple[np.ndarray, float, list[int]]:
    """A clip's sampled frames as [frames, h, w, 3] uint8, its fps and the source index of each frame (PyAV)."""
    import av
    import io

    with av.open(io.BytesIO(raw), mode="r") as container:
        if not container.streams.video:
            raise ValueError("the video has no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        w = int(stream.codec_context.width or 0)
        h = int(stream.codec_context.height or 0)
        if min(w, h) <= 0 or max(w, h) > VIDEO_MAX_DIMENSION:
            raise ValueError("video dimensions are missing or exceed the pixel limit")
        rate = float(stream.average_rate or stream.guessed_rate or 24)
        seconds = float(stream.duration * stream.time_base) if stream.duration else (
            container.duration / 1e6 if container.duration else 0.0)
        total = int(stream.frames or round(seconds * rate))
        if not 0 < rate <= 1000 or total <= 0:
            raise ValueError("the video's frame count or rate is missing")
        out_w, out_h, wanted = video_plan(w, h, total, rate, max_frames=max_frames)
        keep = set(wanted)
        frames, indices = [], []
        for n, frame in enumerate(container.decode(stream)):
            if n > wanted[-1]:
                break
            if n in keep:
                frames.append(frame.to_ndarray(format="rgb24", width=out_w, height=out_h,
                                               interpolation="BICUBIC"))
                indices.append(n)
    if len(frames) < 2:
        raise ValueError("the video has fewer than two decodable frames")
    return np.stack(frames), rate, indices


def video_layout(frames: np.ndarray) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """[T, H, W, 3] uint8 -> ([gt * gh * gw, 3 * TEMPORAL * PATCH * PATCH], (gt, gh, gw)) in the tower's order.

    The same spatial-merge-block order as an image, with the temporal axis the pair of frames a patch holds; an odd
    last frame repeats."""
    count, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
    if h % FACTOR or w % FACTOR:
        raise ValueError("decoded video frames do not match the tower's patch grid")
    if count % TEMPORAL:
        frames = np.concatenate([frames, np.repeat(frames[-1:], TEMPORAL - count % TEMPORAL, axis=0)])
    x = ((frames.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD).transpose(0, 3, 1, 2)  # [T, C, H, W]
    gt, gh, gw = x.shape[0] // TEMPORAL, h // PATCH, w // PATCH
    x = x.reshape(gt, TEMPORAL, x.shape[1], gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = np.ascontiguousarray(x.reshape(gt * gh * gw, -1))
    return torch.from_numpy(flat).to(torch.bfloat16), (gt, gh, gw)


class FlashNextVision:
    """The tower and merger on the device (engine/contracts.VisionEncoder)."""

    image_token = IMAGE_TOKEN
    image_start = IMAGE_START
    image_end = IMAGE_END
    video_token = VIDEO_TOKEN
    identity = IDENTITY
    workspace_bytes = ENCODE_BYTES
    preprocess = staticmethod(preprocess)
    tokens = staticmethod(image_tokens)
    video_tokens = staticmethod(video_tokens)

    def __init__(self, w, device: torch.device, dtype: torch.dtype = torch.bfloat16, hidden: int = OUT_HIDDEN):
        from transformers import Qwen3VLVisionConfig, Qwen3VLVisionModel

        self.device = device
        self.dtype = dtype
        names = [k for k in w._map if k.startswith(f"{TOWER}.")]
        state = {k[len(TOWER) + 1:]: w.get(k) for k in names}
        self.model = Qwen3VLVisionModel(Qwen3VLVisionConfig(**vision_config(hidden))).eval()
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ValueError(f"vision tower: {len(missing)} missing / {len(unexpected)} unexpected weights "
                             f"({missing[:3]} / {unexpected[:3]})")
        self.model.to(device=device, dtype=dtype)

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.model.parameters())

    @staticmethod
    def preprocess_video(raw: bytes) -> torch.Tensor:
        """An encoded clip -> its sampled frames [T, H, W, 3] uint8, decoded at the tower's own resolution."""
        frames, _fps, _idx = decode_video(raw)
        return torch.from_numpy(frames)

    @torch.inference_mode()
    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        """A clip's frames [T, H, W, 3] uint8 -> [tokens, OUT_HIDDEN] embeddings.

        A minute of video is tens of thousands of patches; running them through the tower in one call
        materialised enough activations to push a 121 GiB unified-memory box under its floor and the
        memory guard killed the engine mid-prefill. The clip is therefore encoded one batch of frame
        groups at a time (ENCODE_PATCH_BUDGET patches a call), which bounds the peak to that batch.
        """
        x, (gt, gh, gw) = video_layout(frames.numpy())
        per_group = gh * gw
        step = max(1, min(gt, ENCODE_PATCH_BUDGET // max(1, per_group)))
        pieces = []
        for start in range(0, gt, step):
            take = min(step, gt - start)
            chunk = x[start * per_group:(start + take) * per_group]
            grid = torch.tensor([[take, gh, gw]], dtype=torch.long, device=self.device)
            out = self.model(chunk.to(self.device, self.dtype), grid_thw=grid)
            embeds = getattr(out, "pooler_output", None)
            if embeds is None:
                embeds = out[1] if isinstance(out, (tuple, list)) else out
            pieces.append(embeds)
        res = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
        trace = getattr(self, "video_trace", None)
        if trace is None:
            trace = {"video_calls": 0}
            self.video_trace = trace
        trace["video_calls"] += 1
        trace["native_mp4_branch"] = True
        trace["last_frames_shape"] = list(frames.shape)
        trace["last_grid_thw"] = [int(gt), int(gh), int(gw)]
        trace["last_temporal_groups"] = int(gt)
        trace["last_patch_tensor_shape"] = list(x.shape)
        trace["last_embed_shape"] = list(res.shape)
        return res

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """A preprocessed tile [3, h, w] -> [tokens, 2560] embeddings."""
        x, (rows, cols) = layout(pixels)
        grid = torch.tensor([[1, rows, cols]], dtype=torch.long, device=self.device)
        out = self.model(x.to(self.device, self.dtype), grid_thw=grid)
        embeds = getattr(out, "pooler_output", None)
        if embeds is None:
            embeds = out[1] if isinstance(out, (tuple, list)) else out
        return embeds
