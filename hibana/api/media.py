"""Image parts of a chat request, for a server whose target serves a vision encoder (`model.vision`:
engine/contracts.VisionEncoder, model/nemotron/vision.py).

An image arrives as an OpenAI `image_url` (or `input_image`) part holding a `data:` URL, or as an Anthropic `image`
block with a base64 source (or a `data:` URL); the server fetches nothing. `prepare` reads each image's header, which
sets its placeholder count, and keeps the encoded bytes; the engine decodes an image only when its span is encoded
(engine/media.py), so an image in a cached prefix is never decoded again. A request's new image is decoded once here
as well, so that one that does not decode is a 400 (or, in a tool result, a note) rather than a failed engine step.

The template writes `<image>` for each image part. `escape` keeps the same text in a message from counting as one (the
template would then place no image itself), and `Markers` encodes the render with only the template's `<image>` as the
image token: user text reads as text. `expand` replaces each marker with `<img>`, the image's placeholder ids and
`</img>`, as the checkpoint's processor expands it, and returns the images for the engine.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import re
from dataclasses import dataclass

from hibana.api.messages import MEDIA_NOTE
from hibana.engine import media
from hibana.engine.sampler import InvalidRequest

IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")
MAX_VIDEO_BYTES = 16 * 2**20  # an encoded clip
VIDEOMARKER = "<video>"  # what the template writes for a video part
MAX_IMAGE_BYTES = 32 * 2**20  # an encoded image
MAX_IMAGES = 100  # in one request (Anthropic's limit); their tokens are bounded by the context
MARKER = "<image>"  # what the template writes for an image part
_ESCAPED = "image>"  # a "<image>" of the request's own text while it is rendered (a private-use character for "<")
_ESCAPED_VIDEO = "\ue000video>"  # a "<video>" of the request's own text while rendered
_DECODED: dict[bytes, None] = {}  # digests of images that decoded here: a repeat is not decoded again to check it
# The checkpoint's vision tokens are ordinary added tokens, so a request that quotes one in its own text (an agent
# pasting model output, a document about the template) encodes it as the special id and a phantom marker appears:
# "the template placed 2 of the request's 1 media parts". `escape` neutralises their surface forms the same way it
# does "<image>", with a private-use character that keeps the text's length (so offsets still line up).
_SPECIAL_FORMS = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")


@dataclass
class Prepared:
    digest: bytes  # SHA-256 of the encoder's identity and the encoded bytes
    tokens: int  # the embeddings it becomes
    data: bytes  # the encoded image or clip
    kind: str = "image"


def image_bytes(part: dict) -> bytes:
    """The encoded image of an OpenAI or Anthropic image part; ValueError saying why there is none."""
    if part.get("type") == "image":  # Anthropic: {"source": {"type": "base64", "media_type": ..., "data": ...}} or a URL source
        source = part.get("source")
        if not isinstance(source, dict):
            raise ValueError("an image block needs a source")
        if source.get("type") == "base64":
            return _b64(source.get("data"))
        url = source.get("url")
    else:  # OpenAI: {"image_url": {"url": ...}} (chat) or {"image_url": "..."} (Responses-style input_image)
        url = part.get("image_url")
        url = url.get("url") if isinstance(url, dict) else url
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("send images inline, as a data: URL or base64; this server does not fetch URLs")
    header, _, data = url.partition(",")
    if not header.endswith(";base64"):
        raise ValueError("a data: URL image must be base64")
    return _b64(data)


def _b64(data) -> bytes:
    if not isinstance(data, str):
        raise ValueError("image data must be a base64 string")
    if len(data) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError(f"the image is larger than {MAX_IMAGE_BYTES >> 20} MiB")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the image data is not valid base64") from None


def _read(part: dict, vision, seen: dict[bytes, Prepared], decode: bool) -> Prepared:
    raw = image_bytes(part)
    digest = hashlib.sha256(vision.identity + raw).digest()
    if digest not in seen:
        tokens = vision.tokens(*media.size(raw))
        if decode and digest not in _DECODED:
            media.decode(raw)
            if len(_DECODED) >= 4096:
                _DECODED.clear()
            _DECODED[digest] = None
        seen[digest] = Prepared(digest, tokens, raw)
    return seen[digest]


def video_bytes(part: dict) -> bytes:
    """The encoded clip of an OpenAI video part (a `data:` URL); ValueError saying why there is none."""
    url = part.get("video_url")
    url = url.get("url") if isinstance(url, dict) else url
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("send videos inline, as a data: URL; this server does not fetch URLs")
    header, _, data = url.partition(",")
    if not header.endswith(";base64"):
        raise ValueError("a data: URL video must be base64")
    return _b64(data)


def video_header(raw: bytes) -> tuple[int, int, int, float]:
    """(width, height, frames, fps) of a clip, from its container header (no frame is decoded)."""
    import io

    import av

    try:
        with av.open(io.BytesIO(raw), mode="r") as container:
            if not container.streams.video:
                raise ValueError("the video has no video stream")
            stream = container.streams.video[0]
            width, height = int(stream.codec_context.width or 0), int(stream.codec_context.height or 0)
            rate = float(stream.average_rate or stream.guessed_rate or 24)
            seconds = float(stream.duration * stream.time_base) if stream.duration else (
                container.duration / 1e6 if container.duration else 0.0)
            total = int(stream.frames or round(seconds * rate))
    except (OSError, ValueError) as exc:
        raise ValueError(f"not a readable video ({exc})") from None
    if width <= 0 or height <= 0 or total <= 0 or not 0 < rate <= 1000:
        raise ValueError("the video's frame count, rate or dimensions are missing")
    return width, height, total, rate


def _read_video(part: dict, vision, seen: dict[bytes, Prepared], decode: bool) -> Prepared:
    raw = video_bytes(part)
    if len(raw) > MAX_VIDEO_BYTES:
        raise ValueError(f"the video is larger than {MAX_VIDEO_BYTES >> 20} MiB")
    digest = hashlib.sha256(vision.identity + b"video\0" + raw).digest()
    if digest not in seen:
        width, height, total, rate = video_header(raw)
        tokens = vision.video_tokens(width, height, total, rate)
        if decode and digest not in _DECODED:
            vision.preprocess_video(raw)  # decode once here, so a clip that cannot decode is a 400
            if len(_DECODED) >= 4096:
                _DECODED.clear()
            _DECODED[digest] = None
        seen[digest] = Prepared(digest, tokens, raw, "video")
    return seen[digest]


def prepare(messages: list[dict], vision, decode: bool = True) -> tuple[list[dict], list[Prepared]]:
    """`messages` with each image of a tool message that cannot be read replaced by a note saying why (an agent's
    screenshot that failed is not the user's mistake), and every image, in the order the template renders them (an
    image sent twice is read once). `decode`: also decode each image not decoded before (count_tokens reads headers
    only). An image elsewhere that cannot be read is a 400."""
    out: list[dict] = []
    images: list[Prepared] = []
    seen: dict[bytes, Prepared] = {}
    for i, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list) or not any(
                isinstance(p, dict) and (p.get("type") in IMAGE_PARTS or p.get("type") in VIDEO_PARTS)
                for p in content):
            out.append(message)
            continue
        parts = []
        for j, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in VIDEO_PARTS:
                try:
                    images.append(_read_video(part, vision, seen, decode))
                    parts.append(part)
                except ValueError as exc:
                    if message.get("role") != "tool":
                        raise InvalidRequest(f"messages[{i}].content[{j}]: {exc}") from None
                    parts.append({"type": "text", "text": MEDIA_NOTE.format(kind="video", why=exc)})
                continue
            if isinstance(part, dict) and part.get("type") in IMAGE_PARTS:
                try:
                    images.append(_read(part, vision, seen, decode))
                except ValueError as exc:
                    if message.get("role") != "tool":
                        raise InvalidRequest(f"messages[{i}].content[{j}]: {exc}") from None
                    part = {"type": "text", "text": MEDIA_NOTE.format(kind="image", why=exc)}
            parts.append(part)
        out.append({**message, "content": parts})
    if len(images) > MAX_IMAGES:
        raise InvalidRequest(f"the request has {len(images)} images; at most {MAX_IMAGES} are read")
    return out, images


def escape(value):
    """`value` (messages or tools, at any nesting) with the render's marker and the vision tokens' surface forms in its
    strings escaped, so a request's own text cannot be read as a marker the template placed."""
    if isinstance(value, str):
        out = value.replace(MARKER, _ESCAPED).replace(VIDEOMARKER, _ESCAPED_VIDEO)
        for form in _SPECIAL_FORMS:
            out = out.replace(form, "\ue000" + form[1:])
        return out
    if isinstance(value, list):
        return [escape(v) for v in value]
    if isinstance(value, dict):
        return {k: escape(v) for k, v in value.items()}
    return value


_QUOTED = re.compile("(" + "|".join(map(re.escape, sorted((MARKER, VIDEOMARKER, "<img>", "</img>"),
                                                          key=len, reverse=True))) + ")")


class Markers:
    """`tok` for a render of escaped messages: each `<image>` the template wrote is the image token, and the rest,
    the escapes undone, is encoded with the image tokens read as text (`<image>`, `<img>` and `</img>` in a message are
    its text). Offsets are the render's (an escape has the length of what it stands for)."""

    def __init__(self, tok, vision):
        self.image_token = vision.image_token
        self.video_token = getattr(vision, "video_token", None)
        # `without_specials` rebuilds the tokenizer from JSON, and the `tokenizers` library renumbers
        # every added token above the removed ids: Flash-Next's vision tokens (248053/54/56) sit in the
        # middle of that range, so <think> moved 248068 -> 248065 and every chat answered EOS at once.
        # `escape` already keeps a request's own "<image>" out of the marker, so the tokenizer stays as is.
        self.text = tok
        # A request's own "<img>" and "</img>" are not escaped (`escape` knows the template's marker, not the
        # start/end pair `expand` inserts), so they would encode as those specials and place phantom media. Read
        # the quoted forms through a copy without those added tokens, and only those forms, so the renumbering
        # above cannot reach any other one.
        quoted = {vision.image_token, getattr(vision, "image_start", -1), getattr(vision, "image_end", -1)}
        if self.video_token is not None:
            quoted.add(self.video_token)
        self._quoted = tok.without_specials(quoted)

    def _piece(self, piece: str) -> tuple[list[int], list[tuple[int, int]]]:
        """A non-marker piece: the vision tokens quoted in it are text, everything else the tokenizer's own ids."""
        ids, offsets, at = [], [], 0
        for k, part in enumerate(_QUOTED.split(piece)):
            if part:
                tok = self._quoted if k % 2 else self.text
                part_ids, part_offsets = tok.encode_with_offsets(part)
                ids += part_ids
                offsets += [(a + at, b + at) for a, b in part_offsets]
            at += len(part)
        return ids, offsets

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids, offsets, at = [], [], 0
        pattern = "(" + (MARKER if self.video_token is None else MARKER + "|" + VIDEOMARKER) + ")"
        for k, piece in enumerate(re.split(pattern, text)):
            if k % 2:
                ids.append(self.video_token if piece == VIDEOMARKER else self.image_token)
                offsets.append((at, at + len(piece)))
                at += len(piece)
                continue  # the marker is one token: encoding it as text would place a second one
            piece = piece.replace(_ESCAPED, MARKER).replace(_ESCAPED_VIDEO, VIDEOMARKER)
            piece_ids, piece_offsets = self._piece(piece)
            ids += piece_ids
            offsets += [(a + at, b + at) for a, b in piece_offsets]
            at += len(piece)
        return ids, offsets

    def encode(self, text: str) -> list[int]:
        return self.encode_with_offsets(text)[0]


def expand(ids: list[int], boundary: int, images: list[Prepared], vision) -> tuple[list[int], int, tuple]:
    """`ids` with the n-th image marker replaced by `<img>`, that image's placeholders and `</img>` (a video marker
    likewise, from `media.Video`); the message boundary moved past what was inserted before it (0 stays unknown); and
    the engine's media."""
    video_token = getattr(vision, "video_token", None)
    marks = [(i, t) for i, t in enumerate(ids)
             if t == vision.image_token or (video_token is not None and t == video_token)]
    if len(marks) != len(images):
        kinds = [getattr(m, "kind", "image") for m in images]
        raise InvalidRequest(f"the template placed {len(marks)} of the request's {len(images)} media parts "
                             f"(prepared kinds {kinds}, marker offsets {[i for i, _ in marks][:8]})")
    pictures = [m for m in images if getattr(m, "kind", "image") != "video"]
    videos = [m for m in images if getattr(m, "kind", "image") == "video"]
    got_pictures = sum(1 for _, t in marks if t != video_token)
    if got_pictures != len(pictures):
        raise InvalidRequest(f"the template placed {got_pictures} of the request's {len(pictures)} images and "
                             f"{len(marks) - got_pictures} of its {len(videos)} videos")
    out: list[int] = []
    made: list = []
    next_picture, next_video = iter(pictures), iter(videos)
    moved, last = boundary, 0
    for mark, token in marks:
        out += ids[last:mark]
        prepared = next(next_video) if token == video_token else next(next_picture)
        out.append(vision.image_start)
        if prepared.kind == "video":
            item = media.Video(start=len(out), data=prepared.data,
                               ids=media.placeholder_ids(prepared.digest, prepared.tokens, "video"))
        else:
            item = media.Image(start=len(out), data=prepared.data,
                               ids=media.placeholder_ids(prepared.digest, prepared.tokens))
        made.append(item)
        out += item.ids
        out.append(vision.image_end)
        last = mark + 1
        if boundary and mark < boundary:
            moved += prepared.tokens + 1
    out += ids[last:]
    return out, moved, tuple(made)