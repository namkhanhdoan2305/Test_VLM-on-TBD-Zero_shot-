import math
from pathlib import Path
from typing import Any


def sample_frame_indices(
    t_ask: int,
    source_fps: float = 24.0,
    target_fps: float = 1.0,
    max_frames: int = 32,
    last_only: bool = False,
) -> list[int]:
    if t_ask < 0:
        raise ValueError(f"t_ask must be >= 0, got {t_ask}")
    if source_fps <= 0:
        raise ValueError(f"source_fps must be > 0, got {source_fps}")
    if target_fps <= 0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")

    if last_only or t_ask == 0 or max_frames == 1:
        return [int(t_ask)]

    stride = max(1, round(source_fps / target_fps))
    indices = list(range(0, t_ask + 1, stride))
    if indices[-1] != t_ask:
        indices.append(int(t_ask))

    if len(indices) > max_frames:
        subsampled = [
            round(i * t_ask / (max_frames - 1)) for i in range(max_frames)
        ]
        subsampled[-1] = int(t_ask)
        return subsampled

    return indices


def _draw_dashed_rect(
    draw: Any,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    stroke_width: int = 2,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    x1, y1, x2, y2 = box
    step = dash_len + gap_len
    for x in range(x1, x2, step):
        ex = min(x2, x + dash_len)
        draw.line([(x, y1), (ex, y1)], fill=color, width=stroke_width)
        draw.line([(x, y2), (ex, y2)], fill=color, width=stroke_width)
    for y in range(y1, y2, step):
        ey = min(y2, y + dash_len)
        draw.line([(x1, y), (x1, ey)], fill=color, width=stroke_width)
        draw.line([(x2, y), (x2, ey)], fill=color, width=stroke_width)


def _scale_box(
    box: list[int] | tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    target_w: int,
    target_h: int,
) -> tuple[int, int, int, int]:
    x1 = max(0, min(target_w - 1, round(box[0] * scale_x)))
    y1 = max(0, min(target_h - 1, round(box[1] * scale_y)))
    x2 = max(x1 + 1, min(target_w, round(box[2] * scale_x)))
    y2 = max(y1 + 1, min(target_h, round(box[3] * scale_y)))
    return (x1, y1, x2, y2)


def _resolve_person_boxes(
    item: dict,
    frame_idx: int | None,
) -> tuple[list[int] | None, list[int] | None]:
    frame_boxes = item.get("frame_boxes")
    if isinstance(frame_boxes, dict):
        if frame_idx is None:
            t_ask = item.get("t_ask")
            entry = frame_boxes.get(str(t_ask)) if t_ask is not None else None
            if isinstance(entry, dict):
                return (entry.get("P"), entry.get("Q"))
            boxes_at_ask = item.get("boxes_at_ask", {})
            return (boxes_at_ask.get("P"), boxes_at_ask.get("Q"))
        key = str(frame_idx)
        if key in frame_boxes and isinstance(frame_boxes[key], dict):
            entry = frame_boxes[key]
            return (entry.get("P"), entry.get("Q"))
        causal_keys = [
            int(k)
            for k in frame_boxes.keys()
            if 0 <= frame_idx - int(k) <= 12
        ]
        if causal_keys:
            best_entry = frame_boxes[str(max(causal_keys))]
            if isinstance(best_entry, dict):
                return (best_entry.get("P"), best_entry.get("Q"))
        return (None, None)

    if frame_idx is None or frame_idx == item.get("t_ask"):
        boxes_at_ask = item.get("boxes_at_ask", {})
        return (boxes_at_ask.get("P"), boxes_at_ask.get("Q"))
    return (None, None)


def _snap_dim(value: float, multiple_of: int, max_val: int) -> int:
    if multiple_of <= 1:
        return max(1, min(int(max_val), round(value)))
    mult = int(multiple_of)
    max_mult = max(mult, (int(max_val) // mult) * mult)
    snapped = round(value / mult) * mult
    return max(mult, min(max_mult, snapped))


def crop_object_from_frame(
    frame_rgb: Any,
    bbox: list[int] | tuple[int, int, int, int],
    frame_size: tuple[int, int] | list[int] = (1280, 720),
    pad_ratio: float = 0.15,
    min_size: int = 128,
    max_size: int = 256,
    multiple_of: int = 32,
) -> Any:
    from PIL import Image

    if isinstance(frame_rgb, Image.Image):
        img = frame_rgb
    else:
        img = Image.fromarray(frame_rgb)

    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid frame dimensions: {(src_w, src_h)}")

    ref_w = float(frame_size[0])
    ref_h = float(frame_size[1])
    scale_x = src_w / ref_w if ref_w > 0 else 1.0
    scale_y = src_h / ref_h if ref_h > 0 else 1.0

    bx1 = min(float(bbox[0]), float(bbox[2])) * scale_x
    by1 = min(float(bbox[1]), float(bbox[3])) * scale_y
    bx2 = max(float(bbox[0]), float(bbox[2])) * scale_x
    by2 = max(float(bbox[1]), float(bbox[3])) * scale_y

    box_w = max(1.0, bx2 - bx1)
    box_h = max(1.0, by2 - by1)
    pad_x = max(4.0, box_w * pad_ratio)
    pad_y = max(4.0, box_h * pad_ratio)

    x1 = max(0, min(src_w - 1, math.floor(bx1 - pad_x)))
    y1 = max(0, min(src_h - 1, math.floor(by1 - pad_y)))
    x2 = max(x1 + 1, min(src_w, math.ceil(bx2 + pad_x)))
    y2 = max(y1 + 1, min(src_h, math.ceil(by2 + pad_y)))

    cropped = img.crop((x1, y1, x2, y2))
    crop_w, crop_h = cropped.size
    longest = max(crop_w, crop_h)

    if longest < min_size:
        scale = min_size / float(longest)
    elif longest > max_size:
        scale = max_size / float(longest)
    else:
        scale = 1.0

    new_w = _snap_dim(crop_w * scale, multiple_of, max_size)
    new_h = _snap_dim(crop_h * scale, multiple_of, max_size)

    if (new_w, new_h) != (crop_w, crop_h):
        resample = (
            Image.Resampling.BILINEAR
            if hasattr(Image, "Resampling")
            else 2
        )
        cropped = cropped.resize((new_w, new_h), resample=resample)

    return cropped


def extract_target_object_crop(
    video_path: str | Path,
    item: dict,
    pad_ratio: float = 0.15,
    min_size: int = 128,
    max_size: int = 256,
    multiple_of: int = 32,
) -> Any:
    target_ref = item.get("target_ref")
    if (
        isinstance(target_ref, dict)
        and isinstance(target_ref.get("bbox"), (list, tuple))
        and len(target_ref["bbox"]) == 4
    ):
        ref_frame = int(target_ref.get("frame", item.get("t_ask", 0)))
        bbox = target_ref["bbox"]
    else:
        ref_frame = int(item.get("t_ask", 0))
        boxes_at_ask = item.get("boxes_at_ask")
        bbox = boxes_at_ask.get("obj") if isinstance(boxes_at_ask, dict) else None

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None

    ref_frame = max(0, ref_frame)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    bgr = None
    try:
        seek_ok = False
        if hasattr(cap, "set") and hasattr(cv2, "CAP_PROP_POS_FRAMES"):
            if cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame):
                ok, frame = cap.read()
                if ok and frame is not None:
                    bgr = frame
                    seek_ok = True
        if not seek_ok:
            cap.release()
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {path}")
            last_frame = None
            idx = 0
            while idx <= ref_frame:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                last_frame = frame
                if idx == ref_frame:
                    bgr = frame
                    break
                idx += 1
            if bgr is None:
                bgr = last_frame
    finally:
        cap.release()

    if bgr is None:
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    frame_size = item.get("frame_size") or (1280, 720)
    return crop_object_from_frame(
        rgb,
        bbox=bbox,
        frame_size=frame_size,
        pad_ratio=pad_ratio,
        min_size=min_size,
        max_size=max_size,
        multiple_of=multiple_of,
    )


def draw_overlay_on_frame(
    frame_rgb: Any,
    item: dict,
    frame_idx: int | None = None,
    width: int = 854,
    align_height_to: int | None = None,
) -> Any:
    from PIL import Image, ImageDraw, ImageFont

    if isinstance(frame_rgb, Image.Image):
        img = frame_rgb.copy()
    else:
        img = Image.fromarray(frame_rgb)

    src_w, src_h = img.size
    target_w = int(width)
    target_h = max(1, round(src_h * target_w / src_w)) if src_w > 0 else 480
    if align_height_to is not None and align_height_to > 1:
        align = int(align_height_to)
        target_h = max(align, round(target_h / align) * align)
    if (src_w, src_h) != (target_w, target_h):
        resample = (
            Image.Resampling.BILINEAR
            if hasattr(Image, "Resampling")
            else 2
        )
        img = img.resize((target_w, target_h), resample=resample)

    frame_size = item.get("frame_size") or (1280, 720)
    ref_w = float(frame_size[0])
    ref_h = float(frame_size[1])
    scale_x = target_w / ref_w
    scale_y = target_h / ref_h

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    zones = item.get("zones", {})
    if isinstance(zones, dict):
        for letter in sorted(zones.keys()):
            box = zones[letter]
            scaled = _scale_box(box, scale_x, scale_y, target_w, target_h)
            _draw_dashed_rect(draw, scaled, (255, 255, 0), stroke_width=2)
            label_y = max(0, scaled[1] - 12)
            draw.text((scaled[0] + 2, label_y), str(letter), fill=(255, 255, 0), font=font)

    p_box, q_box = _resolve_person_boxes(item, frame_idx)
    if p_box:
        scaled_p = _scale_box(p_box, scale_x, scale_y, target_w, target_h)
        draw.rectangle(scaled_p, outline=(255, 0, 0), width=3)
    if q_box:
        scaled_q = _scale_box(q_box, scale_x, scale_y, target_w, target_h)
        draw.rectangle(scaled_q, outline=(0, 128, 255), width=3)

    return img


def extract_and_draw_frames(
    video_path: str | Path,
    item: dict,
    frame_indices: list[int],
    width: int = 854,
    align_height_to: int | None = None,
) -> list:
    import cv2

    if not frame_indices:
        return []

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    wanted = set(frame_indices)
    max_idx = max(frame_indices)
    frames_by_idx: dict[int, Any] = {}
    try:
        idx = 0
        while idx <= max_idx:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in wanted:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames_by_idx[idx] = draw_overlay_on_frame(
                    rgb,
                    item,
                    frame_idx=idx,
                    width=width,
                    align_height_to=align_height_to,
                )
            idx += 1
    finally:
        cap.release()

    return [frames_by_idx[idx] for idx in frame_indices if idx in frames_by_idx]
