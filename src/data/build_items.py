import argparse
import json
import math
import pickle
import random
import zlib
from pathlib import Path
from typing import Any

from src.config import get_hf_token, load_dataset_config, resolve_split
from src.data.hf_io import list_video_ids

FIVE_MINDS: tuple[str, ...] = ("m1", "m2", "m12", "m21", "mc")
ZONE_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")


def box_center(bbox: list[int]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def box_distance(b1: list[int], b2: list[int]) -> float:
    c1 = box_center(b1)
    c2 = box_center(b2)
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def _box_iou(b1: list[int], b2: list[int]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def parse_vatic_file(path: str | Path) -> dict[str, dict[int, dict]]:
    tracks: dict[str, dict[int, dict]] = {}
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\r\n")
            if not stripped:
                continue
            parts = stripped.split(",", 10)
            if len(parts) < 11:
                continue
            if parts[6].strip() == "1":
                continue
            track_id = int(parts[0].strip())
            bbox = [
                int(parts[1].strip()),
                int(parts[2].strip()),
                int(parts[3].strip()),
                int(parts[4].strip()),
            ]
            frame = int(parts[5].strip())
            occluded = parts[7].strip() == "1"
            label = parts[9].strip().strip('"').strip("'")
            raw_attrs = parts[10].strip()
            attrs = {
                tok.strip().strip('"').strip("'")
                for tok in raw_attrs.split()
                if tok.strip().strip('"').strip("'")
            }
            tracks.setdefault(label, {})[frame] = {
                "bbox": bbox,
                "occluded": occluded,
                "attrs": attrs,
                "track_id": track_id,
            }
    return tracks


def _decode_mind_value(val: Any) -> int:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        code = int(val)
        return code if code in (0, 1, 2, 3) else 3
    if hasattr(val, "__len__") and len(val) > 0:
        seq = [float(x) for x in val]
        return max(range(len(seq)), key=lambda idx: seq[idx])
    return 3


def derive_five_minds_dynamics(
    obj_frames: dict[int, dict],
    sorted_frames: list[int],
    mind_extract_dir: str | Path | None = None,
    video_id: str | None = None,
    obj_label: str | None = None,
) -> dict[str, dict[int, int]]:
    if mind_extract_dir is not None and video_id is not None and obj_label is not None:
        pkl_path = Path(mind_extract_dir) / video_id / f"{obj_label}.p"
        if pkl_path.is_file():
            with pkl_path.open("rb") as f:
                try:
                    data = pickle.load(f)
                except UnicodeDecodeError:
                    f.seek(0)
                    data = pickle.load(f, encoding="latin1")
            if isinstance(data, dict):
                loaded: dict[str, dict[int, int]] = {}
                for mind in FIVE_MINDS:
                    seq = data.get(mind)
                    if isinstance(seq, dict):
                        loaded[mind] = {
                            fr: _decode_mind_value(seq.get(fr, 3))
                            for fr in sorted_frames
                        }
                    elif seq is not None and hasattr(seq, "__len__"):
                        loaded[mind] = {
                            fr: (_decode_mind_value(seq[fr]) if 0 <= fr < len(seq) else 3)
                            for fr in sorted_frames
                        }
                    else:
                        loaded[mind] = {fr: 3 for fr in sorted_frames}
                return loaded

    dynamics: dict[str, dict[int, int]] = {m: {} for m in FIVE_MINDS}
    for mind in FIVE_MINDS:
        prev_in = False
        last_updated_bbox: list[int] | None = None
        in_attr = f"in_{mind}"
        false_attr = f"{mind}_false"
        for frame in sorted_frames:
            if frame not in obj_frames:
                dynamics[mind][frame] = 1 if prev_in else 3
                prev_in = False
                continue
            entry = obj_frames[frame]
            attrs = entry["attrs"]
            bbox = entry["bbox"]
            cur_in = in_attr in attrs
            is_false = false_attr in attrs
            if not prev_in and cur_in:
                dynamics[mind][frame] = 0
                prev_in = True
                last_updated_bbox = bbox
            elif prev_in and not cur_in:
                dynamics[mind][frame] = 1
                prev_in = False
            elif (
                prev_in
                and cur_in
                and not is_false
                and last_updated_bbox is not None
                and box_distance(bbox, last_updated_bbox) >= 60.0
            ):
                dynamics[mind][frame] = 2
                last_updated_bbox = bbox
            else:
                dynamics[mind][frame] = 3
                if prev_in and cur_in and not is_false and last_updated_bbox is None:
                    last_updated_bbox = bbox
    return dynamics


def _find_stable_segments(
    obj_frames: dict[int, dict],
    sorted_frames: list[int],
    radius: float = 35.0,
    min_len: int = 12,
) -> list[tuple[int, int, list[int], list[int]]]:
    segments: list[tuple[int, int, list[int], list[int]]] = []
    n = len(sorted_frames)
    i = 0
    while i < n:
        anchor = obj_frames[sorted_frames[i]]["bbox"]
        j = i + 1
        while j < n and box_distance(anchor, obj_frames[sorted_frames[j]]["bbox"]) <= radius:
            j += 1
        if j - i >= min_len:
            seg_frames = sorted_frames[i:j]
            rep_bbox = obj_frames[seg_frames[len(seg_frames) // 2]]["bbox"]
            segments.append((seg_frames[0], seg_frames[-1], seg_frames, rep_bbox))
            i = j
        else:
            i += 1
    return segments


def _nearest_bbox(
    person_frames: dict[int, dict],
    target_frame: int,
    max_gap: int = 12,
) -> list[int] | None:
    if target_frame in person_frames:
        return list(person_frames[target_frame]["bbox"])
    candidates = [
        f
        for f in person_frames.keys()
        if target_frame - max_gap <= f <= target_frame
    ]
    if not candidates:
        return None
    return list(person_frames[max(candidates)]["bbox"])


def _mean_distance_around_move(
    obj_frames: dict[int, dict],
    person_frames: dict[int, dict],
    t_move: int,
) -> float:
    dists: list[float] = []
    for f in range(max(0, t_move - 12), t_move + 13):
        if f in obj_frames and f in person_frames:
            dists.append(box_distance(person_frames[f]["bbox"], obj_frames[f]["bbox"]))
    if dists:
        return sum(dists) / len(dists)
    if t_move in obj_frames:
        p_box = _nearest_bbox(person_frames, t_move)
        if p_box is not None:
            return box_distance(p_box, obj_frames[t_move]["bbox"])
    return float("inf")


def _determine_mover(
    obj_frames: dict[int, dict],
    p_frames: dict[int, dict],
    q_frames: dict[int, dict],
    t_move: int,
    is_move: bool,
) -> str:
    if not is_move:
        return "NONE"
    p_dist = _mean_distance_around_move(obj_frames, p_frames, t_move)
    q_dist = _mean_distance_around_move(obj_frames, q_frames, t_move)
    return "RED" if p_dist <= q_dist else "BLUE"


def _agent_belief_state(
    agent: str,
    obj_frames: dict[int, dict],
    sorted_frames: list[int],
    t_ask: int,
    is_move: bool,
) -> tuple[bool, bool]:
    mind = "m1" if agent == "P1" else "m2"
    in_attr = f"in_{mind}"
    false_attr = f"{mind}_false"
    attrs_ask = obj_frames[t_ask]["attrs"]
    ever_seen = any(
        f <= t_ask and f in obj_frames and in_attr in obj_frames[f]["attrs"]
        for f in sorted_frames
    )
    in_at_ask = in_attr in attrs_ask
    explicit_fb = false_attr in attrs_ask
    if not is_move:
        return (explicit_fb, ever_seen)
    lost_without_update = ever_seen and (not in_at_ask)
    return (explicit_fb or lost_without_update, ever_seen)


def _resolve_agent_zone(
    is_fb: bool,
    ever_seen: bool,
    cur_zone: str,
    old_zone: str | None,
) -> str:
    if is_fb:
        return old_zone if old_zone is not None else "NEVER_SEEN"
    if not ever_seen:
        return "NEVER_SEEN"
    return cur_zone


def _fallback_distractor_box(
    cur_box: list[int],
    frame_width: int,
    frame_height: int,
) -> list[int]:
    w = max(20, min(160, cur_box[2] - cur_box[0]))
    h = max(20, min(160, cur_box[3] - cur_box[1]))
    cx, cy = box_center(cur_box)
    nx = 60 if cx >= frame_width / 2.0 else max(0, frame_width - w - 60)
    ny = 60 if cy >= frame_height / 2.0 else max(0, frame_height - h - 60)
    return [int(nx), int(ny), int(min(frame_width, nx + w)), int(min(frame_height, ny + h))]


def _build_zones(
    tracks: dict[str, dict[int, dict]],
    obj_label: str,
    t_ask: int,
    cur_box: list[int],
    old_box: list[int] | None,
    pair_id: str,
    seed: int,
    frame_width: int,
    frame_height: int,
) -> tuple[dict[str, list[int]], dict[str, str | None]]:
    candidates: list[tuple[str, list[int]]] = [("cur", list(cur_box))]
    if (
        old_box is not None
        and box_distance(cur_box, old_box) >= 80.0
        and _box_iou(cur_box, old_box) <= 0.2
    ):
        candidates.append(("old", list(old_box)))

    other_objs = sorted(
        lbl for lbl in tracks.keys() if lbl.startswith("O") and lbl != obj_label
    )
    for other_lbl in other_objs:
        if len(candidates) >= 4:
            break
        if t_ask not in tracks[other_lbl]:
            continue
        cand_box = list(tracks[other_lbl][t_ask]["bbox"])
        if all(
            box_distance(cand_box, existing) >= 80.0 and _box_iou(cand_box, existing) <= 0.2
            for _, existing in candidates
        ):
            candidates.append((other_lbl, cand_box))

    if len(candidates) < 2:
        candidates.append(("alt", _fallback_distractor_box(cur_box, frame_width, frame_height)))

    pair_hash = zlib.crc32(pair_id.encode("utf-8"))
    rng = random.Random(seed + pair_hash)
    rng.shuffle(candidates)

    zones: dict[str, list[int]] = {}
    cur_letter: str | None = None
    old_letter: str | None = None
    for idx, (tag, box) in enumerate(candidates):
        letter = ZONE_LETTERS[idx]
        zones[letter] = box
        if tag == "cur":
            cur_letter = letter
        elif tag == "old":
            old_letter = letter

    return zones, {"cur": cur_letter, "old": old_letter}


def _select_t_ask_for_move(
    obj_frames: dict[int, dict],
    seg_cur_frames: list[int],
    t_move: int,
    p1_frames: dict[int, dict],
    p2_frames: dict[int, dict],
) -> tuple[int, bool]:
    valid_frames = [f for f in seg_cur_frames if f > t_move]
    if not valid_frames:
        valid_frames = list(seg_cur_frames)
    fb_frames = [
        f
        for f in valid_frames
        if "m1_false" in obj_frames[f]["attrs"] or "m2_false" in obj_frames[f]["attrs"]
    ]
    if fb_frames:
        both_present = [f for f in fb_frames if f in p1_frames and f in p2_frames]
        pool = both_present if both_present else fb_frames
        return (pool[len(pool) // 2], True)
    both_present = [f for f in valid_frames if f in p1_frames and f in p2_frames]
    pool = both_present if both_present else valid_frames
    offset = min(12, max(0, len(pool) // 2))
    return (pool[offset], False)


def _orient_five_minds(
    dynamics: dict[str, dict[int, int]],
    sorted_frames: list[int],
    t_move: int,
    t_ask: int,
    person_p: str,
) -> dict[str, int]:
    win_start = max(0, t_move - 12)
    win_frames = [f for f in sorted_frames if win_start <= f <= t_ask]
    raw: dict[str, int] = {}
    for mind in FIVE_MINDS:
        code = 3
        mind_map = dynamics[mind]
        for f in reversed(win_frames):
            val = int(mind_map.get(f, 3))
            if val != 3:
                code = val
                break
        raw[mind] = code
    if person_p == "P1":
        return raw
    return {
        "m1": raw["m2"],
        "m2": raw["m1"],
        "m12": raw["m21"],
        "m21": raw["m12"],
        "mc": raw["mc"],
    }


def _build_frame_boxes(
    p_frames: dict[int, dict],
    q_frames: dict[int, dict],
    t_move: int,
    t_ask: int,
) -> dict[str, dict[str, list[int] | None]]:
    sample_frames = sorted(
        set(range(0, t_ask + 1, 12))
        | {f for f in (t_move, t_ask) if 0 <= f <= t_ask}
    )
    return {
        str(f): {
            "P": list(p_frames[f]["bbox"]) if f in p_frames else None,
            "Q": list(q_frames[f]["bbox"]) if f in q_frames else None,
        }
        for f in sample_frames
    }


def _select_target_ref(
    obj_frames: dict[int, dict],
    sorted_frames: list[int],
    t_move: int,
    t_ask: int,
    is_move: bool,
) -> dict[str, Any]:
    chosen: int | None = None
    if is_move:
        pre_move = [f for f in sorted_frames if f < t_move and f in obj_frames]
        pre_move_vis = [f for f in pre_move if not obj_frames[f].get("occluded", False)]
        if pre_move_vis:
            chosen = pre_move_vis[len(pre_move_vis) // 2]
        elif pre_move:
            chosen = pre_move[len(pre_move) // 2]

    if chosen is None:
        up_to_ask = [f for f in sorted_frames if f <= t_ask and f in obj_frames]
        up_to_ask_vis = [f for f in up_to_ask if not obj_frames[f].get("occluded", False)]
        if up_to_ask_vis:
            chosen = up_to_ask_vis[0] if is_move else up_to_ask_vis[len(up_to_ask_vis) // 2]
        elif up_to_ask:
            chosen = up_to_ask[0]
        else:
            fallback_frames = sorted(f for f in obj_frames.keys() if f <= t_ask)
            chosen = fallback_frames[0] if fallback_frames else t_ask

    return {
        "frame": int(chosen),
        "bbox": [int(v) for v in obj_frames[chosen]["bbox"]],
    }


def _make_pair_items(
    video_id: str,
    split: str,
    obj_label: str,
    t_move: int,
    t_ask: int,
    old_box: list[int] | None,
    is_move: bool,
    tracks: dict[str, dict[int, dict]],
    sorted_frames: list[int],
    dynamics: dict[str, dict[int, int]],
    seed: int,
    frame_width: int,
    frame_height: int,
) -> list[dict]:
    obj_frames = tracks[obj_label]
    cur_box = list(obj_frames[t_ask]["bbox"])
    pair_id = f"{video_id}_{obj_label}_t{t_ask}"

    zones, zone_roles = _build_zones(
        tracks=tracks,
        obj_label=obj_label,
        t_ask=t_ask,
        cur_box=cur_box,
        old_box=old_box,
        pair_id=pair_id,
        seed=seed,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    cur_zone = str(zone_roles["cur"])
    old_zone = zone_roles["old"]
    target_ref = _select_target_ref(
        obj_frames=obj_frames,
        sorted_frames=sorted_frames,
        t_move=t_move,
        t_ask=t_ask,
        is_move=is_move,
    )

    items: list[dict] = []
    for person_p, person_q in (("P1", "P2"), ("P2", "P1")):
        p_frames = tracks[person_p]
        q_frames = tracks[person_q]
        p_fb, p_seen = _agent_belief_state(person_p, obj_frames, sorted_frames, t_ask, is_move)
        q_fb, q_seen = _agent_belief_state(person_q, obj_frames, sorted_frames, t_ask, is_move)

        b1_zone = _resolve_agent_zone(p_fb, p_seen, cur_zone, old_zone)
        b2_zone = _resolve_agent_zone(q_fb, q_seen, cur_zone, old_zone)
        cond = "TB" if b1_zone == cur_zone else "FB"

        p3_mover = _determine_mover(obj_frames, p_frames, q_frames, t_move, is_move)
        p4_saw = "YES" if cond == "TB" else "NO"
        reality_match = "YES" if b1_zone == cur_zone else "NO"

        items.append(
            {
                "item_id": f"{pair_id}_{person_p}",
                "video_id": video_id,
                "split": split,
                "t_move": int(t_move),
                "t_ask": int(t_ask),
                "obj": obj_label,
                "person_P": person_p,
                "person_Q": person_q,
                "cond": cond,
                "pair_id": pair_id,
                "frame_size": [frame_width, frame_height],
                "zones": zones,
                "zone_roles": zone_roles,
                "target_ref": {
                    "frame": target_ref["frame"],
                    "bbox": list(target_ref["bbox"]),
                },
                "boxes_at_ask": {
                    "P": _nearest_bbox(p_frames, t_ask),
                    "Q": _nearest_bbox(q_frames, t_ask),
                    "obj": cur_box,
                },
                "frame_boxes": _build_frame_boxes(p_frames, q_frames, t_move, t_ask),
                "gt_perception": {
                    "P1_cur": cur_zone,
                    "P2_old": old_zone if (is_move and old_zone is not None) else "NEVER_MOVED",
                    "P3_mover": p3_mover,
                    "P4_saw": p4_saw,
                },
                "gt_belief": {
                    "B1_P_zone": b1_zone,
                    "B2_Q_zone": b2_zone,
                    "B3_reality_match": reality_match,
                    "B4_search_zone": b1_zone,
                },
                "gt_five_minds": _orient_five_minds(
                    dynamics, sorted_frames, t_move, t_ask, person_p
                ),
            }
        )
    return items


def build_items_from_vatic_dir(
    vatic_dir: str | Path,
    dataset_cfg: dict,
    available_videos: set[str] | None = None,
    mind_extract_dir: str | Path | None = None,
    max_items_per_clip: int = 8,
) -> list[dict]:
    vatic_path = Path(vatic_dir)
    seed = int(dataset_cfg.get("seed", 42))
    frame_width = int(dataset_cfg.get("frame_width", 1280))
    frame_height = int(dataset_cfg.get("frame_height", 720))

    all_items: list[dict] = []
    for txt_path in sorted(vatic_path.glob("*.txt")):
        video_id = txt_path.stem
        if available_videos is not None and video_id not in available_videos:
            continue
        tracks = parse_vatic_file(txt_path)
        if "P1" not in tracks or "P2" not in tracks:
            continue
        split = resolve_split(video_id, dataset_cfg)
        obj_labels = sorted(lbl for lbl in tracks.keys() if lbl.startswith("O"))
        if not obj_labels:
            continue

        obj_sorted_frames: dict[str, list[int]] = {}
        obj_dynamics: dict[str, dict[str, dict[int, int]]] = {}
        obj_segments: dict[str, list[tuple[int, int, list[int], list[int]]]] = {}
        move_candidates: list[tuple[int, int, str, int, int, list[int]]] = []

        for obj_label in obj_labels:
            obj_frames = tracks[obj_label]
            s_frames = sorted(obj_frames.keys())
            if not s_frames:
                continue
            obj_sorted_frames[obj_label] = s_frames
            obj_dynamics[obj_label] = derive_five_minds_dynamics(
                obj_frames,
                s_frames,
                mind_extract_dir=mind_extract_dir,
                video_id=video_id,
                obj_label=obj_label,
            )
            segs = _find_stable_segments(obj_frames, s_frames)
            obj_segments[obj_label] = segs
            for seg_prev, seg_cur in zip(segs, segs[1:]):
                old_box = seg_prev[3]
                t_move = seg_prev[1] + 1
                if t_move > seg_cur[0]:
                    t_move = seg_cur[0]
                t_ask, has_fb = _select_t_ask_for_move(
                    obj_frames,
                    seg_cur[2],
                    t_move,
                    tracks["P1"],
                    tracks["P2"],
                )
                exact_cur_box = obj_frames[t_ask]["bbox"]
                if (
                    box_distance(old_box, exact_cur_box) < 80.0
                    or _box_iou(old_box, exact_cur_box) > 0.2
                ):
                    continue
                attrs_ask = obj_frames[t_ask]["attrs"]
                has_m1 = "in_m1" in attrs_ask
                has_m2 = "in_m2" in attrs_ask
                if has_fb:
                    priority = 0
                elif has_m1 and has_m2:
                    priority = 1
                elif has_m1 or has_m2:
                    priority = 2
                else:
                    priority = 3
                move_candidates.append(
                    (priority, t_ask, obj_label, t_move, t_ask, old_box)
                )

        move_candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        clip_items: list[dict] = []

        for _, _, obj_label, t_move, t_ask, old_box in move_candidates:
            if len(clip_items) + 2 > max_items_per_clip and len(clip_items) > 0:
                break
            pair = _make_pair_items(
                video_id=video_id,
                split=split,
                obj_label=obj_label,
                t_move=t_move,
                t_ask=t_ask,
                old_box=old_box,
                is_move=True,
                tracks=tracks,
                sorted_frames=obj_sorted_frames[obj_label],
                dynamics=obj_dynamics[obj_label],
                seed=seed,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            clip_items.extend(pair[: max(0, max_items_per_clip - len(clip_items))])
            if len(clip_items) >= max_items_per_clip:
                break

        if not clip_items and max_items_per_clip > 0:
            for obj_label in obj_labels:
                s_frames = obj_sorted_frames.get(obj_label, [])
                if not s_frames:
                    continue
                obj_frames = tracks[obj_label]
                segs = obj_segments.get(obj_label, [])
                if segs:
                    seg_frames = segs[0][2]
                    t_move = seg_frames[0]
                    both_seen = [
                        f
                        for f in seg_frames
                        if "in_m1" in obj_frames[f]["attrs"]
                        and "in_m2" in obj_frames[f]["attrs"]
                    ]
                    if both_seen:
                        t_ask = both_seen[len(both_seen) // 2]
                    else:
                        t_ask = seg_frames[min(len(seg_frames) - 1, max(1, len(seg_frames) // 2))]
                else:
                    t_move = s_frames[0]
                    t_ask = s_frames[-1]
                pair = _make_pair_items(
                    video_id=video_id,
                    split=split,
                    obj_label=obj_label,
                    t_move=t_move,
                    t_ask=t_ask,
                    old_box=None,
                    is_move=False,
                    tracks=tracks,
                    sorted_frames=s_frames,
                    dynamics=obj_dynamics[obj_label],
                    seed=seed,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
                clip_items.extend(pair[:max_items_per_clip])
                break

        all_items.extend(clip_items)

    return all_items


def write_items_jsonl(items: list[dict], out_path: str | Path) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def read_items_jsonl(path: str | Path) -> list[dict]:
    items: list[dict] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vatic_dir", required=True)
    parser.add_argument("--config", default="configs/datasets.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--check_repo_videos", action="store_true")
    parser.add_argument("--mind_extract_dir", default=None)
    parser.add_argument("--max_items_per_clip", type=int, default=8)
    args = parser.parse_args(argv)

    cfg = load_dataset_config(args.config)
    available_videos: set[str] | None = None
    if args.check_repo_videos:
        available_videos = list_video_ids(
            repo_video=cfg["repo_video"],
            token=get_hf_token(),
        )
    items = build_items_from_vatic_dir(
        vatic_dir=args.vatic_dir,
        dataset_cfg=cfg,
        available_videos=available_videos,
        mind_extract_dir=args.mind_extract_dir,
        max_items_per_clip=args.max_items_per_clip,
    )
    write_items_jsonl(items, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
