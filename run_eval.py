import argparse
import inspect
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.config import get_hf_token, load_dataset_config, load_model_config
from src.data.build_items import read_items_jsonl
from src.data.hf_io import VideoLease
from src.data.video_sampler import extract_and_draw_frames, sample_frame_indices
from src.models.qwen_vl_runner import Qwen3VLRunner


def _format_fps(fps: float) -> str:
    val = float(fps)
    if val.is_integer():
        return str(int(val))
    return f"{val:g}"


def _clear_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def build_output_filename(
    model_key: str,
    mode: str,
    fps: float,
    max_frames: int,
    last_only: bool,
) -> str:
    fps_str = _format_fps(fps)
    suffix = "last" if last_only else "full"
    return f"preds_{model_key}_{mode}_fps{fps_str}_max{int(max_frames)}_{suffix}.jsonl"


def load_completed_records(jsonl_path: str | Path) -> dict[tuple[str, str], dict]:
    path = Path(jsonl_path)
    if not path.is_file():
        return {}
    completed: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            item_id = row.get("item_id")
            tier = row.get("tier")
            if item_id is not None and tier is not None:
                completed[(str(item_id), str(tier))] = row
    return completed


def group_items_by_video(items: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for item in items:
        video_id = str(item["video_id"])
        grouped.setdefault(video_id, []).append(item)
    return grouped


def _call_run_item(
    runner: Any,
    frames: list,
    item: dict,
    mode: str,
    completed_tiers: set[str],
    t1_record: dict | None,
    sample_fps: float,
) -> list[dict]:
    kwargs: dict[str, Any] = {
        "frames": frames,
        "item": item,
        "mode": mode,
        "completed_tiers": completed_tiers,
    }
    sig = inspect.signature(runner.run_item)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw or "sample_fps" in sig.parameters:
        kwargs["sample_fps"] = sample_fps
    if isinstance(t1_record, dict):
        extras = {
            "tier1_parsed_override": t1_record.get("parsed"),
            "tier1_raw_override": t1_record.get("raw_text"),
            "tier1_prompt_override": t1_record.get("prompt"),
        }
        for key, val in extras.items():
            if accepts_var_kw or key in sig.parameters:
                kwargs[key] = val
    return runner.run_item(**kwargs)


def run_evaluation(
    args: argparse.Namespace,
    runner: Any | None = None,
    frame_extractor: Callable[..., list] | None = None,
    lease_factory: Callable[[str], Any] | None = None,
) -> Path:
    dataset_cfg = load_dataset_config(args.dataset_config)
    model_cfg = load_model_config(args.model, args.model_config)

    items = read_items_jsonl(args.items)
    allowed_splits = {s.strip() for s in str(args.splits).split(",") if s.strip()}
    if allowed_splits:
        items = [it for it in items if str(it.get("split", "")) in allowed_splits]

    grouped = group_items_by_video(items)
    if args.limit_videos is not None:
        limit = max(0, int(args.limit_videos))
        selected_videos = list(grouped.keys())[:limit]
        grouped = {vid: grouped[vid] for vid in selected_videos}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / build_output_filename(
        model_key=args.model,
        mode=args.mode,
        fps=float(args.fps),
        max_frames=int(args.max_frames),
        last_only=bool(args.last_only),
    )

    completed = load_completed_records(out_path)
    pending_by_video: dict[str, list[dict]] = {}
    for video_id, vid_items in grouped.items():
        pending = [
            it
            for it in vid_items
            if not (
                (str(it["item_id"]), "tier1") in completed
                and (str(it["item_id"]), "tier2") in completed
            )
        ]
        if pending:
            pending_by_video[video_id] = pending

    if not pending_by_video:
        return out_path

    active_runner = runner if runner is not None else Qwen3VLRunner(model_cfg)
    extractor = frame_extractor if frame_extractor is not None else extract_and_draw_frames
    source_fps = float(dataset_cfg.get("source_fps", 24.0))
    target_fps = float(args.fps)
    tmp_dir = (
        args.tmp_dir
        if args.tmp_dir is not None
        else dataset_cfg.get("tmp_video_dir", "/tmp/tbd_videos")
    )
    hf_token = get_hf_token() if lease_factory is None else None
    continue_on_error = bool(getattr(args, "continue_on_error", True))

    def _default_lease(vid: str) -> VideoLease:
        return VideoLease(
            video_id=vid,
            repo_video=dataset_cfg["repo_video"],
            video_path_template=dataset_cfg["video_path_template"],
            tmp_dir=tmp_dir,
            token=hf_token,
            local_video_dir=args.local_video_dir,
        )

    with out_path.open("a", encoding="utf-8") as f_out:
        for video_id, pending_items in pending_by_video.items():
            try:
                lease = (
                    lease_factory(video_id)
                    if lease_factory is not None
                    else _default_lease(video_id)
                )
                with lease as video_path:
                    for item in pending_items:
                        item_id = str(item["item_id"])
                        done_tiers = {
                            tier
                            for tier in ("tier1", "tier2")
                            if (item_id, tier) in completed
                        }
                        if len(done_tiers) == 2:
                            continue
                        try:
                            frame_indices = sample_frame_indices(
                                t_ask=int(item["t_ask"]),
                                source_fps=source_fps,
                                target_fps=target_fps,
                                max_frames=int(args.max_frames),
                                last_only=bool(args.last_only),
                            )
                            frames = extractor(
                                video_path,
                                item,
                                frame_indices,
                                width=int(args.width),
                            )
                            if not frames:
                                raise RuntimeError(
                                    f"No frames extracted for item {item_id}"
                                )
                            t1_record = completed.get((item_id, "tier1"))
                            tier_results = _call_run_item(
                                runner=active_runner,
                                frames=frames,
                                item=item,
                                mode=args.mode,
                                completed_tiers=done_tiers,
                                t1_record=t1_record,
                                sample_fps=target_fps,
                            )
                            for res in tier_results:
                                tier_name = str(res["tier"])
                                if (item_id, tier_name) in completed:
                                    continue
                                row = {
                                    "item_id": item_id,
                                    "video_id": video_id,
                                    "split": str(item.get("split", "")),
                                    "tier": tier_name,
                                    "mode": args.mode,
                                    "model": args.model,
                                    "fps": target_fps,
                                    "max_frames": int(args.max_frames),
                                    "last_only": bool(args.last_only),
                                    "frame_indices": frame_indices,
                                    "prompt": res["prompt"],
                                    "raw_text": res["raw_text"],
                                    "parsed": res["parsed"],
                                    "parse_ok": bool(res["parse_ok"]),
                                    "parse_errors": res["parse_errors"],
                                }
                                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                                f_out.flush()
                                completed[(item_id, tier_name)] = row
                        except Exception as item_exc:
                            _clear_cuda_cache()
                            if not continue_on_error:
                                raise
                            print(
                                f"[WARN] Skipping item {item_id} in video {video_id}: {item_exc}",
                                file=sys.stderr,
                            )
            except Exception as exc:
                _clear_cuda_cache()
                if not continue_on_error:
                    raise
                print(f"[WARN] Skipping video {video_id}: {exc}", file=sys.stderr)

    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["2b", "4b", "8b"])
    parser.add_argument("--mode", required=True, choices=["chained", "direct"])
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max_frames", type=int, default=32)
    parser.add_argument("--last_only", action="store_true")
    parser.add_argument("--splits", default="test,train")
    parser.add_argument("--items", default="data/items.jsonl")
    parser.add_argument("--out_dir", default="outputs")
    parser.add_argument("--dataset_config", default="configs/datasets.json")
    parser.add_argument("--model_config", default="configs/models.json")
    parser.add_argument("--local_video_dir", default=None)
    parser.add_argument("--tmp_dir", default=None)
    parser.add_argument("--limit_videos", type=int, default=None)
    parser.add_argument("--width", type=int, default=854)
    parser.add_argument(
        "--fail_fast",
        action="store_false",
        dest="continue_on_error",
        default=True,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
