import argparse
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.config import get_hf_token, load_dataset_config, load_model_config
from src.data.build_items import read_items_jsonl
from src.data.hf_io import VideoLease
from src.data.video_sampler import (
    extract_and_draw_frames,
    extract_target_object_crop,
    sample_frame_indices,
)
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


def _detect_cuda_device_count() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 0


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


def _validate_shard_args(num_shards: int, shard_idx: int) -> None:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError(
            f"shard_idx must be in [0, {num_shards - 1}], got {shard_idx}"
        )


def _needs_leading_newline(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as f_chk:
        f_chk.seek(-1, os.SEEK_END)
        return f_chk.read(1) != b"\n"


def select_shard_videos(
    grouped: dict[str, list[dict]],
    num_shards: int,
    shard_idx: int,
) -> dict[str, list[dict]]:
    _validate_shard_args(num_shards, shard_idx)
    if num_shards == 1:
        return dict(grouped)
    return {
        video_id: vid_items
        for idx, (video_id, vid_items) in enumerate(grouped.items())
        if idx % num_shards == shard_idx
    }


def shard_output_path(
    base_out_path: Path,
    num_shards: int,
    shard_idx: int,
) -> Path:
    base = Path(base_out_path)
    if num_shards <= 1:
        return base
    return base.with_name(
        f"{base.stem}_shard{shard_idx}of{num_shards}{base.suffix}"
    )


def merge_shard_outputs(
    base_out_path: Path,
    shard_paths: list[Path],
    cleanup: bool = True,
) -> int:
    base = Path(base_out_path)
    base_resolved = base.resolve()
    seen = set(load_completed_records(base).keys())
    new_rows: list[dict] = []
    existing_shards: list[Path] = []
    for shard_path in shard_paths:
        sp = Path(shard_path)
        if not sp.is_file() or sp.resolve() == base_resolved:
            continue
        existing_shards.append(sp)
        with sp.open("r", encoding="utf-8") as f_in:
            for line in f_in:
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
                if item_id is None or tier is None:
                    continue
                key = (str(item_id), str(tier))
                if key in seen:
                    continue
                seen.add(key)
                new_rows.append(row)

    if new_rows:
        base.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_newline = _needs_leading_newline(base)
        with base.open("a", encoding="utf-8") as f_out:
            if needs_leading_newline:
                f_out.write("\n")
            for row in new_rows:
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_out.flush()

    if cleanup:
        for sp in existing_shards:
            if sp.is_file() and sp.resolve() != base_resolved:
                sp.unlink()

    return len(new_rows)


def _call_frame_extractor(
    extractor: Callable[..., list],
    video_path: Path,
    item: dict,
    frame_indices: list[int],
    width: int,
) -> list:
    sig = inspect.signature(extractor)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw or "align_height_to" in sig.parameters:
        return extractor(
            video_path,
            item,
            frame_indices,
            width=int(width),
            align_height_to=32,
        )
    return extractor(video_path, item, frame_indices, width=int(width))


def _call_run_item(
    runner: Any,
    frames: list,
    item: dict,
    mode: str,
    completed_tiers: set[str],
    t1_record: dict | None,
    sample_fps: float,
    target_crop: Any = None,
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
    if accepts_var_kw or "target_crop" in sig.parameters:
        kwargs["target_crop"] = target_crop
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
    crop_extractor: Callable[..., Any] | None = None,
) -> Path:
    dataset_cfg = load_dataset_config(args.dataset_config)
    model_cfg = dict(load_model_config(args.model, args.model_config))
    if getattr(args, "device_map", None) is not None:
        model_cfg["device_map"] = str(args.device_map)

    items = read_items_jsonl(args.items)
    allowed_splits = {s.strip() for s in str(args.splits).split(",") if s.strip()}
    if allowed_splits:
        items = [it for it in items if str(it.get("split", "")) in allowed_splits]

    grouped = group_items_by_video(items)
    if args.limit_videos is not None:
        limit = max(0, int(args.limit_videos))
        selected_videos = list(grouped.keys())[:limit]
        grouped = {vid: grouped[vid] for vid in selected_videos}

    num_shards = int(getattr(args, "num_shards", 1))
    shard_idx = int(getattr(args, "shard_idx", 0))
    grouped = select_shard_videos(grouped, num_shards, shard_idx)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_out_path = out_dir / build_output_filename(
        model_key=args.model,
        mode=args.mode,
        fps=float(args.fps),
        max_frames=int(args.max_frames),
        last_only=bool(args.last_only),
    )
    write_path = shard_output_path(base_out_path, num_shards, shard_idx)

    completed = load_completed_records(base_out_path)
    if write_path != base_out_path:
        completed.update(load_completed_records(write_path))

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
        return write_path

    active_runner = runner if runner is not None else Qwen3VLRunner(model_cfg)
    extractor = frame_extractor if frame_extractor is not None else extract_and_draw_frames
    active_crop_extractor = (
        crop_extractor
        if crop_extractor is not None
        else (extract_target_object_crop if frame_extractor is None else None)
    )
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

    needs_leading_newline = _needs_leading_newline(write_path)
    with write_path.open("a", encoding="utf-8") as f_out:
        if needs_leading_newline:
            f_out.write("\n")
            f_out.flush()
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
                            frames = _call_frame_extractor(
                                extractor,
                                video_path,
                                item,
                                frame_indices,
                                width=int(args.width),
                            )
                            if not frames:
                                raise RuntimeError(
                                    f"No frames extracted for item {item_id}"
                                )
                            target_crop = (
                                active_crop_extractor(video_path, item)
                                if active_crop_extractor is not None
                                else None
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
                                target_crop=target_crop,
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
                                    "answers_ok": bool(
                                        res.get("answers_ok", res["parse_ok"])
                                    ),
                                    "has_target_crop": target_crop is not None,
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

    return write_path


def _build_shard_worker_cmd(
    args: argparse.Namespace,
    num_shards: int,
    shard_idx: int,
) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model",
        str(args.model),
        "--mode",
        str(args.mode),
        "--fps",
        str(args.fps),
        "--max_frames",
        str(args.max_frames),
        "--splits",
        str(args.splits),
        "--items",
        str(args.items),
        "--out_dir",
        str(args.out_dir),
        "--dataset_config",
        str(args.dataset_config),
        "--model_config",
        str(args.model_config),
        "--width",
        str(args.width),
    ]
    if bool(args.last_only):
        cmd.append("--last_only")
    if args.local_video_dir is not None:
        cmd.extend(["--local_video_dir", str(args.local_video_dir)])
    if args.tmp_dir is not None:
        cmd.extend(["--tmp_dir", str(args.tmp_dir)])
    if args.limit_videos is not None:
        cmd.extend(["--limit_videos", str(args.limit_videos)])
    if not bool(getattr(args, "continue_on_error", True)):
        cmd.append("--fail_fast")
    explicit_dm = getattr(args, "device_map", None)
    child_dm = str(explicit_dm) if explicit_dm is not None else "cuda:0"
    cmd.extend(
        [
            "--device_map",
            child_dm,
            "--num_shards",
            str(num_shards),
            "--shard_idx",
            str(shard_idx),
        ]
    )
    return cmd


def _resolve_visible_gpu_tokens(n_gpus: int, env_val: str | None) -> list[str]:
    if env_val:
        tokens = [tok.strip() for tok in env_val.split(",") if tok.strip()]
        if len(tokens) >= n_gpus:
            return tokens[:n_gpus]
    return [str(i) for i in range(n_gpus)]


def _terminate_workers(procs: list[tuple[int, Any]]) -> None:
    for _, proc in procs:
        try:
            terminate_fn = getattr(proc, "terminate", None)
            if callable(terminate_fn):
                terminate_fn()
        except Exception:
            pass
    for _, proc in procs:
        wait_fn = getattr(proc, "wait", None)
        kill_fn = getattr(proc, "kill", None)
        if not callable(wait_fn):
            continue
        try:
            try:
                wait_fn(timeout=5)
            except TypeError:
                wait_fn()
        except Exception:
            try:
                if callable(kill_fn):
                    kill_fn()
            except Exception:
                pass
            try:
                wait_fn()
            except Exception:
                pass


def run_multi_gpu_evaluation(
    args: argparse.Namespace,
    gpu_count: int | None = None,
    popen_factory: Callable[..., Any] | None = None,
) -> Path:
    _validate_shard_args(
        int(getattr(args, "num_shards", 1)),
        int(getattr(args, "shard_idx", 0)),
    )
    out_dir = Path(args.out_dir)
    base_out_path = out_dir / build_output_filename(
        model_key=args.model,
        mode=args.mode,
        fps=float(args.fps),
        max_frames=int(args.max_frames),
        last_only=bool(args.last_only),
    )
    n_gpus = _detect_cuda_device_count() if gpu_count is None else int(gpu_count)
    if n_gpus <= 1:
        return run_evaluation(args)

    out_dir.mkdir(parents=True, exist_ok=True)
    spawn = popen_factory if popen_factory is not None else subprocess.Popen
    gpu_tokens = _resolve_visible_gpu_tokens(
        n_gpus,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    procs: list[tuple[int, Any]] = []
    try:
        for shard_idx in range(n_gpus):
            cmd = _build_shard_worker_cmd(args, num_shards=n_gpus, shard_idx=shard_idx)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_tokens[shard_idx]
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            procs.append((shard_idx, spawn(cmd, env=env)))

        return_codes = [(shard_idx, int(proc.wait())) for shard_idx, proc in procs]
    except BaseException:
        _terminate_workers(procs)
        raise

    shard_paths = [
        shard_output_path(base_out_path, n_gpus, shard_idx)
        for shard_idx in range(n_gpus)
    ]
    failed = [(shard_idx, rc) for shard_idx, rc in return_codes if rc != 0]
    all_ok = len(failed) == 0
    merge_shard_outputs(base_out_path, shard_paths, cleanup=all_ok)
    if not all_ok:
        details = ", ".join(
            f"shard {shard_idx} (returncode={rc})" for shard_idx, rc in failed
        )
        raise RuntimeError(f"Multi-GPU worker(s) failed: {details}")
    return base_out_path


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
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument(
        "--device_map",
        default=None,
        choices=["auto", "balanced", "balanced_low_0", "cuda:0"],
    )
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--multi_gpu", action="store_true")
    parser.add_argument(
        "--fail_fast",
        action="store_false",
        dest="continue_on_error",
        default=True,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_shard_args(int(args.num_shards), int(args.shard_idx))
    if args.multi_gpu and args.num_shards == 1:
        run_multi_gpu_evaluation(args)
    else:
        run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
