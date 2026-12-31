# TBD VLM Benchmark Fixes: Target Object Grounding, Schema Prompts & Multi-GPU Execution Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task with cross-review subagents after each task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the zero-shot benchmark's three critical defects—missing visual target object grounding (`O4`), 0.0% strict parse rate due to flat JSON outputs without reasons, and single-GPU OOM / unused second T4 GPU—while preserving all existing functionality and strict code hygiene.

**Architecture:** Four decoupled tasks: (1) add zero-leakage `target_ref` metadata and tight padded object cropping aligned to multiples of 32; (2) add 1-shot nested JSON examples, target crop instructions, `answers_ok` tracking, and split answer/schema metrics; (3) extend `Qwen3VLRunner` with image+video multimodal input, `inference_mode`, multi-GPU `device_map`/`max_memory` support, and higher token budgets; (4) wire object crops, `--width 640` 32-aligned frames, and multi-GPU data-parallel sharding + auto-merge into `run_eval.py`, `notebooks/kaggle_runner.ipynb`, and `README.md`.

**Tech Stack:** Python 3.12, unittest, Pillow, OpenCV (`cv2`), PyTorch, HuggingFace Transformers (`Qwen3VLForConditionalGeneration`), `qwen_vl_utils`.

## Global Constraints

- **ZERO comments (`# ...`) and ZERO docstrings (`"""..."""`)** in every `.py` file under the repository (`tests/test_no_comments.py` must pass).
- **Zero Ground-Truth Leakage:** Prompts and reference object crops must never contain `SENTINEL_GT_` or expose final `t_ask` zone boxes/labels when the object moved.
- **Backward Compatibility:** Existing `items.jsonl` lacking `target_ref` must fall back safely to `(t_ask, boxes_at_ask["obj"])`; existing `preds_*.jsonl` lacking `answers_ok` must still score cleanly in `score.py`.
- **Kaggle T4 (`sm_75`) Compatibility:** Never use `flash_attention_2` (must stay `sdpa`); keep `float16`; ensure cropped reference images and aligned video frames have dimensions divisible by `32` (`patch_size=16 * merge_size=2`) for `do_resize=False`.
- **Test Gate:** `python3 -m unittest discover -s tests -v` must pass with 0 failures after every task.

## Review Focus

- `target_ref` selection when all frames before `t_move` are occluded or missing, or when `is_move=False` (control clip).
- `crop_object_from_frame` on tiny bboxes (e.g., 10x10) or edge-clamped bboxes near `(0, 0)` or `(W, H)` must still return valid multiple-of-32 PIL images without zero dimensions.
- `Qwen3VLRunner` when `target_crop` is provided vs `None`, especially `process_vision_info` returning `(image_inputs, video_inputs, video_kwargs)` and multi-GPU `hf_device_map` input device resolution.
- `parser.py` distinguishing `answers_ok=True, parse_ok=False` (flat JSON valid answers, missing reason) vs `answers_ok=False` (missing/invalid answer).
- `run_eval.py` multi-GPU sharding resume and shard merge deduplication without losing already-completed records or corrupting canonical JSONL on worker failure.

---

### Task 1: Zero-Leakage Target Object Grounding (`build_items.py` & `video_sampler.py`)

**Files:**
- Modify: `src/data/build_items.py`
- Modify: `src/data/video_sampler.py`
- Test: `tests/test_build_items_and_sampler.py`

**Interfaces:**
- Produces in `src/data/build_items.py`:
  - `_select_target_ref(obj_frames: dict[int, dict], sorted_frames: list[int], t_move: int, t_ask: int, is_move: bool) -> dict[str, Any]` returning `{"frame": int, "bbox": list[int]}`
  - Every item dict emitted by `_make_pair_items` includes `"target_ref": {"frame": int, "bbox": [x1, y1, x2, y2]}`
- Produces in `src/data/video_sampler.py`:
  - `crop_object_from_frame(frame_rgb: Any, bbox: list[int] | tuple[int, int, int, int], frame_size: tuple[int, int] | list[int] = (1280, 720), pad_ratio: float = 0.15, min_size: int = 128, max_size: int = 256, multiple_of: int = 32) -> Any`
  - `extract_target_object_crop(video_path: str | Path, item: dict, pad_ratio: float = 0.15, min_size: int = 128, max_size: int = 256, multiple_of: int = 32) -> Any`
  - `draw_overlay_on_frame(..., align_height_to: int | None = None)` and `extract_and_draw_frames(..., align_height_to: int | None = None)`

- [ ] **Step 1:** Add failing unit tests in `tests/test_build_items_and_sampler.py` covering `target_ref` selection (move clip picks pre-move non-occluded frame, control clip picks visible frame `<= t_ask`, occluded fallback), `crop_object_from_frame` (padding, edge clamping, tiny box upscaling, multiple-of-32 dims), `extract_target_object_crop` (with `target_ref` and legacy fallback to `boxes_at_ask["obj"]`), and `align_height_to=32`.
- [ ] **Step 2:** Run `python3 -m unittest tests.test_build_items_and_sampler -v` to confirm failure.
- [ ] **Step 3:** Implement `_select_target_ref` and add `"target_ref"` in `src/data/build_items.py`; implement `crop_object_from_frame`, `extract_target_object_crop`, and optional `align_height_to` in `src/data/video_sampler.py` with zero comments/docstrings.
- [ ] **Step 4:** Run `python3 -m unittest discover -s tests -v` and verify all tests including `test_no_comments.py` and real 88-clip VATIC test pass.

---

### Task 2: 1-Shot Schema Prompts, `answers_ok` Parser & Split Metrics (`prompts/` & `eval/`)

**Files:**
- Modify: `src/prompts/tier1_perception.py`
- Modify: `src/prompts/tier2_five_minds.py`
- Modify: `src/prompts/parser.py`
- Modify: `src/eval/metrics_tbd.py`
- Modify: `src/eval/audit.py`
- Test: `tests/test_prompts_and_parser.py`
- Test: `tests/test_metrics_and_score.py`

**Interfaces:**
- Produces in `src/prompts/tier1_perception.py`:
  - `build_tier1_prompt(item: dict, has_target_crop: bool = False) -> str`
- Produces in `src/prompts/tier2_five_minds.py`:
  - `build_tier2_prompt(item: dict, mode: str = "chained", tier1_parsed: dict | None = None, has_target_crop: bool = False) -> str`
- Produces in `src/prompts/parser.py`:
  - `parse_structured_response(...)` returns `{"parsed": dict, "parse_ok": bool, "answers_ok": bool, "errors": list[str]}`
- Produces in `src/eval/metrics_tbd.py`:
  - `evaluate_split` returns additional keys `"answer_parse_rate_tier1"` and `"answer_parse_rate_tier2"` alongside `"parse_rate_tier1"` and `"parse_rate_tier2"`
- Produces in `src/eval/audit.py`:
  - `render_summary_markdown` displays `Ans T1`, `Ans T2`, `Parse T1`, `Parse T2` columns

- [ ] **Step 1:** Add failing tests in `tests/test_prompts_and_parser.py` (1-shot nested JSON example present in Tier 1 & Tier 2 without GT leakage, `has_target_crop=True` mentions reference image, flat JSON yields `answers_ok=True` and `parse_ok=False`, invalid/missing answer yields `answers_ok=False`, empty reason omitted cleanly in `_format_tier1_observations`) and `tests/test_metrics_and_score.py` (`answer_parse_rate_tier1`/`tier2` for flat-JSON rows and legacy rows without `answers_ok`, plus markdown columns).
- [ ] **Step 2:** Run targeted unit tests to verify failure.
- [ ] **Step 3:** Update `tier1_perception.py`, `tier2_five_minds.py`, `parser.py`, `metrics_tbd.py`, and `audit.py` with zero comments/docstrings.
- [ ] **Step 4:** Run `python3 -m unittest discover -s tests -v` and verify all tests pass.

---

### Task 3: Multimodal Target Crop & Multi-GPU Memory Hygiene in `Qwen3VLRunner` (`configs/models.json` & `src/models/qwen_vl_runner.py`)

**Files:**
- Modify: `configs/models.json`
- Modify: `src/models/qwen_vl_runner.py`
- Test: `tests/test_runner_and_eval_cli.py`
- Test: `tests/test_config_and_hf_io.py`

**Interfaces:**
- Consumes: `build_tier1_prompt(item, has_target_crop=...)`, `build_tier2_prompt(item, mode=..., tier1_parsed=..., has_target_crop=...)`, `parse_structured_response` returning `answers_ok`
- Produces in `src/models/qwen_vl_runner.py`:
  - `_resolve_input_device(model: Any) -> Any`
  - `Qwen3VLRunner.prepare_video_cache(frames: list, sample_fps: float = 1.0, target_crop: Any = None) -> Any`
  - `Qwen3VLRunner.generate_turn(frames: list, messages: list[dict], max_new_tokens: int, video_cache: Any = None, sample_fps: float = 1.0, target_crop: Any = None) -> str`
  - `Qwen3VLRunner.run_item(..., target_crop: Any = None) -> list[dict]` (each result dict includes `"answers_ok": bool`)
  - Supports `device_map` (`auto`, `balanced`, `balanced_low_0`, `cuda:0`) and optional `max_memory` / `gpu0_max_memory_gib` in `model_cfg`
- Updates `configs/models.json`: `max_new_tokens_tier1: 448`, `max_new_tokens_tier2: 896` for `2b`, `4b`, `8b`

- [ ] **Step 1:** Add failing tests in `tests/test_runner_and_eval_cli.py` and `tests/test_config_and_hf_io.py` for target crop message injection + `images` passed to processor, `answers_ok` in `run_item` output, `inference_mode` usage, `balanced_low_0` `max_memory` computation on multi-GPU, `_resolve_input_device` with `hf_device_map`, and updated token limits in `models.json`.
- [ ] **Step 2:** Run targeted unit tests to verify failure.
- [ ] **Step 3:** Implement updates in `configs/models.json` and `src/models/qwen_vl_runner.py` with zero comments/docstrings.
- [ ] **Step 4:** Run `python3 -m unittest discover -s tests -v` and verify all tests pass.

---

### Task 4: Multi-GPU Sharding, Auto-Merge, Crop Wiring & Kaggle Runner (`run_eval.py`, `notebooks/kaggle_runner.ipynb`, `README.md`)

**Files:**
- Modify: `run_eval.py`
- Modify: `notebooks/kaggle_runner.ipynb`
- Modify: `README.md`
- Test: `tests/test_runner_and_eval_cli.py`

**Interfaces:**
- Consumes: `extract_target_object_crop`, `extract_and_draw_frames(..., align_height_to=32)`, `Qwen3VLRunner.run_item(..., target_crop=...)`
- Produces in `run_eval.py`:
  - `select_shard_videos(grouped: dict[str, list[dict]], num_shards: int, shard_idx: int) -> dict[str, list[dict]]`
  - `shard_output_path(base_out_path: Path, num_shards: int, shard_idx: int) -> Path`
  - `merge_shard_outputs(base_out_path: Path, shard_paths: list[Path], cleanup: bool = True) -> int`
  - `run_multi_gpu_evaluation(args: argparse.Namespace) -> Path`
  - CLI flags: `--width` (default `640`), `--device_map` (default `None`), `--num_shards` (default `1`), `--shard_idx` (default `0`), `--multi_gpu` (store_true)
  - Output JSONL rows include `"answers_ok"` and `"has_target_crop"`

- [ ] **Step 1:** Add failing tests in `tests/test_runner_and_eval_cli.py` for sharding partition completeness/disjointness, shard merge deduplication & resume, `--multi_gpu` worker launch with `CUDA_VISIBLE_DEVICES` and `PYTORCH_CUDA_ALLOC_CONF`, `--device_map` override propagation, `crop_extractor` wiring into `run_evaluation`, and `default width == 640`.
- [ ] **Step 2:** Run targeted unit tests to verify failure.
- [ ] **Step 3:** Implement changes in `run_eval.py`, `notebooks/kaggle_runner.ipynb`, and `README.md` with zero comments/docstrings in `.py` files.
- [ ] **Step 4:** Run full test suite `python3 -m unittest discover -s tests -v` and verify 100% pass.
