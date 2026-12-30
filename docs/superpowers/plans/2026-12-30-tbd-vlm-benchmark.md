# TBD VLM Zero-Shot Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task with fast implementer subagents (`flash`) and high-capability line-by-line cross-reviewers (`inherit`).

**Goal:** Build a single GitHub-ready repository (`tbd-vlm-benchmark`) to run zero-shot 2-tier (Perception + Five Minds Belief) evaluation of Qwen3-VL (2B, 4B, 8B) in parallel on Kaggle GPU T4 using dual HuggingFace repos (unzipped video repo with per-video download-and-delete lease + metadata/annotation repo) and official TBD benchmark metrics across 3 splits (Full 88 / 26 Test / 62 Train-Val, excluding dev).

**Architecture:** Modular Python package with JSON configs (`configs/datasets.json`, `configs/models.json`), dual-HF data & `VideoLease` manager (`src/data/hf_io.py`), deterministic VATIC+Mind item builder (`src/data/build_items.py`), T4-safe video frame sampler/renderer (`src/data/video_sampler.py`), strict 2-tier English prompt & JSON/regex parser (`src/prompts/`), Qwen3-VL runner supporting 2B/4B FP16 and 8B 4-bit NF4 with cached preprocessed vision inputs across Tier 1 and Tier 2 turns (`src/models/qwen_vl_runner.py`), unified Kaggle CLI (`run_eval.py`), and offline 3-split scorer + official TBD Five Minds Macro-P/Macro-F1 + cluster bootstrap CI + error auditor (`src/eval/`, `score.py`).

**Tech Stack:** Python 3.12, `unittest`, `numpy`, `transformers>=4.57.0`, `qwen-vl-utils>=0.0.14`, `bitsandbytes`, `accelerate`, `huggingface_hub`, `opencv-python-headless`, `pillow`.

**Spec:** User requirements + TBD paper (`arXiv:2104.02841v1`, CVPR 2021) + verified local TBD VATIC/Mind schema + verified Qwen3-VL T4 (`sm_75`) compatibility constraints.

## Global Constraints

1. **ZERO COMMENTS IN ALL `.py` FILES:** Every `.py` file under `tbd-vlm-benchmark/` MUST contain zero `#` comments and zero Python docstrings (enforced by `tests/test_no_comments.py` using `tokenize` and `ast`).
2. **Kaggle T4 (`sm_75`, 16GB VRAM) safety:** Always use `torch.float16` (never `bfloat16`), `attn_implementation="sdpa"` (never `flash_attention_2`), `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")` for `8b`, and `device_map="auto"`.
3. **Dual HuggingFace Repos & Disk Hygiene:** `repo_meta` downloaded once; `repo_video` downloaded one `.mp4` at a time into `tmp_dir` (`/kaggle/tmp` on Kaggle) via `VideoLease` and deleted in `finally` immediately after finishing all items for that `video_id`.
4. **2-Tier VLM Reasoning:** Tier 1 (Perception: `P1_cur, P2_old, P3_mover, P4_saw`) and Tier 2 (Five Minds: `m1, m2, m12, m21, mc` belief zones + 4-class dynamics `occur/disappear/update/null` + `reality_match` + `search_zone`). Every single answer MUST carry a `reason` and an `answer`, all persisted to JSONL. Chained mode feeds ONLY the model's own Tier 1 outputs into Tier 2, NEVER ground truth.
5. **Deterministic Resumable Output:** Output filename encodes `model`, `mode`, `fps`, `max_frames`, and `full|last`. Resume key is `(item_id, tier)` for completed rows. Every prediction saves `raw_text`, `parsed`, `parse_ok`, `frame_indices`, and `prompt`. Last sampled frame ALWAYS equals `t_ask`.
6. **Official TBD Evaluation & Split Hygiene:** Report 3 splits (`full_non_dev`, `test_26`, `train_62_non_dev`), strictly excluding `dev` clips from all reported metrics. Report TB vs FB separately, Pair accuracy, Reality Bias rate, `All*`, official Five Minds Macro-Precision & Macro-F1 (`occur/disappear/update/null`), cluster bootstrap 95% CI by `video_id`, random chance & majority baselines, and `error_cases_*.csv`.
7. **Zero third-party dependency required for local unit tests:** Use stdlib `json`, `unittest`, `csv`, `math`, `random`, `tempfile` (plus optional `numpy` from `/Users/namkhanh2305/HRC_NCKH/BeliefObserver/.venv/bin/python3`) so every unit test runs locally without installing heavy GPU libraries.

## Review Focus

1. **Zero-comment invariant:** Ensure no `#` comment, inline `#`, or module/class/function docstring slips into any `.py` file (even inside `tests/`).
2. **Future-frame & GT leakage:** Ensure `sample_frame_indices` never includes `f > t_ask` and always ends with `t_ask`, and `chained` prompt builder never touches any `gt_*` field.
3. **VideoLease cleanup on failure:** Ensure temporary `.mp4` is deleted even when VLM inference raises an exception mid-video.
4. **Macro-F1 / Macro-Precision edge cases:** When a rare class (e.g., `disappear`) has 0 true positives or 0 predictions, macro averaging must handle zero-division cleanly without `NaN`.
5. **Resume & filename collision:** Changing `--fps`, `--max_frames`, `--mode`, or `--last_only` MUST produce distinct prediction filenames and never skip unfinished items or duplicate completed `(item_id, tier)` rows.

---

### Task 1: Project Configs, Metadata & Dual-HF I/O (`VideoLease`)
**Files:**
- Create: `configs/datasets.json`, `configs/models.json`, `requirements.txt`, `.gitignore`, `README.md`
- Create: `src/__init__.py`, `src/config.py`, `src/data/__init__.py`, `src/data/hf_io.py`
- Test: `tests/__init__.py`, `tests/test_config_and_hf_io.py`

**Interfaces:**
- Produces:
  - `load_dataset_config(path: str | Path) -> dict`
  - `load_model_config(model_key: str, path: str | Path) -> dict`
  - `resolve_split(video_id: str, cfg: dict) -> str` (`"dev" | "test" | "train"`)
  - `VideoLease(video_id: str, repo_video: str, video_template: str, tmp_dir: str | Path, token: str | None = None, local_video_dir: str | Path | None = None, downloader: Callable | None = None)` context manager yielding `Path` and guaranteeing unlink on exit when downloaded.
  - `download_meta_files(repo_meta: str, filenames: list[str], dest_dir: str | Path, token: str | None = None, downloader: Callable | None = None) -> dict[str, Path]`
  - `list_video_ids(repo_video: str, token: str | None = None, lister: Callable | None = None) -> set[str]`

### Task 2: TBD Annotation Parser, Item Builder & Video Sampler
**Files:**
- Create: `src/data/build_items.py`, `src/data/video_sampler.py`
- Test: `tests/test_build_items_and_sampler.py`

**Interfaces:**
- Consumes: `src.config.load_dataset_config`, `src.config.resolve_split`
- Produces:
  - `parse_vatic_file(path: str | Path) -> dict` (tracks by label `P1, P2, O1..O15`, filtering `lost == '1'`, parsing column 10 attributes)
  - `derive_five_minds_dynamics(tracks: dict, obj_label: str, frames: list[int]) -> dict[str, list[int]]` (`0=occur, 1=disappear, 2=update, 3=null` for `m1, m2, m12, m21, mc`)
  - `build_items_from_vatic_dir(vatic_dir: str | Path, dataset_cfg: dict, available_videos: set[str] | None = None) -> list[dict]`
  - `write_items_jsonl(items: list[dict], out_path: str | Path) -> None`
  - `read_items_jsonl(path: str | Path) -> list[dict]`
  - `sample_frame_indices(t_ask: int, source_fps: float, target_fps: float, max_frames: int, last_only: bool = False) -> list[int]`
  - `extract_and_draw_frames(video_path: str | Path, item: dict, frame_indices: list[int], width: int = 854) -> list`

### Task 3: 2-Tier English Prompts & Strict Structured Parser
**Files:**
- Create: `src/prompts/__init__.py`, `src/prompts/tier1_perception.py`, `src/prompts/tier2_five_minds.py`, `src/prompts/parser.py`
- Test: `tests/test_prompts_and_parser.py`

**Interfaces:**
- Produces:
  - `build_tier1_prompt(item: dict) -> str`
  - `build_tier2_prompt(item: dict, mode: str = "chained", tier1_parsed: dict | None = None) -> str`
  - `parse_structured_response(raw_text: str, required_keys: list[str], valid_answers: dict[str, set[str]] | None = None) -> dict` returning `{"parsed": dict, "parse_ok": bool, "errors": list[str]}`

### Task 4: Qwen3-VL T4 Runner, Kaggle CLI `run_eval.py` & Kaggle Notebook
**Files:**
- Create: `src/models/__init__.py`, `src/models/qwen_vl_runner.py`, `run_eval.py`, `notebooks/kaggle_runner.ipynb`
- Test: `tests/test_runner_and_eval_cli.py`

**Interfaces:**
- Consumes: `src.config`, `src.data.hf_io.VideoLease`, `src.data.build_items.read_items_jsonl`, `src.data.video_sampler`, `src.prompts`
- Produces:
  - `build_output_filename(model_key: str, mode: str, fps: float, max_frames: int, last_only: bool) -> str`
  - `load_completed_keys(jsonl_path: str | Path) -> set[tuple[str, str]]`
  - `Qwen3VLRunner(model_cfg: dict, backend: Any | None = None)` with `run_two_tier(frames, item, mode, tier1_prompt, tier2_prompt_builder) -> dict`
  - `run_evaluation(args, runner=None, frame_extractor=None, lease_factory=None) -> Path`

### Task 5: Official TBD Metrics, 3-Split Scorer, Audit CSV, `score.py` & Zero-Comment Enforcer
**Files:**
- Create: `src/eval/__init__.py`, `src/eval/metrics_tbd.py`, `src/eval/audit.py`, `score.py`
- Test: `tests/test_metrics_and_score.py`, `tests/test_no_comments.py`

**Interfaces:**
- Consumes: `items.jsonl` & `preds_*.jsonl` schemas from Tasks 2–4
- Produces:
  - `compute_macro_precision_f1(y_true: list[int], y_pred: list[int], labels: list[int] = [0, 1, 2, 3]) -> dict`
  - `cluster_bootstrap_ci(video_scores: dict[str, list[float]], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]`
  - `evaluate_predictions(items: list[dict], preds: list[dict], exclude_dev: bool = True, n_boot: int = 1000, seed: int = 42) -> dict`
  - `render_summary_markdown(results_by_tag: dict[str, dict]) -> str`
  - `export_error_cases_csv(items: list[dict], preds: list[dict], out_csv: str | Path, exclude_dev: bool = True) -> int`
