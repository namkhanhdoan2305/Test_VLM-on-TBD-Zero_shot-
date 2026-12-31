# TBD VLM Benchmark (Qwen3-VL 2B / 4B / 8B)

Benchmark đánh giá Theory of Mind (Perception Tier 1 + Belief States & Five Minds Tier 2) trên tập dữ liệu TBD (`NamKhanhDoan/TBD` & `NamKhanhDoan/TBD_v2`), tối ưu chạy trên Kaggle T4 GPU (16 GB VRAM, `float16`, `sdpa`, 4-bit NF4 cho 8B) và hỗ trợ resume từng video/tier.

Theory of Mind evaluation benchmark (Tier-1 Perception + Tier-2 Belief States & Five Minds) on TBD (`NamKhanhDoan/TBD` & `NamKhanhDoan/TBD_v2`), designed for Kaggle T4 GPUs (`float16`, `sdpa`, NF4 4-bit for 8B) with per-video temp leasing and tier-level JSONL resume.

---

## 1. Tạo `data/items.jsonl` (Offline Item Construction)

Tải metadata từ `NamKhanhDoan/TBD_v2` (hoặc dùng thư mục VATIC đã giải nén) và build danh sách câu hỏi chuẩn:

```bash
python -m src.data.build_items \
  --vatic_dir path/to/vatic_reformat_annotation \
  --config configs/datasets.json \
  --out data/items.jsonl \
  --check_repo_videos
```

Chỉ cần giải nén `Released/data/vatic_reformat_annotation.zip` (4.17 MB trên `NamKhanhDoan/TBD_v2`) là đủ sinh đầy đủ `gt_P1..P4`, `gt_B1..B4`, `gt_five_minds` và metadata `target_ref` cho cả 88 video (tuỳ chọn kèm `--mind_extract_dir` nếu có thư mục `<video_id>/<obj>.p` dạng dict).

Mỗi item trong `data/items.jsonl` chứa trường `target_ref` (khung hình pre-move không bị che khuất và bounding box của vật thể mục tiêu, không rò rỉ nhãn hay vị trí cuối). Khi chạy đánh giá, `run_eval.py` tự động cắt ảnh tham chiếu vật thể mục tiêu (target object crop, kích thước bội số của 32) và truyền kèm chuỗi khung hình video cho Qwen3-VL.

---

## 2. Chạy song song 3 Kaggle T4 Notebooks (`2b / 4b / 8b`)

Mở 3 Kaggle Notebook (Accelerator: **GPU T4 x2** hoặc **T4**, Internet: **ON**, gắn Secret `HF_TOKEN` nếu cần), clone repo và chỉ cần đổi tham số `--model` (và `--mode chained` hoặc `--mode direct`):

### Setup chung (trên cả 3 notebook / all 3 notebooks)

```bash
git clone https://github.com/namkhanhdoan2305/Test_VLM-on-TBD-Zero_shot-.git
cd Test_VLM-on-TBD-Zero_shot-
pip install -q -r requirements.txt
```

### Chế độ khuyến nghị trên GPU T4 x2: Data-Parallel Sharding (`--width 640 --multi_gpu`)

Sử dụng `--width 640 --multi_gpu` (mặc định `--width` là `640`, tự căn chiều cao chia hết cho 32) để chia video theo shard trên 2 GPU T4 độc lập (`CUDA_VISIBLE_DEVICES=0/1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), tăng tốc gần 2x, tránh OOM và tự động gộp + khử trùng lặp về file JSONL chuẩn sau khi hoàn tất (hoặc giữ nguyên tiến độ đã chạy nếu một worker gặp lỗi):

#### Notebook 1 — Qwen3-VL-2B-Instruct (`float16`, `sdpa`)

```bash
python run_eval.py --model 2b --mode chained --fps 1 --max_frames 32 --width 640 --multi_gpu --splits test,train
```

#### Notebook 2 — Qwen3-VL-4B-Instruct (`float16`, `sdpa`)

```bash
python run_eval.py --model 4b --mode chained --fps 1 --max_frames 32 --width 640 --multi_gpu --splits test,train
```

#### Notebook 3 — Qwen3-VL-8B-Instruct (`float16`, `sdpa`, `4-bit NF4`)

```bash
python run_eval.py --model 8b --mode chained --fps 1 --max_frames 32 --width 640 --multi_gpu --splits test,train
```

### Tuỳ chọn full-width Model-Parallel trên 2 GPU (`--width 854 --device_map balanced_low_0`)

Nếu cần chạy độ phân giải khung hình đầy đủ `--width 854` trên 2 GPU T4 mà vẫn tránh OOM trên GPU 0 (dành VRAM trống trên GPU 0 cho vision encoder / KV cache và đẩy phần lớn layer sang GPU 1):

```bash
python run_eval.py --model 4b --mode chained --fps 1 --max_frames 32 --width 854 --device_map balanced_low_0 --splits test,train
```

Các tuỳ chọn ablation & sharding phổ biến / Common ablation & sharding flags:
- `--mode direct` (bỏ qua truyền kết quả Tier 1 sang Tier 2)
- `--last_only` (chỉ lấy frame cuối `t_ask`, ghi ra `*_last.jsonl`)
- `--fps 0.5 --max_frames 16` (giảm mật độ lấy mẫu frame)
- `--width 640` / `--width 854` (mặc định `640`, căn chiều cao theo bội số 32)
- `--multi_gpu` (tự động spawn worker theo số GPU CUDA, tự merge & dọn shard tạm)
- `--num_shards N --shard_idx I` (chạy thủ công shard thứ `I` trong tổng số `N` shard)
- `--device_map auto|balanced|balanced_low_0|cuda:0` (ghi đè `device_map` trong `configs/models.json`)
- `--limit_videos 3` (smoke test nhanh trên 3 video đầu)
- Re-run cùng câu lệnh nếu bị ngắt phiên Kaggle: script tự động resume từ file chuẩn `outputs/preds_<model>_<mode>_fps<fps>_max<max_frames>_<full|last>.jsonl` và file shard (nếu có) mà không ghi trùng `(item_id, tier)` và xoá video tạm ngay sau mỗi video.

Hoặc mở trực tiếp notebook mẫu tại `notebooks/kaggle_runner.ipynb`.

---

## 3. Chấm điểm Offline (`score.py`)

Tổng hợp metrics cho cả 3 split (`full`, `test_26`, `train_62`), bootstrap 95% CI theo cụm video, Reality Bias, Five Minds Macro-P/F1 và xuất CSV error cases:

```bash
python score.py \
  --items data/items.jsonl \
  --preds \
    outputs/preds_2b_chained_fps1_max32_full.jsonl \
    outputs/preds_4b_chained_fps1_max32_full.jsonl \
    outputs/preds_8b_chained_fps1_max32_full.jsonl \
  --out_dir outputs/eval
```

Kết quả được ghi ra `outputs/eval/summary_tables.md` và `outputs/eval/error_cases_<run_tag>.csv`. Bảng **Perception & Parse Rates** phân tách rõ:
- `Ans T1` / `Ans T2`: tỷ lệ item trích xuất được đầy đủ đáp án hợp lệ (`answers_ok`), kể cả khi mô hình xuất JSON phẳng thiếu trường `reason`.
- `Parse T1` / `Parse T2`: tỷ lệ item tuân thủ nghiêm ngặt schema JSON lồng `{"reason": "...", "answer": "..."}` cho mọi khoá bắt buộc (`parse_ok`).
