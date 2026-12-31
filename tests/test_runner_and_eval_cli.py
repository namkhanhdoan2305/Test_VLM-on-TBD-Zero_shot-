import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import run_eval
from src.models.qwen_vl_runner import (
    Qwen3VLRunner,
    _build_max_memory,
    _resolve_input_device,
)
from src.prompts.tier1_perception import TIER1_KEYS
from src.prompts.tier2_five_minds import TIER2_ALL_KEYS


def _make_item(
    item_id: str,
    video_id: str,
    split: str = "test",
    t_ask: int = 48,
    person_p: str = "P1",
    person_q: str = "P2",
) -> dict:
    return {
        "item_id": item_id,
        "video_id": video_id,
        "split": split,
        "t_move": 24,
        "t_ask": t_ask,
        "obj": "O1",
        "person_P": person_p,
        "person_Q": person_q,
        "cond": "FB",
        "pair_id": f"{video_id}_O1_t{t_ask}",
        "zones": {"A": [10, 10, 80, 80], "B": [200, 10, 280, 80], "C": [400, 10, 480, 80]},
        "zone_roles": {"cur": "B", "old": "A"},
        "boxes_at_ask": {
            "P": [20, 20, 70, 90],
            "Q": [210, 20, 260, 90],
            "obj": [220, 30, 250, 60],
        },
        "gt_perception": {
            "P1_cur": "SENTINEL_GT_P1_CUR",
            "P2_old": "SENTINEL_GT_P2_OLD",
            "P3_mover": "SENTINEL_GT_P3_MOVER",
            "P4_saw": "SENTINEL_GT_P4_SAW",
        },
        "gt_belief": {
            "B1_P_zone": "SENTINEL_GT_B1",
            "B2_Q_zone": "SENTINEL_GT_B2",
            "B3_reality_match": "SENTINEL_GT_B3",
            "B4_search_zone": "SENTINEL_GT_B4",
        },
        "gt_five_minds": {
            "m1": 3,
            "m2": 2,
            "m12": 3,
            "m21": 1,
            "mc": 3,
        },
    }


def _valid_t1_json(reason_tag: str = "MODEL_T1_REASON") -> str:
    return json.dumps(
        {
            "P1_cur": {"reason": f"{reason_tag}_P1", "answer": "B"},
            "P2_old": {"reason": f"{reason_tag}_P2", "answer": "A"},
            "P3_mover": {"reason": f"{reason_tag}_P3", "answer": "BLUE"},
            "P4_saw": {"reason": f"{reason_tag}_P4", "answer": "NO"},
        }
    )


def _valid_t2_json(reason_tag: str = "MODEL_T2_REASON") -> str:
    return json.dumps(
        {
            "B1_P_zone": {"reason": f"{reason_tag}_B1", "answer": "A"},
            "B2_Q_zone": {"reason": f"{reason_tag}_B2", "answer": "B"},
            "B3_reality_match": {"reason": f"{reason_tag}_B3", "answer": "NO"},
            "B4_search_zone": {"reason": f"{reason_tag}_B4", "answer": "A"},
            "m1": {"reason": f"{reason_tag}_m1", "answer": "null"},
            "m2": {"reason": f"{reason_tag}_m2", "answer": "update"},
            "m12": {"reason": f"{reason_tag}_m12", "answer": "null"},
            "m21": {"reason": f"{reason_tag}_m21", "answer": "disappear"},
            "mc": {"reason": f"{reason_tag}_mc", "answer": "null"},
        }
    )


class _MockBackend:
    def __init__(self, t1_reason: str = "MOCK_T1_REASON") -> None:
        self.t1_reason = t1_reason
        self.cache_calls = 0
        self.generate_calls: list[dict] = []

    def prepare_video_cache(self, frames: list) -> dict:
        self.cache_calls += 1
        return {"cache_id": self.cache_calls, "n_frames": len(frames)}

    def generate(
        self,
        frames: list,
        messages: list[dict],
        max_new_tokens: int,
        video_cache: object = None,
    ) -> str:
        self.generate_calls.append(
            {
                "frames": frames,
                "messages": messages,
                "max_new_tokens": max_new_tokens,
                "video_cache": video_cache,
            }
        )
        last_text = messages[-1]["content"][-1]["text"]
        if "B1_P_zone" in last_text:
            return _valid_t2_json()
        return _valid_t1_json(self.t1_reason)


class _FakeTensor:
    def __init__(self, data: list[list[int]]) -> None:
        self.data = data
        self.shape = (len(data), len(data[0]) if data else 0)
        self.moved_to: list[str] = []

    def to(self, device: str) -> "_FakeTensor":
        self.moved_to.append(device)
        return self

    def __getitem__(self, idx: object) -> object:
        if isinstance(idx, tuple) and len(idx) == 2:
            row_sel, col_sel = idx
            rows = self.data if row_sel == slice(None) else [self.data[row_sel]]
            return [r[col_sel] for r in rows]
        return self.data[idx]


class _FakeBatch(dict):
    def to(self, device: str) -> "_FakeBatch":
        for val in self.values():
            if hasattr(val, "to"):
                val.to(device)
        return self


class TestRunnerAndEvalCli(unittest.TestCase):
    def test_build_output_filename_uniqueness_and_formatting(self) -> None:
        seen: set[str] = set()
        for model_key in ("2b", "4b", "8b"):
            for mode in ("chained", "direct"):
                for fps in (1.0, 0.5):
                    for max_frames in (16, 32):
                        for last_only in (False, True):
                            name = run_eval.build_output_filename(
                                model_key=model_key,
                                mode=mode,
                                fps=fps,
                                max_frames=max_frames,
                                last_only=last_only,
                            )
                            self.assertNotIn(name, seen)
                            seen.add(name)

        self.assertEqual(
            run_eval.build_output_filename("2b", "chained", 1.0, 32, False),
            "preds_2b_chained_fps1_max32_full.jsonl",
        )
        self.assertEqual(
            run_eval.build_output_filename("8b", "direct", 0.5, 16, True),
            "preds_8b_direct_fps0.5_max16_last.jsonl",
        )

    def test_qwen_runner_cache_once_and_chained_vs_direct(self) -> None:
        item = _make_item("vid1_O1_t48_P1", "vid1")
        frames = ["frame_0", "frame_24", "frame_48"]
        cfg = {
            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
            "dtype": "float16",
            "attn_implementation": "sdpa",
            "max_new_tokens_tier1": 320,
            "max_new_tokens_tier2": 512,
        }

        chained_backend = _MockBackend(t1_reason="OBS_CHAINED_T1")
        runner_chained = Qwen3VLRunner(cfg, backend=chained_backend)
        results_chained = runner_chained.run_item(frames, item, mode="chained")

        self.assertEqual(chained_backend.cache_calls, 1)
        self.assertEqual(len(chained_backend.generate_calls), 2)
        self.assertEqual(
            chained_backend.generate_calls[0]["video_cache"],
            chained_backend.generate_calls[1]["video_cache"],
        )
        self.assertEqual(chained_backend.generate_calls[0]["max_new_tokens"], 320)
        self.assertEqual(chained_backend.generate_calls[1]["max_new_tokens"], 512)
        self.assertEqual(len(chained_backend.generate_calls[0]["messages"]), 1)
        self.assertEqual(len(chained_backend.generate_calls[1]["messages"]), 3)
        self.assertEqual(chained_backend.generate_calls[1]["messages"][1]["role"], "assistant")

        t1_res, t2_res = results_chained
        self.assertEqual(t1_res["tier"], "tier1")
        self.assertEqual(t2_res["tier"], "tier2")
        self.assertTrue(t1_res["parse_ok"])
        self.assertTrue(t2_res["parse_ok"])
        self.assertEqual(set(t1_res["parsed"].keys()), set(TIER1_KEYS))
        self.assertEqual(set(t2_res["parsed"].keys()), set(TIER2_ALL_KEYS))
        self.assertIn("OBS_CHAINED_T1", t2_res["prompt"])
        self.assertNotIn("SENTINEL_GT_", t1_res["prompt"])
        self.assertNotIn("SENTINEL_GT_", t2_res["prompt"])

        direct_backend = _MockBackend(t1_reason="OBS_DIRECT_SHOULD_NOT_LEAK")
        runner_direct = Qwen3VLRunner(cfg, backend=direct_backend)
        results_direct = runner_direct.run_item(frames, item, mode="direct")

        self.assertEqual(direct_backend.cache_calls, 1)
        self.assertEqual(len(direct_backend.generate_calls), 2)
        self.assertEqual(len(direct_backend.generate_calls[1]["messages"]), 1)
        self.assertNotIn("OBS_DIRECT_SHOULD_NOT_LEAK", results_direct[1]["prompt"])
        self.assertNotIn("SENTINEL_GT_", results_direct[1]["prompt"])

    def test_qwen_runner_hf_backend_loading_and_generate(self) -> None:
        recorded: dict = {"model_kwargs": [], "bnb_kwargs": [], "processor_calls": []}

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "TORCH_FLOAT16"
        fake_torch.bfloat16 = "TORCH_BFLOAT16"
        fake_torch.float32 = "TORCH_FLOAT32"

        class _FakeNoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: object) -> bool:
                return False

        fake_torch.no_grad = lambda: _FakeNoGrad()

        class _FakeModel:
            device = "cuda:0"

            def generate(self, **kwargs: object) -> _FakeTensor:
                recorded["generate_kwargs"] = kwargs
                return _FakeTensor([[11, 12, 13, 21, 22]])

        class _FakeQwen3VL:
            @classmethod
            def from_pretrained(cls, hf_id: str, **kwargs: object) -> _FakeModel:
                recorded["model_kwargs"].append((hf_id, kwargs))
                return _FakeModel()

        class _FakeProcessorObj:
            def apply_chat_template(
                self,
                messages: list[dict],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                recorded["chat_template_messages"] = messages
                return "<prompt>"

            def __call__(self, **kwargs: object) -> _FakeBatch:
                recorded["processor_calls"].append(kwargs)
                return _FakeBatch({"input_ids": _FakeTensor([[11, 12, 13]])})

            def batch_decode(
                self,
                seqs: object,
                skip_special_tokens: bool = True,
                clean_up_tokenization_spaces: bool = False,
            ) -> list[str]:
                recorded["decoded_seqs"] = list(seqs)
                return [_valid_t1_json("HF_T1")]

        class _FakeAutoProcessor:
            @classmethod
            def from_pretrained(cls, hf_id: str) -> _FakeProcessorObj:
                recorded["processor_hf_id"] = hf_id
                return _FakeProcessorObj()

        class _FakeBnbConfig:
            def __init__(self, **kwargs: object) -> None:
                recorded["bnb_kwargs"].append(kwargs)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen3VLForConditionalGeneration = _FakeQwen3VL
        fake_transformers.AutoModelForImageTextToText = _FakeQwen3VL
        fake_transformers.AutoProcessor = _FakeAutoProcessor
        fake_transformers.BitsAndBytesConfig = _FakeBnbConfig

        fake_qwen_utils = types.ModuleType("qwen_vl_utils")

        def _fake_process_vision_info(
            messages: list[dict],
            image_patch_size: int = 16,
            return_video_kwargs: bool = True,
            return_video_metadata: bool = True,
        ) -> tuple:
            recorded["pvi_messages"] = messages
            recorded["pvi_kwargs"] = {
                "image_patch_size": image_patch_size,
                "return_video_kwargs": return_video_kwargs,
                "return_video_metadata": return_video_metadata,
            }
            return None, [("VID_TENSOR", {"fps": 1.0})], {"fps": [1.0]}

        fake_qwen_utils.process_vision_info = _fake_process_vision_info

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            cfg_8b = {
                "hf_id": "Qwen/Qwen3-VL-8B-Instruct",
                "dtype": "float16",
                "attn_implementation": "sdpa",
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": "float16",
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "device_map": "auto",
                "image_patch_size": 16,
            }
            runner = Qwen3VLRunner(cfg_8b)
            self.assertEqual(recorded["model_kwargs"], [])
            cache = runner.prepare_video_cache(["img1", "img2"], sample_fps=2.0)
            self.assertEqual(cache, (None, ["VID_TENSOR"], [{"fps": 1.0}], {"fps": [1.0]}))
            self.assertEqual(recorded["pvi_messages"][0]["content"][0]["fps"], 2.0)
            self.assertEqual(len(recorded["model_kwargs"]), 1)
            _, mk = recorded["model_kwargs"][0]
            self.assertEqual(mk["dtype"], "TORCH_FLOAT16")
            self.assertNotIn("torch_dtype", mk)
            self.assertEqual(mk["attn_implementation"], "sdpa")
            self.assertEqual(mk["device_map"], "auto")
            self.assertEqual(len(recorded["bnb_kwargs"]), 1)
            self.assertTrue(recorded["bnb_kwargs"][0]["load_in_4bit"])
            self.assertEqual(recorded["bnb_kwargs"][0]["bnb_4bit_compute_dtype"], "TORCH_FLOAT16")
            self.assertEqual(recorded["bnb_kwargs"][0]["bnb_4bit_quant_type"], "nf4")
            self.assertTrue(recorded["bnb_kwargs"][0]["bnb_4bit_use_double_quant"])

            out = runner.generate_turn(
                frames=["img1", "img2"],
                messages=[{"role": "user", "content": [{"type": "video", "video": ["img1", "img2"]}, {"type": "text", "text": "hi"}]}],
                max_new_tokens=128,
                video_cache=cache,
            )
            self.assertIn("HF_T1", out)
            pc = recorded["processor_calls"][0]
            self.assertNotIn("images", pc)
            self.assertEqual(pc["videos"], ["VID_TENSOR"])
            self.assertEqual(pc["video_metadata"], [{"fps": 1.0}])
            self.assertFalse(pc["do_sample_frames"])
            self.assertFalse(pc["do_resize"])
            self.assertTrue(pc["padding"])
            self.assertEqual(recorded["generate_kwargs"]["max_new_tokens"], 128)
            self.assertFalse(recorded["generate_kwargs"]["do_sample"])
            self.assertEqual(recorded["decoded_seqs"], [[21, 22]])

            fake_qwen_utils.process_vision_info = lambda *a, **kw: (None, [("VID_TENSOR", None)], {})
            runner_none_meta = Qwen3VLRunner(cfg_8b)
            cache_none_meta = runner_none_meta.prepare_video_cache(["img1", "img2"], sample_fps=1.0)
            self.assertEqual(cache_none_meta, (None, ["VID_TENSOR"], None, {}))
            runner_none_meta.generate_turn(
                frames=["img1", "img2"],
                messages=[{"role": "user", "content": [{"type": "video", "video": ["img1", "img2"]}, {"type": "text", "text": "hi"}]}],
                max_new_tokens=64,
                video_cache=cache_none_meta,
            )
            self.assertNotIn("video_metadata", recorded["processor_calls"][-1])

            bad_runner = Qwen3VLRunner(
                {
                    "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                    "dtype": "float16",
                    "attn_implementation": "flash_attention_2",
                }
            )
            with self.assertRaises(ValueError):
                bad_runner._load_hf_backend()

    def test_run_evaluation_grouping_lease_resume_and_last_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            items_path = tmp_root / "items.jsonl"
            out_dir = tmp_root / "outputs"
            ds_cfg_path = tmp_root / "datasets.json"
            model_cfg_path = tmp_root / "models.json"
            lease_tmp_root = tmp_root / "leased_videos"

            ds_cfg_path.write_text(
                json.dumps(
                    {
                        "repo_video": "NamKhanhDoan/TBD",
                        "video_path_template": "videos/{video_id}_kinect.mp4",
                        "source_fps": 24.0,
                        "tmp_video_dir": str(lease_tmp_root),
                    }
                ),
                encoding="utf-8",
            )
            model_cfg_path.write_text(
                json.dumps(
                    {
                        "2b": {
                            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                            "dtype": "float16",
                            "attn_implementation": "sdpa",
                            "load_in_4bit": False,
                            "device_map": "auto",
                            "max_new_tokens_tier1": 320,
                            "max_new_tokens_tier2": 512,
                            "image_patch_size": 16,
                        }
                    }
                ),
                encoding="utf-8",
            )

            items = [
                _make_item("vid1_O1_t48_P1", "vid1", split="test", t_ask=48, person_p="P1", person_q="P2"),
                _make_item("vid2_O1_t24_P1", "vid2", split="test", t_ask=24, person_p="P1", person_q="P2"),
                _make_item("vid1_O1_t48_P2", "vid1", split="test", t_ask=48, person_p="P2", person_q="P1"),
                _make_item("vid3_dev_t24_P1", "vid3", split="dev", t_ask=24, person_p="P1", person_q="P2"),
            ]
            items_path.write_text(
                "\n".join(json.dumps(it) for it in items) + "\n",
                encoding="utf-8",
            )

            lease_log: list[str] = []
            active_files: list[Path] = []

            class _FakeLease:
                def __init__(self, video_id: str) -> None:
                    self.video_id = video_id
                    self.path = lease_tmp_root / f"{video_id}_kinect.mp4"

                def __enter__(self) -> Path:
                    lease_log.append(f"enter:{self.video_id}")
                    lease_tmp_root.mkdir(parents=True, exist_ok=True)
                    self.path.write_bytes(b"fake_mp4")
                    active_files.append(self.path)
                    return self.path

                def __exit__(self, *args: object) -> bool:
                    lease_log.append(f"exit:{self.video_id}")
                    if self.path.exists():
                        self.path.unlink()
                    return False

            extracted_calls: list[tuple[str, str, list[int]]] = []

            def _fake_extractor(video_path: Path, item: dict, frame_indices: list[int], width: int = 854) -> list:
                self.assertTrue(video_path.is_file())
                extracted_calls.append((item["item_id"], item["video_id"], list(frame_indices)))
                return [f"img_{idx}" for idx in frame_indices]

            backend = _MockBackend(t1_reason="FRESH_T1")
            runner = Qwen3VLRunner(
                {"max_new_tokens_tier1": 320, "max_new_tokens_tier2": 512},
                backend=backend,
            )

            args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--fps",
                    "1",
                    "--max_frames",
                    "32",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            out_path = run_eval.run_evaluation(
                args,
                runner=runner,
                frame_extractor=_fake_extractor,
                lease_factory=_FakeLease,
            )

            self.assertEqual(out_path.name, "preds_2b_chained_fps1_max32_full.jsonl")
            self.assertEqual(
                lease_log,
                ["enter:vid1", "exit:vid1", "enter:vid2", "exit:vid2"],
            )
            for leased_p in active_files:
                self.assertFalse(leased_p.exists())

            rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 6)
            required_keys = {
                "item_id",
                "video_id",
                "split",
                "tier",
                "mode",
                "model",
                "fps",
                "max_frames",
                "last_only",
                "frame_indices",
                "prompt",
                "raw_text",
                "parsed",
                "parse_ok",
                "answers_ok",
                "has_target_crop",
                "parse_errors",
            }
            for row in rows:
                self.assertEqual(set(row.keys()), required_keys)
                self.assertTrue(row["parse_ok"])
                self.assertTrue(row["answers_ok"])
                self.assertFalse(row["has_target_crop"])
                self.assertNotEqual(row["split"], "dev")
                expected_t_ask = 48 if row["video_id"] == "vid1" else 24
                self.assertEqual(row["frame_indices"][-1], expected_t_ask)

            out_dir_resume = tmp_root / "outputs_resume"
            out_dir_resume.mkdir(parents=True, exist_ok=True)
            resume_file = out_dir_resume / "preds_2b_chained_fps1_max32_full.jsonl"
            pre_t1_row = {
                "item_id": "vid1_O1_t48_P1",
                "video_id": "vid1",
                "split": "test",
                "tier": "tier1",
                "mode": "chained",
                "model": "2b",
                "fps": 1.0,
                "max_frames": 32,
                "last_only": False,
                "frame_indices": [0, 24, 48],
                "prompt": "PRE_T1_PROMPT",
                "raw_text": _valid_t1_json("RESUME_T1_REASON"),
                "parsed": json.loads(_valid_t1_json("RESUME_T1_REASON")),
                "parse_ok": True,
                "parse_errors": [],
            }
            resume_file.write_text(json.dumps(pre_t1_row) + "\n", encoding="utf-8")

            resume_backend = _MockBackend(t1_reason="SHOULD_NOT_BE_USED_FOR_ITEM1")
            resume_runner = Qwen3VLRunner(
                {"max_new_tokens_tier1": 320, "max_new_tokens_tier2": 512},
                backend=resume_backend,
            )
            lease_log.clear()
            args_resume = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir_resume),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                    "--splits",
                    "test",
                ]
            )
            resumed_path = run_eval.run_evaluation(
                args_resume,
                runner=resume_runner,
                frame_extractor=_fake_extractor,
                lease_factory=_FakeLease,
            )
            self.assertEqual(resumed_path, resume_file)
            resumed_rows = [json.loads(line) for line in resumed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(resumed_rows), 6)
            pairs = [(r["item_id"], r["tier"]) for r in resumed_rows]
            self.assertEqual(len(pairs), len(set(pairs)))
            item1_t2 = next(r for r in resumed_rows if r["item_id"] == "vid1_O1_t48_P1" and r["tier"] == "tier2")
            self.assertIn("RESUME_T1_REASON", item1_t2["prompt"])
            self.assertEqual(len(resume_backend.generate_calls), 5)
            resumed_msgs = resume_backend.generate_calls[0]["messages"]
            self.assertEqual(len(resumed_msgs), 3)
            self.assertEqual(resumed_msgs[0]["role"], "user")
            self.assertEqual(resumed_msgs[0]["content"][0]["type"], "video")
            self.assertEqual(resumed_msgs[1]["role"], "assistant")
            self.assertEqual(resumed_msgs[2]["role"], "user")

            lease_log.clear()
            resume_backend.generate_calls.clear()
            run_eval.run_evaluation(
                args_resume,
                runner=resume_runner,
                frame_extractor=_fake_extractor,
                lease_factory=_FakeLease,
            )
            self.assertEqual(lease_log, [])
            self.assertEqual(len(resume_backend.generate_calls), 0)

            args_last = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--last_only",
                    "--limit_videos",
                    "1",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            last_path = run_eval.run_evaluation(
                args_last,
                runner=Qwen3VLRunner({"max_new_tokens_tier1": 320, "max_new_tokens_tier2": 512}, backend=_MockBackend()),
                frame_extractor=_fake_extractor,
                lease_factory=_FakeLease,
            )
            self.assertEqual(last_path.name, "preds_2b_direct_fps1_max32_last.jsonl")
            last_rows = [json.loads(line) for line in last_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(last_rows), 4)
            for row in last_rows:
                self.assertTrue(row["last_only"])
                self.assertEqual(row["frame_indices"], [48])

    def test_run_evaluation_continues_on_item_and_video_errors_and_cleans_cuda_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            items_path = tmp_root / "items.jsonl"
            out_dir = tmp_root / "outputs"
            ds_cfg_path = tmp_root / "datasets.json"
            model_cfg_path = tmp_root / "models.json"
            lease_tmp_root = tmp_root / "leased_videos"

            ds_cfg_path.write_text(
                json.dumps(
                    {
                        "repo_video": "NamKhanhDoan/TBD",
                        "video_path_template": "videos/{video_id}_kinect.mp4",
                        "source_fps": 24.0,
                        "tmp_video_dir": str(lease_tmp_root),
                    }
                ),
                encoding="utf-8",
            )
            model_cfg_path.write_text(
                json.dumps(
                    {
                        "2b": {
                            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                            "dtype": "float16",
                            "attn_implementation": "sdpa",
                            "load_in_4bit": False,
                            "device_map": "auto",
                            "max_new_tokens_tier1": 320,
                            "max_new_tokens_tier2": 512,
                            "image_patch_size": 16,
                        }
                    }
                ),
                encoding="utf-8",
            )
            items = [
                _make_item("bad_vid_O1_t24_P1", "bad_vid", split="test", t_ask=24),
                _make_item("mixed_vid_bad_empty", "mixed_vid", split="test", t_ask=24, person_p="P1", person_q="P2"),
                _make_item("mixed_vid_good_ok", "mixed_vid", split="test", t_ask=48, person_p="P2", person_q="P1"),
            ]
            items_path.write_text(
                "\n".join(json.dumps(it) for it in items) + "\n",
                encoding="utf-8",
            )

            events: list[str] = []
            cuda_clears = 0

            class _FlakyLease:
                def __init__(self, video_id: str) -> None:
                    self.video_id = video_id
                    self.path = lease_tmp_root / f"{video_id}.mp4"

                def __enter__(self) -> Path:
                    events.append(f"enter:{self.video_id}")
                    lease_tmp_root.mkdir(parents=True, exist_ok=True)
                    self.path.write_bytes(b"mp4")
                    return self.path

                def __exit__(self, *args: object) -> bool:
                    events.append(f"exit:{self.video_id}")
                    if self.path.exists():
                        self.path.unlink()
                    return False

            def _flaky_extractor(video_path: Path, item: dict, frame_indices: list[int], width: int = 854) -> list:
                if item["video_id"] == "bad_vid":
                    raise RuntimeError("corrupt mp4")
                if item["item_id"] == "mixed_vid_bad_empty":
                    return []
                return [f"img_{i}" for i in frame_indices]

            fake_torch = types.ModuleType("torch")
            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                empty_cache=lambda: nonlocal_inc(),
            )

            def nonlocal_inc() -> None:
                nonlocal cuda_clears
                cuda_clears += 1

            fake_torch.cuda = fake_cuda

            args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--fps",
                    "0.5",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            with patch.dict(sys.modules, {"torch": fake_torch}):
                out_path = run_eval.run_evaluation(
                    args,
                    runner=Qwen3VLRunner({"max_new_tokens_tier1": 320, "max_new_tokens_tier2": 512}, backend=_MockBackend()),
                    frame_extractor=_flaky_extractor,
                    lease_factory=_FlakyLease,
                )

            self.assertEqual(
                events,
                ["enter:bad_vid", "exit:bad_vid", "enter:mixed_vid", "exit:mixed_vid"],
            )
            self.assertEqual(cuda_clears, 2)
            self.assertFalse((lease_tmp_root / "bad_vid.mp4").exists())
            self.assertFalse((lease_tmp_root / "mixed_vid.mp4").exists())
            rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["item_id"] == "mixed_vid_good_ok" for r in rows))

    def test_edge_cases_empty_frames_loader_fallback_and_helpers(self) -> None:
        item = _make_item("v1_O1_t48_P1", "v1")
        backend = _MockBackend(t1_reason="RECOMPUTED_T1")
        runner = Qwen3VLRunner(
            {"max_new_tokens_tier1": 320, "max_new_tokens_tier2": 512},
            backend=backend,
        )
        with self.assertRaises(RuntimeError):
            runner.prepare_video_cache([])
        with self.assertRaises(RuntimeError):
            runner.run_item([], item, mode="chained")

        res = runner.run_item(
            frames=["f0", "f48"],
            item=item,
            mode="chained",
            completed_tiers={"tier1"},
        )
        self.assertEqual([r["tier"] for r in res], ["tier2"])
        self.assertIn("RECOMPUTED_T1", res[0]["prompt"])
        self.assertEqual(len(backend.generate_calls), 2)

        res_done = runner.run_item(
            frames=["f0", "f48"],
            item=item,
            mode="chained",
            completed_tiers={"tier1", "tier2"},
        )
        self.assertEqual(res_done, [])

        grouped = run_eval.group_items_by_video(
            [
                {"item_id": "a1", "video_id": "vb"},
                {"item_id": "a2", "video_id": "va"},
                {"item_id": "a3", "video_id": "vb"},
            ]
        )
        self.assertEqual(list(grouped.keys()), ["vb", "va"])
        self.assertEqual([it["item_id"] for it in grouped["vb"]], ["a1", "a3"])

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.jsonl"
            self.assertEqual(run_eval.load_completed_records(missing), {})
            partial = Path(tmp) / "partial.jsonl"
            partial.write_text(
                json.dumps({"item_id": "x1", "tier": "tier1", "parsed": {}}) + "\n{broken_json\n",
                encoding="utf-8",
            )
            loaded = run_eval.load_completed_records(partial)
            self.assertEqual(list(loaded.keys()), [("x1", "tier1")])

        recorded: dict = {"model_kwargs": []}
        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "F16"
        fake_torch.float32 = "F32"

        class _FallbackModel:
            @classmethod
            def from_pretrained(cls, hf_id: str, **kwargs: object) -> object:
                recorded["model_kwargs"].append((hf_id, kwargs))
                return object()

        class _FakeAutoProc:
            @classmethod
            def from_pretrained(cls, hf_id: str) -> object:
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForImageTextToText = _FallbackModel
        fake_transformers.AutoProcessor = _FakeAutoProc
        fake_qwen_utils = types.ModuleType("qwen_vl_utils")
        fake_qwen_utils.process_vision_info = lambda *a, **kw: (None, None, {})

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            r2b = Qwen3VLRunner(
                {
                    "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                    "dtype": "float16",
                    "attn_implementation": "sdpa",
                    "load_in_4bit": False,
                    "device_map": "auto",
                }
            )
            r2b._load_hf_backend()
            self.assertEqual(len(recorded["model_kwargs"]), 1)
            _, kwargs_2b = recorded["model_kwargs"][0]
            self.assertNotIn("quantization_config", kwargs_2b)
            self.assertEqual(kwargs_2b["dtype"], "F16")
            self.assertNotIn("torch_dtype", kwargs_2b)
            self.assertEqual(kwargs_2b["attn_implementation"], "sdpa")

    def test_resolve_input_device_hf_device_map_and_fallbacks(self) -> None:
        class _ModelStub:
            def __init__(self, device: object = None, hf_device_map: object = None) -> None:
                self.device = device
                if hf_device_map is not None:
                    self.hf_device_map = hf_device_map

        m_visual = _ModelStub(
            device="cpu",
            hf_device_map={"model.layers.0": 1, "model.visual": 0},
        )
        self.assertEqual(_resolve_input_device(m_visual), "cuda:0")

        m_embed = _ModelStub(
            device="cpu",
            hf_device_map={"model.layers.0": 1, "model.language_model.embed_tokens": 0},
        )
        self.assertEqual(_resolve_input_device(m_embed), "cuda:0")

        m_skip_cpu_priority = _ModelStub(
            device="cpu",
            hf_device_map={
                "model.language_model.embed_tokens": "cpu",
                "model.visual": 1,
            },
        )
        self.assertEqual(_resolve_input_device(m_skip_cpu_priority), "cuda:1")

        m_non_priority = _ModelStub(
            device="cpu",
            hf_device_map={
                "model.layers.0": "cpu",
                "model.layers.1": "disk",
                "model.layers.2": "meta",
                "model.layers.3": "cuda:1",
            },
        )
        self.assertEqual(_resolve_input_device(m_non_priority), "cuda:1")

        m_all_offload = _ModelStub(
            device="cuda:0",
            hf_device_map={"model.layers.0": "cpu", "model.layers.1": "disk"},
        )
        self.assertEqual(_resolve_input_device(m_all_offload), "cuda:0")

        m_empty = _ModelStub(device="cuda:0", hf_device_map={})
        self.assertEqual(_resolve_input_device(m_empty), "cuda:0")

        m_plain = _ModelStub(device="cuda:0")
        self.assertEqual(_resolve_input_device(m_plain), "cuda:0")

        m_none = _ModelStub()
        self.assertIsNone(_resolve_input_device(m_none))

        cuda_dev_obj = types.SimpleNamespace(type="cuda", index=1)
        cpu_dev_obj = types.SimpleNamespace(type="cpu")
        m_dev_obj = _ModelStub(
            device="cpu",
            hf_device_map={
                "model.embed_tokens": cpu_dev_obj,
                "visual": cuda_dev_obj,
            },
        )
        self.assertIs(_resolve_input_device(m_dev_obj), cuda_dev_obj)

        m_bare_visual = _ModelStub(device="cpu", hf_device_map={"visual": 0})
        self.assertEqual(_resolve_input_device(m_bare_visual), "cuda:0")

        m_neg_int = _ModelStub(
            device="cpu",
            hf_device_map={"visual": -1, "model.layers.0": 1},
        )
        self.assertEqual(_resolve_input_device(m_neg_int), "cuda:1")

    def test_build_max_memory_and_balanced_low_0_loading(self) -> None:
        explicit = {0: "5GiB", 1: "12GiB"}
        fake_torch_cpu = types.ModuleType("torch")
        fake_torch_cpu.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            device_count=lambda: 0,
        )
        res_explicit = _build_max_memory(
            fake_torch_cpu,
            {"max_memory": explicit},
            "auto",
        )
        self.assertEqual(res_explicit, {0: "5GiB", 1: "12GiB"})
        res_explicit[0] = "1GiB"
        self.assertEqual(explicit[0], "5GiB")

        fake_torch_2gpu = types.ModuleType("torch")
        fake_torch_2gpu.float16 = "F16"
        fake_torch_2gpu.float32 = "F32"
        fake_torch_2gpu.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
        )
        self.assertEqual(
            _build_max_memory(fake_torch_2gpu, {}, "balanced_low_0"),
            {0: "6GiB", 1: "13GiB"},
        )
        self.assertEqual(
            _build_max_memory(
                fake_torch_2gpu,
                {"gpu0_max_memory_gib": 4, "other_gpu_max_memory_gib": 10},
                "balanced_low_0",
            ),
            {0: "4GiB", 1: "10GiB"},
        )
        self.assertIsNone(_build_max_memory(fake_torch_2gpu, {}, "auto"))
        self.assertEqual(
            _build_max_memory(
                fake_torch_2gpu,
                {"gpu0_max_memory_gib": 5},
                "balanced",
            ),
            {0: "5GiB", 1: "13GiB"},
        )
        self.assertIsNone(
            _build_max_memory(
                fake_torch_2gpu,
                {"max_memory": explicit, "gpu0_max_memory_gib": 5},
                "cuda:0",
            )
        )

        fake_torch_t4 = types.ModuleType("torch")
        fake_torch_t4.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=lambda idx: types.SimpleNamespace(
                total_memory=int(14.56 * (1024**3))
            ),
        )
        self.assertEqual(
            _build_max_memory(fake_torch_t4, {}, "balanced_low_0"),
            {0: "6GiB", 1: "13GiB"},
        )

        fake_torch_small = types.ModuleType("torch")
        fake_torch_small.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=lambda idx: types.SimpleNamespace(
                total_memory=8 * (1024**3)
            ),
        )
        self.assertEqual(
            _build_max_memory(fake_torch_small, {}, "balanced_low_0"),
            {0: "6GiB", 1: "7GiB"},
        )

        fake_torch_tiny = types.ModuleType("torch")
        fake_torch_tiny.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=lambda idx: types.SimpleNamespace(
                total_memory=int(1.5 * (1024**3))
            ),
        )
        self.assertEqual(
            _build_max_memory(fake_torch_tiny, {}, "balanced_low_0"),
            {0: "1GiB", 1: "1GiB"},
        )

        fake_torch_1gpu = types.ModuleType("torch")
        fake_torch_1gpu.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
        )
        self.assertIsNone(_build_max_memory(fake_torch_1gpu, {}, "balanced_low_0"))
        self.assertIsNone(_build_max_memory(fake_torch_cpu, {}, "balanced_low_0"))

        recorded: dict = {"model_kwargs": []}

        class _FakeModel:
            @classmethod
            def from_pretrained(cls, hf_id: str, **kwargs: object) -> object:
                recorded["model_kwargs"].append((hf_id, kwargs))
                return object()

        class _FakeProc:
            @classmethod
            def from_pretrained(cls, hf_id: str) -> object:
                return object()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen3VLForConditionalGeneration = _FakeModel
        fake_transformers.AutoModelForImageTextToText = _FakeModel
        fake_transformers.AutoProcessor = _FakeProc
        fake_qwen_utils = types.ModuleType("qwen_vl_utils")
        fake_qwen_utils.process_vision_info = lambda *a, **kw: (None, None, {})

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch_2gpu,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            runner = Qwen3VLRunner(
                {
                    "hf_id": "Qwen/Qwen3-VL-4B-Instruct",
                    "dtype": "float16",
                    "attn_implementation": "sdpa",
                    "device_map": "balanced_low_0",
                }
            )
            runner._load_hf_backend()
            self.assertEqual(len(recorded["model_kwargs"]), 1)
            _, mk = recorded["model_kwargs"][0]
            self.assertEqual(mk["device_map"], "balanced_low_0")
            self.assertEqual(mk["max_memory"], {0: "6GiB", 1: "13GiB"})

    def test_qwen_runner_target_crop_multimodal_and_answers_ok(self) -> None:
        item = _make_item("vid1_O1_t48_P1", "vid1")
        frames = ["frame_0", "frame_24", "frame_48"]
        cfg = {
            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
            "dtype": "float16",
            "attn_implementation": "sdpa",
            "max_new_tokens_tier1": 448,
            "max_new_tokens_tier2": 896,
        }

        class _CropAwareBackend:
            def __init__(self, flat_json: bool = False) -> None:
                self.flat_json = flat_json
                self.cache_calls: list[dict] = []
                self.generate_calls: list[dict] = []

            def prepare_video_cache(
                self,
                frames: list,
                sample_fps: float = 1.0,
                target_crop: object = None,
            ) -> dict:
                self.cache_calls.append(
                    {
                        "frames": frames,
                        "sample_fps": sample_fps,
                        "target_crop": target_crop,
                    }
                )
                return {"target_crop": target_crop, "n_frames": len(frames)}

            def generate(
                self,
                frames: list,
                messages: list[dict],
                max_new_tokens: int,
                video_cache: object = None,
            ) -> str:
                self.generate_calls.append(
                    {
                        "frames": frames,
                        "messages": messages,
                        "max_new_tokens": max_new_tokens,
                        "video_cache": video_cache,
                    }
                )
                last_text = messages[-1]["content"][-1]["text"]
                if "B1_P_zone" in last_text:
                    if self.flat_json:
                        return json.dumps(
                            {
                                "B1_P_zone": "A",
                                "B2_Q_zone": "B",
                                "B3_reality_match": "NO",
                                "B4_search_zone": "A",
                                "m1": "null",
                                "m2": "update",
                                "m12": "null",
                                "m21": "disappear",
                                "mc": "null",
                            }
                        )
                    return _valid_t2_json()
                if self.flat_json:
                    return json.dumps(
                        {
                            "P1_cur": "B",
                            "P2_old": "A",
                            "P3_mover": "BLUE",
                            "P4_saw": "NO",
                        }
                    )
                return _valid_t1_json("CROP_T1")

        chained_backend = _CropAwareBackend(flat_json=False)
        runner_chained = Qwen3VLRunner(cfg, backend=chained_backend)
        res_chained = runner_chained.run_item(
            frames,
            item,
            mode="chained",
            target_crop="PIL_CROP_OBJ",
        )
        self.assertEqual(len(chained_backend.cache_calls), 1)
        self.assertEqual(chained_backend.cache_calls[0]["target_crop"], "PIL_CROP_OBJ")
        t1_msgs = chained_backend.generate_calls[0]["messages"]
        self.assertEqual(t1_msgs[0]["content"][0], {"type": "image", "image": "PIL_CROP_OBJ"})
        self.assertEqual(t1_msgs[0]["content"][1], {"type": "video", "video": frames})
        t2_msgs = chained_backend.generate_calls[1]["messages"]
        self.assertEqual(len(t2_msgs), 3)
        self.assertEqual(t2_msgs[0]["content"][0], {"type": "image", "image": "PIL_CROP_OBJ"})
        self.assertEqual(t2_msgs[0]["content"][1], {"type": "video", "video": frames})
        self.assertEqual(len(t2_msgs[2]["content"]), 1)
        self.assertEqual(t2_msgs[2]["content"][0]["type"], "text")
        self.assertIn("FIRST image", res_chained[0]["prompt"])
        self.assertIn("FIRST image", res_chained[1]["prompt"])
        self.assertTrue(res_chained[0]["parse_ok"])
        self.assertTrue(res_chained[0]["answers_ok"])
        self.assertTrue(res_chained[1]["parse_ok"])
        self.assertTrue(res_chained[1]["answers_ok"])

        direct_backend = _CropAwareBackend(flat_json=True)
        runner_direct = Qwen3VLRunner(cfg, backend=direct_backend)
        res_direct = runner_direct.run_item(
            frames,
            item,
            mode="direct",
            target_crop="PIL_CROP_OBJ",
        )
        d_t2_msgs = direct_backend.generate_calls[1]["messages"]
        self.assertEqual(len(d_t2_msgs), 1)
        self.assertEqual(d_t2_msgs[0]["content"][0], {"type": "image", "image": "PIL_CROP_OBJ"})
        self.assertEqual(d_t2_msgs[0]["content"][1], {"type": "video", "video": frames})
        self.assertFalse(res_direct[0]["parse_ok"])
        self.assertTrue(res_direct[0]["answers_ok"])
        self.assertFalse(res_direct[1]["parse_ok"])
        self.assertTrue(res_direct[1]["answers_ok"])

        no_crop_backend = _MockBackend()
        runner_no_crop = Qwen3VLRunner(cfg, backend=no_crop_backend)
        res_no_crop = runner_no_crop.run_item(frames, item, mode="direct")
        self.assertEqual(no_crop_backend.generate_calls[0]["messages"][0]["content"][0]["type"], "video")
        self.assertNotIn("FIRST image", res_no_crop[0]["prompt"])
        self.assertNotIn("FIRST image", res_no_crop[1]["prompt"])
        self.assertTrue(res_no_crop[0]["answers_ok"])
        self.assertTrue(res_no_crop[1]["answers_ok"])

    def test_qwen_runner_hf_target_crop_inference_mode_device_map_and_legacy_cache(
        self,
    ) -> None:
        recorded: dict = {
            "inference_mode_entered": 0,
            "no_grad_entered": 0,
            "processor_calls": [],
            "moved_devices": [],
            "pvi_calls": [],
        }

        class _TrackCtx:
            def __init__(self, key: str) -> None:
                self.key = key

            def __enter__(self) -> None:
                recorded[self.key] += 1

            def __exit__(self, *args: object) -> bool:
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "TORCH_FLOAT16"
        fake_torch.float32 = "TORCH_FLOAT32"
        fake_torch.inference_mode = lambda: _TrackCtx("inference_mode_entered")
        fake_torch.no_grad = lambda: _TrackCtx("no_grad_entered")

        class _ShardedFakeModel:
            device = "cpu"
            hf_device_map = {"model.layers.0": 1, "model.visual": 0}

            def generate(self, **kwargs: object) -> _FakeTensor:
                return _FakeTensor([[1, 2, 3, 9, 10]])

        class _FakeQwen3VL:
            @classmethod
            def from_pretrained(cls, hf_id: str, **kwargs: object) -> _ShardedFakeModel:
                return _ShardedFakeModel()

        class _RecordingBatch(_FakeBatch):
            def to(self, device: str) -> "_RecordingBatch":
                recorded["moved_devices"].append(device)
                return super().to(device)

        class _FakeProcessorObj:
            def apply_chat_template(
                self,
                messages: list[dict],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                return "<prompt>"

            def __call__(self, **kwargs: object) -> _RecordingBatch:
                recorded["processor_calls"].append(kwargs)
                return _RecordingBatch({"input_ids": _FakeTensor([[1, 2, 3]])})

            def batch_decode(
                self,
                seqs: object,
                skip_special_tokens: bool = True,
                clean_up_tokenization_spaces: bool = False,
            ) -> list[str]:
                return [_valid_t1_json("SHARDED_T1")]

        class _FakeAutoProcessor:
            @classmethod
            def from_pretrained(cls, hf_id: str) -> _FakeProcessorObj:
                return _FakeProcessorObj()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen3VLForConditionalGeneration = _FakeQwen3VL
        fake_transformers.AutoModelForImageTextToText = _FakeQwen3VL
        fake_transformers.AutoProcessor = _FakeAutoProcessor

        fake_qwen_utils = types.ModuleType("qwen_vl_utils")

        def _fake_pvi(
            messages: list[dict],
            image_patch_size: int = 16,
            return_video_kwargs: bool = True,
            return_video_metadata: bool = True,
        ) -> tuple:
            recorded["pvi_calls"].append(messages)
            content = messages[0]["content"]
            has_img = any(block.get("type") == "image" for block in content)
            img_out = ["CROP_TENSOR"] if has_img else None
            return img_out, [("VID_TENSOR", {"fps": 1.0})], {"fps": [1.0]}

        fake_qwen_utils.process_vision_info = _fake_pvi

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            runner = Qwen3VLRunner(
                {
                    "hf_id": "Qwen/Qwen3-VL-4B-Instruct",
                    "dtype": "float16",
                    "attn_implementation": "sdpa",
                    "device_map": "auto",
                }
            )
            cache = runner.prepare_video_cache(
                ["img1", "img2"],
                sample_fps=1.0,
                target_crop="PIL_CROP",
            )
            self.assertEqual(
                cache,
                (["CROP_TENSOR"], ["VID_TENSOR"], [{"fps": 1.0}], {"fps": [1.0]}),
            )
            pvi_content = recorded["pvi_calls"][0][0]["content"]
            self.assertEqual(pvi_content[0], {"type": "image", "image": "PIL_CROP"})
            self.assertEqual(pvi_content[1]["type"], "video")

            out = runner.generate_turn(
                frames=["img1", "img2"],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "PIL_CROP"},
                            {"type": "video", "video": ["img1", "img2"]},
                            {"type": "text", "text": "hi"},
                        ],
                    }
                ],
                max_new_tokens=64,
                video_cache=cache,
                target_crop="PIL_CROP",
            )
            self.assertIn("SHARDED_T1", out)
            self.assertEqual(recorded["inference_mode_entered"], 1)
            self.assertEqual(recorded["no_grad_entered"], 0)
            self.assertEqual(recorded["moved_devices"], ["cuda:0"])
            self.assertEqual(recorded["processor_calls"][0]["images"], ["CROP_TENSOR"])
            self.assertEqual(recorded["processor_calls"][0]["videos"], ["VID_TENSOR"])

            legacy_cache = (["VID_TENSOR"], [{"fps": 1.0}], {"fps": [1.0]})
            runner.generate_turn(
                frames=["img1", "img2"],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": ["img1", "img2"]},
                            {"type": "text", "text": "hi"},
                        ],
                    }
                ],
                max_new_tokens=64,
                video_cache=legacy_cache,
            )
            self.assertNotIn("images", recorded["processor_calls"][1])
            self.assertEqual(recorded["processor_calls"][1]["videos"], ["VID_TENSOR"])

            runner.generate_turn(
                frames=["img1", "img2"],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "PIL_CROP_2"},
                            {"type": "video", "video": ["img1", "img2"]},
                            {"type": "text", "text": "hi"},
                        ],
                    }
                ],
                max_new_tokens=64,
                video_cache=None,
                target_crop="PIL_CROP_2",
            )
            self.assertEqual(recorded["processor_calls"][2]["images"], ["CROP_TENSOR"])
            self.assertEqual(
                recorded["pvi_calls"][-1][0]["content"][0],
                {"type": "image", "image": "PIL_CROP_2"},
            )

    def test_generate_turn_image_alignment_video_kwargs_lock_and_finally_cleanup(
        self,
    ) -> None:
        recorded: dict = {
            "pvi_calls": [],
            "processor_calls": [],
            "raise_in_processor": False,
        }

        class _NoOpCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: object) -> bool:
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.float16 = "TORCH_FLOAT16"
        fake_torch.float32 = "TORCH_FLOAT32"
        fake_torch.inference_mode = lambda: _NoOpCtx()

        class _FakeModel:
            device = "cuda:0"

            def generate(self, **kwargs: object) -> _FakeTensor:
                return _FakeTensor([[1, 2, 3, 7, 8]])

        class _FakeQwen3VL:
            @classmethod
            def from_pretrained(cls, hf_id: str, **kwargs: object) -> _FakeModel:
                return _FakeModel()

        class _FakeProc:
            def apply_chat_template(
                self,
                messages: list[dict],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                return "<prompt>"

            def __call__(self, **kwargs: object) -> _FakeBatch:
                if recorded["raise_in_processor"]:
                    raise RuntimeError("processor boom")
                recorded["processor_calls"].append(kwargs)
                return _FakeBatch({"input_ids": _FakeTensor([[1, 2, 3]])})

            def batch_decode(
                self,
                seqs: object,
                skip_special_tokens: bool = True,
                clean_up_tokenization_spaces: bool = False,
            ) -> list[str]:
                return [_valid_t1_json("ALIGN_T1")]

        class _FakeAutoProc:
            @classmethod
            def from_pretrained(cls, hf_id: str) -> _FakeProc:
                return _FakeProc()

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.Qwen3VLForConditionalGeneration = _FakeQwen3VL
        fake_transformers.AutoModelForImageTextToText = _FakeQwen3VL
        fake_transformers.AutoProcessor = _FakeAutoProc

        fake_qwen_utils = types.ModuleType("qwen_vl_utils")

        def _fake_pvi(
            messages: list[dict],
            image_patch_size: int = 16,
            return_video_kwargs: bool = True,
            return_video_metadata: bool = True,
        ) -> tuple:
            recorded["pvi_calls"].append(messages)
            content = messages[0]["content"]
            img_blocks = [b for b in content if b.get("type") == "image"]
            vid_blocks = [b for b in content if b.get("type") == "video"]
            img_out = [f"PROC_{img_blocks[0]['image']}"] if img_blocks else None
            vid_out = [("VID_TENSOR", {"fps": 1.0})] if vid_blocks else None
            v_kwargs = (
                {"fps": [1.0], "do_sample_frames": True, "do_resize": True}
                if vid_blocks
                else {}
            )
            return img_out, vid_out, v_kwargs

        fake_qwen_utils.process_vision_info = _fake_pvi

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            runner = Qwen3VLRunner(
                {
                    "hf_id": "Qwen/Qwen3-VL-4B-Instruct",
                    "dtype": "float16",
                    "attn_implementation": "sdpa",
                    "device_map": "auto",
                }
            )
            legacy_3tuple = (
                ["CACHED_VID"],
                [{"fps": 1.0}],
                {"fps": [1.0], "do_sample_frames": True, "do_resize": True},
            )
            msg_with_img = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "MSG_CROP"},
                        {"type": "video", "video": ["f0"]},
                        {"type": "text", "text": "q"},
                    ],
                }
            ]
            runner.generate_turn(
                frames=["f0"],
                messages=msg_with_img,
                max_new_tokens=32,
                video_cache=legacy_3tuple,
                target_crop="ARG_CROP",
            )
            self.assertEqual(len(recorded["pvi_calls"]), 1)
            self.assertEqual(
                recorded["pvi_calls"][0][0]["content"],
                [{"type": "image", "image": "ARG_CROP"}, {"type": "text", "text": ""}],
            )
            pc0 = recorded["processor_calls"][0]
            self.assertEqual(pc0["images"], ["PROC_ARG_CROP"])
            self.assertEqual(pc0["videos"], ["CACHED_VID"])
            self.assertEqual(pc0["fps"], [1.0])
            self.assertFalse(pc0["do_sample_frames"])
            self.assertFalse(pc0["do_resize"])

            video_only_4tuple = (None, ["CACHED_VID"], [{"fps": 1.0}], {"fps": [1.0]})
            runner.generate_turn(
                frames=["f0"],
                messages=msg_with_img,
                max_new_tokens=32,
                video_cache=video_only_4tuple,
                target_crop=None,
            )
            self.assertEqual(len(recorded["pvi_calls"]), 2)
            self.assertEqual(
                recorded["pvi_calls"][1][0]["content"],
                [{"type": "image", "image": "MSG_CROP"}, {"type": "text", "text": ""}],
            )
            self.assertEqual(recorded["processor_calls"][1]["images"], ["PROC_MSG_CROP"])

            runner.generate_turn(
                frames=["f0"],
                messages=msg_with_img,
                max_new_tokens=32,
                video_cache=None,
                target_crop=None,
            )
            self.assertEqual(len(recorded["pvi_calls"]), 3)
            self.assertEqual(
                recorded["pvi_calls"][2][0]["content"][0],
                {"type": "image", "image": "MSG_CROP"},
            )
            self.assertEqual(recorded["pvi_calls"][2][0]["content"][1]["type"], "video")
            pc2 = recorded["processor_calls"][2]
            self.assertEqual(pc2["images"], ["PROC_MSG_CROP"])
            self.assertFalse(pc2["do_sample_frames"])
            self.assertFalse(pc2["do_resize"])

            cache_with_img = (["CACHED_IMG"], ["CACHED_VID"], [{"fps": 1.0}], {"fps": [1.0]})
            msg_no_img = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": ["f0"]},
                        {"type": "text", "text": "q"},
                    ],
                }
            ]
            runner.generate_turn(
                frames=["f0"],
                messages=msg_no_img,
                max_new_tokens=32,
                video_cache=cache_with_img,
            )
            self.assertNotIn("images", recorded["processor_calls"][3])

            recorded["raise_in_processor"] = True
            with self.assertRaisesRegex(RuntimeError, "processor boom"):
                runner.generate_turn(
                    frames=["f0"],
                    messages=msg_no_img,
                    max_new_tokens=32,
                    video_cache=cache_with_img,
                )

    def test_select_shard_videos_and_shard_output_path(self) -> None:
        grouped = {
            f"v{i}": [{"item_id": f"v{i}_item", "video_id": f"v{i}"}]
            for i in range(5)
        }
        full_copy = run_eval.select_shard_videos(grouped, 1, 0)
        self.assertEqual(full_copy, grouped)
        self.assertIsNot(full_copy, grouped)

        s0 = run_eval.select_shard_videos(grouped, 2, 0)
        s1 = run_eval.select_shard_videos(grouped, 2, 1)
        self.assertEqual(list(s0.keys()), ["v0", "v2", "v4"])
        self.assertEqual(list(s1.keys()), ["v1", "v3"])
        self.assertEqual(set(s0.keys()) & set(s1.keys()), set())
        self.assertEqual(set(s0.keys()) | set(s1.keys()), set(grouped.keys()))

        three_shards = [run_eval.select_shard_videos(grouped, 3, i) for i in range(3)]
        self.assertEqual([list(s.keys()) for s in three_shards], [["v0", "v3"], ["v1", "v4"], ["v2"]])

        for bad_num, bad_idx in [(0, 0), (-2, 0), (2, -1), (2, 2), (1, 1)]:
            with self.assertRaises(ValueError):
                run_eval.select_shard_videos(grouped, bad_num, bad_idx)

        base = Path("/tmp/out/preds_2b_chained_fps1_max32_full.jsonl")
        self.assertEqual(run_eval.shard_output_path(base, 1, 0), base)
        self.assertEqual(run_eval.shard_output_path(base, 0, 0), base)
        self.assertEqual(
            run_eval.shard_output_path(base, 2, 0),
            Path("/tmp/out/preds_2b_chained_fps1_max32_full_shard0of2.jsonl"),
        )
        self.assertEqual(
            run_eval.shard_output_path(base, 2, 1),
            Path("/tmp/out/preds_2b_chained_fps1_max32_full_shard1of2.jsonl"),
        )

    def test_merge_shard_outputs_dedup_cleanup_and_canonical_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_path = root / "preds_2b_chained_fps1_max32_full.jsonl"
            shard0 = run_eval.shard_output_path(base_path, 2, 0)
            shard1 = run_eval.shard_output_path(base_path, 2, 1)
            missing_shard = root / "preds_missing.jsonl"

            base_path.write_text(
                json.dumps({"item_id": "a", "tier": "tier1", "tag": "CANONICAL"}) + "\n",
                encoding="utf-8",
            )
            shard0.write_text(
                "\n".join(
                    [
                        json.dumps({"item_id": "a", "tier": "tier1", "tag": "SHARD0_DUP"}),
                        "",
                        "{corrupt_json",
                        json.dumps({"item_id": "a", "tier": "tier2", "tag": "SHARD0_NEW"}),
                        json.dumps({"item_id": "a", "tier": "tier2", "tag": "SHARD0_DUP2"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            shard1.write_text(
                "\n".join(
                    [
                        json.dumps({"item_id": "a", "tier": "tier2", "tag": "SHARD1_DUP"}),
                        json.dumps({"item_id": "b", "tier": "tier1", "tag": "SHARD1_T1"}),
                        json.dumps({"item_id": "b", "tier": "tier2", "tag": "SHARD1_T2"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            merged_no_clean = run_eval.merge_shard_outputs(
                base_path,
                [shard0, shard1, missing_shard, base_path],
                cleanup=False,
            )
            self.assertEqual(merged_no_clean, 3)
            self.assertTrue(shard0.is_file())
            self.assertTrue(shard1.is_file())
            self.assertTrue(base_path.is_file())
            rows = [
                json.loads(line)
                for line in base_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [(r["item_id"], r["tier"], r["tag"]) for r in rows],
                [
                    ("a", "tier1", "CANONICAL"),
                    ("a", "tier2", "SHARD0_NEW"),
                    ("b", "tier1", "SHARD1_T1"),
                    ("b", "tier2", "SHARD1_T2"),
                ],
            )

            merged_again = run_eval.merge_shard_outputs(
                base_path,
                [shard0, shard1, base_path],
                cleanup=True,
            )
            self.assertEqual(merged_again, 0)
            self.assertFalse(shard0.exists())
            self.assertFalse(shard1.exists())
            self.assertTrue(base_path.is_file())
            rows_after = [
                json.loads(line)
                for line in base_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows_after), 4)

    def test_parse_args_defaults_and_multigpu_flags_and_main_dispatch(self) -> None:
        args = run_eval.parse_args(["--model", "2b", "--mode", "chained"])
        self.assertEqual(args.width, 640)
        self.assertIsNone(args.device_map)
        self.assertEqual(args.num_shards, 1)
        self.assertEqual(args.shard_idx, 0)
        self.assertFalse(args.multi_gpu)

        args_custom = run_eval.parse_args(
            [
                "--model",
                "4b",
                "--mode",
                "direct",
                "--width",
                "854",
                "--device_map",
                "balanced_low_0",
                "--num_shards",
                "2",
                "--shard_idx",
                "1",
                "--multi_gpu",
            ]
        )
        self.assertEqual(args_custom.width, 854)
        self.assertEqual(args_custom.device_map, "balanced_low_0")
        self.assertEqual(args_custom.num_shards, 2)
        self.assertEqual(args_custom.shard_idx, 1)
        self.assertTrue(args_custom.multi_gpu)

        with self.assertRaises(SystemExit):
            run_eval.parse_args(
                ["--model", "2b", "--mode", "chained", "--device_map", "invalid_map"]
            )

        with patch.object(run_eval, "run_multi_gpu_evaluation") as mock_multi, patch.object(
            run_eval, "run_evaluation"
        ) as mock_single:
            rc = run_eval.main(["--model", "2b", "--mode", "chained", "--multi_gpu"])
            self.assertEqual(rc, 0)
            mock_multi.assert_called_once()
            mock_single.assert_not_called()

        with patch.object(run_eval, "run_multi_gpu_evaluation") as mock_multi, patch.object(
            run_eval, "run_evaluation"
        ) as mock_single:
            rc = run_eval.main(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--multi_gpu",
                    "--num_shards",
                    "2",
                    "--shard_idx",
                    "0",
                ]
            )
            self.assertEqual(rc, 0)
            mock_multi.assert_not_called()
            mock_single.assert_called_once()

        with patch.object(run_eval, "run_multi_gpu_evaluation") as mock_multi, patch.object(
            run_eval, "run_evaluation"
        ) as mock_single:
            rc = run_eval.main(["--model", "2b", "--mode", "chained"])
            self.assertEqual(rc, 0)
            mock_multi.assert_not_called()
            mock_single.assert_called_once()

    def test_run_multi_gpu_evaluation_2gpu_launch_merge_failure_and_single_gpu_fallback(
        self,
    ) -> None:
        fake_torch_2 = types.ModuleType("torch")
        fake_torch_2.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
        )
        with patch.dict(sys.modules, {"torch": fake_torch_2}):
            self.assertEqual(run_eval._detect_cuda_device_count(), 2)

        fake_torch_0 = types.ModuleType("torch")
        fake_torch_0.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            device_count=lambda: 2,
        )
        with patch.dict(sys.modules, {"torch": fake_torch_0}):
            self.assertEqual(run_eval._detect_cuda_device_count(), 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir(parents=True, exist_ok=True)
            base_path = out_dir / "preds_2b_chained_fps1_max32_last.jsonl"
            spawned: list[tuple[list[str], dict[str, str]]] = []

            class _FakeProc:
                def __init__(self, rc: int) -> None:
                    self._rc = rc

                def wait(self) -> int:
                    return self._rc

            def _make_popen(rc_by_shard: dict[int, int]):
                def _popen(cmd: list[str], env: dict[str, str]) -> _FakeProc:
                    spawned.append((list(cmd), dict(env)))
                    idx_pos = cmd.index("--shard_idx")
                    s_idx = int(cmd[idx_pos + 1])
                    n_pos = cmd.index("--num_shards")
                    n_shards = int(cmd[n_pos + 1])
                    sp = run_eval.shard_output_path(base_path, n_shards, s_idx)
                    sp.write_text(
                        json.dumps({"item_id": f"item_s{s_idx}", "tier": "tier1"}) + "\n",
                        encoding="utf-8",
                    )
                    return _FakeProc(rc_by_shard[s_idx])

                return _popen

            args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--last_only",
                    "--limit_videos",
                    "4",
                    "--width",
                    "640",
                    "--local_video_dir",
                    "/tmp/vids",
                    "--tmp_dir",
                    "/tmp/work",
                    "--fail_fast",
                    "--multi_gpu",
                    "--out_dir",
                    str(out_dir),
                ]
            )
            clean_env = {
                k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"
            }
            with patch.dict(os.environ, clean_env, clear=True):
                result_path = run_eval.run_multi_gpu_evaluation(
                    args,
                    gpu_count=2,
                    popen_factory=_make_popen({0: 0, 1: 0}),
                )

            self.assertEqual(result_path, base_path)
            self.assertEqual(len(spawned), 2)
            for i, (cmd, env) in enumerate(spawned):
                self.assertEqual(cmd[0], sys.executable)
                self.assertEqual(Path(cmd[1]).resolve(), Path(run_eval.__file__).resolve())
                self.assertNotIn("--multi_gpu", cmd)
                self.assertEqual(cmd[cmd.index("--num_shards") + 1], "2")
                self.assertEqual(cmd[cmd.index("--shard_idx") + 1], str(i))
                self.assertEqual(cmd[cmd.index("--device_map") + 1], "cuda:0")
                self.assertIn("--last_only", cmd)
                self.assertIn("--fail_fast", cmd)
                self.assertEqual(cmd[cmd.index("--limit_videos") + 1], "4")
                self.assertEqual(cmd[cmd.index("--local_video_dir") + 1], "/tmp/vids")
                self.assertEqual(cmd[cmd.index("--tmp_dir") + 1], "/tmp/work")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(i))
                self.assertEqual(
                    env["PYTORCH_CUDA_ALLOC_CONF"],
                    "expandable_segments:True",
                )

            merged_rows = [
                json.loads(line)
                for line in base_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [(r["item_id"], r["tier"]) for r in merged_rows],
                [("item_s0", "tier1"), ("item_s1", "tier1")],
            )
            self.assertFalse(run_eval.shard_output_path(base_path, 2, 0).exists())
            self.assertFalse(run_eval.shard_output_path(base_path, 2, 1).exists())

            spawned.clear()
            base_path.unlink()
            args_explicit_dm = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--last_only",
                    "--device_map",
                    "balanced_low_0",
                    "--multi_gpu",
                    "--out_dir",
                    str(out_dir),
                ]
            )
            with self.assertRaisesRegex(RuntimeError, "shard 1.*2|1.*2"):
                run_eval.run_multi_gpu_evaluation(
                    args_explicit_dm,
                    gpu_count=2,
                    popen_factory=_make_popen({0: 0, 1: 2}),
                )
            self.assertEqual(
                spawned[0][0][spawned[0][0].index("--device_map") + 1],
                "balanced_low_0",
            )
            self.assertTrue(run_eval.shard_output_path(base_path, 2, 0).is_file())
            self.assertTrue(run_eval.shard_output_path(base_path, 2, 1).is_file())
            partial_merged = [
                json.loads(line)
                for line in base_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(partial_merged), 2)

            with patch.object(
                run_eval, "run_evaluation", return_value=base_path
            ) as mock_single:
                out_1 = run_eval.run_multi_gpu_evaluation(args, gpu_count=1)
                self.assertEqual(out_1, base_path)
                mock_single.assert_called_once_with(args)

            with patch.object(
                run_eval, "run_evaluation", return_value=base_path
            ) as mock_single:
                out_0 = run_eval.run_multi_gpu_evaluation(args, gpu_count=0)
                self.assertEqual(out_0, base_path)
                mock_single.assert_called_once_with(args)

    def test_run_evaluation_crop_extractor_align_height_device_map_and_shard_resume(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items_path = root / "items.jsonl"
            out_dir = root / "outputs"
            ds_cfg_path = root / "datasets.json"
            model_cfg_path = root / "models.json"
            lease_dir = root / "leased"

            ds_cfg_path.write_text(
                json.dumps(
                    {
                        "repo_video": "NamKhanhDoan/TBD",
                        "video_path_template": "videos/{video_id}_kinect.mp4",
                        "source_fps": 24.0,
                        "tmp_video_dir": str(lease_dir),
                    }
                ),
                encoding="utf-8",
            )
            model_cfg_path.write_text(
                json.dumps(
                    {
                        "2b": {
                            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                            "dtype": "float16",
                            "attn_implementation": "sdpa",
                            "load_in_4bit": False,
                            "device_map": "auto",
                            "max_new_tokens_tier1": 448,
                            "max_new_tokens_tier2": 896,
                            "image_patch_size": 16,
                        }
                    }
                ),
                encoding="utf-8",
            )
            items = [
                _make_item("v0_i1", "v0", split="test", t_ask=24),
                _make_item("v1_i1", "v1", split="test", t_ask=24),
                _make_item("v2_i1", "v2", split="test", t_ask=24),
                _make_item("v3_i1", "v3", split="test", t_ask=24),
            ]
            items_path.write_text(
                "\n".join(json.dumps(it) for it in items) + "\n",
                encoding="utf-8",
            )

            class _SimpleLease:
                def __init__(self, video_id: str) -> None:
                    self.path = lease_dir / f"{video_id}.mp4"

                def __enter__(self) -> Path:
                    lease_dir.mkdir(parents=True, exist_ok=True)
                    self.path.write_bytes(b"mp4")
                    return self.path

                def __exit__(self, *args: object) -> bool:
                    if self.path.exists():
                        self.path.unlink()
                    return False

            extractor_calls: list[dict] = []

            def _aligned_extractor(
                video_path: Path,
                item: dict,
                frame_indices: list[int],
                width: int = 854,
                align_height_to: int | None = None,
            ) -> list:
                extractor_calls.append(
                    {
                        "item_id": item["item_id"],
                        "width": width,
                        "align_height_to": align_height_to,
                    }
                )
                return [f"f_{i}" for i in frame_indices]

            crop_calls: list[str] = []

            def _fake_crop_extractor(video_path: Path, item: dict) -> object:
                crop_calls.append(item["item_id"])
                return "CROP_OBJ" if item["item_id"] == "v0_i1" else None

            received_crops: list[tuple[str, object]] = []

            class _CapturingRunner:
                def run_item(
                    self,
                    frames: list,
                    item: dict,
                    mode: str,
                    completed_tiers: set[str] | None = None,
                    sample_fps: float = 1.0,
                    target_crop: object = None,
                ) -> list[dict]:
                    received_crops.append((item["item_id"], target_crop))
                    done = completed_tiers or set()
                    out = []
                    if "tier1" not in done:
                        out.append(
                            {
                                "tier": "tier1",
                                "prompt": "p1",
                                "raw_text": "r1",
                                "parsed": {"P1_cur": {"reason": "", "answer": "B"}},
                                "parse_ok": False,
                                "answers_ok": True,
                                "parse_errors": ["missing reason"],
                            }
                        )
                    if "tier2" not in done:
                        out.append(
                            {
                                "tier": "tier2",
                                "prompt": "p2",
                                "raw_text": "r2",
                                "parsed": {"B1_P_zone": {"reason": "ok", "answer": "A"}},
                                "parse_ok": True,
                                "answers_ok": True,
                                "parse_errors": [],
                            }
                        )
                    return out

            args_s0 = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--splits",
                    "test",
                    "--limit_videos",
                    "3",
                    "--num_shards",
                    "2",
                    "--shard_idx",
                    "0",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            base_out = out_dir / "preds_2b_direct_fps1_max32_full.jsonl"
            shard0_out = run_eval.shard_output_path(base_out, 2, 0)
            base_out.write_text(
                json.dumps({"item_id": "v0_i1", "tier": "tier1", "parsed": {}}) + "\n",
                encoding="utf-8",
            )
            shard0_out.write_text(
                json.dumps({"item_id": "v2_i1", "tier": "tier1", "parsed": {}})
                + "\n"
                + json.dumps({"item_id": "v2_i1", "tier": "tier2", "parsed": {}})
                + "\n",
                encoding="utf-8",
            )

            write_path = run_eval.run_evaluation(
                args_s0,
                runner=_CapturingRunner(),
                frame_extractor=_aligned_extractor,
                lease_factory=_SimpleLease,
                crop_extractor=_fake_crop_extractor,
            )
            self.assertEqual(write_path, shard0_out)
            self.assertEqual(extractor_calls, [{"item_id": "v0_i1", "width": 640, "align_height_to": 32}])
            self.assertEqual(crop_calls, ["v0_i1"])
            self.assertEqual(received_crops, [("v0_i1", "CROP_OBJ")])

            s0_rows = [
                json.loads(line)
                for line in shard0_out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            new_row = next(r for r in s0_rows if r["item_id"] == "v0_i1" and r["tier"] == "tier2")
            self.assertTrue(new_row["has_target_crop"])
            self.assertTrue(new_row["answers_ok"])
            self.assertTrue(new_row["parse_ok"])

            received_crops.clear()
            args_s1 = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--splits",
                    "test",
                    "--limit_videos",
                    "3",
                    "--num_shards",
                    "2",
                    "--shard_idx",
                    "1",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            shard1_path = run_eval.run_evaluation(
                args_s1,
                runner=_CapturingRunner(),
                frame_extractor=_aligned_extractor,
                lease_factory=_SimpleLease,
                crop_extractor=_fake_crop_extractor,
            )
            self.assertEqual(shard1_path, run_eval.shard_output_path(base_out, 2, 1))
            self.assertEqual(received_crops, [("v1_i1", None)])
            s1_rows = [
                json.loads(line)
                for line in shard1_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(s1_rows), 2)
            t1_s1 = next(r for r in s1_rows if r["tier"] == "tier1")
            self.assertFalse(t1_s1["parse_ok"])
            self.assertTrue(t1_s1["answers_ok"])
            self.assertFalse(t1_s1["has_target_crop"])

            captured_cfg: dict = {}

            class _LegacyMockRunner:
                def __init__(self, cfg: dict) -> None:
                    captured_cfg.update(cfg)

                def run_item(
                    self,
                    frames: list,
                    item: dict,
                    mode: str,
                    completed_tiers: set[str] | None = None,
                ) -> list[dict]:
                    return [
                        {
                            "tier": "tier1",
                            "prompt": "p",
                            "raw_text": "r",
                            "parsed": {},
                            "parse_ok": True,
                            "parse_errors": [],
                        },
                        {
                            "tier": "tier2",
                            "prompt": "p",
                            "raw_text": "r",
                            "parsed": {},
                            "parse_ok": True,
                            "parse_errors": [],
                        },
                    ]

            args_dm = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--device_map",
                    "balanced_low_0",
                    "--limit_videos",
                    "1",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(root / "out_dm"),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            with patch.object(run_eval, "Qwen3VLRunner", _LegacyMockRunner):
                dm_out = run_eval.run_evaluation(
                    args_dm,
                    frame_extractor=_aligned_extractor,
                    lease_factory=_SimpleLease,
                    crop_extractor=_fake_crop_extractor,
                )
            self.assertEqual(captured_cfg.get("device_map"), "balanced_low_0")
            dm_rows = [
                json.loads(line)
                for line in dm_out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(dm_rows), 2)
            self.assertTrue(all(r["answers_ok"] for r in dm_rows))
            self.assertTrue(all(r["has_target_crop"] for r in dm_rows))

            default_frame_calls: list[dict] = []
            default_crop_calls: list[str] = []

            def _patched_frames(
                video_path: Path,
                item: dict,
                frame_indices: list[int],
                width: int = 854,
                align_height_to: int | None = None,
            ) -> list:
                default_frame_calls.append(
                    {"width": width, "align_height_to": align_height_to}
                )
                return ["f0"]

            def _patched_crop(video_path: Path, item: dict) -> object:
                default_crop_calls.append(item["item_id"])
                return "DEFAULT_CROP"

            args_def = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--limit_videos",
                    "1",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(root / "out_def"),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            with patch.object(
                run_eval, "extract_and_draw_frames", _patched_frames
            ), patch.object(
                run_eval, "extract_target_object_crop", _patched_crop
            ):
                def_out = run_eval.run_evaluation(
                    args_def,
                    runner=_CapturingRunner(),
                    lease_factory=_SimpleLease,
                )
            self.assertEqual(
                default_frame_calls, [{"width": 640, "align_height_to": 32}]
            )
            self.assertEqual(default_crop_calls, ["v0_i1"])
            def_rows = [
                json.loads(line)
                for line in def_out.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(all(r["has_target_crop"] for r in def_rows))

            no_nl_base = root / "no_nl.jsonl"
            no_nl_shard = root / "no_nl_shard0of2.jsonl"
            no_nl_base.write_text(
                json.dumps({"item_id": "x1", "tier": "tier1"}),
                encoding="utf-8",
            )
            no_nl_shard.write_text(
                json.dumps({"item_id": "x1", "tier": "tier2"}) + "\n",
                encoding="utf-8",
            )
            added = run_eval.merge_shard_outputs(no_nl_base, [no_nl_shard], cleanup=True)
            self.assertEqual(added, 1)
            no_nl_rows = [
                json.loads(line)
                for line in no_nl_base.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [(r["item_id"], r["tier"]) for r in no_nl_rows],
                [("x1", "tier1"), ("x1", "tier2")],
            )

    def test_resolve_visible_gpu_tokens_and_cuda_visible_devices_inheritance(
        self,
    ) -> None:
        self.assertEqual(run_eval._resolve_visible_gpu_tokens(2, None), ["0", "1"])
        self.assertEqual(run_eval._resolve_visible_gpu_tokens(2, ""), ["0", "1"])
        self.assertEqual(run_eval._resolve_visible_gpu_tokens(2, "1,3"), ["1", "3"])
        self.assertEqual(
            run_eval._resolve_visible_gpu_tokens(2, " 1 , , 3 , 5 "),
            ["1", "3"],
        )
        self.assertEqual(
            run_eval._resolve_visible_gpu_tokens(2, "GPU-aaa,GPU-bbb"),
            ["GPU-aaa", "GPU-bbb"],
        )
        self.assertEqual(run_eval._resolve_visible_gpu_tokens(2, "2"), ["0", "1"])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--multi_gpu",
                    "--out_dir",
                    str(out_dir),
                ]
            )

            class _OkProc:
                def wait(self) -> int:
                    return 0

            for env_in, expected in [
                (None, ["0", "1"]),
                ("1,3", ["1", "3"]),
                ("GPU-aaa,GPU-bbb", ["GPU-aaa", "GPU-bbb"]),
            ]:
                seen_devs: list[str] = []

                def _popen(cmd: list[str], env: dict[str, str]) -> _OkProc:
                    seen_devs.append(env["CUDA_VISIBLE_DEVICES"])
                    return _OkProc()

                base_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k != "CUDA_VISIBLE_DEVICES"
                }
                if env_in is not None:
                    base_env["CUDA_VISIBLE_DEVICES"] = env_in
                with patch.dict(os.environ, base_env, clear=True):
                    run_eval.run_multi_gpu_evaluation(
                        args,
                        gpu_count=2,
                        popen_factory=_popen,
                    )
                self.assertEqual(seen_devs, expected)

    def test_run_multi_gpu_terminates_workers_on_interrupt_and_spawn_error(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--multi_gpu",
                    "--out_dir",
                    str(out_dir),
                ]
            )

            class _InterruptProc:
                def __init__(self, raise_kb: bool, timeout_on_cleanup: bool = False) -> None:
                    self.raise_kb = raise_kb
                    self.timeout_on_cleanup = timeout_on_cleanup
                    self.terminated = False
                    self.killed = False
                    self.wait_calls = 0

                def terminate(self) -> None:
                    self.terminated = True

                def kill(self) -> None:
                    self.killed = True

                def wait(self, timeout: float | None = None) -> int:
                    self.wait_calls += 1
                    if self.raise_kb and not self.terminated:
                        raise KeyboardInterrupt()
                    if timeout is not None and self.timeout_on_cleanup and not self.killed:
                        raise TimeoutError("still running")
                    return 0

            kb_procs = [
                _InterruptProc(raise_kb=True, timeout_on_cleanup=False),
                _InterruptProc(raise_kb=False, timeout_on_cleanup=True),
            ]
            kb_iter = iter(kb_procs)
            with self.assertRaises(KeyboardInterrupt):
                run_eval.run_multi_gpu_evaluation(
                    args,
                    gpu_count=2,
                    popen_factory=lambda cmd, env: next(kb_iter),
                )
            self.assertTrue(kb_procs[0].terminated)
            self.assertTrue(kb_procs[1].terminated)
            self.assertFalse(kb_procs[0].killed)
            self.assertTrue(kb_procs[1].killed)

            spawn_procs: list[_InterruptProc] = []

            def _flaky_spawn(cmd: list[str], env: dict[str, str]) -> _InterruptProc:
                if len(spawn_procs) == 1:
                    raise OSError("spawn failed")
                p = _InterruptProc(raise_kb=False)
                spawn_procs.append(p)
                return p

            with self.assertRaisesRegex(OSError, "spawn failed"):
                run_eval.run_multi_gpu_evaluation(
                    args,
                    gpu_count=2,
                    popen_factory=_flaky_spawn,
                )
            self.assertEqual(len(spawn_procs), 1)
            self.assertTrue(spawn_procs[0].terminated)

    def test_resume_without_trailing_newline_crop_errors_and_invalid_shard_upfront(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items_path = root / "items.jsonl"
            out_dir = root / "outputs"
            ds_cfg_path = root / "datasets.json"
            model_cfg_path = root / "models.json"
            lease_dir = root / "leased"

            ds_cfg_path.write_text(
                json.dumps(
                    {
                        "repo_video": "NamKhanhDoan/TBD",
                        "video_path_template": "videos/{video_id}_kinect.mp4",
                        "source_fps": 24.0,
                        "tmp_video_dir": str(lease_dir),
                    }
                ),
                encoding="utf-8",
            )
            model_cfg_path.write_text(
                json.dumps(
                    {
                        "2b": {
                            "hf_id": "Qwen/Qwen3-VL-2B-Instruct",
                            "dtype": "float16",
                            "attn_implementation": "sdpa",
                            "load_in_4bit": False,
                            "device_map": "auto",
                            "max_new_tokens_tier1": 448,
                            "max_new_tokens_tier2": 896,
                            "image_patch_size": 16,
                        }
                    }
                ),
                encoding="utf-8",
            )
            items = [
                _make_item("v0_bad", "v0", split="test", t_ask=24),
                _make_item("v0_ok", "v0", split="test", t_ask=24),
            ]
            items_path.write_text(
                "\n".join(json.dumps(it) for it in items) + "\n",
                encoding="utf-8",
            )

            class _SimpleLease:
                def __init__(self, video_id: str) -> None:
                    self.path = lease_dir / f"{video_id}.mp4"

                def __enter__(self) -> Path:
                    lease_dir.mkdir(parents=True, exist_ok=True)
                    self.path.write_bytes(b"mp4")
                    return self.path

                def __exit__(self, *args: object) -> bool:
                    if self.path.exists():
                        self.path.unlink()
                    return False

            def _ok_frames(
                video_path: Path,
                item: dict,
                frame_indices: list[int],
                width: int = 640,
                align_height_to: int | None = None,
            ) -> list:
                return ["f0"]

            out_dir.mkdir(parents=True, exist_ok=True)
            resume_path = out_dir / "preds_2b_direct_fps1_max32_full.jsonl"
            resume_path.write_text(
                json.dumps({"item_id": "v0_ok", "tier": "tier1", "parsed": {}}),
                encoding="utf-8",
            )
            self.assertTrue(run_eval._needs_leading_newline(resume_path))

            cuda_clears = 0

            def _inc_clear() -> None:
                nonlocal cuda_clears
                cuda_clears += 1

            fake_torch = types.ModuleType("torch")
            fake_torch.cuda = types.SimpleNamespace(
                is_available=lambda: True,
                empty_cache=_inc_clear,
            )

            def _flaky_crop(video_path: Path, item: dict) -> object:
                if item["item_id"] == "v0_bad":
                    raise RuntimeError("crop decode failed")
                return "GOOD_CROP"

            runner = Qwen3VLRunner(
                {"max_new_tokens_tier1": 448, "max_new_tokens_tier2": 896},
                backend=_MockBackend(),
            )
            args_continue = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(out_dir),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            with patch.dict(sys.modules, {"torch": fake_torch}):
                written = run_eval.run_evaluation(
                    args_continue,
                    runner=runner,
                    frame_extractor=_ok_frames,
                    lease_factory=_SimpleLease,
                    crop_extractor=_flaky_crop,
                )
            self.assertEqual(written, resume_path)
            self.assertEqual(cuda_clears, 1)
            raw_lines = resume_path.read_text(encoding="utf-8").splitlines()
            parsed_rows = [json.loads(line) for line in raw_lines if line.strip()]
            self.assertEqual(
                [(r["item_id"], r["tier"]) for r in parsed_rows],
                [("v0_ok", "tier1"), ("v0_ok", "tier2")],
            )
            self.assertTrue(parsed_rows[1]["has_target_crop"])
            self.assertFalse(run_eval._needs_leading_newline(resume_path))

            args_ff = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "direct",
                    "--fail_fast",
                    "--splits",
                    "test",
                    "--items",
                    str(items_path),
                    "--out_dir",
                    str(root / "out_ff"),
                    "--dataset_config",
                    str(ds_cfg_path),
                    "--model_config",
                    str(model_cfg_path),
                ]
            )
            with patch.dict(sys.modules, {"torch": fake_torch}):
                with self.assertRaisesRegex(RuntimeError, "crop decode failed"):
                    run_eval.run_evaluation(
                        args_ff,
                        runner=runner,
                        frame_extractor=_ok_frames,
                        lease_factory=_SimpleLease,
                        crop_extractor=_flaky_crop,
                    )

            bad_shard_args = run_eval.parse_args(
                [
                    "--model",
                    "2b",
                    "--mode",
                    "chained",
                    "--multi_gpu",
                    "--num_shards",
                    "1",
                    "--shard_idx",
                    "1",
                    "--out_dir",
                    str(out_dir),
                ]
            )
            with self.assertRaises(ValueError):
                run_eval.run_multi_gpu_evaluation(bad_shard_args, gpu_count=2)
            with self.assertRaises(ValueError):
                run_eval.run_multi_gpu_evaluation(bad_shard_args, gpu_count=1)
            with self.assertRaises(ValueError):
                run_eval.main(
                    [
                        "--model",
                        "2b",
                        "--mode",
                        "chained",
                        "--multi_gpu",
                        "--num_shards",
                        "1",
                        "--shard_idx",
                        "1",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
