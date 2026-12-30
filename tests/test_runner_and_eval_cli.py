import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import run_eval
from src.models.qwen_vl_runner import Qwen3VLRunner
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
            self.assertEqual(cache, (["VID_TENSOR"], [{"fps": 1.0}], {"fps": [1.0]}))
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
            self.assertEqual(cache_none_meta, (["VID_TENSOR"], None, {}))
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
                "parse_errors",
            }
            for row in rows:
                self.assertEqual(set(row.keys()), required_keys)
                self.assertTrue(row["parse_ok"])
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


if __name__ == "__main__":
    unittest.main()
