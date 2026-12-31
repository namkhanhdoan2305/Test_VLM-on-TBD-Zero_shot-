import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import (
    get_hf_token,
    load_dataset_config,
    load_model_config,
    resolve_split,
)
from src.data.hf_io import VideoLease, download_meta_files, list_video_ids


class TestConfig(unittest.TestCase):
    def test_load_dataset_config_and_split_integrity(self):
        cfg = load_dataset_config("configs/datasets.json")
        self.assertEqual(cfg["repo_video"], "NamKhanhDoan/TBD")
        self.assertEqual(cfg["repo_meta"], "NamKhanhDoan/TBD_v2")
        self.assertEqual(cfg["video_path_template"], "videos/{video_id}_kinect.mp4")
        self.assertEqual(cfg["source_fps"], 24.0)
        self.assertEqual(cfg["frame_width"], 1280)
        self.assertEqual(cfg["frame_height"], 720)
        self.assertEqual(cfg["seed"], 42)
        self.assertEqual(cfg["tmp_video_dir"], "/kaggle/tmp/tbd_videos")
        self.assertEqual(
            cfg["meta_files"],
            [
                "Released/data/vatic_reformat_annotation.zip",
                "Released/mind_classifier/mind_classifier_training_data.zip",
                "Released/data/record_attention_matrix.tar.xz",
            ],
        )
        self.assertEqual(cfg["dev_clips"], ["test1", "test6", "test7"])
        self.assertEqual(len(cfg["test_clips"]), 26)
        self.assertEqual(len(set(cfg["test_clips"])), 26)
        self.assertEqual(len(cfg["train_clips"]), 62)
        self.assertEqual(len(set(cfg["train_clips"])), 62)
        self.assertTrue(set(cfg["test_clips"]).isdisjoint(set(cfg["train_clips"])))
        self.assertTrue(set(cfg["dev_clips"]).issubset(set(cfg["train_clips"])))

    def test_load_model_config_variants_and_invalid_key(self):
        cfg_2b = load_model_config("2b", "configs/models.json")
        self.assertEqual(cfg_2b["hf_id"], "Qwen/Qwen3-VL-2B-Instruct")
        self.assertEqual(cfg_2b["dtype"], "float16")
        self.assertEqual(cfg_2b["attn_implementation"], "sdpa")
        self.assertFalse(cfg_2b["load_in_4bit"])

        cfg_4b = load_model_config("4b", "configs/models.json")
        self.assertEqual(cfg_4b["hf_id"], "Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(cfg_4b["dtype"], "float16")
        self.assertEqual(cfg_4b["attn_implementation"], "sdpa")
        self.assertFalse(cfg_4b["load_in_4bit"])

        cfg_8b = load_model_config("8b", "configs/models.json")
        self.assertEqual(cfg_8b["hf_id"], "Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(cfg_8b["dtype"], "float16")
        self.assertEqual(cfg_8b["attn_implementation"], "sdpa")
        self.assertTrue(cfg_8b["load_in_4bit"])
        self.assertEqual(cfg_8b["bnb_4bit_compute_dtype"], "float16")
        self.assertEqual(cfg_8b["bnb_4bit_quant_type"], "nf4")
        self.assertTrue(cfg_8b["bnb_4bit_use_double_quant"])

        with self.assertRaises(ValueError):
            load_model_config("unknown_model", "configs/models.json")

    def test_model_config_token_limits(self):
        for model_key in ("2b", "4b", "8b"):
            cfg = load_model_config(model_key, "configs/models.json")
            self.assertEqual(cfg["max_new_tokens_tier1"], 448)
            self.assertEqual(cfg["max_new_tokens_tier2"], 896)

    def test_resolve_split_dev_precedence(self):
        cfg = load_dataset_config("configs/datasets.json")
        for clip in ["test1", "test6", "test7"]:
            self.assertEqual(resolve_split(clip, cfg), "dev")
        for clip in cfg["test_clips"]:
            self.assertEqual(resolve_split(clip, cfg), "test")
        for clip in cfg["train_clips"]:
            if clip not in cfg["dev_clips"]:
                self.assertEqual(resolve_split(clip, cfg), "train")
        self.assertEqual(resolve_split("nonexistent_clip", cfg), "unknown")

    def test_get_hf_token_precedence_and_safety(self):
        with patch.dict(os.environ, {"HF_TOKEN": "env_tok"}, clear=True):
            self.assertEqual(get_hf_token("explicit_tok"), "explicit_tok")
            self.assertEqual(get_hf_token(), "env_tok")

        with patch.dict(os.environ, {}, clear=True):
            fake_module = types.ModuleType("kaggle_secrets")

            class FakeClient:
                def get_secret(self, name):
                    if name == "HF_TOKEN":
                        return "kaggle_tok"
                    return None

            fake_module.UserSecretsClient = FakeClient
            with patch.dict(sys.modules, {"kaggle_secrets": fake_module}):
                self.assertEqual(get_hf_token(), "kaggle_tok")

            class BrokenClient:
                def get_secret(self, name):
                    raise RuntimeError("no secret")

            fake_module.UserSecretsClient = BrokenClient
            with patch.dict(sys.modules, {"kaggle_secrets": fake_module}):
                self.assertIsNone(get_hf_token())


class TestHfIo(unittest.TestCase):
    def test_video_lease_downloads_and_cleans_up_on_normal_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            calls = []

            def fake_downloader(repo_id, filename, local_dir, token=None):
                calls.append((repo_id, filename, Path(local_dir), token))
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"video-bytes")
                return str(target)

            leased_path = None
            with VideoLease(
                video_id="test2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp_dir,
                token="tok123",
                downloader=fake_downloader,
                retry_delay=0.0,
            ) as path:
                leased_path = path
                self.assertTrue(path.exists())
                self.assertEqual(path.read_bytes(), b"video-bytes")

            self.assertEqual(len(calls), 1)
            self.assertFalse(leased_path.exists())

    def test_video_lease_cleans_up_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            def fake_downloader(repo_id, filename, local_dir, token=None):
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"video-bytes")
                return str(target)

            leased_path = None
            with self.assertRaises(RuntimeError):
                with VideoLease(
                    video_id="test2",
                    repo_video="NamKhanhDoan/TBD",
                    video_path_template="videos/{video_id}_kinect.mp4",
                    tmp_dir=tmp_dir,
                    downloader=fake_downloader,
                    retry_delay=0.0,
                ) as path:
                    leased_path = path
                    self.assertTrue(path.exists())
                    raise RuntimeError("inference boom")

            self.assertIsNotNone(leased_path)
            self.assertFalse(leased_path.exists())

    def test_video_lease_does_not_delete_local_video_dir_files(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as local_dir:
            local_root = Path(local_dir)
            kinect_file = local_root / "test2_kinect.mp4"
            kinect_file.write_bytes(b"local-kinect")
            plain_file = local_root / "test3.mp4"
            plain_file.write_bytes(b"local-plain")

            def failing_downloader(*args, **kwargs):
                raise AssertionError("downloader should not be called")

            with VideoLease(
                video_id="test2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp,
                local_video_dir=local_root,
                downloader=failing_downloader,
            ) as path:
                self.assertEqual(path, kinect_file)
                self.assertTrue(path.exists())

            self.assertTrue(kinect_file.exists())

            with self.assertRaises(RuntimeError):
                with VideoLease(
                    video_id="test3",
                    repo_video="NamKhanhDoan/TBD",
                    video_path_template="videos/{video_id}_kinect.mp4",
                    tmp_dir=tmp,
                    local_video_dir=local_root,
                    downloader=failing_downloader,
                ) as path:
                    self.assertEqual(path, plain_file)
                    raise RuntimeError("fail after yield")

            self.assertTrue(plain_file.exists())

            template_dir = local_root / "videos"
            template_dir.mkdir(parents=True, exist_ok=True)
            template_file = template_dir / "test4_kinect.mp4"
            template_file.write_bytes(b"local-template")

            with VideoLease(
                video_id="test4",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp,
                local_video_dir=local_root,
                downloader=failing_downloader,
            ) as path:
                self.assertEqual(path, template_file)
                self.assertTrue(path.exists())

            self.assertTrue(template_file.exists())

    def test_video_lease_retries_transient_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            attempts = 0

            def flaky_downloader(repo_id, filename, local_dir, token=None):
                nonlocal attempts
                attempts += 1
                if attempts < 3:
                    raise ConnectionError("transient error")
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"recovered")
                return str(target)

            with VideoLease(
                video_id="test_94342_2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp_dir,
                downloader=flaky_downloader,
                max_retries=3,
                retry_delay=0.0,
            ) as path:
                self.assertEqual(attempts, 3)
                self.assertEqual(path.read_bytes(), b"recovered")

            self.assertFalse(path.exists())
            self.assertEqual(list(tmp_dir.iterdir()), [])

            def always_failing_with_cache(repo_id, filename, local_dir, token=None):
                cache_dir = Path(local_dir) / ".cache" / "huggingface" / "download"
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "partial.incomplete").write_bytes(b"partial")
                raise ConnectionError("permanent failure")

            with self.assertRaises(ConnectionError):
                with VideoLease(
                    video_id="test_94342_2",
                    repo_video="NamKhanhDoan/TBD",
                    video_path_template="videos/{video_id}_kinect.mp4",
                    tmp_dir=tmp_dir,
                    downloader=always_failing_with_cache,
                    max_retries=2,
                    retry_delay=0.0,
                ):
                    pass

            self.assertEqual(list(tmp_dir.iterdir()), [])

    def test_video_lease_cleans_cache_artifacts_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            def cache_polluting_downloader(repo_id, filename, local_dir, token=None):
                lease_root = Path(local_dir)
                cache_dir = lease_root / ".cache" / "huggingface" / "download"
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "video.incomplete").write_bytes(b"temp")
                target = lease_root / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"video-data")
                return str(target)

            with VideoLease(
                video_id="test2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp_dir,
                downloader=cache_polluting_downloader,
                retry_delay=0.0,
            ) as path:
                self.assertEqual(path.read_bytes(), b"video-data")

            self.assertEqual(list(tmp_dir.iterdir()), [])

    def test_video_lease_copies_external_cache_path_into_tmp_dir(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cache_dir:
            tmp_dir = Path(tmp)
            cache_file = Path(cache_dir) / "cached_test2.mp4"
            cache_file.write_bytes(b"cached-video")

            def cache_downloader(repo_id, filename, local_dir, token=None):
                return str(cache_file)

            leased_path = None
            with VideoLease(
                video_id="test2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp_dir,
                downloader=cache_downloader,
                retry_delay=0.0,
            ) as path:
                leased_path = path
                self.assertTrue(path.resolve().is_relative_to(tmp_dir.resolve()))
                self.assertEqual(path.read_bytes(), b"cached-video")

            self.assertFalse(leased_path.exists())
            self.assertTrue(cache_file.exists())
            self.assertEqual(list(tmp_dir.iterdir()), [])

    def test_symlink_in_target_dir_is_returned_directly_and_cache_preserved(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cache_dir:
            tmp_dir = Path(tmp)
            cache_file = Path(cache_dir) / "blob_video.mp4"
            cache_file.write_bytes(b"symlinked-video")

            def symlink_video_downloader(repo_id, filename, local_dir, token=None):
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(cache_file)
                return str(target)

            leased_path = None
            with VideoLease(
                video_id="test2",
                repo_video="NamKhanhDoan/TBD",
                video_path_template="videos/{video_id}_kinect.mp4",
                tmp_dir=tmp_dir,
                downloader=symlink_video_downloader,
                retry_delay=0.0,
            ) as path:
                leased_path = path
                self.assertTrue(path.is_symlink())
                self.assertTrue(path.parent.resolve().is_relative_to(tmp_dir.resolve()))
                self.assertEqual(path.read_bytes(), b"symlinked-video")

            self.assertFalse(leased_path.exists())
            self.assertTrue(cache_file.exists())
            self.assertEqual(list(tmp_dir.iterdir()), [])

        with tempfile.TemporaryDirectory() as dest, tempfile.TemporaryDirectory() as cache_dir:
            dest_dir = Path(dest)
            meta_blob = Path(cache_dir) / "blob_meta.zip"
            meta_blob.write_bytes(b"symlinked-meta")

            def symlink_meta_downloader(repo_id, filename, local_dir, token=None):
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(meta_blob)
                return str(target)

            result = download_meta_files(
                repo_meta="NamKhanhDoan/TBD_v2",
                filenames=["meta.zip"],
                dest_dir=dest_dir,
                downloader=symlink_meta_downloader,
            )
            self.assertTrue(result["meta.zip"].is_symlink())
            self.assertEqual(result["meta.zip"].parent.resolve(), dest_dir.resolve())
            self.assertEqual(result["meta.zip"].read_bytes(), b"symlinked-meta")
            self.assertTrue(meta_blob.exists())

    def test_download_meta_files_and_list_video_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest_dir = Path(tmp)

            def fake_downloader(repo_id, filename, local_dir, token=None):
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(f"data:{filename}".encode("utf-8"))
                return str(target)

            files = ["Released/data/a.zip", "Released/data/b.tar.xz"]
            result = download_meta_files(
                repo_meta="NamKhanhDoan/TBD_v2",
                filenames=files,
                dest_dir=dest_dir,
                token="tok",
                downloader=fake_downloader,
            )
            self.assertEqual(set(result.keys()), set(files))
            for name, path in result.items():
                self.assertTrue(path.exists())
                self.assertEqual(path.read_bytes(), f"data:{name}".encode("utf-8"))

        def fake_lister(repo_id, token=None):
            return [
                "README.md",
                "videos/test1_kinect.mp4",
                "videos/test1_battery.mp4",
                "videos/test1_tracker.mp4",
                "videos/test_94342_11_kinect.mp4",
                "videos/custom.mp4",
                "other/not_a_video.txt",
            ]

        video_ids = list_video_ids(
            repo_video="NamKhanhDoan/TBD",
            token="tok",
            lister=fake_lister,
        )
        self.assertEqual(video_ids, {"test1", "test_94342_11", "custom"})


if __name__ == "__main__":
    unittest.main()
