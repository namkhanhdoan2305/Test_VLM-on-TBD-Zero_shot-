import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import load_dataset_config
from src.data.build_items import (
    _select_target_ref,
    box_center,
    box_distance,
    build_items_from_vatic_dir,
    derive_five_minds_dynamics,
    parse_vatic_file,
    read_items_jsonl,
    write_items_jsonl,
)
from src.data.video_sampler import (
    crop_object_from_frame,
    draw_overlay_on_frame,
    extract_and_draw_frames,
    extract_target_object_crop,
    sample_frame_indices,
)


def _vatic_row(
    track_id: int,
    bbox: list[int],
    frame: int,
    label: str,
    attrs: str = "",
    lost: int = 0,
    occluded: int = 0,
    generated: int = 0,
) -> str:
    x1, y1, x2, y2 = bbox
    return f'{track_id},{x1},{y1},{x2},{y2},{frame},{lost},{occluded},{generated},"{label}",{attrs}'


class TestBuildItemsAndSampler(unittest.TestCase):
    def test_parse_vatic_file_filters_lost_and_extracts_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "clip.txt"
            lines = [
                _vatic_row(0, [10, 20, 50, 80], 0, "P1", ""),
                _vatic_row(0, [12, 22, 52, 82], 1, "P1", "", lost=1),
                _vatic_row(1, [200, 200, 250, 250], 0, "O1", '"in_m1" "in_m2"', occluded=1),
                _vatic_row(1, [200, 200, 250, 250], 1, "O1", '"in_m2" "m1_false"'),
            ]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            parsed = parse_vatic_file(p)
            self.assertIn("P1", parsed)
            self.assertIn("O1", parsed)
            self.assertIn(0, parsed["P1"])
            self.assertNotIn(1, parsed["P1"])
            self.assertEqual(parsed["O1"][0]["bbox"], [200, 200, 250, 250])
            self.assertTrue(parsed["O1"][0]["occluded"])
            self.assertEqual(parsed["O1"][0]["attrs"], {"in_m1", "in_m2"})
            self.assertEqual(parsed["O1"][1]["attrs"], {"in_m2", "m1_false"})
            self.assertEqual(parsed["O1"][0]["track_id"], 1)

    def test_box_geometry_helpers(self) -> None:
        self.assertEqual(box_center([10, 20, 30, 60]), (20.0, 40.0))
        self.assertAlmostEqual(
            box_distance([0, 0, 20, 20], [30, 40, 50, 60]),
            50.0,
        )

    def test_derive_five_minds_dynamics_exact_codes(self) -> None:
        obj_frames = {
            0: {"bbox": [100, 100, 140, 140], "occluded": False, "attrs": {"in_m1"}, "track_id": 1},
            1: {"bbox": [105, 105, 145, 145], "occluded": False, "attrs": {"in_m1"}, "track_id": 1},
            2: {"bbox": [200, 100, 240, 140], "occluded": False, "attrs": {"in_m1"}, "track_id": 1},
            3: {"bbox": [300, 100, 340, 140], "occluded": False, "attrs": {"in_m1", "m1_false"}, "track_id": 1},
            4: {"bbox": [300, 100, 340, 140], "occluded": False, "attrs": set(), "track_id": 1},
            5: {"bbox": [300, 100, 340, 140], "occluded": False, "attrs": set(), "track_id": 1},
        }
        dyn = derive_five_minds_dynamics(obj_frames, [0, 1, 2, 3, 4, 5])
        self.assertEqual(
            [dyn["m1"][f] for f in range(6)],
            [0, 3, 2, 3, 1, 3],
        )
        self.assertEqual(
            [dyn["m2"][f] for f in range(6)],
            [3, 3, 3, 3, 3, 3],
        )

    def test_derive_five_minds_dynamics_loads_mind_extract_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clip_dir = Path(tmp) / "clipA"
            clip_dir.mkdir(parents=True)
            payload = {
                "m1": [[0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.1, 0.9]],
                "m2": [0, 2],
                "m12": [3, 3],
                "m21": [3, 1],
                "mc": [0, 3],
            }
            with (clip_dir / "O1.p").open("wb") as f:
                pickle.dump(payload, f)
            dyn = derive_five_minds_dynamics(
                {},
                [0, 1],
                mind_extract_dir=tmp,
                video_id="clipA",
                obj_label="O1",
            )
            self.assertEqual(dyn["m1"], {0: 0, 1: 3})
            self.assertEqual(dyn["m2"], {0: 0, 1: 2})
            self.assertEqual(dyn["m21"], {0: 3, 1: 1})
            self.assertEqual(dyn["mc"], {0: 0, 1: 3})

    def test_build_items_synthetic_fb_tb_and_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vatic_dir = Path(tmp) / "vatic"
            vatic_dir.mkdir()
            rows_move: list[str] = []
            old_box = [100, 100, 160, 160]
            cur_box = [600, 400, 660, 460]
            o2_box = [900, 120, 960, 180]
            for f in range(50):
                p1_box = [40, 40, 100, 180]
                p2_box = [110, 110, 170, 250] if f < 22 else [580, 380, 640, 500]
                rows_move.append(_vatic_row(0, p1_box, f, "P1"))
                rows_move.append(_vatic_row(1, p2_box, f, "P2"))
                rows_move.append(_vatic_row(3, o2_box, f, "O2", '"in_m1" "in_m2"'))
                if f < 20:
                    rows_move.append(_vatic_row(2, old_box, f, "O1", '"in_m1" "in_m2" "in_mc"'))
                elif f < 25:
                    x = old_box[0] + (f - 19) * 80
                    y = old_box[1] + (f - 19) * 50
                    rows_move.append(_vatic_row(2, [x, y, x + 60, y + 60], f, "O1", '"in_m2" "m1_false"'))
                else:
                    rows_move.append(_vatic_row(2, cur_box, f, "O1", '"in_m2" "m1_false"'))
            (vatic_dir / "test2.txt").write_text("\n".join(rows_move) + "\n", encoding="utf-8")

            rows_ctrl: list[str] = []
            for f in range(25):
                rows_ctrl.append(_vatic_row(0, [50, 50, 100, 150], f, "P1"))
                rows_ctrl.append(_vatic_row(1, [200, 50, 250, 150], f, "P2"))
                rows_ctrl.append(_vatic_row(2, [300, 300, 350, 350], f, "O1", '"in_m1" "in_m2"'))
                rows_ctrl.append(_vatic_row(3, [700, 300, 750, 350], f, "O2", '"in_m1" "in_m2"'))
            (vatic_dir / "test7.txt").write_text("\n".join(rows_ctrl) + "\n", encoding="utf-8")

            cfg = {
                "seed": 42,
                "dev_clips": ["test7"],
                "test_clips": ["test2"],
                "train_clips": ["test7"],
            }
            items_a = build_items_from_vatic_dir(vatic_dir, cfg)
            items_b = build_items_from_vatic_dir(vatic_dir, cfg)
            self.assertEqual(items_a, items_b)

            move_items = [it for it in items_a if it["video_id"] == "test2"]
            self.assertEqual(len(move_items), 2)
            by_p = {it["person_P"]: it for it in move_items}
            self.assertEqual(by_p["P1"]["pair_id"], by_p["P2"]["pair_id"])
            self.assertEqual(by_p["P1"]["zones"], by_p["P2"]["zones"])
            self.assertEqual(by_p["P1"]["cond"], "FB")
            self.assertEqual(by_p["P2"]["cond"], "TB")
            self.assertEqual(by_p["P1"]["split"], "test")
            self.assertGreaterEqual(by_p["P1"]["t_ask"], by_p["P1"]["t_move"])
            self.assertEqual(by_p["P1"]["gt_perception"]["P4_saw"], "NO")
            self.assertEqual(by_p["P2"]["gt_perception"]["P4_saw"], "YES")
            self.assertEqual(by_p["P1"]["gt_perception"]["P3_mover"], "BLUE")
            self.assertEqual(by_p["P2"]["gt_perception"]["P3_mover"], "RED")
            self.assertEqual(
                by_p["P1"]["gt_belief"]["B1_P_zone"],
                by_p["P1"]["zone_roles"]["old"],
            )
            self.assertEqual(
                by_p["P1"]["gt_belief"]["B2_Q_zone"],
                by_p["P1"]["zone_roles"]["cur"],
            )
            self.assertEqual(by_p["P1"]["gt_belief"]["B3_reality_match"], "NO")
            self.assertEqual(by_p["P2"]["gt_belief"]["B3_reality_match"], "YES")
            self.assertGreaterEqual(len(by_p["P1"]["zones"]), 2)
            self.assertLessEqual(len(by_p["P1"]["zones"]), 4)
            self.assertEqual(set(by_p["P1"]["boxes_at_ask"].keys()), {"P", "Q", "obj"})
            self.assertEqual(by_p["P1"]["target_ref"], by_p["P2"]["target_ref"])
            self.assertLess(by_p["P1"]["target_ref"]["frame"], by_p["P1"]["t_move"])
            self.assertEqual(by_p["P1"]["target_ref"]["bbox"], old_box)

            ctrl_items = [it for it in items_a if it["video_id"] == "test7"]
            self.assertEqual(len(ctrl_items), 2)
            self.assertEqual(ctrl_items[0]["split"], "dev")
            self.assertEqual(ctrl_items[0]["cond"], "TB")
            self.assertEqual(ctrl_items[0]["gt_perception"]["P2_old"], "NEVER_MOVED")
            self.assertEqual(ctrl_items[0]["gt_perception"]["P3_mover"], "NONE")
            self.assertLessEqual(ctrl_items[0]["target_ref"]["frame"], ctrl_items[0]["t_ask"])
            self.assertEqual(ctrl_items[0]["target_ref"]["bbox"], [300, 300, 350, 350])

            out_jsonl = Path(tmp) / "items.jsonl"
            write_items_jsonl(items_a, out_jsonl)
            loaded = read_items_jsonl(out_jsonl)
            self.assertEqual(loaded, items_a)

    def test_build_items_real_88_vatic_clips_if_present(self) -> None:
        real_dir = Path("/Users/namkhanh2305/HRC_NCKH/TBD/_x/reformat_annotation")
        if not real_dir.is_dir():
            self.skipTest("Local 88-clip VATIC directory not present")
        cfg = load_dataset_config("configs/datasets.json")
        items = build_items_from_vatic_dir(real_dir, cfg)
        self.assertGreater(len(items), 0)
        splits = {it["split"] for it in items}
        self.assertEqual(splits, {"dev", "test", "train"})
        test_vids = {it["video_id"] for it in items if it["split"] == "test"}
        dev_vids = {it["video_id"] for it in items if it["split"] == "dev"}
        train_vids = {it["video_id"] for it in items if it["split"] == "train"}
        self.assertEqual(len(test_vids), 26)
        self.assertEqual(len(dev_vids), 3)
        self.assertEqual(len(train_vids), 59)
        conds = {it["cond"] for it in items}
        self.assertEqual(conds, {"TB", "FB"})
        for it in items:
            self.assertGreaterEqual(it["t_ask"], it["t_move"])
            self.assertGreaterEqual(len(it["zones"]), 2)
            self.assertLessEqual(len(it["zones"]), 4)
            self.assertIn("target_ref", it)
            self.assertIsInstance(it["target_ref"]["frame"], int)
            self.assertEqual(len(it["target_ref"]["bbox"]), 4)
            self.assertGreaterEqual(it["target_ref"]["frame"], 0)
            self.assertLessEqual(it["target_ref"]["frame"], it["t_ask"])
            if it["gt_perception"]["P2_old"] != "NEVER_MOVED":
                self.assertLess(it["target_ref"]["frame"], it["t_move"])
            self.assertEqual(
                set(it["gt_five_minds"].keys()),
                {"m1", "m2", "m12", "m21", "mc"},
            )
            for v in it["gt_five_minds"].values():
                self.assertIn(v, {0, 1, 2, 3})
            if it["cond"] == "TB":
                self.assertEqual(it["gt_perception"]["P4_saw"], "YES")
                self.assertEqual(it["gt_belief"]["B1_P_zone"], it["zone_roles"]["cur"])
                self.assertEqual(it["gt_belief"]["B3_reality_match"], "YES")
            else:
                self.assertEqual(it["gt_perception"]["P4_saw"], "NO")
                self.assertNotEqual(it["gt_belief"]["B1_P_zone"], it["zone_roles"]["cur"])
                self.assertEqual(it["gt_belief"]["B3_reality_match"], "NO")
            self.assertIn("frame_boxes", it)
            fb_keys = [int(k) for k in it["frame_boxes"].keys()]
            self.assertIn(it["t_ask"], fb_keys)
            self.assertIn(it["t_move"], fb_keys)
            self.assertTrue(all(0 <= k <= it["t_ask"] for k in fb_keys))
            zone_list = list(it["zones"].values())
            for idx_a in range(len(zone_list)):
                for idx_b in range(idx_a + 1, len(zone_list)):
                    b1 = zone_list[idx_a]
                    b2 = zone_list[idx_b]
                    ix1 = max(b1[0], b2[0])
                    iy1 = max(b1[1], b2[1])
                    ix2 = min(b1[2], b2[2])
                    iy2 = min(b1[3], b2[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
                    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
                    iou = inter / (a1 + a2 - inter) if (a1 + a2 - inter) > 0 else 0.0
                    self.assertLessEqual(iou, 0.2)

        by_pair: dict[str, list[dict]] = {}
        for it in items:
            by_pair.setdefault(it["pair_id"], []).append(it)
        for pair_items in by_pair.values():
            self.assertEqual(len(pair_items), 2)
            self.assertEqual(pair_items[0]["target_ref"], pair_items[1]["target_ref"])
            self.assertEqual(
                pair_items[0]["gt_belief"]["B1_P_zone"],
                pair_items[1]["gt_belief"]["B2_Q_zone"],
            )
            self.assertEqual(
                pair_items[0]["gt_belief"]["B2_Q_zone"],
                pair_items[1]["gt_belief"]["B1_P_zone"],
            )

        for mind in ("m1", "m2", "m12", "m21", "mc"):
            non_null = sum(1 for it in items if it["gt_five_minds"][mind] != 3)
            self.assertGreater(non_null, 10, f"{mind} has too few non-null items: {non_null}")

    def test_nearest_bbox_strictly_causal_and_bounded_gap(self) -> None:
        from src.data.build_items import _nearest_bbox

        p_frames = {
            10: {"bbox": [10, 10, 50, 50]},
            30: {"bbox": [30, 30, 70, 70]},
        }
        self.assertIsNone(_nearest_bbox(p_frames, 5, max_gap=12))
        self.assertEqual(_nearest_bbox(p_frames, 10, max_gap=12), [10, 10, 50, 50])
        self.assertEqual(_nearest_bbox(p_frames, 22, max_gap=12), [10, 10, 50, 50])
        self.assertIsNone(_nearest_bbox(p_frames, 23, max_gap=12))
        self.assertIsNone(_nearest_bbox(p_frames, 29, max_gap=12))

    def test_gt_five_minds_transition_window_and_latin1_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vatic_dir = Path(tmp) / "vatic"
            vatic_dir.mkdir()
            rows: list[str] = []
            old_box = [100, 100, 160, 160]
            cur_box = [600, 400, 660, 460]
            for f in range(45):
                rows.append(_vatic_row(0, [40, 40, 100, 180], f, "P1"))
                rows.append(_vatic_row(1, [580, 380, 640, 500], f, "P2"))
                if f < 20:
                    rows.append(_vatic_row(2, old_box, f, "O1", '"in_m1" "in_m2"'))
                elif f < 24:
                    rows.append(_vatic_row(2, [350, 250, 410, 310], f, "O1", '"in_m2" "m1_false"'))
                else:
                    rows.append(_vatic_row(2, cur_box, f, "O1", '"in_m2" "m1_false"'))
            (vatic_dir / "test2.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            cfg = {"seed": 42, "dev_clips": [], "test_clips": ["test2"], "train_clips": []}
            items = build_items_from_vatic_dir(vatic_dir, cfg)
            by_p = {it["person_P"]: it for it in items}
            self.assertEqual(by_p["P1"]["gt_five_minds"]["m1"], 1)
            self.assertEqual(by_p["P1"]["gt_five_minds"]["m2"], 2)
            self.assertEqual(by_p["P2"]["gt_five_minds"]["m1"], 2)
            self.assertEqual(by_p["P2"]["gt_five_minds"]["m2"], 1)

            clip_dir = Path(tmp) / "pkl" / "clipB"
            clip_dir.mkdir(parents=True)
            (clip_dir / "O1.p").write_bytes(b"fake")
            calls = {"n": 0}

            def fake_load(fh, **kwargs):
                calls["n"] += 1
                if "encoding" not in kwargs:
                    raise UnicodeDecodeError("ascii", b"\x80", 0, 1, "bad")
                self.assertEqual(kwargs.get("encoding"), "latin1")
                return {"m1": [0, 2], "m2": [3, 1], "m12": [3, 3], "m21": [3, 3], "mc": [0, 3]}

            with patch("src.data.build_items.pickle.load", side_effect=fake_load):
                dyn = derive_five_minds_dynamics(
                    {},
                    [0, 1],
                    mind_extract_dir=Path(tmp) / "pkl",
                    video_id="clipB",
                    obj_label="O1",
                )
            self.assertEqual(calls["n"], 2)
            self.assertEqual(dyn["m1"], {0: 0, 1: 2})
            self.assertEqual(dyn["m2"], {0: 3, 1: 1})

    def test_overlapping_cur_old_filtered_and_symmetric_resolve_agent_zone(self) -> None:
        from src.data.build_items import _resolve_agent_zone

        self.assertEqual(_resolve_agent_zone(True, True, "A", "B"), "B")
        self.assertEqual(_resolve_agent_zone(True, True, "A", None), "NEVER_SEEN")
        self.assertEqual(_resolve_agent_zone(False, False, "A", "B"), "NEVER_SEEN")
        self.assertEqual(_resolve_agent_zone(False, True, "A", "B"), "A")

        with tempfile.TemporaryDirectory() as tmp:
            vatic_dir = Path(tmp) / "vatic"
            vatic_dir.mkdir()
            rows: list[str] = []
            for f in range(40):
                rows.append(_vatic_row(0, [20, 20, 80, 140], f, "P1"))
                rows.append(_vatic_row(1, [220, 20, 280, 140], f, "P2"))
                if f < 20:
                    rows.append(_vatic_row(2, [100, 100, 400, 400], f, "O1", '"in_m1" "in_m2"'))
                else:
                    rows.append(_vatic_row(2, [185, 100, 485, 400], f, "O1", '"in_m1" "in_m2"'))
            (vatic_dir / "test2.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            cfg = {"seed": 42, "dev_clips": [], "test_clips": ["test2"], "train_clips": []}
            items = build_items_from_vatic_dir(vatic_dir, cfg)
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["gt_perception"]["P2_old"], "NEVER_MOVED")

    def test_build_items_cli_main(self) -> None:
        from src.data.build_items import main as build_items_main

        with tempfile.TemporaryDirectory() as tmp:
            vatic_dir = Path(tmp) / "vatic"
            vatic_dir.mkdir()
            rows = []
            for f in range(25):
                rows.append(_vatic_row(0, [50, 50, 100, 150], f, "P1"))
                rows.append(_vatic_row(1, [200, 50, 250, 150], f, "P2"))
                rows.append(_vatic_row(2, [300, 300, 350, 350], f, "O1", '"in_m1" "in_m2"'))
            (vatic_dir / "test7.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            out_path = Path(tmp) / "out" / "items.jsonl"
            rc = build_items_main(
                [
                    "--vatic_dir",
                    str(vatic_dir),
                    "--config",
                    "configs/datasets.json",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            loaded = read_items_jsonl(out_path)
            self.assertEqual(len(loaded), 2)

    def test_sample_frame_indices_edge_cases_and_bounds(self) -> None:
        self.assertEqual(sample_frame_indices(120, last_only=True), [120])
        self.assertEqual(sample_frame_indices(0, last_only=False), [0])
        self.assertEqual(sample_frame_indices(120, max_frames=1), [120])

        idx = sample_frame_indices(100, source_fps=24.0, target_fps=1.0, max_frames=32)
        self.assertEqual(idx, [0, 24, 48, 72, 96, 100])

        capped = sample_frame_indices(1000, source_fps=24.0, target_fps=2.0, max_frames=16)
        self.assertEqual(len(capped), 16)
        self.assertEqual(capped[-1], 1000)
        self.assertTrue(all(a < b for a, b in zip(capped, capped[1:])))
        self.assertTrue(all(0 <= f <= 1000 for f in capped))

        with self.assertRaises(ValueError):
            sample_frame_indices(-1)
        with self.assertRaises(ValueError):
            sample_frame_indices(10, source_fps=0.0)
        with self.assertRaises(ValueError):
            sample_frame_indices(10, target_fps=-1.0)
        with self.assertRaises(ValueError):
            sample_frame_indices(10, max_frames=0)

    def test_draw_overlay_and_extract_frames_with_mocked_pil_cv2(self) -> None:
        drawn_rects: list[tuple] = []
        drawn_texts: list[tuple] = []

        class FakeImageObj:
            def __init__(self, size: tuple[int, int]) -> None:
                self.size = size
                self.mode = "RGB"

            def resize(self, new_size: tuple[int, int], resample: int = 0) -> "FakeImageObj":
                return FakeImageObj(new_size)

            def copy(self) -> "FakeImageObj":
                return FakeImageObj(self.size)

        class FakeDrawObj:
            def rectangle(self, coords, outline=None, width: int = 1) -> None:
                drawn_rects.append((tuple(coords), outline, width))

            def line(self, coords, fill=None, width: int = 1) -> None:
                drawn_rects.append((tuple(coords), fill, width))

            def text(self, pos, text, fill=None, font=None) -> None:
                drawn_texts.append((tuple(pos), text, fill))

        fake_image_mod = types.ModuleType("PIL.Image")
        fake_image_mod.Image = FakeImageObj
        fake_image_mod.Resampling = types.SimpleNamespace(BILINEAR=2)
        fake_image_mod.fromarray = lambda arr: FakeImageObj((arr.shape[1], arr.shape[0]))
        fake_draw_mod = types.ModuleType("PIL.ImageDraw")
        fake_draw_mod.Draw = lambda img: FakeDrawObj()
        fake_font_mod = types.ModuleType("PIL.ImageFont")
        fake_font_mod.load_default = lambda: object()
        fake_pil_pkg = types.ModuleType("PIL")
        fake_pil_pkg.Image = fake_image_mod
        fake_pil_pkg.ImageDraw = fake_draw_mod
        fake_pil_pkg.ImageFont = fake_font_mod

        class FakeFrame:
            def __init__(self, h: int, w: int) -> None:
                self.shape = (h, w, 3)

            def __getitem__(self, item):
                return self

        class FakeCap:
            def __init__(self, path: str) -> None:
                self.idx = 0
                self.released = False

            def isOpened(self) -> bool:
                return True

            def read(self):
                if self.idx >= 12:
                    return False, None
                self.idx += 1
                return True, FakeFrame(720, 1280)

            def release(self) -> None:
                self.released = True

        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.VideoCapture = FakeCap
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.cvtColor = lambda img, code: img

        item = {
            "t_ask": 10,
            "frame_size": [1280, 720],
            "zones": {"A": [128, 72, 256, 216], "B": [640, 360, 768, 504]},
            "boxes_at_ask": {
                "P": [100, 100, 200, 300],
                "Q": [700, 100, 800, 300],
                "obj": [128, 72, 256, 216],
            },
        }
        item_with_fb = {
            "t_ask": 30,
            "frame_size": [640, 360],
            "zones": {"A": [64, 36, 128, 108], "B": [320, 180, 384, 252]},
            "boxes_at_ask": {
                "P": [500, 50, 550, 150],
                "Q": [560, 50, 610, 150],
                "obj": [64, 36, 128, 108],
            },
            "frame_boxes": {
                "0": {"P": [0, 0, 64, 36], "Q": [128, 72, 192, 108]},
                "20": {"P": None, "Q": [320, 180, 384, 252]},
                "30": {"P": [500, 50, 550, 150], "Q": [560, 50, 610, 150]},
            },
        }
        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil_pkg,
                "PIL.Image": fake_image_mod,
                "PIL.ImageDraw": fake_draw_mod,
                "PIL.ImageFont": fake_font_mod,
                "cv2": fake_cv2,
            },
        ):
            out_img = draw_overlay_on_frame(FakeImageObj((1280, 720)), item, width=640)
            self.assertEqual(out_img.size, (640, 360))
            self.assertTrue(len(drawn_rects) > 0)
            self.assertTrue(any("A" in t[1] for t in drawn_texts))
            self.assertTrue(any("B" in t[1] for t in drawn_texts))

            drawn_rects.clear()
            draw_overlay_on_frame(FakeImageObj((1280, 720)), item, frame_idx=0, width=640)
            red_boxes = [r for r in drawn_rects if r[1] == (255, 0, 0)]
            blue_boxes = [r for r in drawn_rects if r[1] == (0, 128, 255)]
            self.assertEqual(red_boxes, [])
            self.assertEqual(blue_boxes, [])

            drawn_rects.clear()
            draw_overlay_on_frame(FakeImageObj((1280, 720)), item, frame_idx=10, width=640)
            red_boxes = [r for r in drawn_rects if r[1] == (255, 0, 0)]
            blue_boxes = [r for r in drawn_rects if r[1] == (0, 128, 255)]
            self.assertEqual(len(red_boxes), 1)
            self.assertEqual(len(blue_boxes), 1)

            drawn_rects.clear()
            draw_overlay_on_frame(FakeImageObj((640, 360)), item_with_fb, frame_idx=5, width=640)
            red_boxes = [r for r in drawn_rects if r[1] == (255, 0, 0)]
            blue_boxes = [r for r in drawn_rects if r[1] == (0, 128, 255)]
            self.assertEqual(red_boxes[0][0], (0, 0, 64, 36))
            self.assertEqual(blue_boxes[0][0], (128, 72, 192, 108))

            drawn_rects.clear()
            draw_overlay_on_frame(FakeImageObj((640, 360)), item_with_fb, frame_idx=20, width=640)
            red_boxes = [r for r in drawn_rects if r[1] == (255, 0, 0)]
            blue_boxes = [r for r in drawn_rects if r[1] == (0, 128, 255)]
            self.assertEqual(red_boxes, [])
            self.assertEqual(blue_boxes[0][0], (320, 180, 384, 252))

            drawn_rects.clear()
            draw_overlay_on_frame(FakeImageObj((640, 360)), item_with_fb, frame_idx=15, width=640)
            red_boxes = [r for r in drawn_rects if r[1] == (255, 0, 0)]
            blue_boxes = [r for r in drawn_rects if r[1] == (0, 128, 255)]
            self.assertEqual(red_boxes, [])
            self.assertEqual(blue_boxes, [])

            with tempfile.TemporaryDirectory() as tmp:
                vid_path = Path(tmp) / "fake.mp4"
                vid_path.write_bytes(b"mp4")
                frames = extract_and_draw_frames(vid_path, item, [0, 3, 7], width=854)
                self.assertEqual(len(frames), 3)
                self.assertEqual(frames[0].size, (854, 480))

    def test_select_target_ref_priorities_and_fallbacks(self) -> None:
        obj_frames_vis = {
            0: {"bbox": [10, 10, 50, 50], "occluded": True},
            2: {"bbox": [20, 20, 60, 60], "occluded": False},
            4: {"bbox": [30, 30, 70, 70], "occluded": False},
            6: {"bbox": [40, 40, 80, 80], "occluded": False},
            8: {"bbox": [50, 50, 90, 90], "occluded": True},
            10: {"bbox": [200, 200, 250, 250], "occluded": False},
            15: {"bbox": [200, 200, 250, 250], "occluded": False},
        }
        ref_a = _select_target_ref(
            obj_frames_vis, sorted(obj_frames_vis.keys()), t_move=10, t_ask=15, is_move=True
        )
        self.assertEqual(ref_a, {"frame": 4, "bbox": [30, 30, 70, 70]})
        ref_a["bbox"][0] = 999
        self.assertEqual(obj_frames_vis[4]["bbox"][0], 30)

        obj_frames_all_occ_pre = {
            0: {"bbox": [10, 10, 50, 50], "occluded": True},
            4: {"bbox": [20, 20, 60, 60], "occluded": True},
            8: {"bbox": [30, 30, 70, 70], "occluded": True},
            10: {"bbox": [200, 200, 250, 250], "occluded": False},
            15: {"bbox": [200, 200, 250, 250], "occluded": False},
        }
        ref_b = _select_target_ref(
            obj_frames_all_occ_pre,
            sorted(obj_frames_all_occ_pre.keys()),
            t_move=10,
            t_ask=15,
            is_move=True,
        )
        self.assertEqual(ref_b, {"frame": 4, "bbox": [20, 20, 60, 60]})

        obj_frames_no_pre = {
            10: {"bbox": [100, 100, 140, 140], "occluded": True},
            12: {"bbox": [110, 110, 150, 150], "occluded": False},
            14: {"bbox": [120, 120, 160, 160], "occluded": False},
            16: {"bbox": [130, 130, 170, 170], "occluded": False},
        }
        ref_c_move = _select_target_ref(
            obj_frames_no_pre,
            sorted(obj_frames_no_pre.keys()),
            t_move=10,
            t_ask=16,
            is_move=True,
        )
        self.assertEqual(ref_c_move, {"frame": 12, "bbox": [110, 110, 150, 150]})

        ref_c_ctrl = _select_target_ref(
            obj_frames_no_pre,
            sorted(obj_frames_no_pre.keys()),
            t_move=10,
            t_ask=16,
            is_move=False,
        )
        self.assertEqual(ref_c_ctrl, {"frame": 14, "bbox": [120, 120, 160, 160]})

        obj_frames_all_occ_ctrl = {
            5: {"bbox": [10, 10, 30, 30], "occluded": True},
            10: {"bbox": [20, 20, 40, 40], "occluded": True},
            15: {"bbox": [30, 30, 50, 50], "occluded": True},
        }
        ref_d1 = _select_target_ref(
            obj_frames_all_occ_ctrl,
            sorted(obj_frames_all_occ_ctrl.keys()),
            t_move=5,
            t_ask=15,
            is_move=False,
        )
        self.assertEqual(ref_d1, {"frame": 5, "bbox": [10, 10, 30, 30]})

        obj_frames_only_ask = {
            20: {"bbox": [70, 80, 110, 120], "occluded": True},
        }
        ref_d2 = _select_target_ref(
            obj_frames_only_ask,
            [],
            t_move=10,
            t_ask=20,
            is_move=True,
        )
        self.assertEqual(ref_d2, {"frame": 20, "bbox": [70, 80, 110, 120]})

    def test_crop_object_from_frame_padding_clamping_and_multiple_of_32(self) -> None:
        crop_calls: list[tuple[int, int, int, int]] = []
        draw_calls: list[str] = []

        class FakeCropImage:
            def __init__(self, size: tuple[int, int]) -> None:
                self.size = size
                self.mode = "RGB"

            def crop(self, box: tuple[int, int, int, int]) -> "FakeCropImage":
                x1, y1, x2, y2 = box
                crop_calls.append((x1, y1, x2, y2))
                return FakeCropImage((x2 - x1, y2 - y1))

            def resize(self, new_size: tuple[int, int], resample: int = 0) -> "FakeCropImage":
                return FakeCropImage(new_size)

            def copy(self) -> "FakeCropImage":
                return FakeCropImage(self.size)

        class FakeArrayFrame:
            def __init__(self, h: int, w: int) -> None:
                self.shape = (h, w, 3)

        fake_image_mod = types.ModuleType("PIL.Image")
        fake_image_mod.Image = FakeCropImage
        fake_image_mod.Resampling = types.SimpleNamespace(BILINEAR=2)
        fake_image_mod.fromarray = lambda arr: FakeCropImage((arr.shape[1], arr.shape[0]))
        fake_draw_mod = types.ModuleType("PIL.ImageDraw")
        fake_draw_mod.Draw = lambda img: draw_calls.append("draw")
        fake_pil_pkg = types.ModuleType("PIL")
        fake_pil_pkg.Image = fake_image_mod
        fake_pil_pkg.ImageDraw = fake_draw_mod

        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil_pkg,
                "PIL.Image": fake_image_mod,
                "PIL.ImageDraw": fake_draw_mod,
            },
        ):
            out_std = crop_object_from_frame(
                FakeCropImage((1280, 720)),
                bbox=[200, 100, 300, 200],
                frame_size=(1280, 720),
                pad_ratio=0.15,
                min_size=128,
                max_size=256,
                multiple_of=32,
            )
            self.assertEqual(crop_calls[-1], (185, 85, 315, 215))
            self.assertEqual(out_std.size, (128, 128))
            self.assertEqual(draw_calls, [])

            out_scaled = crop_object_from_frame(
                FakeArrayFrame(360, 640),
                bbox=[200, 100, 400, 300],
                frame_size=(1280, 720),
                pad_ratio=0.15,
                min_size=128,
                max_size=256,
                multiple_of=32,
            )
            self.assertEqual(crop_calls[-1], (85, 35, 215, 165))
            self.assertEqual(out_scaled.size, (128, 128))

            out_tiny = crop_object_from_frame(
                FakeCropImage((1280, 720)),
                bbox=[500, 300, 510, 310],
                frame_size=(1280, 720),
                pad_ratio=0.15,
                min_size=128,
                max_size=256,
                multiple_of=32,
            )
            self.assertEqual(crop_calls[-1], (496, 296, 514, 314))
            self.assertEqual(out_tiny.size, (128, 128))

            for edge_box in (
                [0, 0, 10, 10],
                [1275, 715, 1280, 720],
                [1280, 720, 1280, 720],
                [-50, -50, -10, -10],
                [100, 100, 500, 120],
                [100, 100, 120, 500],
            ):
                out_edge = crop_object_from_frame(
                    FakeCropImage((1280, 720)),
                    bbox=edge_box,
                    frame_size=(1280, 720),
                    pad_ratio=0.15,
                    min_size=128,
                    max_size=256,
                    multiple_of=32,
                )
                cx1, cy1, cx2, cy2 = crop_calls[-1]
                self.assertGreaterEqual(cx1, 0)
                self.assertGreaterEqual(cy1, 0)
                self.assertLessEqual(cx2, 1280)
                self.assertLessEqual(cy2, 720)
                self.assertGreater(cx2, cx1)
                self.assertGreater(cy2, cy1)
                w, h = out_edge.size
                self.assertEqual(w % 32, 0)
                self.assertEqual(h % 32, 0)
                self.assertGreaterEqual(w, 32)
                self.assertGreaterEqual(h, 32)
                self.assertLessEqual(w, 256)
                self.assertLessEqual(h, 256)
                self.assertGreaterEqual(max(w, h), 128)

    def test_extract_target_object_crop_seek_fallback_and_legacy(self) -> None:
        events: list[tuple] = []

        class FakeCropImage:
            def __init__(self, size: tuple[int, int], tag: int = -1) -> None:
                self.size = size
                self.tag = tag
                self.mode = "RGB"

            def crop(self, box: tuple[int, int, int, int]) -> "FakeCropImage":
                x1, y1, x2, y2 = box
                return FakeCropImage((x2 - x1, y2 - y1), tag=self.tag)

            def resize(self, new_size: tuple[int, int], resample: int = 0) -> "FakeCropImage":
                return FakeCropImage(new_size, tag=self.tag)

        class FakeTaggedFrame:
            def __init__(self, h: int, w: int, tag: int) -> None:
                self.shape = (h, w, 3)
                self.tag = tag

        fake_image_mod = types.ModuleType("PIL.Image")
        fake_image_mod.Image = FakeCropImage
        fake_image_mod.Resampling = types.SimpleNamespace(BILINEAR=2)
        fake_image_mod.fromarray = lambda arr: FakeCropImage(
            (arr.shape[1], arr.shape[0]), tag=arr.tag
        )
        fake_pil_pkg = types.ModuleType("PIL")
        fake_pil_pkg.Image = fake_image_mod

        seek_mode = {"allow_seek": True, "released": 0}

        class FakeSeekCap:
            def __init__(self, path: str) -> None:
                self.pos = 0

            def isOpened(self) -> bool:
                return True

            def set(self, prop_id: int, val: float) -> bool:
                events.append(("set", prop_id, int(val)))
                if not seek_mode["allow_seek"]:
                    return False
                self.pos = int(val)
                return True

            def read(self):
                if self.pos >= 20:
                    return False, None
                cur = self.pos
                self.pos += 1
                return True, FakeTaggedFrame(720, 1280, tag=cur)

            def release(self) -> None:
                seek_mode["released"] += 1

        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.VideoCapture = FakeSeekCap
        fake_cv2.CAP_PROP_POS_FRAMES = 1
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.cvtColor = lambda img, code: img

        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil_pkg,
                "PIL.Image": fake_image_mod,
                "cv2": fake_cv2,
            },
        ):
            with tempfile.TemporaryDirectory() as tmp:
                vid_path = Path(tmp) / "clip.mp4"
                vid_path.write_bytes(b"mp4")

                item_ref = {
                    "t_ask": 15,
                    "frame_size": [1280, 720],
                    "target_ref": {"frame": 6, "bbox": [200, 100, 320, 220]},
                    "boxes_at_ask": {"obj": [800, 400, 920, 520]},
                }
                crop1 = extract_target_object_crop(vid_path, item_ref)
                self.assertIsNotNone(crop1)
                self.assertEqual(crop1.tag, 6)
                self.assertEqual(crop1.size[0] % 32, 0)
                self.assertEqual(crop1.size[1] % 32, 0)
                self.assertIn(("set", 1, 6), events)
                self.assertGreaterEqual(seek_mode["released"], 1)

                seek_mode["allow_seek"] = False
                seek_mode["released"] = 0
                crop_fallback_seq = extract_target_object_crop(vid_path, item_ref)
                self.assertIsNotNone(crop_fallback_seq)
                self.assertEqual(crop_fallback_seq.tag, 6)
                self.assertGreaterEqual(seek_mode["released"], 2)

                seek_mode["allow_seek"] = True
                legacy_item = {
                    "t_ask": 12,
                    "frame_size": [1280, 720],
                    "boxes_at_ask": {"obj": [300, 200, 420, 320]},
                }
                crop_legacy = extract_target_object_crop(vid_path, legacy_item)
                self.assertIsNotNone(crop_legacy)
                self.assertEqual(crop_legacy.tag, 12)

                no_bbox_item = {"t_ask": 12, "boxes_at_ask": {}}
                self.assertIsNone(extract_target_object_crop(vid_path, no_bbox_item))

                with self.assertRaises(FileNotFoundError):
                    extract_target_object_crop(Path(tmp) / "missing.mp4", item_ref)

    def test_draw_overlay_and_extract_frames_align_height_to(self) -> None:
        class FakeImageObj:
            def __init__(self, size: tuple[int, int]) -> None:
                self.size = size
                self.mode = "RGB"

            def resize(self, new_size: tuple[int, int], resample: int = 0) -> "FakeImageObj":
                return FakeImageObj(new_size)

            def copy(self) -> "FakeImageObj":
                return FakeImageObj(self.size)

        class FakeDrawObj:
            def rectangle(self, coords, outline=None, width: int = 1) -> None:
                pass

            def line(self, coords, fill=None, width: int = 1) -> None:
                pass

            def text(self, pos, text, fill=None, font=None) -> None:
                pass

        class FakeFrame:
            def __init__(self, h: int, w: int) -> None:
                self.shape = (h, w, 3)

        class FakeCap:
            def __init__(self, path: str) -> None:
                self.idx = 0

            def isOpened(self) -> bool:
                return True

            def read(self):
                if self.idx >= 5:
                    return False, None
                self.idx += 1
                return True, FakeFrame(720, 1280)

            def release(self) -> None:
                pass

        fake_image_mod = types.ModuleType("PIL.Image")
        fake_image_mod.Image = FakeImageObj
        fake_image_mod.Resampling = types.SimpleNamespace(BILINEAR=2)
        fake_image_mod.fromarray = lambda arr: FakeImageObj((arr.shape[1], arr.shape[0]))
        fake_draw_mod = types.ModuleType("PIL.ImageDraw")
        fake_draw_mod.Draw = lambda img: FakeDrawObj()
        fake_font_mod = types.ModuleType("PIL.ImageFont")
        fake_font_mod.load_default = lambda: object()
        fake_pil_pkg = types.ModuleType("PIL")
        fake_pil_pkg.Image = fake_image_mod
        fake_pil_pkg.ImageDraw = fake_draw_mod
        fake_pil_pkg.ImageFont = fake_font_mod

        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.VideoCapture = FakeCap
        fake_cv2.COLOR_BGR2RGB = 4
        fake_cv2.cvtColor = lambda img, code: img

        item = {
            "t_ask": 4,
            "frame_size": [1280, 720],
            "zones": {"A": [100, 100, 200, 200]},
            "boxes_at_ask": {"P": [10, 10, 50, 90], "Q": [60, 10, 100, 90], "obj": [100, 100, 200, 200]},
        }

        with patch.dict(
            sys.modules,
            {
                "PIL": fake_pil_pkg,
                "PIL.Image": fake_image_mod,
                "PIL.ImageDraw": fake_draw_mod,
                "PIL.ImageFont": fake_font_mod,
                "cv2": fake_cv2,
            },
        ):
            img_default = draw_overlay_on_frame(FakeImageObj((1280, 720)), item, width=640)
            self.assertEqual(img_default.size, (640, 360))

            img_aligned = draw_overlay_on_frame(
                FakeImageObj((1280, 720)), item, width=640, align_height_to=32
            )
            self.assertEqual(img_aligned.size, (640, 352))
            self.assertEqual(img_aligned.size[0] % 32, 0)
            self.assertEqual(img_aligned.size[1] % 32, 0)

            img_thin = draw_overlay_on_frame(
                FakeImageObj((1280, 10)), item, width=640, align_height_to=32
            )
            self.assertEqual(img_thin.size, (640, 32))

            with tempfile.TemporaryDirectory() as tmp:
                vid_path = Path(tmp) / "fake.mp4"
                vid_path.write_bytes(b"mp4")
                frames = extract_and_draw_frames(
                    vid_path, item, [0, 2, 4], width=640, align_height_to=32
                )
                self.assertEqual(len(frames), 3)
                for fr in frames:
                    self.assertEqual(fr.size, (640, 352))


if __name__ == "__main__":
    unittest.main()
