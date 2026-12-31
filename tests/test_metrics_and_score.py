import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.eval.audit import export_error_cases_csv, render_summary_markdown
from src.eval.metrics_tbd import (
    cluster_bootstrap_ci,
    compute_macro_precision_f1,
    evaluate_predictions,
)


def _make_item(
    item_id: str,
    video_id: str,
    split: str,
    cond: str,
    pair_id: str,
    cur_zone: str,
    old_zone: str,
    p4_saw: str,
    m_vals: dict[str, int],
) -> dict:
    b1_gt = cur_zone if cond == "TB" else old_zone
    return {
        "item_id": item_id,
        "video_id": video_id,
        "split": split,
        "t_move": 50,
        "t_ask": 100,
        "obj": "O1",
        "person_P": "P1",
        "person_Q": "P2",
        "cond": cond,
        "pair_id": pair_id,
        "zones": ["A", "B", "C"],
        "zone_roles": {"cur": cur_zone, "old": old_zone},
        "gt_perception": {
            "P1_cur": cur_zone,
            "P2_old": old_zone,
            "P3_mover": "BLUE",
            "P4_saw": p4_saw,
        },
        "gt_belief": {
            "B1_P_zone": b1_gt,
            "B2_Q_zone": cur_zone,
            "B3_reality_match": "yes" if cond == "TB" else "no",
            "B4_search_zone": b1_gt,
        },
        "gt_five_minds": m_vals,
    }


def _make_pred_pair(
    item: dict,
    p1: str,
    p2: str,
    p3: str,
    p4: str,
    b1: str,
    b2: str,
    b3: str,
    b4: str,
    minds: dict[str, str],
    parse_ok_t1: bool = True,
    parse_ok_t2: bool = True,
) -> list[dict]:
    base = {
        "item_id": item["item_id"],
        "video_id": item["video_id"],
        "split": item["split"],
        "mode": "chained",
        "model": "qwen3vl_2b",
        "fps": 1.0,
        "max_frames": 16,
        "last_only": False,
        "frame_indices": [0, 50, 100],
        "prompt": "p",
        "raw_text": "r",
    }
    t1_parsed = (
        {
            "P1_cur": {"reason": "r1", "answer": p1},
            "P2_old": {"reason": "r2", "answer": p2},
            "P3_mover": {"reason": "r3", "answer": p3},
            "P4_saw": {"reason": "r4", "answer": p4},
        }
        if parse_ok_t1
        else {}
    )
    t2_parsed = (
        {
            "B1_P_zone": {"reason": "rb1", "answer": b1},
            "B2_Q_zone": {"reason": "rb2", "answer": b2},
            "B3_reality_match": {"reason": "rb3", "answer": b3},
            "B4_search_zone": {"reason": "rb4", "answer": b4},
            "m1": {"reason": "rm1", "answer": minds["m1"]},
            "m2": {"reason": "rm2", "answer": minds["m2"]},
            "m12": {"reason": "rm12", "answer": minds["m12"]},
            "m21": {"reason": "rm21", "answer": minds["m21"]},
            "mc": {"reason": "rmc", "answer": minds["mc"]},
        }
        if parse_ok_t2
        else {}
    )
    return [
        {
            **base,
            "tier": "tier1",
            "parsed": t1_parsed,
            "parse_ok": parse_ok_t1,
            "parse_errors": [] if parse_ok_t1 else ["fail_t1"],
        },
        {
            **base,
            "tier": "tier2",
            "parsed": t2_parsed,
            "parse_ok": parse_ok_t2,
            "parse_errors": [] if parse_ok_t2 else ["fail_t2"],
        },
    ]


class TestMetricsAndScore(unittest.TestCase):
    def test_macro_precision_f1_exact(self) -> None:
        y_true = [0, 0, 1, 2, 3, 3]
        y_pred = [0, 1, 1, 2, 3, 0]
        res = compute_macro_precision_f1(y_true, y_pred)
        self.assertAlmostEqual(res["macro_precision"], 0.75, places=6)
        self.assertAlmostEqual(res["macro_f1"], 17.0 / 24.0, places=6)
        self.assertAlmostEqual(res["per_class"][0]["precision"], 0.5, places=6)
        self.assertAlmostEqual(res["per_class"][1]["f1"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(res["per_class"][2]["f1"], 1.0, places=6)

    def test_macro_precision_f1_zero_division_and_empty(self) -> None:
        res = compute_macro_precision_f1([0, 0, 2, 3], [0, -1, 3, 3])
        self.assertAlmostEqual(res["macro_precision"], 0.375, places=6)
        self.assertAlmostEqual(res["macro_f1"], 1.0 / 3.0, places=6)
        self.assertEqual(res["per_class"][1]["precision"], 0.0)
        self.assertEqual(res["per_class"][1]["f1"], 0.0)
        self.assertEqual(res["per_class"][2]["f1"], 0.0)
        empty_res = compute_macro_precision_f1([], [])
        self.assertEqual(empty_res["macro_precision"], 0.0)
        self.assertEqual(empty_res["macro_f1"], 0.0)

    def test_cluster_bootstrap_ci(self) -> None:
        self.assertEqual(cluster_bootstrap_ci({}), (0.0, 0.0, 0.0))
        self.assertEqual(cluster_bootstrap_ci({"v1": []}), (0.0, 0.0, 0.0))
        self.assertEqual(
            cluster_bootstrap_ci({"v1": [1.0, 1.0], "v2": [1.0]}, n_boot=50, seed=42),
            (1.0, 1.0, 1.0),
        )
        scores = {"v1": [1.0, 1.0, 0.0], "v2": [0.0, 0.0], "v3": [1.0]}
        ci1 = cluster_bootstrap_ci(scores, n_boot=200, seed=42)
        ci2 = cluster_bootstrap_ci(scores, n_boot=200, seed=42)
        self.assertEqual(ci1, ci2)
        mean, lo, hi = ci1
        self.assertAlmostEqual(mean, 0.5, places=6)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLessEqual(lo, mean)
        self.assertLessEqual(mean, hi)

    def _build_fixture(self) -> tuple[list[dict], list[dict]]:
        m_gt = {"m1": 0, "m2": 1, "m12": 2, "m21": 3, "mc": 2}
        m_str_ok = {"m1": "occur", "m2": "disappear", "m12": "update", "m21": "null", "mc": "update"}
        m_str_bad = {"m1": "null", "m2": "null", "m12": "null", "m21": "null", "mc": "null"}
        it_dev = _make_item("dev_1", "v_dev", "dev", "TB", "p_dev", "A", "B", "yes", m_gt)
        it_t1 = _make_item("test_1", "v1", "test", "TB", "p_test", "A", "B", "yes", m_gt)
        it_t2 = _make_item("test_2", "v1", "test", "FB", "p_test", "A", "B", "no", m_gt)
        it_tr1 = _make_item("tr_1", "v2", "train", "TB", "p_tr1", "A", "B", "yes", m_gt)
        it_tr2 = _make_item("tr_2", "v2", "train", "FB", "p_tr1", "A", "B", "no", m_gt)
        it_tr3 = _make_item("tr_3", "v3", "train", "FB", "p_tr_single", "A", "B", "no", m_gt)
        items = [it_dev, it_t1, it_t2, it_tr1, it_tr2, it_tr3]
        preds: list[dict] = []
        preds.extend(_make_pred_pair(it_dev, "C", "C", "RED", "no", "C", "C", "no", "C", m_str_bad))
        preds.extend(_make_pred_pair(it_t1, "A", "B", "BLUE", "yes", "A", "A", "yes", "A", m_str_ok))
        preds.extend(_make_pred_pair(it_t2, "A", "B", "BLUE", "yes", "A", "A", "no", "A", m_str_bad))
        preds.extend(_make_pred_pair(it_tr1, "A", "B", "BLUE", "yes", "A", "A", "yes", "A", m_str_ok))
        preds.extend(_make_pred_pair(it_tr2, "A", "B", "BLUE", "no", "B", "A", "no", "B", m_str_ok))
        preds.extend(_make_pred_pair(it_tr3, "A", "B", "BLUE", "no", "C", "A", "no", "C", m_str_ok))
        return items, preds

    def test_evaluate_predictions_three_splits_and_dev_exclusion(self) -> None:
        items, preds = self._build_fixture()
        res = evaluate_predictions(items, preds, exclude_dev=True, n_boot=100, seed=42)
        self.assertEqual(set(res.keys()), {"full", "test_26", "train_62"})
        full = res["full"]
        self.assertEqual(full["n_items"], 5)
        self.assertEqual(full["n_videos"], 3)
        self.assertAlmostEqual(full["parse_rate_tier1"], 1.0, places=6)
        self.assertAlmostEqual(full["parse_rate_tier2"], 1.0, places=6)
        self.assertAlmostEqual(full["answer_parse_rate_tier1"], 1.0, places=6)
        self.assertAlmostEqual(full["answer_parse_rate_tier2"], 1.0, places=6)
        self.assertAlmostEqual(full["perception"]["P1_cur"], 1.0, places=6)
        self.assertAlmostEqual(full["perception"]["P4_saw"], 0.8, places=6)
        self.assertAlmostEqual(full["belief"]["TB_acc"], 1.0, places=6)
        self.assertAlmostEqual(full["belief"]["FB_acc"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(full["belief"]["B1_overall_acc"], 0.6, places=6)
        self.assertAlmostEqual(full["belief"]["B2_Q_acc"], 1.0, places=6)
        self.assertAlmostEqual(full["belief"]["B3_match_acc"], 1.0, places=6)
        self.assertAlmostEqual(full["belief"]["B4_search_acc"], 0.6, places=6)
        self.assertAlmostEqual(full["belief"]["pair_acc"], 0.5, places=6)
        self.assertAlmostEqual(full["belief"]["reality_bias_rate"], 0.5, places=6)
        self.assertAlmostEqual(full["belief"]["all_star"], 0.6, places=6)
        self.assertAlmostEqual(full["baselines"]["random_b1_fb"], 0.25, places=6)
        self.assertAlmostEqual(full["baselines"]["majority_b1_overall"], 0.6, places=6)
        self.assertAlmostEqual(full["baselines"]["majority_p4_saw"], 0.6, places=6)
        self.assertIn("avg_macro_precision", full["five_minds"])
        self.assertIn("avg_macro_f1", full["five_minds"])
        for mind in ("m1", "m2", "m12", "m21", "mc"):
            self.assertIn(mind, full["five_minds"])

        test_res = res["test_26"]
        self.assertEqual(test_res["n_items"], 2)
        self.assertAlmostEqual(test_res["belief"]["TB_acc"], 1.0, places=6)
        self.assertAlmostEqual(test_res["belief"]["FB_acc"], 0.0, places=6)
        self.assertAlmostEqual(test_res["belief"]["pair_acc"], 0.0, places=6)
        self.assertAlmostEqual(test_res["belief"]["reality_bias_rate"], 1.0, places=6)

        train_res = res["train_62"]
        self.assertEqual(train_res["n_items"], 3)
        self.assertAlmostEqual(train_res["belief"]["pair_acc"], 1.0, places=6)
        self.assertAlmostEqual(train_res["belief"]["reality_bias_rate"], 0.0, places=6)

        res_with_dev = evaluate_predictions(items, preds, exclude_dev=False, n_boot=50, seed=42)
        self.assertEqual(res_with_dev["full"]["n_items"], 6)

        empty_eval = evaluate_predictions([], [], exclude_dev=True, n_boot=20, seed=42)
        self.assertEqual(empty_eval["full"]["n_items"], 0)
        self.assertEqual(empty_eval["full"]["belief"]["B1_FB_ci"], (0.0, 0.0, 0.0))
        self.assertEqual(empty_eval["full"]["five_minds"]["avg_macro_f1"], 0.0)

    def test_markdown_audit_csv_and_score_cli(self) -> None:
        items, preds = self._build_fixture()
        preds.extend(
            _make_pred_pair(
                items[1],
                "A",
                "B",
                "BLUE",
                "yes",
                "A",
                "A",
                "yes",
                "A",
                {"m1": "occur", "m2": "disappear", "m12": "update", "m21": "null", "mc": "update"},
                parse_ok_t1=True,
                parse_ok_t2=False,
            )
        )
        preds = [p for p in preds if not (p["item_id"] == "test_1" and p["parse_ok"] and p["tier"] == "tier2")]
        res = evaluate_predictions(items, preds, exclude_dev=True, n_boot=50, seed=42)
        md = render_summary_markdown({"qwen3vl_2b_chained": res})
        self.assertIn("full", md)
        self.assertIn("test_26", md)
        self.assertIn("train_62", md)
        self.assertIn("qwen3vl_2b_chained", md)
        self.assertIn("P1_cur", md)
        self.assertIn("RealityBias", md)
        self.assertIn("Avg Macro-F1", md)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            items_path = tmp_dir / "items.jsonl"
            preds_path = tmp_dir / "preds_qwen3vl_2b.jsonl"
            out_dir = tmp_dir / "out"
            items_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
            preds_path.write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")

            csv_path = tmp_dir / "direct_errors.csv"
            n_err = export_error_cases_csv(items, preds, csv_path, exclude_dev=True)
            self.assertEqual(n_err, 3)
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["item_id"] for r in rows], ["test_1", "test_2", "tr_3"])
            self.assertEqual(rows[1]["reality_bias_hit"], "True")
            self.assertEqual(rows[2]["reality_bias_hit"], "False")

            repo_root = Path(__file__).resolve().parents[1]
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "score.py"),
                    "--items",
                    str(items_path),
                    "--preds",
                    str(preds_path),
                    "--out_dir",
                    str(out_dir),
                    "--n_boot",
                    "50",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("qwen3vl_2b", proc.stdout)
            self.assertTrue((out_dir / "summary_tables.md").is_file())
            self.assertTrue((out_dir / "error_cases_preds_qwen3vl_2b.csv").is_file())

    def test_answer_parse_rates_flat_legacy_and_markdown_columns(self) -> None:
        m_gt = {"m1": 0, "m2": 1, "m12": 2, "m21": 3, "mc": 2}
        m_str_ok = {"m1": "occur", "m2": "disappear", "m12": "update", "m21": "null", "mc": "update"}
        it1 = _make_item("test_1", "v1", "test", "TB", "p1", "A", "B", "yes", m_gt)
        it2 = _make_item("test_2", "v1", "test", "FB", "p1", "A", "B", "no", m_gt)
        it3 = _make_item("tr_1", "v2", "train", "TB", "p2", "A", "B", "yes", m_gt)
        it4 = _make_item("tr_2", "v2", "train", "FB", "p2", "A", "B", "no", m_gt)
        items = [it1, it2, it3, it4]

        p1_t1, p1_t2 = _make_pred_pair(it1, "A", "B", "BLUE", "yes", "A", "A", "yes", "A", m_str_ok)
        p1_t1["answers_ok"] = True
        p1_t2["answers_ok"] = True

        p2_t1, p2_t2 = _make_pred_pair(it2, "A", "B", "BLUE", "no", "B", "A", "no", "B", m_str_ok)
        p2_t1["parse_ok"] = False
        p2_t1["answers_ok"] = True
        p2_t2["parse_ok"] = False
        p2_t2["answers_ok"] = False

        p3_t1, p3_t2 = _make_pred_pair(it3, "A", "B", "BLUE", "yes", "A", "A", "yes", "A", m_str_ok)
        p3_t1["parse_ok"] = False
        p3_t1["parsed"] = {
            "P1_cur": {"reason": "", "answer": "A"},
            "P2_old": {"reason": "", "answer": "B"},
            "P3_mover": {"reason": "", "answer": "BLUE"},
            "P4_saw": {"reason": "", "answer": "yes"},
        }
        p3_t2["parse_ok"] = False
        p3_t2["parsed"] = {
            "B1_P_zone": "A",
            "B2_Q_zone": "A",
            "B3_reality_match": "yes",
            "B4_search_zone": "A",
            "m1": "occur",
            "m2": "disappear",
            "m12": "update",
            "m21": "null",
            "mc": "update",
        }

        p4_t1, p4_t2 = _make_pred_pair(it4, "A", "B", "BLUE", "no", "B", "A", "no", "B", m_str_ok)
        p4_t1["parse_ok"] = False
        p4_t1["parsed"] = {
            "P1_cur": {"reason": "", "answer": "A"},
            "P2_old": {"reason": "", "answer": ""},
            "P3_mover": {"reason": "", "answer": "BLUE"},
            "P4_saw": {"reason": "", "answer": "no"},
        }
        p4_t2["parse_ok"] = False
        p4_t2["parsed"] = {
            "B1_P_zone": {"reason": "", "answer": "B"},
        }

        preds = [p1_t1, p1_t2, p2_t1, p2_t2, p3_t1, p3_t2, p4_t1, p4_t2]
        res = evaluate_predictions(items, preds, exclude_dev=True, n_boot=50, seed=42)
        full = res["full"]
        self.assertAlmostEqual(full["parse_rate_tier1"], 0.25, places=6)
        self.assertAlmostEqual(full["parse_rate_tier2"], 0.25, places=6)
        self.assertAlmostEqual(full["answer_parse_rate_tier1"], 0.75, places=6)
        self.assertAlmostEqual(full["answer_parse_rate_tier2"], 0.50, places=6)

        empty_res = evaluate_predictions([], [], exclude_dev=True, n_boot=20, seed=42)
        self.assertEqual(empty_res["full"]["answer_parse_rate_tier1"], 0.0)
        self.assertEqual(empty_res["full"]["answer_parse_rate_tier2"], 0.0)

        md = render_summary_markdown({"run_flat": res})
        self.assertIn(
            "| Run | Items | Videos | Ans T1 | Ans T2 | Parse T1 | Parse T2 | P1_cur | P2_old | P3_mover | P4_saw | Maj P4 |",
            md,
        )
        self.assertIn("| run_flat | 4 | 2 | 75.0% | 50.0% | 25.0% | 25.0% |", md)

    def test_legacy_rows_with_invalid_answers_are_rejected(self) -> None:
        m_gt = {"m1": 0, "m2": 1, "m12": 2, "m21": 3, "mc": 2}
        m_str_ok = {"m1": "occur", "m2": "disappear", "m12": "update", "m21": "null", "mc": "update"}
        it1 = _make_item("test_1", "v1", "test", "TB", "p1", "A", "B", "yes", m_gt)
        it2 = _make_item("test_2", "v1", "test", "FB", "p1", "A", "B", "no", m_gt)
        it3 = _make_item("tr_1", "v2", "train", "TB", "p2", "A", "B", "yes", m_gt)
        del it3["zones"]

        p1_t1, p1_t2 = _make_pred_pair(it1, "Z", "B", "BLUE", "yes", "A", "A", "yes", "A", m_str_ok)
        p1_t1["parse_ok"] = False
        p1_t2["parse_ok"] = False
        p1_t2["parsed"]["m1"]["answer"] = "bogus_dynamic"

        p2_t1, p2_t2 = _make_pred_pair(it2, "A", "B", "P2", "no", "Z", "A", "no", "B", m_str_ok)
        p2_t1["parse_ok"] = False
        p2_t2["parse_ok"] = False

        p3_t1, p3_t2 = _make_pred_pair(it3, "Z", "B", "P2", "yes", "Z", "A", "yes", "A", m_str_ok)
        p3_t1["parse_ok"] = False
        p3_t2["parse_ok"] = False

        res = evaluate_predictions(
            [it1, it2, it3],
            [p1_t1, p1_t2, p2_t1, p2_t2, p3_t1, p3_t2],
            exclude_dev=True,
            n_boot=20,
            seed=42,
        )
        self.assertAlmostEqual(res["test_26"]["answer_parse_rate_tier1"], 0.0, places=6)
        self.assertAlmostEqual(res["test_26"]["answer_parse_rate_tier2"], 0.0, places=6)
        self.assertAlmostEqual(res["train_62"]["answer_parse_rate_tier1"], 1.0, places=6)
        self.assertAlmostEqual(res["train_62"]["answer_parse_rate_tier2"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
