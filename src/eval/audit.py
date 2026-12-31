import csv
import json
from pathlib import Path

from src.eval.metrics_tbd import FIVE_MINDS, group_preds_by_item

SPLIT_ORDER: tuple[str, ...] = ("full", "test_26", "train_62")

ERROR_CSV_FIELDS: list[str] = [
    "item_id",
    "video_id",
    "split",
    "cond",
    "t_ask",
    "gt_p4_saw",
    "pred_p4_saw",
    "reason_p4_saw",
    "gt_b1_zone",
    "pred_b1_zone",
    "cur_zone",
    "reality_bias_hit",
    "reason_b1",
    "frame_indices",
]


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def _fmt_ci(ci: tuple[float, float, float]) -> str:
    return f"[{ci[1] * 100.0:.1f}%, {ci[2] * 100.0:.1f}%]"


def _norm(val: object) -> str:
    if val is None:
        return ""
    return str(val).strip().lower()


def _extract_entry(pred_tier: dict | None, key: str) -> tuple[str, str]:
    if not isinstance(pred_tier, dict):
        return ("", "")
    parsed = pred_tier.get("parsed")
    if not isinstance(parsed, dict):
        return ("", "")
    entry = parsed.get(key)
    if isinstance(entry, dict):
        ans = entry.get("answer")
        rsn = entry.get("reason")
        return (
            "" if ans is None else str(ans),
            "" if rsn is None else str(rsn),
        )
    if isinstance(entry, str):
        return (entry, "")
    return ("", "")


def render_summary_markdown(results_by_tag: dict[str, dict]) -> str:
    lines: list[str] = ["# TBD VLM Benchmark Evaluation Summary", ""]
    tags = list(results_by_tag.keys())
    for split_name in SPLIT_ORDER:
        lines.append(f"## Split: `{split_name}`")
        lines.append("")
        lines.append("### Perception & Parse Rates")
        lines.append("")
        lines.append(
            "| Run | Items | Videos | Ans T1 | Ans T2 | Parse T1 | Parse T2 | P1_cur | P2_old | P3_mover | P4_saw | Maj P4 |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for tag in tags:
            split_res = results_by_tag[tag].get(split_name, {})
            perc = split_res.get("perception", {})
            base = split_res.get("baselines", {})
            lines.append(
                f"| {tag} | {split_res.get('n_items', 0)} | {split_res.get('n_videos', 0)} "
                f"| {_fmt_pct(split_res.get('answer_parse_rate_tier1', 0.0))} "
                f"| {_fmt_pct(split_res.get('answer_parse_rate_tier2', 0.0))} "
                f"| {_fmt_pct(split_res.get('parse_rate_tier1', 0.0))} "
                f"| {_fmt_pct(split_res.get('parse_rate_tier2', 0.0))} "
                f"| {_fmt_pct(perc.get('P1_cur', 0.0))} "
                f"| {_fmt_pct(perc.get('P2_old', 0.0))} "
                f"| {_fmt_pct(perc.get('P3_mover', 0.0))} "
                f"| {_fmt_pct(perc.get('P4_saw', 0.0))} "
                f"| {_fmt_pct(base.get('majority_p4_saw', 0.0))} |"
            )
        lines.append("")
        lines.append("### Belief & Baselines")
        lines.append("")
        lines.append(
            "| Run | TB | TB 95% CI | FB | FB 95% CI | B1 Overall | Pair | B2_Q | B3_Match | B4_Search | RealityBias | All* | Rand B1_FB | Maj B1 |"
        )
        lines.append(
            "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for tag in tags:
            split_res = results_by_tag[tag].get(split_name, {})
            bel = split_res.get("belief", {})
            base = split_res.get("baselines", {})
            tb_ci = tuple(bel.get("B1_TB_ci", (0.0, 0.0, 0.0)))
            fb_ci = tuple(bel.get("B1_FB_ci", (0.0, 0.0, 0.0)))
            lines.append(
                f"| {tag} | {_fmt_pct(bel.get('TB_acc', 0.0))} | {_fmt_ci(tb_ci)} "
                f"| {_fmt_pct(bel.get('FB_acc', 0.0))} | {_fmt_ci(fb_ci)} "
                f"| {_fmt_pct(bel.get('B1_overall_acc', 0.0))} "
                f"| {_fmt_pct(bel.get('pair_acc', 0.0))} "
                f"| {_fmt_pct(bel.get('B2_Q_acc', 0.0))} "
                f"| {_fmt_pct(bel.get('B3_match_acc', 0.0))} "
                f"| {_fmt_pct(bel.get('B4_search_acc', 0.0))} "
                f"| {_fmt_pct(bel.get('reality_bias_rate', 0.0))} "
                f"| {_fmt_pct(bel.get('all_star', 0.0))} "
                f"| {_fmt_pct(base.get('random_b1_fb', 0.0))} "
                f"| {_fmt_pct(base.get('majority_b1_overall', 0.0))} |"
            )
        lines.append("")
        lines.append("### Five Minds (Macro-P / Macro-F1)")
        lines.append("")
        lines.append(
            "| Run | m1 (P/F1) | m2 (P/F1) | m12 (P/F1) | m21 (P/F1) | mc (P/F1) | Avg Macro-P | Avg Macro-F1 |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | ---: | ---: |")
        for tag in tags:
            split_res = results_by_tag[tag].get(split_name, {})
            fm = split_res.get("five_minds", {})
            mind_cells: list[str] = []
            for mind in FIVE_MINDS:
                m_res = fm.get(mind, {})
                mind_cells.append(
                    f"{_fmt_pct(m_res.get('macro_precision', 0.0))} / {_fmt_pct(m_res.get('macro_f1', 0.0))}"
                )
            lines.append(
                f"| {tag} | {' | '.join(mind_cells)} "
                f"| {_fmt_pct(fm.get('avg_macro_precision', 0.0))} "
                f"| {_fmt_pct(fm.get('avg_macro_f1', 0.0))} |"
            )
        lines.append("")
    return "\n".join(lines)


def export_error_cases_csv(
    items: list[dict],
    preds: list[dict],
    out_csv: str | Path,
    exclude_dev: bool = True,
) -> int:
    preds_by_item = group_preds_by_item(preds)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for item in items:
        split = str(item.get("split", ""))
        if exclude_dev and split == "dev":
            continue
        item_id = str(item.get("item_id", ""))
        tiers = preds_by_item.get(item_id, {})
        t1 = tiers.get("tier1")
        t2 = tiers.get("tier2")
        t1_ok = isinstance(t1, dict) and bool(t1.get("parse_ok"))
        t2_ok = isinstance(t2, dict) and bool(t2.get("parse_ok"))

        gt_p4 = str(item.get("gt_perception", {}).get("P4_saw", ""))
        pred_p4, reason_p4 = _extract_entry(t1, "P4_saw")
        gt_b1 = str(item.get("gt_belief", {}).get("B1_P_zone", ""))
        pred_b1, reason_b1 = _extract_entry(t2, "B1_P_zone")
        cur_zone = str(item.get("zone_roles", {}).get("cur", ""))

        p4_wrong = (not _norm(gt_p4)) or (_norm(pred_p4) != _norm(gt_p4))
        b1_wrong = (not _norm(gt_b1)) or (_norm(pred_b1) != _norm(gt_b1))
        parse_failed = (not t1_ok) or (not t2_ok)

        if not (b1_wrong or p4_wrong or parse_failed):
            continue

        cond = str(item.get("cond", ""))
        reality_bias_hit = (
            cond == "FB"
            and b1_wrong
            and bool(_norm(cur_zone))
            and (_norm(pred_b1) == _norm(cur_zone))
        )
        frame_indices = (
            t2.get("frame_indices", [])
            if isinstance(t2, dict) and t2.get("frame_indices") is not None
            else (t1.get("frame_indices", []) if isinstance(t1, dict) else [])
        )
        rows.append(
            {
                "item_id": item_id,
                "video_id": str(item.get("video_id", "")),
                "split": split,
                "cond": cond,
                "t_ask": item.get("t_ask", ""),
                "gt_p4_saw": gt_p4,
                "pred_p4_saw": pred_p4,
                "reason_p4_saw": reason_p4,
                "gt_b1_zone": gt_b1,
                "pred_b1_zone": pred_b1,
                "cur_zone": cur_zone,
                "reality_bias_hit": str(reality_bias_hit),
                "reason_b1": reason_b1,
                "frame_indices": json.dumps(frame_indices),
            }
        )
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
