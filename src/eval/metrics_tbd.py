import math
import random
from collections import Counter
from typing import Sequence

from src.prompts.tier2_five_minds import TIER2_ALL_KEYS, valid_answers_for_item

DYNAMIC_STR_TO_INT: dict[str, int] = {
    "occur": 0,
    "disappear": 1,
    "update": 2,
    "null": 3,
}

FIVE_MINDS: list[str] = ["m1", "m2", "m12", "m21", "mc"]

PERCEPTION_KEYS: tuple[str, ...] = ("P1_cur", "P2_old", "P3_mover", "P4_saw")


def _norm_answer(val: object) -> str:
    if val is None:
        return ""
    return str(val).strip().lower()


def _extract_answer(pred_tier: dict | None, key: str) -> str:
    if not isinstance(pred_tier, dict):
        return ""
    parsed = pred_tier.get("parsed")
    if not isinstance(parsed, dict):
        return ""
    entry = parsed.get(key)
    if isinstance(entry, dict):
        return _norm_answer(entry.get("answer"))
    if isinstance(entry, str):
        return _norm_answer(entry)
    return ""


def _row_answers_ok(
    pred_tier: dict | None,
    required_keys: Sequence[str],
    valid_answers: dict[str, set[str]] | None = None,
) -> bool:
    if not isinstance(pred_tier, dict):
        return False
    explicit = pred_tier.get("answers_ok")
    if isinstance(explicit, bool):
        return explicit
    for k in required_keys:
        ans = _extract_answer(pred_tier, k)
        if not ans:
            return False
        if valid_answers is not None and k in valid_answers:
            allowed = {v.lower() for v in valid_answers[k]}
            if ans not in allowed:
                return False
    return True


def _extract_dynamic_int(pred_tier: dict | None, key: str) -> int:
    ans = _extract_answer(pred_tier, key)
    if ans in DYNAMIC_STR_TO_INT:
        return DYNAMIC_STR_TO_INT[ans]
    if ans in {"0", "1", "2", "3"}:
        return int(ans)
    return -1


def _percentile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _safe_mean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def _majority_rate(labels: list[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    return max(counts.values()) / len(labels)


def compute_macro_precision_f1(
    y_true: list[int],
    y_pred: list[int],
    labels: Sequence[int] = (0, 1, 2, 3),
) -> dict:
    per_class: dict[int, dict[str, float | int]] = {}
    for c in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    n_labels = len(labels)
    macro_precision = (
        sum(float(per_class[c]["precision"]) for c in labels) / n_labels
        if n_labels > 0
        else 0.0
    )
    macro_f1 = (
        sum(float(per_class[c]["f1"]) for c in labels) / n_labels
        if n_labels > 0
        else 0.0
    )
    return {
        "macro_precision": macro_precision,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def cluster_bootstrap_ci(
    video_scores: dict[str, list[float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    video_ids = sorted(vid for vid, scores in video_scores.items() if scores)
    if not video_ids:
        return (0.0, 0.0, 0.0)
    vid_stats = [(sum(video_scores[v]), len(video_scores[v])) for v in video_ids]
    total_sum = sum(s for s, _ in vid_stats)
    total_cnt = sum(n for _, n in vid_stats)
    if total_cnt == 0:
        return (0.0, 0.0, 0.0)
    obs_mean = total_sum / total_cnt
    if n_boot <= 0:
        return (obs_mean, obs_mean, obs_mean)
    rng = random.Random(seed)
    n_vids = len(vid_stats)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choices(vid_stats, k=n_vids)
        b_sum = sum(s for s, _ in sampled)
        b_cnt = sum(n for _, n in sampled)
        boot_means.append(b_sum / b_cnt if b_cnt > 0 else 0.0)
    boot_means.sort()
    ci_low = _percentile(boot_means, 0.025)
    ci_high = _percentile(boot_means, 0.975)
    return (obs_mean, ci_low, ci_high)


def group_preds_by_item(preds: list[dict]) -> dict[str, dict[str, dict]]:
    preds_by_item: dict[str, dict[str, dict]] = {}
    for row in preds:
        item_id = row.get("item_id")
        tier = row.get("tier")
        if item_id is not None and tier is not None:
            preds_by_item.setdefault(str(item_id), {})[str(tier)] = row
    return preds_by_item


def evaluate_split(
    items: list[dict],
    preds_by_item: dict[str, dict],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    n_items = len(items)
    n_videos = len({str(it.get("video_id", "")) for it in items}) if items else 0
    t1_parse_hits = 0
    t2_parse_hits = 0
    t1_answer_hits = 0
    t2_answer_hits = 0

    perc_hits: dict[str, list[float]] = {k: [] for k in PERCEPTION_KEYS}
    tb_scores: list[float] = []
    fb_scores: list[float] = []
    b1_scores: list[float] = []
    b2_scores: list[float] = []
    b3_scores: list[float] = []
    b4_scores: list[float] = []
    all_star_scores: list[float] = []

    tb_video_scores: dict[str, list[float]] = {}
    fb_video_scores: dict[str, list[float]] = {}
    pair_b1_outcomes: dict[str, list[bool]] = {}

    fb_wrong_total = 0
    fb_reality_bias_hits = 0
    fb_random_terms: list[float] = []
    gt_b1_labels: list[str] = []
    gt_p4_labels: list[str] = []

    mind_true: dict[str, list[int]] = {m: [] for m in FIVE_MINDS}
    mind_pred: dict[str, list[int]] = {m: [] for m in FIVE_MINDS}

    for item in items:
        item_id = str(item.get("item_id", ""))
        video_id = str(item.get("video_id", ""))
        cond = str(item.get("cond", ""))
        pair_id = item.get("pair_id")
        tiers = preds_by_item.get(item_id, {})
        t1 = tiers.get("tier1")
        t2 = tiers.get("tier2")

        if isinstance(t1, dict) and bool(t1.get("parse_ok")):
            t1_parse_hits += 1
        if isinstance(t2, dict) and bool(t2.get("parse_ok")):
            t2_parse_hits += 1
        if item.get("zones"):
            t1_valid, t2_valid = valid_answers_for_item(item)
        else:
            t1_valid, t2_valid = None, None
        if _row_answers_ok(t1, PERCEPTION_KEYS, t1_valid):
            t1_answer_hits += 1
        if _row_answers_ok(t2, TIER2_ALL_KEYS, t2_valid):
            t2_answer_hits += 1

        gt_perc = item.get("gt_perception", {})
        item_perc_ok: dict[str, bool] = {}
        for k in PERCEPTION_KEYS:
            gt_val = _norm_answer(gt_perc.get(k))
            pred_val = _extract_answer(t1, k)
            ok = bool(gt_val) and (pred_val == gt_val)
            item_perc_ok[k] = ok
            perc_hits[k].append(1.0 if ok else 0.0)

        gt_p4_labels.append(_norm_answer(gt_perc.get("P4_saw")))

        gt_bel = item.get("gt_belief", {})
        gt_b1 = _norm_answer(gt_bel.get("B1_P_zone"))
        pred_b1 = _extract_answer(t2, "B1_P_zone")
        b1_ok = bool(gt_b1) and (pred_b1 == gt_b1)
        b1_score = 1.0 if b1_ok else 0.0
        b1_scores.append(b1_score)
        gt_b1_labels.append(gt_b1)

        if cond == "TB":
            tb_scores.append(b1_score)
            tb_video_scores.setdefault(video_id, []).append(b1_score)
        elif cond == "FB":
            fb_scores.append(b1_score)
            fb_video_scores.setdefault(video_id, []).append(b1_score)
            zones = item.get("zones", [])
            fb_random_terms.append(1.0 / (len(zones) + 1))
            if not b1_ok:
                fb_wrong_total += 1
                cur_zone = _norm_answer(item.get("zone_roles", {}).get("cur"))
                if cur_zone and pred_b1 == cur_zone:
                    fb_reality_bias_hits += 1

        if pair_id is not None:
            pair_b1_outcomes.setdefault(str(pair_id), []).append(b1_ok)

        gt_b2 = _norm_answer(gt_bel.get("B2_Q_zone"))
        b2_ok = bool(gt_b2) and (_extract_answer(t2, "B2_Q_zone") == gt_b2)
        b2_scores.append(1.0 if b2_ok else 0.0)

        gt_b3 = _norm_answer(gt_bel.get("B3_reality_match"))
        b3_ok = bool(gt_b3) and (_extract_answer(t2, "B3_reality_match") == gt_b3)
        b3_scores.append(1.0 if b3_ok else 0.0)

        gt_b4 = _norm_answer(gt_bel.get("B4_search_zone"))
        b4_ok = bool(gt_b4) and (_extract_answer(t2, "B4_search_zone") == gt_b4)
        b4_scores.append(1.0 if b4_ok else 0.0)

        star_ok = b1_ok and all(item_perc_ok[k] for k in PERCEPTION_KEYS)
        all_star_scores.append(1.0 if star_ok else 0.0)

        gt_minds = item.get("gt_five_minds", {})
        for mind in FIVE_MINDS:
            mind_true[mind].append(int(gt_minds[mind]))
            mind_pred[mind].append(_extract_dynamic_int(t2, mind))

    valid_pairs = [vals for vals in pair_b1_outcomes.values() if len(vals) >= 2]
    pair_acc = (
        sum(1.0 for vals in valid_pairs if all(vals)) / len(valid_pairs)
        if valid_pairs
        else 0.0
    )

    reality_bias_rate = (
        fb_reality_bias_hits / fb_wrong_total if fb_wrong_total > 0 else 0.0
    )

    five_minds_res: dict = {}
    for mind in FIVE_MINDS:
        five_minds_res[mind] = compute_macro_precision_f1(
            mind_true[mind], mind_pred[mind], labels=(0, 1, 2, 3)
        )
    five_minds_res["avg_macro_precision"] = sum(
        five_minds_res[m]["macro_precision"] for m in FIVE_MINDS
    ) / len(FIVE_MINDS)
    five_minds_res["avg_macro_f1"] = sum(
        five_minds_res[m]["macro_f1"] for m in FIVE_MINDS
    ) / len(FIVE_MINDS)

    return {
        "n_items": n_items,
        "n_videos": n_videos,
        "parse_rate_tier1": t1_parse_hits / n_items if n_items > 0 else 0.0,
        "parse_rate_tier2": t2_parse_hits / n_items if n_items > 0 else 0.0,
        "answer_parse_rate_tier1": t1_answer_hits / n_items if n_items > 0 else 0.0,
        "answer_parse_rate_tier2": t2_answer_hits / n_items if n_items > 0 else 0.0,
        "perception": {k: _safe_mean(perc_hits[k]) for k in PERCEPTION_KEYS},
        "belief": {
            "TB_acc": _safe_mean(tb_scores),
            "FB_acc": _safe_mean(fb_scores),
            "B1_overall_acc": _safe_mean(b1_scores),
            "B1_FB_ci": cluster_bootstrap_ci(fb_video_scores, n_boot=n_boot, seed=seed),
            "B1_TB_ci": cluster_bootstrap_ci(tb_video_scores, n_boot=n_boot, seed=seed),
            "pair_acc": pair_acc,
            "B2_Q_acc": _safe_mean(b2_scores),
            "B3_match_acc": _safe_mean(b3_scores),
            "B4_search_acc": _safe_mean(b4_scores),
            "reality_bias_rate": reality_bias_rate,
            "all_star": _safe_mean(all_star_scores),
        },
        "baselines": {
            "random_b1_fb": _safe_mean(fb_random_terms),
            "majority_b1_overall": _majority_rate(gt_b1_labels),
            "majority_p4_saw": _majority_rate(gt_p4_labels),
        },
        "five_minds": five_minds_res,
    }


def evaluate_predictions(
    items: list[dict],
    preds: list[dict],
    exclude_dev: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    preds_by_item = group_preds_by_item(preds)
    if exclude_dev:
        full_items = [it for it in items if it.get("split") != "dev"]
    else:
        full_items = list(items)
    test_items = [it for it in full_items if it.get("split") == "test"]
    train_items = [it for it in full_items if it.get("split") == "train"]
    return {
        "full": evaluate_split(full_items, preds_by_item, n_boot=n_boot, seed=seed),
        "test_26": evaluate_split(test_items, preds_by_item, n_boot=n_boot, seed=seed),
        "train_62": evaluate_split(train_items, preds_by_item, n_boot=n_boot, seed=seed),
    }
