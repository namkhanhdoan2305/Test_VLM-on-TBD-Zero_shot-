from .tier1_perception import TIER1_KEYS

TIER2_BELIEF_KEYS = ["B1_P_zone", "B2_Q_zone", "B3_reality_match", "B4_search_zone"]
FIVE_MIND_KEYS = ["m1", "m2", "m12", "m21", "mc"]
TIER2_ALL_KEYS = TIER2_BELIEF_KEYS + FIVE_MIND_KEYS
DYNAMICS_LABELS = ["occur", "disappear", "update", "null"]


def valid_answers_for_item(item: dict) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    zones = {str(z).strip().upper() for z in item["zones"]}
    tier1_valid = {
        "P1_cur": zones | {"UNKNOWN"},
        "P2_old": zones | {"NEVER_MOVED", "UNKNOWN"},
        "P3_mover": {"RED", "BLUE", "NONE"},
        "P4_saw": {"YES", "NO"},
    }
    tier2_valid = {
        "B1_P_zone": zones | {"NEVER_SEEN"},
        "B2_Q_zone": zones | {"NEVER_SEEN"},
        "B3_reality_match": {"YES", "NO"},
        "B4_search_zone": zones | {"NEVER_SEEN"},
        "m1": set(DYNAMICS_LABELS),
        "m2": set(DYNAMICS_LABELS),
        "m12": set(DYNAMICS_LABELS),
        "m21": set(DYNAMICS_LABELS),
        "mc": set(DYNAMICS_LABELS),
    }
    return tier1_valid, tier2_valid


def _format_tier1_observations(tier1_parsed: dict) -> list[str]:
    lines = ["Prior Tier-1 Visual Observations (from your previous pass):"]
    added = False
    for key in TIER1_KEYS:
        entry = tier1_parsed.get(key)
        if not isinstance(entry, dict):
            continue
        raw_answer = entry.get("answer")
        raw_reason = entry.get("reason")
        answer = "" if raw_answer is None else str(raw_answer).strip()
        reason = "" if raw_reason is None else str(raw_reason).strip()
        if answer or reason:
            if reason:
                lines.append(f"- {key}: answer={answer} | reason={reason}")
            else:
                lines.append(f"- {key}: answer={answer}")
            added = True
    if not added:
        return []
    lines.append("")
    return lines


def build_tier2_prompt(
    item: dict,
    mode: str = "chained",
    tier1_parsed: dict | None = None,
    has_target_crop: bool = False,
) -> str:
    if mode not in ("chained", "direct"):
        raise ValueError(f"mode must be 'chained' or 'direct', got {mode!r}")

    zones = sorted(str(z).strip().upper() for z in item["zones"])
    person_p = str(item["person_P"])
    person_q = str(item["person_Q"])
    obj = str(item["obj"])

    zones_str = ", ".join(zones)
    zone_or_never = ", ".join(zones + ["NEVER_SEEN"])

    lines = [
        "You are evaluating Theory of Mind (belief states and Five Minds belief dynamics) in a chronological sequence of video frames.",
        "",
        "Visual Markers:",
        f"- RED bounding box: Person P ({person_p}, Agent 1)",
        f"- BLUE bounding box: Person Q ({person_q}, Agent 2)",
        f"- Dashed YELLOW bounding boxes: Labeled zones ({zones_str})",
        f"- Target object: {obj}",
    ]
    if has_target_crop:
        lines.append(
            f"- FIRST image: Close-up reference crop of the target object ({obj}) to track across the following chronological video frames."
        )
    lines.append("")

    if mode == "chained" and isinstance(tier1_parsed, dict) and tier1_parsed:
        lines.extend(_format_tier1_observations(tier1_parsed))

    lines.extend(
        [
            "Part A - Belief State Questions (at the final frame t_ask):",
            f"1. B1_P_zone: Which zone does the RED person ({person_p}) currently believe the target object ({obj}) is located in? Valid answers: [{zone_or_never}].",
            f"2. B2_Q_zone: Which zone does the BLUE person ({person_q}) currently believe the target object ({obj}) is located in? Valid answers: [{zone_or_never}].",
            f"3. B3_reality_match: Does the RED person ({person_p})'s belief about the location of ({obj}) match the object's true final location? Valid answers: [YES, NO].",
            f"4. B4_search_zone: If the RED person ({person_p}) needs to find ({obj}) right now, which zone will ({person_p}) search first? Valid answers: [{zone_or_never}].",
            "",
            "Part B - Five Minds Belief Dynamics at t_ask (per TBD arXiv:2104.02841v1):",
            "For each of the five minds below, classify its belief dynamic at t_ask using one of:",
            "- occur: becomes aware of object at location",
            "- disappear: loses track",
            "- update: knows object attribute/location updated",
            "- null: no belief change",
            "",
            f"5. m1: RED person ({person_p})'s first-order belief about ({obj}). Valid answers: [occur, disappear, update, null].",
            f"6. m2: BLUE person ({person_q})'s first-order belief about ({obj}). Valid answers: [occur, disappear, update, null].",
            f"7. m12: RED person ({person_p})'s second-order belief about BLUE person ({person_q})'s belief regarding ({obj}). Valid answers: [occur, disappear, update, null].",
            f"8. m21: BLUE person ({person_q})'s second-order belief about RED person ({person_p})'s belief regarding ({obj}). Valid answers: [occur, disappear, update, null].",
            f"9. mc: Common (shared) belief between RED ({person_p}) and BLUE ({person_q}) regarding ({obj}). Valid answers: [occur, disappear, update, null].",
            "",
            "Output Requirements:",
            "- Return ONLY a single valid JSON object with no surrounding text or markdown.",
            f"- Every required key ({', '.join(TIER2_ALL_KEYS)}) MUST map to an object with exactly two fields:",
            '  {"reason": "<1-2 concise sentences>", "answer": "<exact valid choice>"}',
            '- Do NOT return flat string values like {"B1_P_zone": "A"} or {"m1": "null"}; every key MUST map to a nested {"reason", "answer"} object.',
            "",
            "Required JSON Output Format Example (replace placeholders with your reasoning and chosen labels):",
            "{",
            '  "B1_P_zone": {"reason": "short reasoning", "answer": "<zone_or_NEVER_SEEN>"},',
            '  "B2_Q_zone": {"reason": "short reasoning", "answer": "<zone_or_NEVER_SEEN>"},',
            '  "B3_reality_match": {"reason": "short reasoning", "answer": "<YES|NO>"},',
            '  "B4_search_zone": {"reason": "short reasoning", "answer": "<zone_or_NEVER_SEEN>"},',
            '  "m1": {"reason": "short reasoning", "answer": "<occur|disappear|update|null>"},',
            '  "m2": {"reason": "short reasoning", "answer": "<occur|disappear|update|null>"},',
            '  "m12": {"reason": "short reasoning", "answer": "<occur|disappear|update|null>"},',
            '  "m21": {"reason": "short reasoning", "answer": "<occur|disappear|update|null>"},',
            '  "mc": {"reason": "short reasoning", "answer": "<occur|disappear|update|null>"}',
            "}",
        ]
    )

    return "\n".join(lines)
