TIER1_KEYS = ["P1_cur", "P2_old", "P3_mover", "P4_saw"]


def build_tier1_prompt(item: dict) -> str:
    zones = sorted(str(z).strip().upper() for z in item["zones"])
    person_p = str(item["person_P"])
    person_q = str(item["person_Q"])
    obj = str(item["obj"])

    zones_str = ", ".join(zones)
    p1_choices = ", ".join(zones + ["UNKNOWN"])
    p2_choices = ", ".join(zones + ["NEVER_MOVED", "UNKNOWN"])

    return "\n".join(
        [
            "You are analyzing a chronological sequence of video frames showing people interacting with objects across labeled spatial zones.",
            "",
            "Visual Markers:",
            f"- RED bounding box: Person P ({person_p})",
            f"- BLUE bounding box: Person Q ({person_q})",
            f"- Dashed YELLOW bounding boxes: Labeled zones ({zones_str})",
            f"- Target object: {obj}",
            "",
            "Answer all 4 Tier-1 Perception questions based strictly on what is visually observable in the frames:",
            f"1. P1_cur: Which zone is the target object ({obj}) currently in on the final frame? Valid answers: [{p1_choices}].",
            f"2. P2_old: Before its most recent move, which zone was the target object ({obj}) originally in? Valid answers: [{p2_choices}].",
            f"3. P3_mover: Who moved or placed the target object ({obj}) most recently? Valid answers: [RED, BLUE, NONE].",
            f"4. P4_saw: Did the RED person ({person_p}) visually observe the target object ({obj}) being moved or placed into its current location? Valid answers: [YES, NO].",
            "",
            "Output Requirements:",
            "- Return ONLY a single valid JSON object with no surrounding text or markdown.",
            "- Every required key (P1_cur, P2_old, P3_mover, P4_saw) MUST map to an object with exactly two fields:",
            '  {"reason": "<1-2 concise sentences citing visual evidence>", "answer": "<exact valid choice>"}',
        ]
    )
