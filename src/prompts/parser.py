import json
import re
from typing import Any

from .tier2_five_minds import FIVE_MIND_KEYS

DYNAMICS_ANSWERS = {"occur", "disappear", "update", "null"}
FIVE_MIND_KEY_SET = set(FIVE_MIND_KEYS)


def _normalize_answer(raw_answer: Any) -> str:
    if raw_answer is None or isinstance(raw_answer, (dict, list)):
        return ""
    text = str(raw_answer).strip()
    if not text:
        return ""
    if text.lower() in DYNAMICS_ANSWERS:
        return text.lower()
    return text.upper()


def _collect_matching_dicts(obj: Any, required_set: set[str], results: list[dict]) -> None:
    if isinstance(obj, dict):
        if required_set & set(obj.keys()):
            results.append(obj)
        for val in obj.values():
            if isinstance(val, (dict, list)):
                _collect_matching_dicts(val, required_set, results)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _collect_matching_dicts(item, required_set, results)


def _extract_json_dict(raw_text: str, required_keys: list[str]) -> dict | None:
    required_set = set(required_keys)
    if not required_set:
        return {}

    decoder = json.JSONDecoder()
    matches: list[tuple[int, int, dict]] = []

    for fenced in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", raw_text, flags=re.IGNORECASE):
        block = fenced.group(1).strip()
        if not block:
            continue
        try:
            loaded = json.loads(block)
            found: list[dict] = []
            _collect_matching_dicts(loaded, required_set, found)
            for item in found:
                score = len(required_set & set(item.keys()))
                matches.append((score, fenced.start(), item))
        except json.JSONDecodeError:
            pass

    idx = 0
    while idx < len(raw_text):
        brace_pos = raw_text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            loaded, end_pos = decoder.raw_decode(raw_text, brace_pos)
            found = []
            _collect_matching_dicts(loaded, required_set, found)
            if found:
                for item in found:
                    score = len(required_set & set(item.keys()))
                    matches.append((score, brace_pos, item))
                idx = max(brace_pos + 1, end_pos)
            else:
                idx = brace_pos + 1
        except json.JSONDecodeError:
            idx = brace_pos + 1

    if not matches:
        return None

    matches.sort(key=lambda item: (item[0], item[1]))
    merged: dict = {}
    for _, _, matched_dict in matches:
        merged.update(matched_dict)
    return merged


def _extract_field_from_slice(body: str) -> dict[str, Any]:
    reason = ""
    answer: Any = ""

    reason_dq = re.search(r'["\']reason["\']\s*:\s*"((?:\\.|[^"\\])*)"', body, re.IGNORECASE | re.DOTALL)
    reason_sq = re.search(r"['\"]reason['\"]\s*:\s*'((?:\\.|[^'\\])*)'", body, re.IGNORECASE | re.DOTALL)
    if reason_dq:
        reason = reason_dq.group(1).strip()
    elif reason_sq:
        reason = reason_sq.group(1).strip()

    ans_dq = re.search(r'["\']answer["\']\s*:\s*"([^"]*)"', body, re.IGNORECASE)
    ans_sq = re.search(r"['\"]answer['\"]\s*:\s*'([^']*)'", body, re.IGNORECASE)
    ans_json_bare = re.search(r'["\']answer["\']\s*:\s*(null|[A-Za-z0-9_]+)', body, re.IGNORECASE)
    ans_prose = re.search(r"\banswer[ \t]*:[ \t]*([A-Za-z0-9_]+)", body, re.IGNORECASE)

    if ans_dq:
        answer = ans_dq.group(1).strip()
    elif ans_sq:
        answer = ans_sq.group(1).strip()
    elif ans_json_bare:
        bare_val = ans_json_bare.group(1).strip()
        answer = None if bare_val.lower() == "null" else bare_val
    elif ans_prose:
        answer = ans_prose.group(1).strip()
        if not reason:
            prefix = body[: ans_prose.start()]
            prefix = re.sub(r'^\s*\{?\s*(?:["\']?reason["\']?[ \t]*:[ \t]*)?', "", prefix, flags=re.IGNORECASE)
            candidate = prefix.strip(" \t\r\n\"'{}.,;:-")
            if candidate and not re.match(r"^\s*answer[ \t]*:", candidate, re.IGNORECASE):
                reason = candidate

    if not reason:
        reason_prose = re.search(
            r"\breason[ \t]*:[ \t]*(.+?)(?=(?:\banswer[ \t]*:|\n|$))",
            body,
            re.IGNORECASE,
        )
        if reason_prose:
            candidate = reason_prose.group(1).strip(" \t\r\n\"'{},")
            if candidate and not re.match(r"^\s*answer[ \t]*:", candidate, re.IGNORECASE):
                reason = candidate

    if answer == "" and not reason:
        unquoted = body.strip(" \t\r\n{},.")
        if unquoted.lower() == "null":
            answer = None
        else:
            bare = body.strip(" \t\r\n\"'{},.")
            if bare and len(bare.split()) == 1:
                answer = bare

    return {"reason": reason, "answer": answer}


def _regex_extract_keys(raw_text: str, required_keys: list[str]) -> dict[str, dict[str, Any]]:
    if not required_keys:
        return {}
    canonical_by_lower = {k.lower(): k for k in required_keys}
    sorted_keys = sorted(required_keys, key=len, reverse=True)
    key_alt = "|".join(re.escape(k) for k in sorted_keys)
    header_re = re.compile(
        rf'(?im)(?:^|[\n,{{}}])[ \t]*(?:(?:\d+[.)]|[-*•])[ \t]+)?["\'\*]*({key_alt})["\'\*]*[ \t]*:'
    )
    matches = list(header_re.finditer(raw_text))
    extracted: dict[str, dict[str, Any]] = {}
    for idx, match in enumerate(matches):
        key = canonical_by_lower[match.group(1).lower()]
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        body = raw_text[start:end]
        extracted[key] = _extract_field_from_slice(body)
    return extracted


def parse_structured_response(
    raw_text: str,
    required_keys: list[str],
    valid_answers: dict[str, set[str]] | None = None,
) -> dict:
    text = raw_text or ""
    raw_dict = _extract_json_dict(text, required_keys)
    if raw_dict is None:
        raw_dict = _regex_extract_keys(text, required_keys)
    else:
        missing_keys = [k for k in required_keys if k not in raw_dict]
        if missing_keys:
            backfill = _regex_extract_keys(text, required_keys)
            for key in missing_keys:
                if key in backfill:
                    raw_dict[key] = backfill[key]

    parsed: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    answers_ok = True

    for key in required_keys:
        if key not in raw_dict:
            errors.append(f"Missing required key: {key}")
            answers_ok = False
            continue

        allows_null = (
            (valid_answers is not None and key in valid_answers and "null" in valid_answers[key])
            or key in FIVE_MIND_KEY_SET
        )
        entry = raw_dict[key]
        if isinstance(entry, dict):
            raw_reason = entry.get("reason")
            if isinstance(raw_reason, (dict, list)) or raw_reason is None:
                reason = ""
            else:
                reason = str(raw_reason).strip()

            if "answer" in entry and entry.get("answer") is None:
                answer = "null" if allows_null else ""
            else:
                answer = _normalize_answer(entry.get("answer"))
        else:
            reason = ""
            if entry is None:
                answer = "null" if allows_null else ""
            else:
                answer = _normalize_answer(entry)

        parsed[key] = {"reason": reason, "answer": answer}

        if not reason:
            errors.append(f"Missing or empty reason for key: {key}")
        if not answer:
            errors.append(f"Missing or empty answer for key: {key}")
            answers_ok = False
        elif valid_answers is not None and key in valid_answers and answer not in valid_answers[key]:
            allowed = sorted(valid_answers[key])
            errors.append(f"Invalid answer {answer!r} for key {key!r}; expected one of {allowed}")
            answers_ok = False

    return {
        "parsed": parsed,
        "parse_ok": len(errors) == 0,
        "answers_ok": answers_ok,
        "errors": errors,
    }
