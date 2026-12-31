import ast
import json
from pathlib import Path
import tokenize
import unittest

from src.prompts import (
    DYNAMICS_LABELS,
    FIVE_MIND_KEYS,
    TIER1_KEYS,
    TIER2_ALL_KEYS,
    TIER2_BELIEF_KEYS,
    build_tier1_prompt,
    build_tier2_prompt,
    parse_structured_response,
    valid_answers_for_item,
)


def make_sample_item():
    return {
        "item_id": "vid01_t120_O1",
        "video_id": "vid01",
        "t_ask": 120,
        "obj": "O1",
        "person_P": "P1",
        "person_Q": "P2",
        "zones": ["C", "A", "B"],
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
            "m1": "SENTINEL_GT_M1",
            "m2": "SENTINEL_GT_M2",
            "m12": "SENTINEL_GT_M12",
            "m21": "SENTINEL_GT_M21",
            "mc": "SENTINEL_GT_MC",
        },
    }


class TestPromptsAndParser(unittest.TestCase):
    def test_tier1_prompt_contents_and_sorted_zones(self):
        item = make_sample_item()
        prompt = build_tier1_prompt(item)
        for key in TIER1_KEYS:
            self.assertIn(key, prompt)
        self.assertIn("RED", prompt)
        self.assertIn("BLUE", prompt)
        self.assertIn("YELLOW", prompt)
        self.assertIn("P1", prompt)
        self.assertIn("P2", prompt)
        self.assertIn("O1", prompt)
        self.assertIn("A, B, C", prompt)
        self.assertIn("NEVER_MOVED", prompt)
        self.assertIn("UNKNOWN", prompt)

        dict_zone_item = dict(item)
        dict_zone_item["zones"] = {"C": [0, 0, 1, 1], "A": [1, 1, 2, 2], "B": [2, 2, 3, 3]}
        prompt_dict = build_tier1_prompt(dict_zone_item)
        self.assertIn("A, B, C", prompt_dict)

    def test_tier1_prompt_never_leaks_gt(self):
        item = make_sample_item()
        prompt = build_tier1_prompt(item)
        self.assertNotIn("SENTINEL_GT_", prompt)

    def test_tier2_prompt_chained_and_no_gt(self):
        item = make_sample_item()
        t1_parsed = {
            "P1_cur": {"reason": "MODEL_T1_CUR_REASON", "answer": "B"},
            "P2_old": {"reason": "MODEL_T1_OLD_REASON", "answer": "A"},
            "P3_mover": {"reason": "MODEL_T1_MOVER_REASON", "answer": "BLUE"},
            "P4_saw": {"reason": "MODEL_T1_SAW_REASON", "answer": "NO"},
        }
        prompt = build_tier2_prompt(item, mode="chained", tier1_parsed=t1_parsed)
        self.assertNotIn("SENTINEL_GT_", prompt)
        for key in TIER2_ALL_KEYS:
            self.assertIn(key, prompt)
        for label in DYNAMICS_LABELS:
            self.assertIn(label, prompt)
        self.assertIn("MODEL_T1_CUR_REASON", prompt)
        self.assertIn("MODEL_T1_MOVER_REASON", prompt)
        self.assertIn("NEVER_SEEN", prompt)

    def test_tier2_prompt_direct_omits_tier1_and_no_gt(self):
        item = make_sample_item()
        t1_parsed = {
            "P1_cur": {"reason": "MODEL_T1_SHOULD_NOT_APPEAR", "answer": "B"},
        }
        prompt = build_tier2_prompt(item, mode="direct", tier1_parsed=t1_parsed)
        self.assertNotIn("SENTINEL_GT_", prompt)
        self.assertNotIn("MODEL_T1_SHOULD_NOT_APPEAR", prompt)
        for key in TIER2_ALL_KEYS:
            self.assertIn(key, prompt)

    def test_tier2_prompt_invalid_mode_raises(self):
        item = make_sample_item()
        with self.assertRaises(ValueError):
            build_tier2_prompt(item, mode="oracle")

    def test_valid_answers_for_item(self):
        item = make_sample_item()
        t1_valid, t2_valid = valid_answers_for_item(item)
        self.assertEqual(set(t1_valid.keys()), set(TIER1_KEYS))
        self.assertEqual(set(t2_valid.keys()), set(TIER2_ALL_KEYS))
        self.assertEqual(t1_valid["P1_cur"], {"A", "B", "C", "UNKNOWN"})
        self.assertEqual(t1_valid["P2_old"], {"A", "B", "C", "NEVER_MOVED", "UNKNOWN"})
        self.assertEqual(t1_valid["P3_mover"], {"RED", "BLUE", "NONE"})
        self.assertEqual(t1_valid["P4_saw"], {"YES", "NO"})
        self.assertEqual(t2_valid["B1_P_zone"], {"A", "B", "C", "NEVER_SEEN"})
        self.assertEqual(t2_valid["B2_Q_zone"], {"A", "B", "C", "NEVER_SEEN"})
        self.assertEqual(t2_valid["B3_reality_match"], {"YES", "NO"})
        self.assertEqual(t2_valid["B4_search_zone"], {"A", "B", "C", "NEVER_SEEN"})
        for mind_key in FIVE_MIND_KEYS:
            self.assertEqual(t2_valid[mind_key], {"occur", "disappear", "update", "null"})

    def test_parser_clean_json(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        payload = {
            "P1_cur": {"reason": "Target sits inside yellow zone B.", "answer": "B"},
            "P2_old": {"reason": "It started in zone A.", "answer": "A"},
            "P3_mover": {"reason": "Blue person carried it.", "answer": "BLUE"},
            "P4_saw": {"reason": "Red person was looking away.", "answer": "NO"},
        }
        res = parse_structured_response(json.dumps(payload), TIER1_KEYS, t1_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["parsed"]["P1_cur"]["answer"], "B")
        self.assertEqual(res["parsed"]["P3_mover"]["answer"], "BLUE")

    def test_parser_fenced_json_with_prose_and_normalization(self):
        item = make_sample_item()
        _, t2_valid = valid_answers_for_item(item)
        raw = (
            "Here is my step-by-step analysis of the video.\n"
            "```json\n"
            "{\n"
            '  "B1_P_zone": {"reason": "Red saw it in A.", "answer": " a "},\n'
            '  "B2_Q_zone": {"reason": "Blue moved it to B.", "answer": "b"},\n'
            '  "B3_reality_match": {"reason": "Red did not see the move.", "answer": "no"},\n'
            '  "B4_search_zone": {"reason": "Red checks A first.", "answer": "a"},\n'
            '  "m1": {"reason": "No new perception for Red.", "answer": "NULL"},\n'
            '  "m2": {"reason": "Blue updated location to B.", "answer": " Update "},\n'
            '  "m12": {"reason": "Red thinks Blue still thinks A.", "answer": "null"},\n'
            '  "m21": {"reason": "Blue knows Red still thinks A.", "answer": "OCCUR"},\n'
            '  "mc": {"reason": "Shared belief is broken.", "answer": "Disappear"}\n'
            "}\n"
            "```\n"
            "That concludes the evaluation."
        )
        res = parse_structured_response(raw, TIER2_ALL_KEYS, t2_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["parsed"]["B1_P_zone"]["answer"], "A")
        self.assertEqual(res["parsed"]["B3_reality_match"]["answer"], "NO")
        self.assertEqual(res["parsed"]["m1"]["answer"], "null")
        self.assertEqual(res["parsed"]["m2"]["answer"], "update")
        self.assertEqual(res["parsed"]["m21"]["answer"], "occur")
        self.assertEqual(res["parsed"]["mc"]["answer"], "disappear")

    def test_parser_rejects_missing_reason_or_invalid_answer_or_missing_key(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        bad_payload = {
            "P1_cur": {"reason": "   ", "answer": "A"},
            "P2_old": {"reason": "Started in A.", "answer": "Z"},
            "P3_mover": {"reason": "Moved by Red.", "answer": "RED"},
        }
        res = parse_structured_response(json.dumps(bad_payload), TIER1_KEYS, t1_valid)
        self.assertFalse(res["parse_ok"])
        self.assertGreaterEqual(len(res["errors"]), 3)

    def test_parser_broken_json_fallback(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        broken = (
            '{\n'
            '  "P1_cur": {"reason": "Currently in zone B.", "answer": "b"},\n'
            '  "P2_old": {"reason": "Originally in zone A.", "answer": "a"},\n'
            '  "P3_mover": {"reason": "Blue moved it.", "answer": "blue"},\n'
            '  "P4_saw": {"reason": "Red was absent.", "answer": "no"\n'
        )
        res = parse_structured_response(broken, TIER1_KEYS, t1_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["parsed"]["P1_cur"]["answer"], "B")
        self.assertEqual(res["parsed"]["P4_saw"]["answer"], "NO")

    def test_parser_key_value_text_fallback(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        text = (
            "P1_cur: The target sits inside zone C in the final frame. ANSWER: c\n"
            "P2_old: Before the move it was in zone A. ANSWER: A\n"
            "P3_mover: The red person placed it there. ANSWER: red\n"
            "P4_saw: Red performed the move directly. ANSWER: yes\n"
        )
        res = parse_structured_response(text, TIER1_KEYS, t1_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["parsed"]["P1_cur"]["answer"], "C")
        self.assertEqual(res["parsed"]["P3_mover"]["answer"], "RED")
        self.assertEqual(res["parsed"]["P4_saw"]["answer"], "YES")

    def test_parser_empty_input_and_no_valid_answers(self):
        empty_res = parse_structured_response("", TIER1_KEYS, None)
        self.assertFalse(empty_res["parse_ok"])
        self.assertEqual(len(empty_res["errors"]), len(TIER1_KEYS))

        raw = json.dumps(
            {
                "P1_cur": {"reason": "In zone A.", "answer": "a"},
                "P2_old": {"reason": "Never moved.", "answer": "never_moved"},
                "P3_mover": {"reason": "No mover.", "answer": "none"},
                "P4_saw": {"reason": "Red observed.", "answer": "yes"},
            }
        )
        no_val_res = parse_structured_response(raw, TIER1_KEYS, None)
        self.assertTrue(no_val_res["parse_ok"], no_val_res["errors"])
        self.assertEqual(no_val_res["parsed"]["P1_cur"]["answer"], "A")
        self.assertEqual(no_val_res["parsed"]["P2_old"]["answer"], "NEVER_MOVED")

    def test_parser_nested_json_wrapper(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        wrapped = {
            "analysis": "Person Q moved the object while Person P was away.",
            "answers": {
                "P1_cur": {"reason": "Object is in zone B.", "answer": "B"},
                "P2_old": {"reason": "Object started in zone A.", "answer": "A"},
                "P3_mover": {"reason": "Blue person moved it.", "answer": "BLUE"},
                "P4_saw": {"reason": "Red person did not see it.", "answer": "NO"},
            },
        }
        res = parse_structured_response(json.dumps(wrapped), TIER1_KEYS, t1_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["parsed"]["P1_cur"]["answer"], "B")
        self.assertEqual(res["parsed"]["P4_saw"]["answer"], "NO")

    def test_parser_merges_multiple_json_blocks_and_backfills_missing_keys(self):
        item = make_sample_item()
        t1_valid, t2_valid = valid_answers_for_item(item)
        two_blocks = (
            "Beliefs:\n"
            "```json\n"
            "{\n"
            '  "B1_P_zone": {"reason": "Red saw it in A.", "answer": "A"},\n'
            '  "B2_Q_zone": {"reason": "Blue placed it in B.", "answer": "B"},\n'
            '  "B3_reality_match": {"reason": "Mismatch.", "answer": "NO"},\n'
            '  "B4_search_zone": {"reason": "Red searches A.", "answer": "A"}\n'
            "}\n"
            "```\n"
            "Five Minds:\n"
            "```json\n"
            "{\n"
            '  "m1": {"reason": "Unchanged.", "answer": "null"},\n'
            '  "m2": {"reason": "Updated to B.", "answer": "update"},\n'
            '  "m12": {"reason": "Unchanged.", "answer": "null"},\n'
            '  "m21": {"reason": "Updated.", "answer": "update"},\n'
            '  "mc": {"reason": "Lost shared view.", "answer": "disappear"}\n'
            "}\n"
            "```\n"
        )
        res_two = parse_structured_response(two_blocks, TIER2_ALL_KEYS, t2_valid)
        self.assertTrue(res_two["parse_ok"], res_two["errors"])
        self.assertEqual(res_two["parsed"]["B1_P_zone"]["answer"], "A")
        self.assertEqual(res_two["parsed"]["m2"]["answer"], "update")

        conflict_blocks = (
            '{"P1_cur": {"reason": "Initial guess.", "answer": "A"}}\n'
            '{"P1_cur": {"reason": "Corrected after review.", "answer": "B"}, '
            '"P2_old": {"reason": "Started in A.", "answer": "A"}}\n'
            "P3_mover: Blue carried it. ANSWER: BLUE\n"
            "P4_saw: Red did not observe. ANSWER: NO\n"
        )
        res_merge = parse_structured_response(conflict_blocks, TIER1_KEYS, t1_valid)
        self.assertTrue(res_merge["parse_ok"], res_merge["errors"])
        self.assertEqual(res_merge["parsed"]["P1_cur"]["answer"], "B")
        self.assertEqual(res_merge["parsed"]["P1_cur"]["reason"], "Corrected after review.")
        self.assertEqual(res_merge["parsed"]["P3_mover"]["answer"], "BLUE")
        self.assertEqual(res_merge["parsed"]["P4_saw"]["answer"], "NO")

    def test_parser_regex_case_insensitive_keys_and_numbered_bulleted_prefixes(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        text = (
            "1. p1_cur: Target is in zone C. ANSWER: c\n"
            "2) **P2_OLD**: Started in zone A. ANSWER: a\n"
            "- p3_mover: Blue moved it. ANSWER: blue\n"
            "* P4_saw: Red watched it. ANSWER: yes\n"
        )
        res = parse_structured_response(text, TIER1_KEYS, t1_valid)
        self.assertTrue(res["parse_ok"], res["errors"])
        self.assertEqual(res["parsed"]["P1_cur"]["answer"], "C")
        self.assertEqual(res["parsed"]["P2_old"]["answer"], "A")
        self.assertEqual(res["parsed"]["P3_mover"]["answer"], "BLUE")
        self.assertEqual(res["parsed"]["P4_saw"]["answer"], "YES")

    def test_parser_rejects_empty_prose_reason_and_non_scalar_reason(self):
        item = make_sample_item()
        t1_valid, _ = valid_answers_for_item(item)
        empty_prose_reason = (
            "P1_cur: reason:\n"
            "answer: A\n"
            "P2_old: Started in A. ANSWER: A\n"
            "P3_mover: Red moved it. ANSWER: RED\n"
            "P4_saw: Red saw it. ANSWER: YES\n"
        )
        res_prose = parse_structured_response(empty_prose_reason, TIER1_KEYS, t1_valid)
        self.assertFalse(res_prose["parse_ok"])
        self.assertEqual(res_prose["parsed"]["P1_cur"]["reason"], "")

        non_scalar = {
            "P1_cur": {"reason": {"note": "bad"}, "answer": "A"},
            "P2_old": {"reason": ["list"], "answer": "A"},
            "P3_mover": {"reason": "Red moved it.", "answer": "RED"},
            "P4_saw": {"reason": "Red saw it.", "answer": "YES"},
        }
        res_non_scalar = parse_structured_response(json.dumps(non_scalar), TIER1_KEYS, t1_valid)
        self.assertFalse(res_non_scalar["parse_ok"])
        self.assertEqual(res_non_scalar["parsed"]["P1_cur"]["reason"], "")
        self.assertEqual(res_non_scalar["parsed"]["P2_old"]["reason"], "")

    def test_parser_json_null_handling(self):
        item = make_sample_item()
        t1_valid, t2_valid = valid_answers_for_item(item)
        t2_payload = {
            "B1_P_zone": {"reason": "Red saw A.", "answer": "A"},
            "B2_Q_zone": {"reason": "Blue saw B.", "answer": "B"},
            "B3_reality_match": {"reason": "Mismatch.", "answer": "NO"},
            "B4_search_zone": {"reason": "Red checks A.", "answer": "A"},
            "m1": {"reason": "No change.", "answer": None},
            "m2": {"reason": "Updated.", "answer": "update"},
            "m12": {"reason": "No change.", "answer": None},
            "m21": {"reason": "No change.", "answer": None},
            "mc": {"reason": "Lost shared view.", "answer": "disappear"},
        }
        res_json = parse_structured_response(json.dumps(t2_payload), TIER2_ALL_KEYS, t2_valid)
        self.assertTrue(res_json["parse_ok"], res_json["errors"])
        self.assertEqual(res_json["parsed"]["m1"]["answer"], "null")

        res_no_valid = parse_structured_response(json.dumps(t2_payload), TIER2_ALL_KEYS, None)
        self.assertTrue(res_no_valid["parse_ok"], res_no_valid["errors"])
        self.assertEqual(res_no_valid["parsed"]["m1"]["answer"], "null")

        broken_null = (
            "{\n"
            '  "m1": {"reason": "No change.", "answer": null},\n'
            '  "m2": {"reason": "Updated.", "answer": "update"\n'
        )
        res_broken = parse_structured_response(broken_null, ["m1", "m2"], t2_valid)
        self.assertTrue(res_broken["parse_ok"], res_broken["errors"])
        self.assertEqual(res_broken["parsed"]["m1"]["answer"], "null")

        bad_t1_null = {
            "P1_cur": {"reason": "Unclear.", "answer": None},
            "P2_old": {"reason": "In A.", "answer": "A"},
            "P3_mover": {"reason": "Red moved.", "answer": "RED"},
            "P4_saw": {"reason": "Red saw.", "answer": "YES"},
        }
        res_t1 = parse_structured_response(json.dumps(bad_t1_null), TIER1_KEYS, t1_valid)
        self.assertFalse(res_t1["parse_ok"])
        self.assertEqual(res_t1["parsed"]["P1_cur"]["answer"], "")

    def test_tier2_prompt_guards_non_dict_and_none_fields(self):
        item = make_sample_item()
        prompt_str_t1 = build_tier2_prompt(item, mode="chained", tier1_parsed="not-a-dict")
        self.assertIn("B1_P_zone", prompt_str_t1)
        prompt_none_fields = build_tier2_prompt(
            item,
            mode="chained",
            tier1_parsed={"P1_cur": {"reason": None, "answer": None}},
        )
        self.assertNotIn("None", prompt_none_fields)

    def test_tier1_prompt_target_crop_and_oneshot_schema(self):
        item = make_sample_item()
        prompt_no_crop = build_tier1_prompt(item, has_target_crop=False)
        prompt_with_crop = build_tier1_prompt(item, has_target_crop=True)
        self.assertNotIn("SENTINEL_GT_", prompt_no_crop)
        self.assertNotIn("SENTINEL_GT_", prompt_with_crop)
        self.assertNotIn("close-up reference crop", prompt_no_crop.lower())
        self.assertIn("close-up reference crop", prompt_with_crop.lower())
        self.assertIn("FIRST image", prompt_with_crop)
        self.assertIn("O1", prompt_with_crop)
        self.assertIn("flat", prompt_no_crop.lower())

        json_start = prompt_no_crop.index('{\n  "P1_cur"')
        schema_example = json.loads(prompt_no_crop[json_start:])
        self.assertEqual(set(schema_example.keys()), set(TIER1_KEYS))
        for key in TIER1_KEYS:
            self.assertIsInstance(schema_example[key], dict)
            self.assertIn("reason", schema_example[key])
            self.assertIn("answer", schema_example[key])
            self.assertNotIn("SENTINEL_GT_", str(schema_example[key]))

    def test_tier2_prompt_target_crop_oneshot_schema_and_empty_reason(self):
        item = make_sample_item()
        t1_parsed = {
            "P1_cur": {"reason": "", "answer": "B"},
            "P2_old": {"reason": "Started in zone A.", "answer": "A"},
            "P3_mover": {"reason": "   ", "answer": "BLUE"},
            "P4_saw": {"reason": "Red looked away.", "answer": "NO"},
        }
        prompt_no_crop = build_tier2_prompt(
            item,
            mode="chained",
            tier1_parsed=t1_parsed,
            has_target_crop=False,
        )
        prompt_with_crop = build_tier2_prompt(
            item,
            mode="chained",
            tier1_parsed=t1_parsed,
            has_target_crop=True,
        )
        self.assertNotIn("SENTINEL_GT_", prompt_no_crop)
        self.assertNotIn("SENTINEL_GT_", prompt_with_crop)
        self.assertNotIn("close-up reference crop", prompt_no_crop.lower())
        self.assertIn("close-up reference crop", prompt_with_crop.lower())
        self.assertIn("FIRST image", prompt_with_crop)
        self.assertIn("flat", prompt_no_crop.lower())

        self.assertIn("- P1_cur: answer=B\n", prompt_no_crop)
        self.assertNotIn("- P1_cur: answer=B | reason=", prompt_no_crop)
        self.assertIn("- P3_mover: answer=BLUE\n", prompt_no_crop)
        self.assertNotIn("- P3_mover: answer=BLUE | reason=", prompt_no_crop)
        self.assertIn("- P2_old: answer=A | reason=Started in zone A.\n", prompt_no_crop)
        self.assertIn("- P4_saw: answer=NO | reason=Red looked away.\n", prompt_no_crop)

        json_start = prompt_no_crop.index('{\n  "B1_P_zone"')
        schema_example = json.loads(prompt_no_crop[json_start:])
        self.assertEqual(set(schema_example.keys()), set(TIER2_ALL_KEYS))
        for key in TIER2_ALL_KEYS:
            self.assertIsInstance(schema_example[key], dict)
            self.assertIn("reason", schema_example[key])
            self.assertIn("answer", schema_example[key])
            self.assertNotIn("SENTINEL_GT_", str(schema_example[key]))

    def test_parser_answers_ok_for_flat_nested_missing_and_invalid(self):
        item = make_sample_item()
        t1_valid, t2_valid = valid_answers_for_item(item)

        clean_nested_t1 = {
            "P1_cur": {"reason": "Target is in zone B.", "answer": "B"},
            "P2_old": {"reason": "Target began in zone A.", "answer": "A"},
            "P3_mover": {"reason": "Blue carried it.", "answer": "BLUE"},
            "P4_saw": {"reason": "Red was absent.", "answer": "NO"},
        }
        res_clean = parse_structured_response(json.dumps(clean_nested_t1), TIER1_KEYS, t1_valid)
        self.assertTrue(res_clean["parse_ok"], res_clean["errors"])
        self.assertTrue(res_clean["answers_ok"])

        flat_t1 = {
            "P1_cur": "B",
            "P2_old": "A",
            "P3_mover": "BLUE",
            "P4_saw": "NO",
        }
        res_flat_t1 = parse_structured_response(json.dumps(flat_t1), TIER1_KEYS, t1_valid)
        self.assertFalse(res_flat_t1["parse_ok"])
        self.assertTrue(res_flat_t1["answers_ok"])
        self.assertEqual(res_flat_t1["parsed"]["P1_cur"]["answer"], "B")
        self.assertEqual(res_flat_t1["parsed"]["P1_cur"]["reason"], "")

        flat_t1_null = {
            "P1_cur": None,
            "P2_old": "A",
            "P3_mover": "BLUE",
            "P4_saw": "NO",
        }
        res_flat_null = parse_structured_response(json.dumps(flat_t1_null), TIER1_KEYS, t1_valid)
        self.assertFalse(res_flat_null["parse_ok"])
        self.assertFalse(res_flat_null["answers_ok"])
        self.assertEqual(res_flat_null["parsed"]["P1_cur"]["answer"], "")

        flat_t1_invalid = {
            "P1_cur": "Z",
            "P2_old": "A",
            "P3_mover": "BLUE",
            "P4_saw": "NO",
        }
        res_flat_invalid = parse_structured_response(json.dumps(flat_t1_invalid), TIER1_KEYS, t1_valid)
        self.assertFalse(res_flat_invalid["parse_ok"])
        self.assertFalse(res_flat_invalid["answers_ok"])

        truncated_flat_t1_null = (
            "{\n"
            '  "P1_cur": null,\n'
            '  "P2_old": "A",\n'
            '  "P3_mover": "BLUE",\n'
            '  "P4_saw": "NO"\n'
        )
        res_trunc_t1_null = parse_structured_response(truncated_flat_t1_null, TIER1_KEYS, t1_valid)
        self.assertFalse(res_trunc_t1_null["parse_ok"])
        self.assertFalse(res_trunc_t1_null["answers_ok"])
        self.assertEqual(res_trunc_t1_null["parsed"]["P1_cur"]["answer"], "")

        truncated_flat_m_null = '{\n  "m1": null,\n  "m2": "update"\n'
        res_trunc_m_null = parse_structured_response(truncated_flat_m_null, ["m1", "m2"], t2_valid)
        self.assertFalse(res_trunc_m_null["parse_ok"])
        self.assertTrue(res_trunc_m_null["answers_ok"])
        self.assertEqual(res_trunc_m_null["parsed"]["m1"]["answer"], "null")

        flat_t2 = {
            "B1_P_zone": "A",
            "B2_Q_zone": "B",
            "B3_reality_match": "NO",
            "B4_search_zone": "A",
            "m1": None,
            "m2": "update",
            "m12": "null",
            "m21": "occur",
            "mc": "disappear",
        }
        res_flat_t2 = parse_structured_response(json.dumps(flat_t2), TIER2_ALL_KEYS, t2_valid)
        self.assertFalse(res_flat_t2["parse_ok"])
        self.assertTrue(res_flat_t2["answers_ok"])
        self.assertEqual(res_flat_t2["parsed"]["m1"]["answer"], "null")

        nested_disallowed_null = {
            "P1_cur": {"reason": "Unclear.", "answer": None},
            "P2_old": {"reason": "In zone A.", "answer": "A"},
            "P3_mover": {"reason": "Blue moved it.", "answer": "BLUE"},
            "P4_saw": {"reason": "Red did not see.", "answer": "NO"},
        }
        res_nested_null = parse_structured_response(
            json.dumps(nested_disallowed_null), TIER1_KEYS, t1_valid
        )
        self.assertFalse(res_nested_null["parse_ok"])
        self.assertFalse(res_nested_null["answers_ok"])
        self.assertEqual(res_nested_null["parsed"]["P1_cur"]["answer"], "")

        invalid_t1 = {
            "P1_cur": {"reason": "In zone Z.", "answer": "Z"},
            "P2_old": {"reason": "In zone A.", "answer": "A"},
            "P3_mover": {"reason": "Blue moved it.", "answer": "BLUE"},
            "P4_saw": {"reason": "Red did not see.", "answer": "NO"},
        }
        res_invalid = parse_structured_response(json.dumps(invalid_t1), TIER1_KEYS, t1_valid)
        self.assertFalse(res_invalid["parse_ok"])
        self.assertFalse(res_invalid["answers_ok"])

        missing_t1 = {
            "P1_cur": "B",
            "P2_old": "A",
            "P3_mover": "BLUE",
        }
        res_missing = parse_structured_response(json.dumps(missing_t1), TIER1_KEYS, t1_valid)
        self.assertFalse(res_missing["parse_ok"])
        self.assertFalse(res_missing["answers_ok"])

        empty_ans_t1 = {
            "P1_cur": {"reason": "Unsure.", "answer": ""},
            "P2_old": {"reason": "In zone A.", "answer": "A"},
            "P3_mover": {"reason": "Blue moved it.", "answer": "BLUE"},
            "P4_saw": {"reason": "Red did not see.", "answer": "NO"},
        }
        res_empty_ans = parse_structured_response(json.dumps(empty_ans_t1), TIER1_KEYS, t1_valid)
        self.assertFalse(res_empty_ans["parse_ok"])
        self.assertFalse(res_empty_ans["answers_ok"])

        res_empty_raw = parse_structured_response("", TIER1_KEYS, t1_valid)
        self.assertFalse(res_empty_raw["parse_ok"])
        self.assertFalse(res_empty_raw["answers_ok"])

    def test_zero_comments_and_docstrings_in_prompt_files(self):
        root = Path(__file__).resolve().parent.parent
        files = [
            root / "src" / "prompts" / "__init__.py",
            root / "src" / "prompts" / "tier1_perception.py",
            root / "src" / "prompts" / "tier2_five_minds.py",
            root / "src" / "prompts" / "parser.py",
            root / "tests" / "test_prompts_and_parser.py",
        ]
        for path in files:
            source = path.read_text(encoding="utf-8")
            with path.open("rb") as fh:
                for tok in tokenize.tokenize(fh.readline):
                    self.assertNotEqual(tok.type, tokenize.COMMENT, f"Comment in {path}")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertIsNone(ast.get_docstring(node), f"Docstring in {path}")


if __name__ == "__main__":
    unittest.main()
