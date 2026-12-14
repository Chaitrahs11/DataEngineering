import json
import unittest
from unittest.mock import patch

from jobs.mapping.review_name_matches import parse_reviews, request_reviews, select_candidates


def candidate(identifier, score):
    return {
        "id": identifier, "name": identifier, "cosine": score,
        "english_names": [], "conflicts": [],
    }


class NameReviewTests(unittest.TestCase):
    def test_selects_mapped_product_or_three_highest_review_candidates(self):
        candidates = [candidate("a", .6), candidate("b", .8),
                      candidate("c", .7), candidate("d", .9)]
        self.assertEqual([c["id"] for c in select_candidates("MAPPED", "a", candidates)], ["a"])
        self.assertEqual([c["id"] for c in select_candidates("REVIEW", None, candidates)],
                         ["d", "b", "c"])
        self.assertEqual(select_candidates("REVIEW", None, []), [])
        with self.assertRaisesRegex(ValueError, "missing from"):
            select_candidates("MAPPED", "missing", candidates)

    def test_rejects_bad_candidate_scores(self):
        with self.assertRaisesRegex(ValueError, "invalid cosine"):
            select_candidates("REVIEW", None, [candidate("a", float("nan"))])

    def test_response_requires_valid_ids_decisions_and_reasons(self):
        for response in (
            '[{"id": 0, "decision": "MAYBE", "reason": "x"}]',
            '[{"id": 0, "decision": "MATCH", "reason": ""}]',
            '[{"id": 1, "decision": "MATCH", "reason": "x"}]',
            '[{"id": 0, "decision": "MATCH", "reason": "x"}, '
            '{"id": 0, "decision": "MATCH", "reason": "x"}]',
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_reviews(response, [0])

    def test_request_preserves_response_id_order(self):
        response = json.dumps([
            {"id": 1, "decision": "UNCERTAIN", "reason": "unknown"},
            {"id": 0, "decision": "NOT_MATCH", "reason": "different product"},
        ])
        with patch("jobs.mapping.review_name_matches.request_qwen", return_value=response):
            result = request_reviews(object(), [{"pvo_name": "a"}, {"pvo_name": "b"}])
        self.assertEqual([item["decision"] for item in result], ["NOT_MATCH", "UNCERTAIN"])

    def test_invalid_response_retries_without_accepting_bad_data(self):
        valid = '[{"id": 0, "decision": "UNCERTAIN", "reason": "not enough evidence"}]'
        with patch("jobs.mapping.review_name_matches.request_qwen",
                   side_effect=["not json", valid]) as request:
            result = request_reviews(object(), [{"pvo_name": "a"}])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result[0]["decision"], "UNCERTAIN")

    def test_repeated_invalid_responses_fail_explicitly(self):
        with patch("jobs.mapping.review_name_matches.request_qwen", return_value="not json"):
            with self.assertRaisesRegex(ValueError, "after three attempts"):
                request_reviews(object(), [{"pvo_name": "a"}])


if __name__ == "__main__":
    unittest.main()
