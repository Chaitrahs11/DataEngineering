import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

from jobs.cleaning.clean_sds import (
    fill_blank_cas,
    parse_cas,
    parse_concentration,
    print_review_summary,
)


class SDSCleaningTests(unittest.TestCase):
    def test_concentration_formats(self):
        for value, expected in [
            ("0.1 < 1.0", (0.1, 1.0)),
            (">= 1.0 < 10.0", (1.0, 10.0)),
            ("1,5 - 2,5%", (1.5, 2.5)),
            ("20%", (20.0, 20.0)),
            ("<5%", (0.0, 5.0)),
            ("\u2265 5%", (5.0, 100.0)),
            (">= 1 - < 3", (1.0, 3.0)),
            ("1\u202f\u2013\u202f<10", (1.0, 10.0)),
            ("1.0E-4 - 0.09", (0.0001, 0.09)),
            (">= 2.0E-4 < 0.0015", (0.0002, 0.0015)),
        ]:
            with self.subTest(value=value):
                self.assertEqual(parse_concentration(value, False)[:2], expected)

    def test_unsafe_concentrations_are_not_guessed(self):
        for value in ("4.5, 0.9, 4.5", "-5", "101", "20-10", "<0", ">100",
                      "< 10.0 - 20.0", "1e4", ">=3 - <1"):
            with self.subTest(value=value):
                self.assertEqual(parse_concentration(value, False)[:2], (None, None))
        self.assertEqual(parse_concentration("2026-01-05", True)[2], "excel_date_review")
        self.assertEqual(parse_concentration(None, False)[2], "missing")

    def test_cas_cleanup_and_ambiguity(self):
        self.assertEqual(parse_cas("CAS (67 56 1)", False), (["67-56-1"], None))
        self.assertEqual(parse_cas("106-97-8-", False), (["106-97-8"], None))
        self.assertEqual(parse_cas("67-56-1; 71-43-2", False),
                         (["67-56-1", "71-43-2"], None))
        self.assertEqual(parse_cas("2026-01-05", True)[1], "excel_date")
        self.assertEqual(parse_cas("67375-30-85", False)[0], [])

    def test_fill_requires_unambiguous_same_product_supplier_and_name(self):
        raw = ("Product", "Supplier", "Methanol", "67-56-1", "20%", "Site")
        reference = (2, *raw, "Product", "Supplier", "Methanol", "Site",
                     "67-56-1", True, True, 20.0, 20.0, "single")
        blank = (3, "Product", "Supplier", "Methanol", None, "20%", "Site",
                 "blank_or_placeholder")
        other_supplier = (4, "Product", "Other", "Methanol", None, "20%", "Site",
                          "blank_or_placeholder")
        rows = [reference]
        counts, concentrations = Counter(), Counter()
        remaining = fill_blank_cas(
            rows, [blank, other_supplier], counts, concentrations,
            Counter(blank_or_placeholder=2),
        )
        self.assertEqual(remaining, [other_supplier])
        self.assertEqual(counts["cas_filled"], 1)
        self.assertEqual(rows[-1][11], "67-56-1")

    def test_review_summary_groups_rejections_and_limits_examples(self):
        rejects = [
            (2, "Product", "Supplier", "Ingredient", "bad", "20%", "Site", "invalid"),
            (3, "Product", "Supplier", "Ingredient", "bad", "20%", "Site", "invalid"),
            (4, "Product", "Supplier", "Ingredient", "other", "20%", "Site", "invalid"),
        ]
        output = StringIO()
        with redirect_stdout(output):
            print_review_summary([], rejects, limit=1)
        report = output.getvalue()
        self.assertIn("3 rows; 2 distinct values", report)
        self.assertIn("Excel row 2 | 'bad'", report)
        self.assertNotIn("'other'", report)


if __name__ == "__main__":
    unittest.main()
