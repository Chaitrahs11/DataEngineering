import unittest
from unittest.mock import MagicMock, patch

from jobs.cleaning.clean_soc import clean_soc_record, read_and_clean_soc


class SOCCleaningTests(unittest.TestCase):
    def record(self, **overrides):
        record = {
            "Authority": " BOMcheck ",
            "LODS Substance Name": " Methanol\n",
            "CAS No.": "CAS (67 56 1)",
            "CAS Name": None,
            "Siemens Master Database Synonyms": "['Methyl alcohol', 'Methanol']",
            "Threshold": "No intentionally added content",
        }
        record.update(overrides)
        return record

    def test_normalizes_text_and_cas_without_altering_regulatory_meaning(self):
        record = self.record()
        cleaned, flags = clean_soc_record(record)
        self.assertEqual(cleaned["CAS No."], "67-56-1")
        self.assertEqual(cleaned["LODS Substance Name"], "Methanol")
        self.assertEqual(cleaned["Authority"], "BOMcheck")
        self.assertEqual(cleaned["Threshold"], record["Threshold"])
        self.assertEqual(cleaned["Siemens Master Database Synonyms"],
                         record["Siemens Master Database Synonyms"])
        self.assertTrue(flags[4])
        self.assertEqual(flags[5], "")

    def test_missing_authority_and_name_are_retained_and_flagged(self):
        cleaned, flags = clean_soc_record(self.record(**{
            "Authority": None, "LODS Substance Name": None,
        }))
        self.assertIsNone(cleaned["Authority"])
        self.assertIn("missing_authority", flags[5])
        self.assertIn("missing_substance_name", flags[5])
        self.assertTrue(flags[4])

    def test_unsafe_cas_is_not_mapping_ready(self):
        for cas in (None, "Mixture", "67-56-2", "67-56-1; 71-43-2"):
            with self.subTest(cas=cas):
                _, flags = clean_soc_record(self.record(**{"CAS No.": cas}))
                self.assertFalse(flags[4])
                self.assertTrue(flags[5])

    def test_retains_duplicate_cas_name_and_exact_source_rows(self):
        header = ["Authority", "LODS Substance Name", "CAS No.", "CAS Name",
                  "Siemens Master Database Synonyms"]
        rows = [
            header,
            ["First authority", " Methanol ", "67 56 1", None, None],
            ["Second authority", "Methanol", "67-56-1", None, None],
            ["Second authority", "Methanol", "67-56-1", None, None],
            ["Other authority", "Different name", "67-56-1", None, None],
            ["Invalid 1", "Methanol", "invalid", None, None],
            ["Invalid 2", "Methanol", "invalid", None, None],
            ["Blank 1", None, "67-56-1", None, None],
            ["Blank 2", None, "67-56-1", None, None],
        ]
        workbook = MagicMock()
        workbook.__getitem__.return_value.iter_rows.return_value = iter(rows)
        with patch("jobs.cleaning.clean_soc.load_workbook", return_value=workbook):
            _, cleaned, counts = read_and_clean_soc()
        self.assertEqual(counts["input"], 8)
        self.assertEqual(len(cleaned), 8)
        self.assertEqual(cleaned[0][1], "First authority")
        self.assertEqual(cleaned[1][1], "Second authority")
        self.assertEqual(cleaned[2][1], "Second authority")
        self.assertEqual(cleaned[3][2], "Different name")
        workbook.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
