import os
import sys
import unittest
from unittest.mock import patch

from pyspark.sql import SparkSession

from jobs.translation.retry_french import FRENCH_HINT, apply_retries, french_rows
from jobs.translation.translate_text import translate_batch


class FrenchRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        cls.spark = (SparkSession.builder.master("local[1]").appName("french_retry_test")
                     .config("spark.ui.enabled", "false").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_only_exact_french_labels_are_replaced(self):
        frame = self.spark.createDataFrame([
            ("Gant 11", ("French", "Gant 11", "TRANSLATED")),
            ("Gant 11", ("English", "Gant 11", "TRANSLATED")),
            ("Gant 11", ("French/English", "old mixed", "TRANSLATION_REVIEW")),
            ("Guanto", (" fr ", "old", "TRANSLATED")),
        ], "MATERIAL_DESC string, MATERIAL_DESC_TRANSLATION "
           "struct<DETECTED_LANGUAGE:string,TRANSLATED_TEXT_EN:string,STATUS:string>")
        lookup = self.spark.createDataFrame([
            ("Gant 11", "French", "Glove 11", "TRANSLATED", []),
            ("Guanto", "Italian", "Glove", "TRANSLATION_REVIEW", ["MODEL_UNCERTAIN"]),
        ], "ORIGINAL_TEXT string, DETECTED_LANGUAGE string, TRANSLATED_TEXT_EN string, "
           "STATUS string, REVIEW_FLAGS array<string>")
        self.assertEqual(french_rows(frame, "MATERIAL_DESC").count(), 2)
        rows = apply_retries(frame, "MATERIAL_DESC", lookup).collect()
        by_language = {row.MATERIAL_DESC_TRANSLATION_BEFORE_FRENCH_RETRY.DETECTED_LANGUAGE: row
                       for row in rows}
        self.assertEqual(by_language["French"].MATERIAL_DESC_TRANSLATION.TRANSLATED_TEXT_EN, "Glove 11")
        self.assertTrue(by_language["French"].FRENCH_RETRY_APPLIED)
        self.assertEqual(by_language["English"].MATERIAL_DESC_TRANSLATION.TRANSLATED_TEXT_EN, "Gant 11")
        self.assertFalse(by_language["French/English"].FRENCH_RETRY_APPLIED)
        self.assertEqual(by_language[" fr "].FRENCH_RETRY_REVIEW_FLAGS, ["MODEL_UNCERTAIN"])
        self.assertEqual(by_language[" fr "].MATERIAL_DESC_TRANSLATION_BEFORE_FRENCH_RETRY.TRANSLATED_TEXT_EN, "old")

    def test_missing_retry_is_an_error(self):
        frame = self.spark.createDataFrame([("abc", ("fr",))],
            "MATERIAL_DESC string, MATERIAL_DESC_TRANSLATION struct<DETECTED_LANGUAGE:string>")
        lookup = self.spark.createDataFrame([], "ORIGINAL_TEXT string, REVIEW_FLAGS array<string>")
        with self.assertRaisesRegex(ValueError, "Missing French retry"):
            apply_retries(frame, "MATERIAL_DESC", lookup)

    def test_french_hint_reuses_identifier_protection(self):
        with patch("jobs.translation.translate_text.request_qwen",
                   return_value='[{"id":0,"language":"French","translation":"Glove [[KEEP0001]]","uncertain":false}]') as request:
            result = translate_batch(None, ["Gant 11"], source_hint=FRENCH_HINT)[0]
        self.assertEqual(result["TRANSLATED_TEXT_EN"], "Glove 11")
        self.assertIn("previously labelled French", request.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
