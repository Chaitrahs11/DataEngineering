import os
import sys
import unittest

from pyspark.sql import SparkSession, functions as F

from jobs.mapping.map_chemicals import pvo_record_id


class FrenchRetryMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        cls.spark = (SparkSession.builder.master("local[1]")
                     .appName("french_retry_mapping_test")
                     .config("spark.ui.enabled", "false").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_record_id_is_preserved_when_french_translation_changes(self):
        original = self.spark.createDataFrame(
            [("1", "Gant", ("French", "Gant"))],
            "MATERIAL_ID string, MATERIAL_DESC string, MATERIAL_DESC_TRANSLATION "
            "struct<DETECTED_LANGUAGE:string,TRANSLATED_TEXT_EN:string>",
        )
        retry = (original
                 .withColumn("MATERIAL_DESC_TRANSLATION_BEFORE_FRENCH_RETRY",
                             F.col("MATERIAL_DESC_TRANSLATION"))
                 .withColumn("FRENCH_RETRY_APPLIED", F.lit(True))
                 .withColumn("FRENCH_RETRY_REVIEW_FLAGS", F.array().cast("array<string>"))
                 .withColumn("MATERIAL_DESC_TRANSLATION",
                             F.struct(F.lit("French").alias("DETECTED_LANGUAGE"),
                                      F.lit("Glove").alias("TRANSLATED_TEXT_EN"))))
        old_id = original.select(pvo_record_id(original).alias("id")).first().id
        new_id = retry.select(pvo_record_id(retry, french_retry=True).alias("id")).first().id
        self.assertEqual(old_id, new_id)

    def test_retry_requires_original_translation(self):
        frame = self.spark.createDataFrame([("1",)], "MATERIAL_ID string")
        with self.assertRaisesRegex(ValueError, "missing original translation metadata"):
            pvo_record_id(frame, french_retry=True)


if __name__ == "__main__":
    unittest.main()
