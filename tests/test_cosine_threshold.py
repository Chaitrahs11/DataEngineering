import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pyspark.sql import SparkSession

from jobs.mapping.apply_cosine_threshold import (
    add_selected_product_ambiguity, apply_threshold, prepare_name_only_source,
)
from jobs.mapping.map_chemicals import QUERY_INSTRUCTION


class CosineThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        cls.spark = (SparkSession.builder.master("local[1]")
                     .appName("cosine_threshold_tests")
                     .config("spark.ui.enabled", "false").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_threshold_conflicts_multiple_and_existing_statuses(self):
        def candidate(identifier, score, conflicts=()):
            return {"id": identifier, "cosine": score, "conflicts": list(conflicts)}

        schema = ("row_id string, MATCH_STATUS string, MATCH_METHOD string, "
                  "MATCH_REASON string, SDS_PRODUCT_ID string, SUGGESTED_SDS_PRODUCT_ID string, "
                  "CANDIDATES_JSON string")
        rows = [
            ("boundary", "REVIEW", "old", "old", None, "a", json.dumps([candidate("a", .75)])),
            ("below", "REVIEW", "old", "old", None, "b", json.dumps([candidate("b", .7499)])),
            ("conflict", "REVIEW", "old", "old", None, None,
             json.dumps([candidate("c", .99, ["supplier_conflict"])])),
            ("multiple", "REVIEW", "old", "old", None, "a",
             json.dumps([candidate("a", .8), candidate("b", .9)])),
            ("accepted", "ACCEPTED", "exact", "exact", "exact-id", None, "[]"),
            ("unmatched", "UNMATCHED", "NONE", "none", None, None, "[]"),
        ]
        result = {r.row_id: r for r in apply_threshold(
            self.spark.createDataFrame(rows, schema)
        ).collect()}
        self.assertEqual(result["boundary"].MATCH_STATUS, "MAPPED")
        self.assertEqual(result["boundary"].SDS_PRODUCT_ID, "a")
        self.assertEqual(result["boundary"].MAPPED_COSINE_SCORE, .75)
        self.assertIsNone(result["boundary"].SUGGESTED_SDS_PRODUCT_ID)
        self.assertEqual(result["below"].MATCH_STATUS, "REVIEW")
        self.assertEqual(result["conflict"].MATCH_STATUS, "REVIEW")
        self.assertEqual(result["multiple"].SDS_PRODUCT_ID, "b")
        self.assertEqual(result["multiple"].COSINE_075_CANDIDATE_COUNT, 2)
        self.assertEqual(result["accepted"].SDS_PRODUCT_ID, "exact-id")
        self.assertEqual(result["accepted"].MATCH_STATUS, "ACCEPTED")
        self.assertEqual(result["unmatched"].MATCH_STATUS, "UNMATCHED")

    def test_name_only_retains_conflicts_and_selects_highest_score(self):
        frame = self.spark.createDataFrame([
            ("REVIEW", "old", "old", None, None, json.dumps([
                {"id": "safe", "cosine": .76, "conflicts": []},
                {"id": "flagged", "cosine": .90, "conflicts": ["supplier_conflict"]},
            ])),
        ], "MATCH_STATUS string, MATCH_METHOD string, MATCH_REASON string, "
           "SDS_PRODUCT_ID string, SUGGESTED_SDS_PRODUCT_ID string, CANDIDATES_JSON string")
        row = apply_threshold(frame, name_only=True).first()
        self.assertEqual(row.MATCH_STATUS, "MAPPED")
        self.assertEqual(row.MATCH_METHOD, "COSINE_075_NAME_ONLY")
        self.assertEqual(row.SDS_PRODUCT_ID, "flagged")
        self.assertEqual(json.loads(row.MAPPED_CONFLICTS_JSON), ["supplier_conflict"])
        self.assertEqual(row.COSINE_075_CANDIDATE_COUNT, 2)

    def test_selected_product_ambiguity_flags_shared_sds_name(self):
        products = [
            SimpleNamespace(SDS_PRODUCT_ID="a", ORIGINAL_ALIASES_JSON='["Cleaner ABC"]'),
            SimpleNamespace(SDS_PRODUCT_ID="b", ORIGINAL_ALIASES_JSON='["cleaner abc"]'),
            SimpleNamespace(SDS_PRODUCT_ID="c", ORIGINAL_ALIASES_JSON='["Other"]'),
        ]
        product_frame = SimpleNamespace(
            select=lambda *args: SimpleNamespace(toLocalIterator=lambda: iter(products))
        )
        fake_spark = SimpleNamespace(
            read=SimpleNamespace(parquet=lambda _: product_frame),
            createDataFrame=self.spark.createDataFrame,
        )
        frame = self.spark.createDataFrame(
            [("a",), ("c",), (None,)], "SDS_PRODUCT_ID string"
        )
        rows = {r.SDS_PRODUCT_ID: r for r in add_selected_product_ambiguity(fake_spark, frame).collect()}
        self.assertTrue(rows["a"].SDS_NAME_AMBIGUOUS)
        self.assertEqual(rows["a"].SDS_NAME_PRODUCT_COUNT, 2)
        self.assertFalse(rows["c"].SDS_NAME_AMBIGUOUS)
        self.assertIsNone(rows[None].SDS_NAME_AMBIGUOUS)

    def test_invalid_candidate_data_is_rejected(self):
        frame = self.spark.createDataFrame(
            [("REVIEW", '[{"id": "a", "cosine": 0.9}]')],
            "MATCH_STATUS string, CANDIDATES_JSON string",
        )
        with self.assertRaisesRegex(ValueError, "Invalid candidate evidence"):
            apply_threshold(frame)

    def test_exact_matches_obey_cosine_and_flag_duplicate_names(self):
        frame = self.spark.createDataFrame([
            ("p1", "Same", "Supplier A", ("Same",), "ACCEPTED", "old-id", "exact", "old", "[]"),
            ("p2", "Other", "Supplier A", ("Other",), "ACCEPTED", "old-id", "exact", "old", "[]"),
        ], "PVO_RECORD_ID string, MATERIAL_DESC string, SUPPLIER_NAME1 string, "
           "MATERIAL_DESC_TRANSLATION struct<TRANSLATED_TEXT_EN:string>, MATCH_STATUS string, "
           "SDS_PRODUCT_ID string, MATCH_METHOD string, MATCH_REASON string, CANDIDATES_JSON string")
        frame = frame.withColumn("SUGGESTED_SDS_PRODUCT_ID", frame.SDS_PRODUCT_ID)

        def product(identifier, name, supplier):
            return SimpleNamespace(
                SDS_PRODUCT_ID=identifier, PRODUCT_NAME=name, SUPPLIER_KEY=supplier,
                ORIGINAL_ALIASES_JSON=json.dumps([name]), ENGLISH_ALIASES_JSON="[]",
                TRANSLATION_STATUSES_JSON="[]",
            )

        products = [product("a", "Same", "supplier a"), product("b", "Same", "supplier b"),
                    product("c", "Other", "supplier a")]
        fake_spark = SimpleNamespace(
            read=SimpleNamespace(parquet=lambda _: SimpleNamespace(toLocalIterator=lambda: iter(products))),
            createDataFrame=self.spark.createDataFrame,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "data" / "gold" / "sds_products_qwen.parquet"
            checkpoint.mkdir(parents=True)
            (checkpoint / "_SUCCESS").touch()
            cache = root / "data" / "cache" / "mapping_cache_french_retry.sqlite3"
            cache.parent.mkdir(parents=True)
            with closing(sqlite3.connect(cache)) as db:
                db.execute("CREATE TABLE embeddings (endpoint text, model text, text text, vector text)")
                for text, vector in [
                    (QUERY_INSTRUCTION + "Same", [1, 0]), ("Same", [.8, .6]),
                    (QUERY_INSTRUCTION + "Other", [1, 0]), ("Other", [.7, .714142842854285]),
                ]:
                    db.execute("INSERT INTO embeddings VALUES (?, ?, ?, ?)",
                               ("https://example.test", "model", text, json.dumps(vector)))
                db.commit()
            with patch("jobs.mapping.apply_cosine_threshold.ROOT", root), \
                 patch("jobs.mapping.apply_cosine_threshold.dotenv_values", return_value={}), \
                 patch.dict(os.environ, {"OPENAI_BASE_URL": "https://example.test", "EMBEDDING_MODEL": "model"}):
                prepared = prepare_name_only_source(fake_spark, frame, checkpoint, cache)
                rows = {r.PVO_RECORD_ID: r for r in apply_threshold(prepared, name_only=True).collect()}
        self.assertEqual(rows["p1"].MATCH_STATUS, "MAPPED")
        self.assertEqual(rows["p1"].SDS_PRODUCT_ID, "a")
        self.assertTrue(rows["p1"].NAME_AMBIGUOUS)
        self.assertEqual(rows["p1"].EXACT_NAME_PRODUCT_COUNT, 2)
        self.assertEqual(rows["p2"].MATCH_STATUS, "REVIEW")
        self.assertIsNone(rows["p2"].SDS_PRODUCT_ID)


if __name__ == "__main__":
    unittest.main()
