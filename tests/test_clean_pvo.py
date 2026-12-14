import os
import sys
import unittest
from decimal import Decimal

from pyspark.sql import SparkSession

from jobs.cleaning.clean_pvo import (
    AUDIT,
    PVO_VALUE_COLUMN,
    aggregate_pvo,
    filter_negative_pvo,
)


class PVOAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        cls.spark = (SparkSession.builder.master("local[1]")
                     .appName("pvo_aggregation_tests")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", "1")
                     .getOrCreate())

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def tearDown(self):
        AUDIT.clear()

    def frame(self, rows):
        return self.spark.createDataFrame(
            rows, f"MATERIAL_ID string, PLANT_CODE string, {PVO_VALUE_COLUMN} string"
        )

    def test_sums_identical_purchases_and_preserves_different_plants(self):
        df = self.frame([
            ("A", "P1", "0.100000001"),
            ("A", "P1", "0.100000001"),
            ("A", "P1", "0.200000002"),
            ("A", "P2", "3"),
        ])
        rows = {r["PLANT_CODE"]: r for r in aggregate_pvo(filter_negative_pvo(df)).collect()}
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows["P1"][PVO_VALUE_COLUMN], Decimal("0.400000004"))
        self.assertEqual(rows["P1"]["SOURCE_ROW_COUNT"], 3)
        self.assertEqual(rows["P2"][PVO_VALUE_COLUMN], Decimal("3"))
        self.assertEqual(rows["P2"]["SOURCE_ROW_COUNT"], 1)

    def test_invalid_purchase_values_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "missing/malformed"):
            filter_negative_pvo(self.frame([("A", "P1", "invalid")]))

    def test_empty_input_reconciles(self):
        self.assertEqual(
            aggregate_pvo(filter_negative_pvo(self.frame([]))).count(), 0
        )


if __name__ == "__main__":
    unittest.main()
