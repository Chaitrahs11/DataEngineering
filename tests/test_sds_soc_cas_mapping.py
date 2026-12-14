import os
import sys
import unittest

from pyspark.sql import SparkSession

from jobs.mapping.map_chemicals import product_id
from jobs.mapping.map_sds_soc_cas import build_matches, build_product_links, build_sds_soc_matches


class CasMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["PYSPARK_PYTHON"] = sys.executable
        cls.spark = (SparkSession.builder.master("local[1]")
                     .appName("sds_soc_cas_tests")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", "1").getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_only_both_matches_are_kept_with_all_soc_records(self):
        product = product_id("Product A", None)
        pvo = self.spark.createDataFrame([
            ("p1", "ACCEPTED", product),
            ("p2", "MAPPED", product),
            ("review", "REVIEW", product),
            ("unmatched", "UNMATCHED", None),
        ], "PVO_RECORD_ID string, MATCH_STATUS string, SDS_PRODUCT_ID string")
        sds = self.spark.createDataFrame([
            ("Product A", None, "good", "64-17-5", True, True),
            ("Product A", None, "no-soc", "7732-18-5", True, True),
            ("Product A", None, "bad-checksum", "64-17-5", True, False),
            ("Product A", "Other supplier", "other-product", "64-17-5", True, True),
        ], "PRODUCT_NAME string, SUPPLIER string, INGREDIENT_NAME string, CAS string, "
           "CAS_VALID boolean, CAS_CHECKSUM_VALID boolean")
        soc = self.spark.createDataFrame([
            ("64-17-5", "Authority 1", True, True),
            ("64-17-5", "Authority 2", True, True),
            ("64-17-5", "Invalid", True, False),
        ], "CAS string, Authority string, CAS_VALID boolean, CAS_CHECKSUM_VALID boolean")
        cas_rows = build_sds_soc_matches(sds, soc).collect()
        self.assertEqual(len(cas_rows), 4)
        self.assertEqual({row.SDS_INGREDIENT_NAME for row in cas_rows}, {"good", "other-product"})
        links = build_product_links(self.spark, sds)
        rows = build_matches(pvo, sds, soc, links).collect()
        self.assertEqual(len(rows), 4)
        self.assertEqual({row.PVO_RECORD_ID for row in rows}, {"p1", "p2"})
        self.assertEqual({row.SOC_Authority for row in rows}, {"Authority 1", "Authority 2"})
        self.assertEqual({row.SDS_INGREDIENT_NAME for row in rows}, {"good"})
        self.assertEqual({row.CAS_MATCH_METHOD for row in rows}, {"EXACT_VALID_CAS"})


if __name__ == "__main__":
    unittest.main()
