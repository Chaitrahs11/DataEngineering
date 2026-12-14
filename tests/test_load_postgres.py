import unittest
from unittest.mock import patch

from psycopg.types.json import Jsonb
from pyspark.sql import Row
from pyspark.sql.types import BinaryType, DecimalType, IntegerType, StringType, StructType

from jobs.loading.load_postgres import convert_value, main, postgres_name, postgres_type


class PostgresLoadTests(unittest.TestCase):
    def test_long_column_names_are_distinct_and_within_limit(self):
        prefix = "Long_Column_Name_" * 6
        first = postgres_name(prefix + "A")
        second = postgres_name(prefix + "B")
        self.assertNotEqual(first, second)
        self.assertLessEqual(len(first.encode("utf-8")), 63)
        self.assertEqual(first, postgres_name(prefix + "A"))
        self.assertEqual(postgres_name("MATERIAL_DESC"), "material_desc")

    def test_nested_translation_preserved_as_json(self):
        value = Row(TRANSLATED_TEXT_EN="Cleaner", REVIEW_FLAGS=["check"])
        converted = convert_value(value, StructType())
        self.assertIsInstance(converted, Jsonb)
        self.assertEqual(converted.obj["TRANSLATED_TEXT_EN"], "Cleaner")
        self.assertEqual(converted.obj["REVIEW_FLAGS"], ["check"])
        self.assertIsNone(convert_value(None, StructType()))

    def test_types_preserve_decimal_and_reject_unsupported(self):
        self.assertEqual(postgres_type(DecimalType(38, 12)), "numeric(38,12)")
        self.assertEqual(postgres_type(IntegerType()), "integer")
        self.assertEqual(postgres_type(StringType()), "text")
        with self.assertRaisesRegex(ValueError, "Unsupported Spark type"):
            postgres_type(BinaryType())

    def test_connection_uses_dotenv_without_prompting(self):
        settings = {
            "PGHOST": "localhost", "PGPORT": "5432", "PGUSER": "tester",
            "PGDATABASE": "chemical_compliance", "PGPASSWORD": "test-password",
        }
        with patch("jobs.loading.load_postgres.dotenv_values", return_value=settings), \
             patch.dict("os.environ", {}, clear=True), \
             patch("sys.argv", ["load_postgres"]), \
             patch("jobs.loading.load_postgres.DATASETS", {}), \
             patch("jobs.loading.load_postgres.getpass.getpass") as prompt, \
             patch("jobs.loading.load_postgres.SparkSession"), \
             patch("jobs.loading.load_postgres.psycopg.connect", side_effect=RuntimeError("stop")) as connect:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                main()
            prompt.assert_not_called()
            connect.assert_called_once_with(
                host="localhost", port=5432, user="tester",
                dbname="chemical_compliance", password="test-password", connect_timeout=10,
            )

    def test_current_option_validates_current_paths_before_connecting(self):
        missing = unittest.mock.MagicMock()
        missing.__truediv__.return_value.is_file.return_value = False
        with patch("sys.argv", ["load_postgres", "--current", "--database", "new_database"]), \
             patch("jobs.loading.load_postgres.CURRENT_DATASETS", {"new_table": missing}), \
             patch("jobs.loading.load_postgres.psycopg.connect") as connect:
            with self.assertRaisesRegex(FileNotFoundError, "Parquet checkpoint"):
                main()
            connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
