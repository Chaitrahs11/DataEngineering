
import argparse
import os
import sys
from collections import Counter
from datetime import date, datetime, time
from pathlib import Path

from openpyxl import load_workbook
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    LongType,
    StringType,
    StructField,
    StructType,
)

if __package__:
    from .clean_sds import cas_checksum_valid, cell_text, clean_text, parse_cas
    from .parquet_checkpoint import checkpoint_path, write_checkpoint
else:
    from clean_sds import cas_checksum_valid, cell_text, clean_text, parse_cas
    from parquet_checkpoint import checkpoint_path, write_checkpoint


RAW_SOC_PATH = Path("data") / "raw" / "20261028_FY26_SOC_Register_1.xlsx"
SHEET_NAME = "FY26 SoC Register v2"
REQUIRED_COLUMNS = [
    "Authority", "LODS Substance Name", "CAS No.", "CAS Name",
    "Siemens Master Database Synonyms",
]


def clean_soc_record(record):
    """Keep the original fields and add explicit CAS and quality flags."""
    cleaned = {name: clean_text(cell_text(value)) for name, value in record.items()}
    raw_cas = record["CAS No."]
    values, reason = parse_cas(
        cell_text(raw_cas), isinstance(raw_cas, (date, datetime, time))
    )
    valid = reason is None and len(values) == 1
    cas = values[0] if valid else None
    checksum_valid = valid and cas_checksum_valid(cas)
    if valid:
        cleaned["CAS No."] = cas
    reasons = []
    if not valid:
        reasons.append(reason or "multiple_cas_review")
    elif not checksum_valid:
        reasons.append("invalid_cas_checksum")
    if not cleaned["Authority"]:
        reasons.append("missing_authority")
    if not (cleaned["LODS Substance Name"] or cleaned["CAS Name"]):
        reasons.append("missing_substance_name")
    return cleaned, (
        cell_text(raw_cas), cas, valid, checksum_valid,
        valid and checksum_valid, "; ".join(reasons),
    )


def read_and_clean_soc():
    workbook = load_workbook(RAW_SOC_PATH, read_only=True, data_only=True)
    counts = Counter()
    cleaned_rows = []
    try:
        rows = workbook[SHEET_NAME].iter_rows(values_only=True)
        header = list(next(rows))
        if any(not isinstance(name, str) or not name.strip() for name in header):
            raise ValueError("SOC workbook contains a blank or non-text column header")
        if len(set(header)) != len(header):
            raise ValueError("SOC workbook contains duplicate column headers")
        missing = [name for name in REQUIRED_COLUMNS if name not in header]
        if missing:
            raise ValueError(f"SOC workbook is missing required columns: {missing}")

        for excel_row, values in enumerate(rows, start=2):
            counts["input"] += 1
            if all(clean_text(cell_text(value)) is None for value in values):
                counts["empty"] += 1
                continue
            record = dict(zip(header, values))
            cleaned, flags = clean_soc_record(record)
            if any(cleaned[name] != cell_text(record[name]) for name in header):
                counts["corrected_rows"] += 1
            cleaned_rows.append((excel_row, *[cleaned[name] for name in header], *flags))
    finally:
        workbook.close()
    return header, cleaned_rows, counts


def clean_soc(output=None):
    output = Path(output) if output is not None else checkpoint_path("soc_clean")
    if output.exists():
        raise FileExistsError(f"Checkpoint already exists: {output}. Move or rename it before rerunning.")
    header, rows, counts = read_and_clean_soc()
    print(f"Input rows: {counts['input']:,}")
    print(f"Empty rows removed: {counts['empty']:,}")
    print("Nonempty source rows retained without deduplication.")
    print(f"Rows with text/CAS corrections: {counts['corrected_rows']:,}")
    print(f"Retained SOC rows: {len(rows):,}")
    print(f"Source columns preserved: {len(header)}")

    schema = StructType([
        StructField("SOURCE_EXCEL_ROW", LongType(), False),
        *[StructField(name, StringType(), True) for name in header],
        StructField("RAW_CAS", StringType(), True),
        StructField("CAS", StringType(), True),
        StructField("CAS_VALID", BooleanType(), False),
        StructField("CAS_CHECKSUM_VALID", BooleanType(), False),
        StructField("SOC_READY_FOR_CAS_MAPPING", BooleanType(), False),
        StructField("SOC_REVIEW_REASONS", StringType(), False),
    ])
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = SparkSession.builder.appName("soc_cleaning").master("local[*]").getOrCreate()
    try:
        df = spark.createDataFrame(rows, schema)
        print(f"Output SOC rows: {df.count():,}")
        print(f"Distinct normalized CAS: {df.select('CAS').where(F.col('CAS').isNotNull()).distinct().count():,}")
        print("CAS mapping readiness (not verification of regulatory applicability):")
        df.groupBy("SOC_READY_FOR_CAS_MAPPING").count().show(truncate=False)
        print("Authorities (missing values retained):")
        df.groupBy("Authority").count().orderBy(F.desc("count")).show(truncate=False)
        print("Review reason combinations:")
        (df.filter(F.col("SOC_REVIEW_REASONS") != "")
         .groupBy("SOC_REVIEW_REASONS").count()
         .orderBy(F.desc("count")).show(20, truncate=False))
        print("Review examples:")
        (df.filter(F.col("SOC_REVIEW_REASONS") != "")
         .select("SOURCE_EXCEL_ROW", "CAS", "Authority", "LODS Substance Name",
                 "SOC_REVIEW_REASONS")
         .orderBy("SOURCE_EXCEL_ROW").show(5, truncate=60))
        print("Top repeated CAS values (retained; not treated as duplicates):")
        (df.where(F.col("CAS").isNotNull()).groupBy("CAS")
         .agg(F.count("*").alias("ROWS"),
              F.countDistinct("Authority").alias("AUTHORITIES"))
         .where(F.col("ROWS") > 1).orderBy(F.desc("ROWS"), "CAS")
         .show(5, truncate=False))
        write_checkpoint(df, output)
        print("No database writes.")
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Separate output Parquet directory; never overwritten")
    clean_soc(parser.parse_args().output)
