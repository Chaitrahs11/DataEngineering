
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, time
from pathlib import Path

from openpyxl import load_workbook
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

if __package__:
    from .parquet_checkpoint import checkpoint_path, write_checkpoint
else:
    from parquet_checkpoint import checkpoint_path, write_checkpoint

RAW_SDS_PATH = Path("data") / "raw" / "SDS Unclean version.xlsx"
SHEET_NAME = "CSRD_Report"
COLUMNS = [
    "Chemicals.Name",
    "Chemicals.Supplier",
    "Ingredients.Name",
    "Ingredients.CAS",
    "Ingredients.Concentration",
    "Standort",
]
PLACEHOLDERS = {"", "/", "-", "n/a", "na", "mixture", "proprietary", "(varies)"}
DASHES = str.maketrans({"–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-"})
CAS_PATTERN = re.compile(r"(\d{2,7})[-\s]+(\d{2})[-\s]+(\d)")
NUMBER = r"(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?"


def cell_text(value):
    """Preserve the cell's value as text; keep blanks as None."""
    if value is None:
        return None
    return str(value)


def clean_text(value):
    if value is None:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def parse_cas(value, is_excel_date):
    """Return safely recognizable CAS numbers, or a reason for rejection."""
    if is_excel_date:
        return [], "excel_date"
    text = unicodedata.normalize("NFKC", value or "").translate(DASHES).strip()
    if text.casefold() in PLACEHOLDERS:
        return [], "blank_or_placeholder"

    # Only split clear separators; do not extract numbers from arbitrary text.
    parts = re.split(r"[,;/\n\r]+", text)
    numbers = []
    for part in parts:
        part = re.sub(r"^\s*CAS(?:\s*(?:No\.?|number))?\s*[:#]?\s*",
                      "", part, flags=re.IGNORECASE)
        part = part.strip(" \t()[]{}")
        part = part.strip("-").strip()
        match = CAS_PATTERN.fullmatch(part)
        if not match:
            return [], "unrecognized_or_invalid_format"
        numbers.append("-".join(match.groups()))
    return list(dict.fromkeys(numbers)), None


def cas_checksum_valid(cas):
    digits, check_digit = cas.replace("-", "")[:-1], int(cas[-1])
    return sum(int(digit) * weight for weight, digit in enumerate(reversed(digits), 1)) % 10 == check_digit


def parse_concentration(value, is_excel_date):
    """Parse percentages as bounds; retain unsupported values for review."""
    if is_excel_date:
        return None, None, "excel_date_review"
    text = unicodedata.normalize("NFKC", value or "").translate(DASHES).strip()
    if not text:
        return None, None, "missing"
    text = text.replace("٪", "%").replace("٫", ".")
    text = text.replace("≤", "<=").replace("≥", ">=")
    text = text.replace("%", "").strip()
    number = lambda raw: float(raw.replace(",", "."))
    range_match = re.fullmatch(rf"\s*({NUMBER})\s*-\s*({NUMBER})\s*", text)
    inequality_range = re.fullmatch(
        rf"\s*(>=|>)?\s*({NUMBER})\s*-?\s*(<=|<)\s*({NUMBER})\s*", text
    )
    bound_match = re.fullmatch(rf"\s*(<=|>=|<|>|≤|≥)\s*({NUMBER})\s*", text)
    single_match = re.fullmatch(rf"\s*({NUMBER})\s*", text)
    if inequality_range:
        minimum, maximum = number(inequality_range[2]), number(inequality_range[4])
        status = "range_" + (inequality_range[1] or ">=") + "_" + inequality_range[3]
    elif range_match:
        minimum, maximum = number(range_match[1]), number(range_match[2])
        status = "range"
    elif bound_match:
        bound = number(bound_match[2])
        if bound_match[1] in ("<", "<=", "≤"):
            minimum, maximum = 0.0, bound
        else:
            minimum, maximum = bound, 100.0
        status = "bound_" + bound_match[1]
    elif single_match:
        minimum = maximum = number(single_match[1])
        status = "single"
    else:
        return None, None, "unrecognized_review"
    if not 0 <= minimum <= maximum <= 100:
        return None, None, "out_of_range_review"
    if minimum == maximum and status not in ("single", "range"):
        if "<" in status.replace("<=", "") or ">" in status.replace(">=", ""):
            return None, None, "out_of_range_review"
    return minimum, maximum, status


def ingredient_key(raw):
    """Require product, supplier and ingredient before inferring a missing CAS."""
    names = [clean_text(raw[index]) for index in (0, 1, 2)]
    if any(name is None for name in names):
        return None
    return tuple(name.casefold() for name in names)


def fill_blank_cas(cleaned_rows, rejected_rows, counts, concentration_counts, rejection_counts):
    references = {}
    for row in cleaned_rows:
        key = ingredient_key(row[1:7])
        if key is not None and row[13]:
            references.setdefault(key, set()).add(row[11])
    remaining = []
    for row in rejected_rows:
        excel_row, *rest = row
        raw, reason = rest[:6], rest[6]
        candidates = references.get(ingredient_key(raw), set())
        # Do not reinterpret placeholders, dates or malformed identifiers.
        if reason != "blank_or_placeholder" or (raw[3] or "").strip() or len(candidates) != 1:
            remaining.append(row)
            continue
        minimum, maximum, status = parse_concentration(
            raw[4], bool(re.match(r"^\d{4}-\d{2}-\d{2}", raw[4] or ""))
        )
        names = [clean_text(raw[index]) for index in (0, 1, 2, 5)]
        for label, name in zip(("product", "supplier", "ingredient", "standort"), names):
            if name is None:
                counts["missing_" + label] += 1
        cas = next(iter(candidates))
        cleaned_rows.append((excel_row, *raw, *names, cas, True, True,
                             minimum, maximum, status))
        counts["cas_filled"] += 1
        concentration_counts[status] += 1
        rejection_counts[reason] -= 1
    return remaining


def read_and_clean_sds():
    """Read Excel, preserve raw values and record decisions for each source row."""
    workbook = load_workbook(RAW_SDS_PATH, read_only=True, data_only=True)
    counts = Counter()
    concentration_counts = Counter()
    rejection_counts = Counter()
    cleaned_rows = []
    rejected_rows = []
    seen = set()
    try:
        sheet = workbook[SHEET_NAME]
        rows = sheet.iter_rows(values_only=True)
        header = next(rows)
        positions = {}
        for column in COLUMNS:
            if header.count(column) != 1:
                raise ValueError(f"Expected exactly one column named {column!r} in {SHEET_NAME}")
            positions[column] = header.index(column)

        for excel_row, cells in enumerate(rows, start=2):
            counts["input"] += 1
            values = [cells[positions[column]] if positions[column] < len(cells) else None
                      for column in COLUMNS]
            raw = tuple(cell_text(value) for value in values)
            if all(value is None or not value.strip() for value in raw):
                counts["empty"] += 1
                continue
            if raw in seen:
                counts["exact_duplicates"] += 1
                continue
            seen.add(raw)

            cas_values, reason = parse_cas(raw[3], isinstance(values[3], (date, datetime, time)))
            if reason:
                rejection_counts[reason] += 1
                rejected_rows.append((excel_row, *raw, reason))
                continue

            minimum, maximum, status = parse_concentration(
                raw[4], isinstance(values[4], (date, datetime, time))
            )
            if len(cas_values) > 1:
                counts["split_source_rows"] += 1
                counts["additional_split_rows"] += len(cas_values) - 1
                # We cannot assign one concentration to several CAS values safely.
                minimum, maximum, status = None, None, "multiple_cas_review"
            concentration_counts[status] += 1
            cleaned_names = [clean_text(raw[index]) for index in (0, 1, 2, 5)]
            for label, name in zip(("product", "supplier", "ingredient", "standort"), cleaned_names):
                if name is None:
                    counts["missing_" + label] += 1
            if len(cas_values) == 1 and cas_values[0] != (raw[3] or ""):
                counts["cas_corrected"] += 1
            for cas in cas_values:
                cleaned_rows.append((
                    excel_row, *raw, *cleaned_names, cas, True,
                    cas_checksum_valid(cas), minimum, maximum, status,
                ))
    finally:
        workbook.close()
    rejected_rows = fill_blank_cas(
        cleaned_rows, rejected_rows, counts, concentration_counts, rejection_counts
    )
    return cleaned_rows, rejected_rows, counts, concentration_counts, rejection_counts


RAW_FIELDS = [StructField("RAW_" + name, StringType(), True) for name in COLUMNS]
CLEAN_SCHEMA = StructType([
    StructField("SOURCE_EXCEL_ROW", LongType(), False),
    *RAW_FIELDS,
    StructField("PRODUCT_NAME", StringType(), True),
    StructField("SUPPLIER", StringType(), True),
    StructField("INGREDIENT_NAME", StringType(), True),
    StructField("STANDORT", StringType(), True),
    StructField("CAS", StringType(), False),
    StructField("CAS_VALID", BooleanType(), False),
    StructField("CAS_CHECKSUM_VALID", BooleanType(), False),
    StructField("CONCENTRATION_MIN", DoubleType(), True),
    StructField("CONCENTRATION_MAX", DoubleType(), True),
    StructField("CONCENTRATION_STATUS", StringType(), False),
])


def print_review_summary(cleaned_rows, rejected_rows, limit=5):
    """Report grouped issues before normalized deduplication; never save data."""
    groups = defaultdict(Counter)
    examples = {}

    def record(reason, value, excel_row):
        groups[reason][value] += 1
        examples.setdefault((reason, value), excel_row)

    for row in cleaned_rows:
        if row[14] is None:
            record("Concentration: " + row[16], row[5], row[0])
        if not row[13]:
            record("CAS: invalid checksum", row[11], row[0])
        for field, index in (("supplier", 8), ("ingredient", 9), ("site", 10)):
            if row[index] is None:
                record("Missing " + field, row[7], row[0])
    for row in rejected_rows:
        record("Rejected CAS: " + row[-1], row[4], row[0])

    print("\n========== REVIEW GROUPS (before normalized deduplication) ==========")
    print("Counts include split ingredient rows; issues can overlap.")
    for reason, values in sorted(groups.items()):
        print(f"\n{reason}: {sum(values.values()):,} rows; "
              f"{len(values):,} distinct values; top {limit}:")
        for value, count in values.most_common(limit):
            preview = repr(value)
            if len(preview) > 160:
                preview = preview[:157] + "..."
            print(f"  {count:>6,} | Excel row {examples[(reason, value)]} | {preview}")


def clean_sds():
    output = checkpoint_path("sds_clean")
    cleaned_rows, rejected_rows, counts, concentrations, rejections = read_and_clean_sds()
    print(f"Input rows: {counts['input']:,}")
    print(f"Empty rows removed: {counts['empty']:,}")
    print(f"Exact source duplicates removed: {counts['exact_duplicates']:,}")
    print(f"CAS rows rejected: {sum(rejections.values()):,} ({dict(rejections)})")
    print(f"CAS rows corrected: {counts['cas_corrected']:,}; "
          f"filled from matching product/supplier/ingredient: {counts['cas_filled']:,}")
    print(f"Multiple-CAS source rows split: {counts['split_source_rows']:,}; "
          f"additional rows: {counts['additional_split_rows']:,}")
    print(f"Concentration statuses (source rows): {dict(concentrations)}")
    for field in ("product", "supplier", "ingredient", "standort"):
        print(f"Missing {field} (valid-CAS source rows): {counts['missing_' + field]:,}")
    print_review_summary(cleaned_rows, rejected_rows)

    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = SparkSession.builder.appName("sds_cleaning").master("local[*]").getOrCreate()
    try:
        df = spark.createDataFrame(cleaned_rows, CLEAN_SCHEMA)
        for name in ("PRODUCT_NAME", "SUPPLIER", "INGREDIENT_NAME", "STANDORT"):
            df = df.withColumn(name + "_KEY", F.lower(F.col(name)))
            df = df.withColumn("MISSING_" + name, F.col(name).isNull())
        group = Window.partitionBy("PRODUCT_NAME_KEY", "SUPPLIER_KEY", "STANDORT_KEY", "CAS")
        # Raw spelling and Excel row numbers must not prevent normalized deduplication.
        business_columns = [
            "PRODUCT_NAME_KEY", "SUPPLIER_KEY", "INGREDIENT_NAME_KEY", "STANDORT_KEY",
            "CAS", "CONCENTRATION_MIN", "CONCENTRATION_MAX", "CONCENTRATION_STATUS",
        ]
        df = df.withColumn(
            "_CONCENTRATION_REVIEW_TEXT",
            F.when(F.col("CONCENTRATION_MIN").isNull(),
                   F.col("`RAW_Ingredients.Concentration`")),
        )
        before = df.count()
        df = df.dropDuplicates(business_columns + ["_CONCENTRATION_REVIEW_TEXT"])
        print(f"Normalized duplicate ingredient rows removed: {before - df.count():,}")
        df = df.drop("_CONCENTRATION_REVIEW_TEXT")
        df = df.withColumn(
            "DUPLICATE_INGREDIENT_REVIEW",
            F.when(F.col("PRODUCT_NAME").isNull(), F.lit(True))
            .otherwise(F.count("*").over(group) > 1),
        )
        df = df.withColumn(
            "SDS_READY_FOR_MAPPING",
            F.col("CAS_VALID") & F.col("CAS_CHECKSUM_VALID")
            & ~F.col("MISSING_PRODUCT_NAME"),
        )
        df = df.withColumn(
            "SDS_REVIEW_REASONS",
            F.concat_ws(
                "; ",
                F.when(~F.col("CAS_CHECKSUM_VALID"), F.lit("invalid_cas_checksum")),
                F.when(F.col("CONCENTRATION_MIN").isNull()
                       | F.col("CONCENTRATION_MAX").isNull(),
                       F.lit("missing_or_unresolved_concentration")),
                F.when(F.col("DUPLICATE_INGREDIENT_REVIEW"),
                       F.lit("repeated_ingredient_or_missing_product")),
                *[
                    F.when(F.col("MISSING_" + name), F.lit("missing_" + name.lower()))
                    for name in ("PRODUCT_NAME", "SUPPLIER", "INGREDIENT_NAME", "STANDORT")
                ],
            ),
        )
        df = df.withColumn(
            "SDS_MASS_INPUTS_READY",
            F.col("SDS_READY_FOR_MAPPING") & (F.col("SDS_REVIEW_REASONS") == ""),
        )
        print(f"Output ingredient rows: {df.count():,}")
        print(f"Rows flagged for repeated ingredient or missing product: "
              f"{df.filter(F.col('DUPLICATE_INGREDIENT_REVIEW')).count():,}")
        print(f"Format-valid CAS rows with invalid checksum: "
              f"{df.filter(~F.col('CAS_CHECKSUM_VALID')).count():,}")
        print(f"Rows with missing or unresolved concentration: "
              f"{df.filter(F.col('CONCENTRATION_MIN').isNull()).count():,}")
        print("SDS readiness (not final calculation eligibility):")
        (df.groupBy("SDS_READY_FOR_MAPPING", "SDS_MASS_INPUTS_READY")
         .count().show(truncate=False))
        print("Review reason combinations (rows retained, not removed):")
        (df.filter(F.col("SDS_REVIEW_REASONS") != "")
         .groupBy("SDS_REVIEW_REASONS").count()
         .orderBy(F.desc("count"), "SDS_REVIEW_REASONS")
         .show(20, truncate=False))
        print("Top repeated product/supplier/site/CAS groups after deduplication:")
        (df.filter(F.col("DUPLICATE_INGREDIENT_REVIEW"))
         .groupBy("PRODUCT_NAME_KEY", "SUPPLIER_KEY", "STANDORT_KEY", "CAS")
         .agg(F.count("*").alias("ROWS"),
              F.min("SOURCE_EXCEL_ROW").alias("EXAMPLE_EXCEL_ROW"))
         .orderBy(F.desc("ROWS"), "EXAMPLE_EXCEL_ROW")
         .show(5, truncate=50))
        write_checkpoint(df, output)
    finally:
        spark.stop()


if __name__ == "__main__":
    clean_sds()
