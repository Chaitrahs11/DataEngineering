

import time

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

if __package__:
    from .parquet_checkpoint import checkpoint_path, write_checkpoint
else:
    from parquet_checkpoint import checkpoint_path, write_checkpoint

RAW_PVO_PATH = "data/raw/PVO_Q4.csv"

ESN_TO_REMOVE = [
    "AB","ABA","ABB","ABC","ABD","AC","ACA","ACB","ACC","ACE","ACF","ACH","ADL","ADR","ADT","ADU","AHE","BB",
    "BBA","BBC","BBD","BBE","BBI","BBJ","BBK","BBN","BBO","BBP","BBQ","BBR","BCB","BCC","BCF","BCG","BEB","BFB",
    "BH","BHA","BIN","BIO","BJJ","BKB","CBB","CCB","CCC","CF","CFA","DBC","DC","DCA","DD","DDA","DDC","DDD","DDG",
    "DFS","DG","EC","ECB","ECF","ED","ED1","HB","HBC","HC","HCA","HCB","HCC","HDD","HDE","HDH","HDI","HDJ","HDK",
    "HDM","HDN","HDQ","HDR","HDS","HDU","HDX","HDY","HDZ","HEX","HF","HFA","HFC","HFE","HHE","HHH","HIX","HK",
    "HKJ","HKN","HLM","HLN","HLX","HO","HOA","HOB","HOC","HOD","HP","HPA","HPB","HPJ","HPO","I","ICL","IDG","IDL",
    "ILA",
]

COLUMNS_TO_DROP = [
    "FISCAL_PERIOD",
    "QUANTITY_UNIT",
    "QUANTITY_BOOKED",
    "SUPPLIER_COMPANY_CODE_POS",
    "SUPPLIER_LOCATION_BRS",
    "SUPPLIER_LOCATION_IVS",
    "SUPPLIER_LOCATION_POS",
    "SUPPLIER_PURCHASE_ORGANIZATION_BRS",
    "SUPPLIER_PURCHASE_ORGANIZATION_IVS",
    "SUPPLIER_PURCHASE_ORGANIZATION_POS",
    "LAST_UPDATED",
    "SOURCE_LAST_UPDATED",
    "ACTIVITY_TYPE_DESCRIPTION27",
    "ACTIVITY_TYPE_DESCRIPTION.1",
]

# Rule 3: Spark renamed the duplicated header ACTIVITY_TYPE_DESCRIPTION by
# position (-> ...9 and ...27). We dropped ...27 in Rule 2, so ...9 gets its
# proper name back. SUPLLIER_NAME1 is a typo in the source header.
COLUMNS_TO_RENAME = {
    "ACTIVITY_TYPE_DESCRIPTION9": "ACTIVITY_TYPE_DESCRIPTION",
    "SUPLLIER_NAME1": "SUPPLIER_NAME1",
}

# Rule 6: BUSINESS_UNIT values are descriptions like "DI PA Process Automation",
# so we match on the first token (the BU code).
BUSINESS_UNITS_TO_KEEP = ["SI", "SMO", "DI"]
PVO_VALUE_COLUMN = "PVO_VALUE_LOCALCURRENCY_EUR"


AUDIT: list[tuple[str, int, int, int]] = []


def log_step(step: str, before: int, after: int) -> None:
    removed = before - after
    pct = (removed / before * 100) if before else 0.0
    AUDIT.append((step, before, after, removed))
    print(f"[{step}] before={before:,} | after={after:,} | removed={removed:,} ({pct:.2f}%)")

def get_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("pvo_cleaning")
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def read_pvo(spark: SparkSession) -> DataFrame:

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)  # keep everything as string for now (faster, safer)
        .option("mode", "PERMISSIVE")
        .csv(RAW_PVO_PATH)
    )
    print("Columns found:", df.columns)
    print("Total columns:", len(df.columns))
    return df

def filter_esn(df: DataFrame) -> DataFrame:
    """Keep only ESN_CORP starting with 'G', then remove the exclusion list."""
    before = df.count()

    
    df_g = df.filter(F.upper(F.trim(F.col("ESN_CORP"))).startswith("G"))
    after_g = df_g.count()
    log_step("Rule 1a: ESN starts with 'G'", before, after_g)

    
    df_excl = df_g.filter(~F.upper(F.trim(F.col("ESN_CORP"))).isin(ESN_TO_REMOVE))

    
    df_excl = df_excl.cache()
    after_excl = df_excl.count()
    log_step("Rule 1b: ESN exclusion list", after_g, after_excl)

    return df_excl


def drop_columns(df: DataFrame) -> DataFrame:
    """Drop the configured columns when they exist."""
    existing = [c for c in COLUMNS_TO_DROP if c in df.columns]
    missing = [c for c in COLUMNS_TO_DROP if c not in df.columns]

    print(f"[Rule 2] dropping {len(existing)} columns: {existing}")
    if missing:
        print(f"[Rule 2] not present (skipped): {missing}")

    df_out = df.drop(*existing)
    print(f"[Rule 2] columns: {len(df.columns)} -> {len(df_out.columns)}")
    return df_out


def rename_columns(df: DataFrame) -> DataFrame:
    """Rule 3: rename columns where required (check existing columns)."""
    for old, new in COLUMNS_TO_RENAME.items():
        if old in df.columns:
            df = df.withColumnRenamed(old, new)
            print(f"[Rule 3] renamed: {old} -> {new}")
        else:
            print(f"[Rule 3] not found (skipped): {old}")
    return df


def filter_negative_pvo(df: DataFrame) -> DataFrame:
    """Rule 4: keep only rows where PVO_VALUE_LOCALCURRENCY_EUR >= 0.

    Convert to fixed-point decimals for aggregation. Missing/malformed values
    fail explicitly rather than silently changing the purchase total.
    """
    before = df.count()
    df = df.withColumn(
        PVO_VALUE_COLUMN,
        F.expr(f"try_cast(trim(`{PVO_VALUE_COLUMN}`) as decimal(38, 12))"),
    )
    pvo_val = F.col(PVO_VALUE_COLUMN)

    null_or_malformed = df.filter(pvo_val.isNull()).count()
    if null_or_malformed:
        raise ValueError(f"Rule 4: {null_or_malformed:,} missing/malformed PVO values; "
                         "resolve them before aggregating purchase EUR")

    df_out = df.filter(pvo_val >= 0)
    log_step("Rule 4: PVO value >= 0", before, df_out.count())
    return df_out


def filter_activity_type(df: DataFrame) -> DataFrame:
    """Rule 5: keep only ACTIVITY_TYPE_DESCRIPTION == 'Direct' (ignore case)."""
    before = df.count()

    # show what values exist so the filter is verifiable
    print("[Rule 5] distinct ACTIVITY_TYPE_DESCRIPTION values:")
    df.groupBy("ACTIVITY_TYPE_DESCRIPTION").count().orderBy(F.desc("count")).show(20, truncate=False)

    df_out = df.filter(F.upper(F.trim(F.col("ACTIVITY_TYPE_DESCRIPTION"))) == "DIRECT")
    log_step("Rule 5: activity type = Direct", before, df_out.count())
    return df_out


def filter_business_unit(df: DataFrame) -> DataFrame:
    """Rule 6: keep rows where the Business Unit is SI, SMO or DI.

    BUSINESS_UNIT holds descriptions like 'DI PA Process Automation', so the
    BU code is taken as the first whitespace-separated token.
    """
    before = df.count()

    # show what values exist so the filter is verifiable
    print("[Rule 6] distinct BUSINESS_UNIT values:")
    df.groupBy("BUSINESS_UNIT").count().orderBy(F.desc("count")).show(30, truncate=False)

    bu_code = F.upper(F.split(F.trim(F.col("BUSINESS_UNIT")), r"\s+").getItem(0))
    df_out = df.filter(bu_code.isin(BUSINESS_UNITS_TO_KEEP))
    log_step("Rule 6: BU in SI/SMO/DI", before, df_out.count())
    return df_out


def aggregate_pvo(df: DataFrame) -> DataFrame:
    """Consolidate equal non-value attributes without losing purchase EUR."""
    group_columns = [name for name in df.columns if name != PVO_VALUE_COLUMN]
    before_stats = df.agg(
        F.count("*").alias("rows"),
        F.sum(PVO_VALUE_COLUMN).alias("eur"),
    ).first()
    df_out = df.groupBy(*group_columns).agg(
        F.sum(PVO_VALUE_COLUMN).alias(PVO_VALUE_COLUMN),
        F.count("*").alias("SOURCE_ROW_COUNT"),
    )
    after_stats = df_out.agg(
        F.count("*").alias("rows"),
        F.sum(PVO_VALUE_COLUMN).alias("eur"),
        F.sum("SOURCE_ROW_COUNT").alias("source_rows"),
    ).first()
    if before_stats["eur"] != after_stats["eur"]:
        raise ValueError("Rule 7: purchase EUR total changed during aggregation")
    if before_stats["rows"] != (after_stats["source_rows"] or 0):
        raise ValueError("Rule 7: source row counts do not reconcile")
    before, after = before_stats["rows"], after_stats["rows"]
    AUDIT.append(("Rule 7: aggregate purchase EUR", before, after, before - after))
    print(f"[Rule 7] source rows={before:,} | aggregated rows={after:,} | "
          f"consolidated={before - after:,}")
    print(f"[Rule 7] EUR before={before_stats['eur']} | after={after_stats['eur']} "
          "(reconciled)")
    return df_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def clean_pvo() -> None:
    output = checkpoint_path("pvo_clean")
    t0 = time.time()
    spark = get_spark()

    df = read_pvo(spark)

    df = filter_esn(df)             # Rule 1
    df = drop_columns(df)           # Rule 2
    df = rename_columns(df)         # Rule 3
    df = filter_negative_pvo(df)    # Rule 4
    df = filter_activity_type(df)   # Rule 5
    df = filter_business_unit(df)   # Rule 6
    df = aggregate_pvo(df)          # Rule 7

    # ---- summary -----------------------------------------------------------
    print("\n========== AUDIT SUMMARY ==========")
    for step, before, after, removed in AUDIT:
        print(f"{step:<35} {before:>12,} -> {after:>12,}  (-{removed:,})")
    print(f"Remaining columns ({len(df.columns)}): {df.columns}")
    try:
        write_checkpoint(df, output)
    finally:
        spark.stop()
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    clean_pvo()
