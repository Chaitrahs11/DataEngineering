"""Retry only French-labelled PVO descriptions or SDS product names with Qwen.

Run one dataset at a time:
    python -m jobs.translation.retry_french pvo --workers 2
    python -m jobs.translation.retry_french sds --workers 2

The original translated checkpoint is never overwritten. Only labels exactly
French or fr are selected; ambiguous and mixed language labels are excluded.
Results are cached separately from the original translation policy.
The merged result is written as pvo_translated.parquet or sds_translated.parquet.
"""

import argparse
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from jobs.cleaning.parquet_checkpoint import write_checkpoint
from jobs.translation.translate_text import build_cache, create_client, open_cache

ROOT = Path(__file__).resolve().parents[2]
SILVER = ROOT / "data" / "silver"
COLUMNS = {"pvo": "MATERIAL_DESC", "sds": "PRODUCT_NAME"}
FRENCH_HINT = (
    "These descriptions were previously labelled French, but that label may be wrong. "
    "Translate French descriptive words to English, including ordinary nouns such as "
    "'gant' (glove), while preserving brand names and product identifiers. "
    "If the text is not French or is ambiguous, do not guess; mark uncertain."
)
CACHE_KIND = "french_retry_v1"


def french_rows(frame, column):
    translation = column + "_TRANSLATION"
    return frame.filter(F.lower(F.trim(F.col(translation + ".DETECTED_LANGUAGE"))).isin("fr", "french"))


def apply_retries(frame, column, lookup):
    translation = column + "_TRANSLATION"
    original_type = frame.schema[translation].dataType
    selected = F.lower(F.trim(F.col(translation + ".DETECTED_LANGUAGE"))).isin("fr", "french")
    replacement = F.struct(*[F.col("_retry." + name).alias(name)
                             for name in original_type.fieldNames()])
    joined = frame.join(
        lookup.select(
            F.col("ORIGINAL_TEXT").alias("_retry_key"),
            F.struct(*[F.col(name) for name in lookup.columns]).alias("_retry"),
        ),
        F.col(column) == F.col("_retry_key"), "left",
    )
    if joined.filter(selected & F.col("_retry").isNull()).limit(1).count():
        raise ValueError(f"Missing French retry result for {column}")
    return (joined.withColumn(translation + "_BEFORE_FRENCH_RETRY", F.col(translation))
            .withColumn("FRENCH_RETRY_APPLIED", F.coalesce(selected, F.lit(False)))
            .withColumn("FRENCH_RETRY_REVIEW_FLAGS",
                        F.when(selected, F.col("_retry.REVIEW_FLAGS")))
            .withColumn(translation, F.when(selected, replacement).otherwise(F.col(translation)))
            .drop("_retry_key", "_retry"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=COLUMNS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--batch-size", type=int, default=5, choices=range(1, 51), metavar="1-50")
    args = parser.parse_args()
    source_path = SILVER / f"{args.dataset}_qwen_translated.parquet"
    output = SILVER / f"{args.dataset}_translated.parquet"
    if not (source_path / "_SUCCESS").is_file():
        raise FileNotFoundError(f"Missing completed translated checkpoint: {source_path}")
    if output.exists():
        raise FileExistsError(f"Output exists; move or rename it before retrying: {output}")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[2]").appName("french_translation_retry")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        source = spark.read.parquet(str(source_path))
        column = COLUMNS[args.dataset]
        selected = french_rows(source, column)
        if selected.filter(F.col(column).isNull() | (F.trim(F.col(column)) == "")).limit(1).count():
            raise ValueError("A French-labelled row has an empty source text")
        texts = selected.select(F.col(column).alias("ORIGINAL_TEXT")).distinct()
        print(f"French-labelled {args.dataset} rows: {selected.count():,}", flush=True)
        client = create_client()
        connection = open_cache()
        try:
            lookup = build_cache(
                spark, texts, client, connection, batch_size=args.batch_size, workers=args.workers,
                cache_kind=CACHE_KIND, source_hint=FRENCH_HINT,
            ).cache()
            result = apply_retries(source, column, lookup).cache()
            expected = source.count()
            if result.count() != expected or result.filter(F.col("FRENCH_RETRY_APPLIED")).count() != selected.count():
                raise ValueError("French retry changed the row count or selection")
            result.filter("FRENCH_RETRY_APPLIED").groupBy(
                F.col(column + "_TRANSLATION.STATUS").alias("STATUS")
            ).count().show(truncate=False)
            write_checkpoint(result, output)
            print("French retry complete; compare outputs before trusting replacements.")
        finally:
            connection.close()
            client.close()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
