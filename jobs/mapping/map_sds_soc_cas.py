
import argparse
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from jobs.cleaning.parquet_checkpoint import write_checkpoint
from jobs.mapping.map_chemicals import normalize, product_id

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "pvo": ROOT / "data" / "gold" / "pvo_sds_mapping_cosine_075.parquet",
    "sds": ROOT / "data" / "silver" / "sds_qwen_translated.parquet",
    "soc": ROOT / "data" / "silver" / "soc_clean.parquet",
}
OUTPUT = ROOT / "data" / "gold" / "pvo_sds_soc_cas_matches.parquet"
NAME_ONLY_PVO = ROOT / "data" / "gold" / "pvo_sds_mapping_name_only_075_flagged.parquet"
NAME_ONLY_OUTPUT = ROOT / "data" / "gold" / "pvo_sds_soc_cas_name_only_075_flagged.parquet"


def build_product_links(spark, sds):
    pairs = sds.select("PRODUCT_NAME", "SUPPLIER").distinct().collect()
    links = [
        (row.PRODUCT_NAME, row.SUPPLIER, product_id(row.PRODUCT_NAME, row.SUPPLIER))
        for row in pairs if normalize(row.PRODUCT_NAME)
    ]
    return spark.createDataFrame(
        links, "LINK_PRODUCT_NAME string, LINK_SUPPLIER string, LINK_PRODUCT_ID string"
    )


def build_sds_soc_matches(sds, soc):
    valid_sds = sds.filter(
        F.col("CAS").isNotNull() & (F.col("CAS_VALID") == True)
        & (F.col("CAS_CHECKSUM_VALID") == True)
    ).alias("s")
    valid_soc = soc.filter(
        F.col("CAS").isNotNull() & (F.col("CAS_VALID") == True)
        & (F.col("CAS_CHECKSUM_VALID") == True)
    ).alias("r")
    return (valid_sds.join(valid_soc, F.col("s.CAS") == F.col("r.CAS"), "inner")
            .select(
                *[F.col(f"s.`{name}`").alias(f"SDS_{name}") for name in sds.columns],
                *[F.col(f"r.`{name}`").alias(f"SOC_{name}") for name in soc.columns],
                F.lit("EXACT_VALID_CAS").alias("CAS_MATCH_METHOD"),
            ))


def build_matches(pvo, sds, soc, links):
    eligible = pvo.filter(
        F.col("MATCH_STATUS").isin("ACCEPTED", "MAPPED")
        & F.col("SDS_PRODUCT_ID").isNotNull()
    ).alias("p")
    cas_matches = build_sds_soc_matches(sds, soc).alias("c")
    links = links.alias("l")
    return (eligible
            .join(links, F.col("p.SDS_PRODUCT_ID") == F.col("l.LINK_PRODUCT_ID"), "inner")
            .join(
                cas_matches,
                (F.col("c.SDS_PRODUCT_NAME") == F.col("l.LINK_PRODUCT_NAME"))
                & F.col("c.SDS_SUPPLIER").eqNullSafe(F.col("l.LINK_SUPPLIER")),
                "inner",
            )
            .select(
                *[F.col(f"p.`{name}`").alias(name) for name in pvo.columns],
                *[F.col(f"c.`{name}`").alias(name) for name in cas_matches.columns],
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name-only", action="store_true",
                        help="Use the name-only PVO mapping and write a separate output.")
    parser.add_argument("--french-retry", action="store_true",
                        help="Use French-retry mappings and SDS with the full SOC checkpoint.")
    args = parser.parse_args()
    if args.french_retry and not args.name_only:
        parser.error("--french-retry requires --name-only")
    inputs = {**INPUTS, "pvo": NAME_ONLY_PVO} if args.name_only else INPUTS
    output = NAME_ONLY_OUTPUT if args.name_only else OUTPUT
    if args.french_retry:
        inputs = {
            "pvo": ROOT / "data" / "gold" / "pvo_sds_mapping.parquet",
            "sds": ROOT / "data" / "silver" / "sds_translated.parquet",
            "soc": ROOT / "data" / "silver" / "soc_clean.parquet",
        }
        output = ROOT / "data" / "gold" / "pvo_sds_soc_mapping.parquet"
    for path in inputs.values():
        if not (path / "_SUCCESS").is_file():
            raise FileNotFoundError(f"Missing completed input checkpoint: {path}")
    if output.exists():
        raise FileExistsError(f"Output exists; move or rename it before rerunning: {output}")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[2]").appName("pvo_sds_soc_cas_mapping")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        pvo, sds, soc = [spark.read.parquet(str(inputs[name])) for name in ("pvo", "sds", "soc")]
        links = build_product_links(spark, sds)
        eligible = pvo.filter(F.col("MATCH_STATUS").isin("ACCEPTED", "MAPPED"))
        if eligible.filter(F.col("SDS_PRODUCT_ID").isNull()).limit(1).count():
            raise ValueError("An eligible PVO mapping has no SDS product ID")
        missing = eligible.join(
            links.select("LINK_PRODUCT_ID").distinct(),
            eligible.SDS_PRODUCT_ID == links.LINK_PRODUCT_ID, "left_anti",
        ).count()
        if missing:
            raise ValueError(f"{missing} eligible PVO rows reference an unknown SDS product")
        result = build_matches(pvo, sds, soc, links).cache()
        print(f"Eligible PVO rows: {eligible.count():,}", flush=True)
        print(f"PVO rows with at least one SDS–SOC CAS match: "
              f"{result.select('PVO_RECORD_ID').distinct().count():,}", flush=True)
        print(f"Final matched PVO–SDS–SOC rows: {result.count():,}", flush=True)
        print("PVO match methods in final rows:", flush=True)
        result.groupBy("MATCH_STATUS", "MATCH_METHOD").count().show(truncate=False)
        write_checkpoint(result, output)
        print("CAS equality does not establish regulatory applicability; "
              "automatic PVO product matches require verification.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
