
import argparse
from collections import defaultdict
from contextlib import closing
import json
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import dotenv_values
import numpy as np
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

from jobs.cleaning.parquet_checkpoint import write_checkpoint
from jobs.mapping.map_chemicals import (
    DEFAULT_EMBEDDING_CACHE, FRENCH_RETRY_EMBEDDING_CACHE, QUERY_INSTRUCTION,
    conflicts, normalize, validate_vector,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "gold" / "pvo_sds_mapping_qwen.parquet"
OUTPUT = ROOT / "data" / "gold" / "pvo_sds_mapping_cosine_075.parquet"
NAME_ONLY_OUTPUT = ROOT / "data" / "gold" / "pvo_sds_mapping_name_only_075_flagged.parquet"
THRESHOLD = 0.75
CANDIDATE_SCHEMA = ArrayType(StructType([
    StructField("id", StringType()),
    StructField("cosine", DoubleType()),
    StructField("conflicts", ArrayType(StringType())),
]))


def prepare_name_only_source(spark, frame, products_path=None, cache_path=None):
    products_path = products_path or ROOT / "data" / "gold" / "sds_products_qwen.parquet"
    cache_path = cache_path or ROOT / "data" / "cache" / "mapping_cache.sqlite3"
    if not (products_path / "_SUCCESS").is_file() or not cache_path.is_file():
        raise FileNotFoundError("The completed SDS product table and embedding cache are required")
    products = spark.read.parquet(str(products_path))
    by_name = defaultdict(dict)
    for row in products.toLocalIterator():
        product = {
            "id": row.SDS_PRODUCT_ID, "name": row.PRODUCT_NAME, "supplier": row.SUPPLIER_KEY,
            "names": json.loads(row.ORIGINAL_ALIASES_JSON),
            "english_names": json.loads(row.ENGLISH_ALIASES_JSON),
            "translation_statuses": json.loads(row.TRANSLATION_STATUSES_JSON),
        }
        for name in product["names"]:
            by_name[normalize(name)][product["id"]] = product

    settings = dotenv_values(ROOT / ".env")
    endpoint = (os.environ.get("OPENAI_BASE_URL") or settings.get("OPENAI_BASE_URL")
                or "https://api.siemens.com/llm/v1").rstrip("/")
    model = (os.environ.get("EMBEDDING_MODEL") or settings.get("EMBEDDING_MODEL")
             or "qwen3-embedding-0.6b").strip()
    metadata = []
    with closing(sqlite3.connect(str(cache_path))) as db:
        vectors = {}

        def vector(text):
            if text not in vectors:
                cached = db.execute(
                    "SELECT vector FROM embeddings WHERE endpoint=? AND model=? AND text=?",
                    (endpoint, model, text),
                ).fetchone()
                if not cached:
                    raise ValueError("A required cached embedding is missing; no API call was made")
                vectors[text] = validate_vector(json.loads(cached[0]))
            return vectors[text]

        fields = frame.select(
            "PVO_RECORD_ID", "MATERIAL_DESC", "SUPPLIER_NAME1", "MATERIAL_DESC_TRANSLATION",
            "MATCH_STATUS",
        )
        for row in fields.toLocalIterator():
            exact = by_name.get(normalize(row.MATERIAL_DESC), {})
            evidence = None
            if row.MATCH_STATUS == "ACCEPTED":
                if not exact:
                    raise ValueError("An existing exact match has no corresponding SDS product")
                translation = row.MATERIAL_DESC_TRANSLATION
                english = translation["TRANSLATED_TEXT_EN"] if translation else None
                aliases = [row.MATERIAL_DESC]
                if normalize(english) and normalize(english) != normalize(row.MATERIAL_DESC):
                    aliases.append(english)
                queries = [vector(QUERY_INSTRUCTION + alias) for alias in aliases]
                candidates = []
                for product in exact.values():
                    documents = [vector(name) for name in set(product["names"] + product["english_names"])]
                    score = max(float(np.dot(document, query))
                                for document in documents for query in queries)
                    candidates.append({
                        "id": product["id"], "name": product["name"],
                        "english_names": product["english_names"],
                        "translation_statuses": product["translation_statuses"],
                        "cosine": score, "fuzzy_score": 100.0, "keyword_match": True,
                        "conflicts": conflicts(row.MATERIAL_DESC, row.SUPPLIER_NAME1, product),
                    })
                evidence = json.dumps(candidates, ensure_ascii=False, allow_nan=False)
            metadata.append((row.PVO_RECORD_ID, len(exact), evidence))

    meta = spark.createDataFrame(
        metadata, "PVO_RECORD_ID string, EXACT_NAME_PRODUCT_COUNT int, _exact_evidence string"
    )
    result = frame.join(meta, "PVO_RECORD_ID", "inner")
    old_exact = F.col("MATCH_STATUS") == "ACCEPTED"
    return (result
            .withColumn("NAME_AMBIGUOUS", F.col("EXACT_NAME_PRODUCT_COUNT") > 1)
            .withColumn("CANDIDATES_JSON",
                        F.when(old_exact, F.col("_exact_evidence")).otherwise(F.col("CANDIDATES_JSON")))
            .withColumn("SDS_PRODUCT_ID",
                        F.when(old_exact, F.lit(None).cast("string")).otherwise(F.col("SDS_PRODUCT_ID")))
            .withColumn("MATCH_METHOD",
                        F.when(old_exact, "COSINE_075_NAME_ONLY").otherwise(F.col("MATCH_METHOD")))
            .withColumn("MATCH_REASON",
                        F.when(old_exact, "Exact name candidate below cosine threshold")
                         .otherwise(F.col("MATCH_REASON")))
            .withColumn("MATCH_STATUS", F.when(old_exact, "REVIEW").otherwise(F.col("MATCH_STATUS")))
            .drop("_exact_evidence"))


def add_selected_product_ambiguity(spark, frame, products_path=None):
    products_path = products_path or ROOT / "data" / "gold" / "sds_products_qwen.parquet"
    products = spark.read.parquet(str(products_path))
    aliases = {}
    name_ids = defaultdict(set)
    for row in products.select("SDS_PRODUCT_ID", "ORIGINAL_ALIASES_JSON").toLocalIterator():
        names = {normalize(name) for name in json.loads(row.ORIGINAL_ALIASES_JSON)}
        aliases[row.SDS_PRODUCT_ID] = names
        for name in names:
            name_ids[name].add(row.SDS_PRODUCT_ID)
    counts = [
        (identifier, max((len(name_ids[name]) for name in names), default=0))
        for identifier, names in aliases.items()
    ]
    lookup = spark.createDataFrame(counts, "_selected_product_id string, SDS_NAME_PRODUCT_COUNT int")
    result = frame.join(lookup, frame.SDS_PRODUCT_ID == lookup._selected_product_id, "left")
    return (result.withColumn("SDS_NAME_AMBIGUOUS", F.col("SDS_NAME_PRODUCT_COUNT") > 1)
            .drop("_selected_product_id"))


def apply_threshold(frame, name_only=False):
    candidates = F.from_json("CANDIDATES_JSON", CANDIDATE_SCHEMA)
    parsed = frame.withColumn("_cosine_candidates", candidates)
    invalid = parsed.filter(
        (F.col("MATCH_STATUS") == "REVIEW")
        & (
            F.col("_cosine_candidates").isNull()
            | F.exists(
                "_cosine_candidates",
                lambda c: c.isNull() | c["id"].isNull() | c["cosine"].isNull()
                | F.isnan(c["cosine"]) | c["conflicts"].isNull(),
            )
        )
    )
    if invalid.limit(1).count():
        raise ValueError("Invalid candidate evidence in existing mapping; refusing to classify")

    eligible = F.filter(
        F.col("_cosine_candidates"),
        lambda c: (c["cosine"] >= THRESHOLD)
        & (F.lit(name_only) | (F.size(c["conflicts"]) == 0)),
    )
    ranked = F.array_sort(F.transform(
        eligible, lambda c: F.struct(
            (-c["cosine"]).alias("rank"), c["id"].alias("id"),
            c["conflicts"].alias("conflicts"),
        )
    ))
    result = (parsed.withColumn("_eligible", eligible)
              .withColumn("_best", F.try_element_at(ranked, F.lit(1))))
    should_map = (F.col("MATCH_STATUS") == "REVIEW") & F.col("_best").isNotNull()
    return (result
            .withColumn("COSINE_075_CANDIDATE_COUNT",
                        F.when(F.col("MATCH_STATUS") == "REVIEW", F.size("_eligible")))
            .withColumn("MAPPED_COSINE_SCORE", F.when(should_map, -F.col("_best.rank")))
            .withColumn("MAPPED_CONFLICTS_JSON",
                        F.when(should_map, F.to_json(F.col("_best.conflicts"))))
            .withColumn("SDS_PRODUCT_ID",
                        F.when(should_map, F.col("_best.id")).otherwise(F.col("SDS_PRODUCT_ID")))
            .withColumn("SUGGESTED_SDS_PRODUCT_ID",
                        F.when(should_map, F.lit(None).cast("string"))
                         .otherwise(F.col("SUGGESTED_SDS_PRODUCT_ID")))
            .withColumn("MATCH_METHOD",
                        F.when(should_map, "COSINE_075_NAME_ONLY" if name_only
                               else "COSINE_075_NO_CONFLICT")
                         .otherwise(F.col("MATCH_METHOD")))
            .withColumn("MATCH_REASON",
                        F.when(should_map, "Automated cosine threshold match; product identity needs review")
                         .otherwise(F.col("MATCH_REASON")))
            .withColumn("MATCH_STATUS", F.when(should_map, "MAPPED").otherwise(F.col("MATCH_STATUS")))
            .drop("_cosine_candidates", "_eligible", "_best"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name-only", action="store_true",
                        help="Include high-cosine candidates even if conflict flags exist.")
    parser.add_argument("--french-retry", action="store_true",
                        help="Use French-retry mapping and product checkpoints.")
    args = parser.parse_args()
    if args.french_retry and not args.name_only:
        parser.error("--french-retry requires --name-only")
    source_path = (ROOT / "data" / "gold" / "pvo_sds_candidates.parquet"
                   if args.french_retry else SOURCE)
    products_path = (ROOT / "data" / "gold" / "sds_products.parquet"
                     if args.french_retry else ROOT / "data" / "gold" / "sds_products_qwen.parquet")
    cache_path = FRENCH_RETRY_EMBEDDING_CACHE if args.french_retry else DEFAULT_EMBEDDING_CACHE
    output = (ROOT / "data" / "gold" / "pvo_sds_mapping.parquet"
              if args.french_retry else NAME_ONLY_OUTPUT if args.name_only else OUTPUT)
    if not (source_path / "_SUCCESS").is_file():
        raise FileNotFoundError(f"Missing completed source mapping: {source_path}")
    if output.exists():
        raise FileExistsError(f"Output exists; move or rename it before rerunning: {output}")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[2]").appName("apply_cosine_threshold")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        source = spark.read.parquet(str(source_path))
        if args.name_only:
            source = prepare_name_only_source(spark, source, products_path, cache_path)
        result = apply_threshold(source, name_only=args.name_only)
        if args.name_only:
            result = add_selected_product_ambiguity(spark, result, products_path)
        result = result.cache()
        if result.count() != source.count():
            raise ValueError("Threshold mapping changed the source row count")
        result.groupBy("MATCH_STATUS").count().orderBy("MATCH_STATUS").show(truncate=False)
        write_checkpoint(result, output)
        print("Cosine mappings are automated suggestions and require product-identity review.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
