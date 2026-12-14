
import argparse
from collections import defaultdict
import hashlib
import json
import os
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

if __name__ == "__main__" and not __package__:
    raise SystemExit("Run from the project root: python -m jobs.mapping.map_chemicals")

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pyspark.sql import functions as F
from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType
from rapidfuzz import fuzz, process

from jobs.cleaning.parquet_checkpoint import SILVER_DIR, write_checkpoint

ROOT = Path(__file__).resolve().parents[2]
GOLD_DIR = ROOT / "data" / "gold"
DEFAULT_EMBEDDING_CACHE = ROOT / "data" / "cache" / "mapping_cache.sqlite3"
FRENCH_RETRY_EMBEDDING_CACHE = ROOT / "data" / "cache" / "mapping_cache_french_retry.sqlite3"
COSINE_CANDIDATE_THRESHOLD = 0.75
FUZZY_CANDIDATE_THRESHOLD = 60.0
TOP_K = 5
FUZZY_ALIAS_LIMIT = 100
QWEN_TRANSLATED_PATHS = {
    name: SILVER_DIR / f"{name}_qwen_translated.parquet"
    for name in ("pvo", "sds")
}
QUERY_INSTRUCTION = (
    "Instruct: Retrieve the safety data sheet product name identifying the same "
    "purchased material, preserving product codes and grades.\nQuery: "
)
MATCH_SCHEMA = StructType([
    StructField("PVO_RECORD_ID", StringType(), False),
    StructField("MATCH_STATUS", StringType(), False),
    StructField("MATCH_METHOD", StringType(), False),
    StructField("SDS_PRODUCT_ID", StringType(), True),
    StructField("SUGGESTED_SDS_PRODUCT_ID", StringType(), True),
    StructField("MATCH_REASON", StringType(), False),
    StructField("CANDIDATES_JSON", StringType(), False),
])


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = text.translate(str.maketrans({"\u2013": "-", "\u2011": "-", "\u2212": "-"}))
    return " ".join(text.split())


def product_id(name, supplier):
    key = json.dumps([normalize(name), normalize(supplier)], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def product_codes(text):
    return set(re.findall(r"\b[\w.-]*\d[\w.-]*\b", normalize(text)))


def conflicts(description, supplier, product):
    reasons = []
    left, right = product_codes(description), product_codes(product["name"])
    if left and right and left != right:
        reasons.append("product_code_or_numeric_detail_conflict")
    if normalize(supplier) and product["supplier"] and normalize(supplier) != product["supplier"]:
        reasons.append("supplier_conflict")
    return reasons


def make_products(rows):
    grouped = {}
    links = set()
    for row in rows:
        name, supplier = row["PRODUCT_NAME"], row["SUPPLIER"]
        if not normalize(name):
            continue
        translation = row["PRODUCT_NAME_TRANSLATION"]
        english_name = translation["TRANSLATED_TEXT_EN"] if translation else None
        translation_status = translation["STATUS"] if translation else "MISSING_TRANSLATION"
        identifier = product_id(name, supplier)
        product = grouped.setdefault(identifier, {
            "id": identifier, "supplier": normalize(supplier),
            "names": set(), "english_names": set(), "translation_statuses": set(),
        })
        product["names"].add(name)
        if normalize(english_name):
            product["english_names"].add(english_name)
        product["translation_statuses"].add(translation_status)
        links.add((name, supplier, identifier))
    products = []
    for identifier in sorted(grouped):
        product = grouped[identifier]
        product["names"] = sorted(product["names"])
        product["english_names"] = sorted(product["english_names"])
        product["translation_statuses"] = sorted(product["translation_statuses"])
        product["name"] = product["names"][0]
        product["aliases"] = sorted(set(product["names"] + product["english_names"]))
        products.append(product)
    return products, sorted(links, key=lambda row: (row[0], row[1] or ""))


def validate_vector(values):
    if not isinstance(values, list) or not values:
        raise ValueError("Embedding response must contain a nonempty vector")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("Embedding vector contains a non-numeric component")
    vector = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding vector is non-finite or has zero magnitude")
    return vector / norm


class MappingAPI:
    def __init__(self, cache_path=None):
        load_dotenv(ROOT / ".env", override=False)
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.siemens.com/llm/v1").rstrip("/")
        if not key:
            raise ValueError("Set OPENAI_API_KEY in your environment or local .env")
        parsed = urlparse(base_url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("OPENAI_BASE_URL must be an HTTPS URL without embedded credentials")
        self.embedding_model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding-0.6b").strip()
        if not self.embedding_model:
            raise ValueError("EMBEDDING_MODEL cannot be blank")
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=120.0, max_retries=2)
        cache_path = cache_path or DEFAULT_EMBEDDING_CACHE
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache_path)
        self.namespace = base_url
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings "
            "(endpoint TEXT, model TEXT, text TEXT, vector TEXT, "
            "PRIMARY KEY (endpoint, model, text))"
        )
        self.db.commit()

    def close(self):
        self.db.close()
        self.client.close()

    def embeddings(self, texts):
        unique = list(dict.fromkeys(texts))
        vectors = {}
        missing = []
        for text in unique:
            cached = self.db.execute(
                "SELECT vector FROM embeddings WHERE endpoint=? AND model=? AND text=?",
                (self.namespace, self.embedding_model, text),
            ).fetchone()
            if cached:
                vectors[text] = validate_vector(json.loads(cached[0]))
            else:
                missing.append(text)
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            response = self.client.embeddings.create(
                model=self.embedding_model, input=batch, encoding_format="float"
            )
            returned = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in returned] != list(range(len(batch))):
                raise ValueError("Embedding API response has missing/duplicate indices")
            for text, item in zip(batch, returned):
                vectors[text] = validate_vector(item.embedding)
                self.db.execute(
                    "INSERT INTO embeddings VALUES (?, ?, ?, ?)",
                    (self.namespace, self.embedding_model, text, json.dumps(item.embedding)),
                )
            self.db.commit()
            if (start // 32) % 25 == 0 or start + len(batch) == len(missing):
                print(f"Embedded {min(start + 32, len(missing)):,}/{len(missing):,} new texts",
                      flush=True)
        if len({len(vector) for vector in vectors.values()}) > 1:
            raise ValueError("Embedding dimensions changed; inspect the model/cache version")
        return np.stack([vectors[text] for text in texts])

class ProductMatcher:
    def __init__(self, products, api=None):
        self.products = products
        self.api = api
        self.document_matrix = None
        self.document_products = []
        self.documents = []
        self.query_vectors = {}
        self.original_index = {}
        self.alias_products = defaultdict(set)
        self.alias_entries = []
        self.aliases_by_token = defaultdict(set)
        for index, product in enumerate(products):
            for name in product["names"]:
                self.original_index.setdefault(normalize(name), set()).add(index)
            for alias in product["aliases"]:
                self.documents.append(alias)
                self.document_products.append(index)
                normalized = normalize(alias)
                self.alias_products[normalized].add(index)
                tokens = set(re.findall(r"\w+", normalized))
                entry_index = len(self.alias_entries)
                self.alias_entries.append((index, normalized, tokens, bool(product_codes(alias))))
                for token in tokens:
                    self.aliases_by_token[token].add(entry_index)
        self.fuzzy_aliases = sorted(self.alias_products)

    def match(self, description, supplier, translated_description=None):
        base = {
            "MATCH_STATUS": "UNMATCHED", "MATCH_METHOD": "NONE",
            "SDS_PRODUCT_ID": None, "SUGGESTED_SDS_PRODUCT_ID": None,
            "MATCH_REASON": "No sufficiently supported product candidate",
            "CANDIDATES_JSON": "[]",
        }
        if not normalize(description):
            return {**base, "MATCH_STATUS": "REVIEW", "MATCH_REASON": "Missing material description"}
        exact = [self.products[index]
                 for index in self.original_index.get(normalize(description), set())
                 if not conflicts(description, supplier, self.products[index])]
        if len(exact) == 1:
            return {**base, "MATCH_STATUS": "ACCEPTED", "MATCH_METHOD": "EXACT_ORIGINAL_NAME",
                    "SDS_PRODUCT_ID": exact[0]["id"],
                    "MATCH_REASON": "Unique exact original-name match; no known code/supplier conflict"}

        aliases = [description]
        if normalize(translated_description) and normalize(translated_description) not in {
            normalize(alias) for alias in aliases
        }:
            aliases.append(translated_description)
        cosine = np.full(len(self.products), -1.0)
        if self.api and self.document_matrix is None:
            self.document_matrix = self.api.embeddings(self.documents)
        if self.document_matrix is not None:
            query_texts = [QUERY_INSTRUCTION + alias for alias in aliases]
            missing = [text for text in query_texts if text not in self.query_vectors]
            if missing:
                vectors = self.api.embeddings(missing)
                self.query_vectors.update(zip(missing, vectors))
            query = np.stack([self.query_vectors[text] for text in query_texts])
            if query.shape[1] != self.document_matrix.shape[1]:
                raise ValueError("Query and document embedding dimensions differ")
            scores = (self.document_matrix @ query.T).max(axis=1)
            np.maximum.at(cosine, self.document_products, np.clip(scores, -1.0, 1.0))
        fuzzy_scores = defaultdict(float)
        keyword_products = set()
        for alias in aliases:
            normalized = normalize(alias)
            fuzzy_matches = process.extract(
                normalized, self.fuzzy_aliases, scorer=fuzz.WRatio,
                limit=min(FUZZY_ALIAS_LIMIT, len(self.fuzzy_aliases)),
            )
            for matched_alias, score, _ in fuzzy_matches:
                for index in self.alias_products[matched_alias]:
                    fuzzy_scores[index] = max(fuzzy_scores[index], float(score))
            query_tokens = set(re.findall(r"\w+", normalized))
            possible_entries = set()
            for token in query_tokens:
                possible_entries.update(self.aliases_by_token.get(token, ()))
            for entry_index in possible_entries:
                index, _, tokens, has_codes = self.alias_entries[entry_index]
                if tokens and tokens.issubset(query_tokens) and (len(tokens) >= 2 or has_codes):
                    keyword_products.add(index)

        fuzzy_indices = sorted(
            fuzzy_scores, key=lambda index: (-fuzzy_scores[index], self.products[index]["id"])
        )[:TOP_K]
        keyword_indices = sorted(
            keyword_products,
            key=lambda index: (-fuzzy_scores[index], self.products[index]["id"]),
        )[:TOP_K]
        semantic_indices = []
        if self.document_matrix is not None:
            product_scores = np.full(len(self.products), -1.0)
            document_scores = (self.document_matrix @ query.T).max(axis=1)
            np.maximum.at(
                product_scores, self.document_products, np.clip(document_scores, -1.0, 1.0)
            )
            semantic_indices = sorted(
                range(len(self.products)),
                key=lambda index: (-product_scores[index], self.products[index]["id"]),
            )[:TOP_K]

        selected_indices = set(fuzzy_indices + keyword_indices + semantic_indices)
        evidence = []
        for index in selected_indices:
            product = self.products[index]
            fuzzy = fuzzy_scores.get(index, 0.0)
            pattern = index in keyword_products
            semantic = float(product_scores[index]) if self.document_matrix is not None else None
            if not (pattern or fuzzy >= FUZZY_CANDIDATE_THRESHOLD
                    or (semantic is not None and semantic >= COSINE_CANDIDATE_THRESHOLD)):
                continue
            item = {
                "id": product["id"], "name": product["name"],
                "english_names": product["english_names"],
                "translation_statuses": product["translation_statuses"],
                "fuzzy_score": round(fuzzy, 4), "keyword_match": pattern,
                "cosine": semantic, "conflicts": conflicts(description, supplier, product),
            }
            evidence.append(item)
        evidence.sort(key=lambda c: (
            bool(c["conflicts"]), -(c["cosine"] if c["cosine"] is not None else -1),
            -c["fuzzy_score"], c["id"],
        ))
        base["CANDIDATES_JSON"] = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
        if not evidence:
            return base
        eligible = [candidate for candidate in evidence if not candidate["conflicts"]]
        base.update(
            MATCH_STATUS="REVIEW",
            MATCH_METHOD="KEYWORD_FUZZY_COSINE" if self.api else "KEYWORD_FUZZY",
            MATCH_REASON="Candidate evidence requires human review",
        )
        if not eligible:
            return {**base, "MATCH_REASON": "All candidates have supplier/product-code conflicts"}
        if not self.api:
            return {**base, "SUGGESTED_SDS_PRODUCT_ID": eligible[0]["id"]}
        base["SUGGESTED_SDS_PRODUCT_ID"] = eligible[0]["id"]
        return base


def load_qwen_translated(spark, dataset, french_retry=False):
    path = (SILVER_DIR / f"{dataset}_translated.parquet"
            if french_retry else QWEN_TRANSLATED_PATHS[dataset])
    if not (path / "_SUCCESS").is_file():
        raise FileNotFoundError(f"Translation must finish first: {path}")
    frame = spark.read.parquet(str(path))
    text_column = "MATERIAL_DESC" if dataset == "pvo" else "PRODUCT_NAME"
    translation_column = text_column + "_TRANSLATION"
    for column in (text_column, translation_column):
        if column not in frame.columns:
            raise ValueError(f"{dataset}: missing required mapping column {column}")
    translation_type = frame.schema[translation_column].dataType
    for field in ("TRANSLATED_TEXT_EN", "STATUS"):
        if field not in translation_type.fieldNames():
            raise ValueError(f"{dataset}: missing {field} in {translation_column}")
    return frame


def pvo_record_id(frame, french_retry=False):
    retry_columns = {
        "MATERIAL_DESC_TRANSLATION_BEFORE_FRENCH_RETRY",
        "FRENCH_RETRY_APPLIED", "FRENCH_RETRY_REVIEW_FLAGS",
    }
    if french_retry and not retry_columns.issubset(frame.columns):
        raise ValueError("French retry PVO checkpoint is missing original translation metadata")
    columns = [
        F.col("MATERIAL_DESC_TRANSLATION_BEFORE_FRENCH_RETRY").alias(name)
        if french_retry and name == "MATERIAL_DESC_TRANSLATION" else F.col(name)
        for name in frame.columns if not french_retry or name not in retry_columns
    ]
    return F.sha2(F.to_json(F.struct(*columns)), 256)


def prepare_query_vectors(api, matcher, pvo):
    texts = []
    for row in pvo.select(
        "MATERIAL_DESC", "MATERIAL_DESC_TRANSLATION.TRANSLATED_TEXT_EN"
    ).distinct().toLocalIterator():
        for value in (row["MATERIAL_DESC"], row["TRANSLATED_TEXT_EN"]):
            if normalize(value) and QUERY_INSTRUCTION + value not in texts:
                texts.append(QUERY_INSTRUCTION + value)
    if not texts:
        raise ValueError("No nonempty PVO descriptions available for embedding")
    vectors = api.embeddings(texts)
    matcher.query_vectors.update(zip(texts, vectors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-embeddings", action="store_true",
                        help="Use Siemens embeddings for cosine candidate retrieval")
    parser.add_argument("--french-retry", action="store_true",
                        help="Use French-retry translations and separate gold outputs.")
    args = parser.parse_args()
    outputs = (
        {"sds_products": GOLD_DIR / "sds_products.parquet",
         "pvo_sds_mapping": GOLD_DIR / "pvo_sds_candidates.parquet"}
        if args.french_retry else
        {name: GOLD_DIR / f"{name}_qwen.parquet"
         for name in ("sds_products", "pvo_sds_mapping")}
    )
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(f"Output exists; move/rename before rerunning: {path}")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    spark = (SparkSession.builder.master("local[4]").appName("chemical_mapping")
             .config("spark.sql.shuffle.partitions", "4").getOrCreate())
    api = None
    try:
        pvo, sds = [load_qwen_translated(spark, dataset, args.french_retry)
                    for dataset in ("pvo", "sds")]
        aliases = sds.select(
            "PRODUCT_NAME", "SUPPLIER", "PRODUCT_NAME_TRANSLATION"
        ).distinct().collect()
        products, links = make_products(aliases)
        if not products:
            raise ValueError("No named SDS products available for matching")
        link_schema = "PRODUCT_NAME string, SUPPLIER string, SDS_PRODUCT_ID string"
        product_links = spark.createDataFrame(links, link_schema)
        product_rows = [
            (p["id"], p["name"], p["supplier"], json.dumps(p["names"], ensure_ascii=False),
             json.dumps(p["english_names"], ensure_ascii=False),
             json.dumps(p["translation_statuses"], ensure_ascii=False))
            for p in products
        ]
        product_table = spark.createDataFrame(
            product_rows, "SDS_PRODUCT_ID string, PRODUCT_NAME string, SUPPLIER_KEY string, "
            "ORIGINAL_ALIASES_JSON string, ENGLISH_ALIASES_JSON string, "
            "TRANSLATION_STATUSES_JSON string",
        )
        pvo = pvo.withColumn("PVO_RECORD_ID", pvo_record_id(pvo, args.french_retry))
        total = pvo.count()
        if pvo.select("PVO_RECORD_ID").distinct().count() != total:
            raise ValueError("PVO record IDs are not unique; inspect duplicate input records")
        if args.use_embeddings:
            print("Cosine mode: selected original and Qwen-translated descriptions are sent "
                  "to the configured Siemens embedding endpoint.", flush=True)
            cache_path = (FRENCH_RETRY_EMBEDDING_CACHE if args.french_retry
                          else DEFAULT_EMBEDDING_CACHE)
            print(f"Embedding cache: {cache_path}", flush=True)
            api = MappingAPI(cache_path)
        matcher = ProductMatcher(products, api)
        if api:
            print(f"Embedding {len(matcher.documents):,} SDS name aliases.", flush=True)
            matcher.document_matrix = api.embeddings(matcher.documents)
            prepare_query_vectors(api, matcher, pvo)
        requests = pvo.select(
            "PVO_RECORD_ID", "MATERIAL_DESC", "SUPPLIER_NAME1",
            "MATERIAL_DESC_TRANSLATION.TRANSLATED_TEXT_EN",
        ).orderBy("PVO_RECORD_ID")
        decisions = []
        local_cache = {}
        for index, row in enumerate(requests.toLocalIterator(), start=1):
            key = (row.MATERIAL_DESC, row.SUPPLIER_NAME1, row["TRANSLATED_TEXT_EN"])
            if key not in local_cache:
                local_cache[key] = matcher.match(
                    row.MATERIAL_DESC, row.SUPPLIER_NAME1, row["TRANSLATED_TEXT_EN"])
            decision = local_cache[key]
            decisions.append((row.PVO_RECORD_ID, *[
                decision[field] for field in MATCH_SCHEMA.fieldNames()[1:]
            ]))
            if index % 50 == 0:
                print(f"Mapped/reviewed {index:,}/{total:,} PVO rows", flush=True)
        match_frame = spark.createDataFrame(decisions, MATCH_SCHEMA)
        mapped = pvo.join(match_frame, "PVO_RECORD_ID", "left")
        if mapped.count() != total or mapped.filter(F.col("MATCH_STATUS").isNull()).limit(1).count():
            raise ValueError("PVO mapping lost or multiplied source rows")

        print("PVO product mapping statuses:")
        mapped.groupBy("MATCH_STATUS", "MATCH_METHOD").count().show(truncate=False)
        write_checkpoint(product_table, outputs["sds_products"])
        write_checkpoint(mapped, outputs["pvo_sds_mapping"])
        print("PVO-to-SDS mapping outputs saved. Approximate matches remain review suggestions.")
    finally:
        if api is not None:
            api.close()
        spark.stop()


if __name__ == "__main__":
    main()
