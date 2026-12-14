
import argparse
import getpass
import hashlib
import os
from pathlib import Path

import psycopg
from dotenv import dotenv_values
from psycopg import sql
from psycopg.types.json import Jsonb
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType, BooleanType, DecimalType, DoubleType, IntegerType, LongType, MapType,
    StringType, StructType,
)

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "pvo_clean": ROOT / "data" / "silver" / "pvo_clean.parquet",
    "sds_clean": ROOT / "data" / "silver" / "sds_clean.parquet",
    "soc_clean": ROOT / "data" / "silver" / "soc_clean.parquet",
    "sds_products_qwen": ROOT / "data" / "gold" / "sds_products_qwen.parquet",
    "pvo_sds_mapping_cosine_075": ROOT / "data" / "gold" / "pvo_sds_mapping_cosine_075.parquet",
    "sds_soc_cas_matches": ROOT / "data" / "gold" / "sds_soc_cas_matches.parquet",
    "pvo_sds_soc_cas_matches": ROOT / "data" / "gold" / "pvo_sds_soc_cas_matches.parquet",
}
CURRENT_DATASETS = {
    name: ROOT / "data" / layer / f"{name}.parquet"
    for layer, names in (
        ("silver", ("pvo_clean", "sds_clean", "soc_clean", "pvo_translated", "sds_translated")),
        ("gold", ("pvo_sds_mapping", "pvo_sds_soc_mapping")),
    )
    for name in names
}


def postgres_name(name):
    name = name.lower()
    if len(name.encode("utf-8")) <= 63:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return name.encode("utf-8")[:54].decode("utf-8", errors="ignore") + "_" + digest


def postgres_type(data_type):
    if isinstance(data_type, StringType):
        return "text"
    if isinstance(data_type, BooleanType):
        return "boolean"
    if isinstance(data_type, LongType):
        return "bigint"
    if isinstance(data_type, IntegerType):
        return "integer"
    if isinstance(data_type, DoubleType):
        return "double precision"
    if isinstance(data_type, DecimalType):
        return f"numeric({data_type.precision},{data_type.scale})"
    if isinstance(data_type, (StructType, ArrayType, MapType)):
        return "jsonb"
    raise ValueError(f"Unsupported Spark type: {data_type.simpleString()}")


def convert_value(value, data_type):
    if value is None:
        return None
    if isinstance(data_type, StructType):
        return Jsonb(value.asDict(recursive=True))
    if isinstance(data_type, (ArrayType, MapType)):
        return Jsonb(value)
    return value


def main():
    settings = dotenv_values(ROOT / ".env")

    def setting(name, default=None):
        return os.environ.get(name) or settings.get(name) or default

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=setting("PGHOST", "localhost"))
    parser.add_argument("--port", type=int, default=setting("PGPORT", "5432"))
    parser.add_argument("--user", default=setting("PGUSER", "postgres"))
    parser.add_argument("--database", default=setting("PGDATABASE", "chemical_compliance"))
    parser.add_argument("--current", action="store_true",
                        help="Load the seven current cleaned, translated and mapping datasets.")
    args = parser.parse_args()
    datasets = CURRENT_DATASETS if args.current else DATASETS

    for path in datasets.values():
        if not (path / "_SUCCESS").is_file():
            raise FileNotFoundError(f"Parquet checkpoint missing or incomplete: {path}")

    password = setting("PGPASSWORD") or getpass.getpass("PostgreSQL password (not displayed): ")
    if not password:
        raise ValueError("A PostgreSQL password is required")
    spark = (SparkSession.builder.master("local[2]").appName("load_postgres")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        with psycopg.connect(
            host=args.host, port=args.port, user=args.user, dbname=args.database,
            password=password, connect_timeout=10,
        ) as connection:
            with connection.cursor() as cursor:
                tables = list(datasets)
                if not args.current:
                    tables.append("parquet_column_names")
                for table in tables:
                    cursor.execute("SELECT to_regclass(%s)", (f"public.{table}",))
                    if cursor.fetchone()[0] is not None:
                        raise FileExistsError(f"Table public.{table} already exists; no tables changed")
                if not args.current:
                    cursor.execute(
                        "CREATE TABLE public.parquet_column_names "
                        "(table_name text NOT NULL, postgres_column_name text NOT NULL, "
                        "parquet_column_name text NOT NULL)"
                    )
                for table, path in datasets.items():
                    frame = spark.read.parquet(str(path))
                    if args.current and table == "pvo_sds_mapping":
                        frame = frame.filter(F.col("MATCH_STATUS") == "MAPPED")
                    fields = frame.schema.fields
                    names = [postgres_name(field.name) for field in fields]
                    if len(set(names)) != len(names):
                        raise ValueError(f"PostgreSQL column-name collision in {table}")
                    columns = [
                        sql.SQL("{} {}").format(sql.Identifier(name), sql.SQL(postgres_type(field.dataType)))
                        for name, field in zip(names, fields)
                    ]
                    cursor.execute(
                        sql.SQL("CREATE TABLE public.{} ({})").format(
                            sql.Identifier(table), sql.SQL(", ").join(columns)
                        )
                    )
                    if args.current:
                        for name, field in zip(names, fields):
                            cursor.execute(
                                sql.SQL("COMMENT ON COLUMN public.{}.{} IS {}").format(
                                    sql.Identifier(table), sql.Identifier(name),
                                    sql.Literal(field.metadata.get("original_column_name", field.name)),
                                )
                            )
                    else:
                        cursor.executemany(
                            "INSERT INTO public.parquet_column_names VALUES (%s, %s, %s)",
                            [(table, name, field.name) for name, field in zip(names, fields)],
                        )
                    count = 0
                    copy_sql = sql.SQL("COPY public.{} ({}) FROM STDIN").format(
                        sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, names))
                    )
                    with cursor.copy(copy_sql) as copy:
                        for row in frame.toLocalIterator():
                            copy.write_row([
                                convert_value(value, field.dataType)
                                for value, field in zip(row, fields)
                            ])
                            count += 1
                    source_count = frame.count()
                    cursor.execute(sql.SQL("SELECT count(*) FROM public.{}").format(sql.Identifier(table)))
                    database_count = cursor.fetchone()[0]
                    if count != source_count or database_count != source_count:
                        raise ValueError(f"{table}: Parquet and PostgreSQL row counts differ")
                    print(f"{table}: {database_count:,} rows loaded and checked", flush=True)
        print("All tables committed successfully.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
