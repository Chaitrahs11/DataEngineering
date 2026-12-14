"""Shared clean-Parquet saving with overwrite protection and read-back checks."""

import re
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

SILVER_DIR = Path(__file__).resolve().parents[2] / "data" / "silver"


def checkpoint_path(dataset: str) -> Path:
    path = SILVER_DIR / f"{dataset}.parquet"
    if path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {path}. Move or rename it before rerunning; "
            "existing data will not be overwritten."
        )
    return path


def write_checkpoint(df: DataFrame, path: Path) -> None:
    """Keep values/types; normalize names and retain original names as metadata."""
    names = []
    columns = []
    for field in df.schema:
        name = re.sub(r"[^A-Za-z0-9_]", "_", field.name)
        name = re.sub(r"_+", "_", name).strip("_")
        if not name:
            raise ValueError(f"Cannot create a Parquet column name for {field.name!r}")
        if name[0].isdigit():
            name = "_" + name
        if name.casefold() in names:
            raise ValueError(f"Parquet column-name collision for {field.name!r}: {name!r}")
        names.append(name.casefold())
        metadata = dict(field.metadata)
        metadata.setdefault("original_column_name", field.name)
        escaped = field.name.replace("`", "``")
        columns.append(F.col(f"`{escaped}`").alias(name, metadata=metadata))

    output = df.select(*columns)
    expected_count = output.count()
    output.write.mode("errorifexists").parquet(str(path))
    restored = df.sparkSession.read.parquet(str(path))
    actual_count = restored.count()
    # Parquet reads relax nullability, including inside arrays and structs.
    if actual_count != expected_count or output.schema.toNullable() != restored.schema.toNullable():
        raise ValueError(f"Parquet read-back validation failed: {path}")
    print(f"Saved and verified {actual_count:,} rows: {path}")
    print("Checkpoint columns are Parquet-safe; original names are retained in field metadata.")
