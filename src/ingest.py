"""Convert the raw SCANIA CSV files to Parquet with DuckDB and print basic counts.

Run from the project root:  python -m src.ingest
"""
from pathlib import Path

import duckdb

from src.config import PROCESSED_DIR, RAW_DIR

SPLITS: tuple[str, ...] = ("train", "validation", "test")
SMALL_FILES: dict[str, str] = {
    "train": "tte",
    "validation": "labels",
    "test": "labels",
}


def csv_to_parquet(con: duckdb.DuckDBPyConnection, src: Path, dst: Path) -> int:
    """Stream one CSV into a Parquet file without loading it into memory. Returns the row count."""
    # sample_size=-1 makes DuckDB scan the whole file before choosing column types.
    con.execute(
        f"COPY (SELECT * FROM read_csv('{src.as_posix()}', header=true, sample_size=-1)) "
        f"TO '{dst.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    return con.execute(f"SELECT count(*) FROM '{dst.as_posix()}'").fetchone()[0]


def ingest() -> None:
    """Write every split's readouts, specifications and tte/labels file to PROCESSED_DIR."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for split in SPLITS:
        for kind in ("operational_readouts", "specifications", SMALL_FILES[split]):
            name = f"{split}_{kind}"
            rows = csv_to_parquet(con, RAW_DIR / f"{name}.csv", PROCESSED_DIR / f"{name}.parquet")
            print(f"{name:<35} {rows:>10,} rows")
    print()
    report(con)


def report(con: duckdb.DuckDBPyConnection) -> None:
    """Print the vehicle counts to compare with the facts in context.md."""
    p = PROCESSED_DIR.as_posix()
    for split in SPLITS:
        n = con.execute(
            f"SELECT count(DISTINCT vehicle_id) FROM '{p}/{split}_operational_readouts.parquet'"
        ).fetchone()[0]
        print(f"{split:<11} vehicles in readouts: {n:,}")
    repaired = con.execute(
        f"SELECT sum(in_study_repair) FROM '{p}/train_tte.parquet'"
    ).fetchone()[0]
    print(f"train repaired (in_study_repair = 1): {repaired:,}")


if __name__ == "__main__":
    ingest()
