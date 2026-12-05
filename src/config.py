"""Paths used across the project."""
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
RAW_DIR: Path = ROOT / "2024-34-3" / "2024-34-3" / "data"  # extracted SCANIA files, read-only
PROCESSED_DIR: Path = ROOT / "data" / "processed"           # Parquet written by src/ingest.py
