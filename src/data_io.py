from __future__ import annotations
import pandas as pd
from pathlib import Path
from dateutil import parser

def read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in [".csv", ".tsv"]:
        return pd.read_csv(p)
    if p.suffix.lower() in [".parquet", ".pq"]:
        return pd.read_parquet(p)
    if p.suffix.lower() in [".json"]:
        return pd.read_json(p, lines=p.name.endswith('.jsonl'))
    raise ValueError(f"Unsupported file type: {p.suffix}")

def ensure_datetime(df: pd.DataFrame, col: str) -> pd.DataFrame:
    df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def to_parquet(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
