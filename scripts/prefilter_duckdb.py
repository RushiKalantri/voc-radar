# scripts/prefilter_duckdb.py
# Fast prefilter for standardized review CSVs.
# Enforces required columns: review_id, text, rating, timestamp
# - Deduplicates by `text`
# - Drops rows with token count < --min-tokens
# - Keeps ALL ratings (no rating filter)

import argparse
import os
import sys
import duckdb

REQUIRED_COLS = ["review_id", "text", "rating", "timestamp"]

SQL_TEMPLATE = """
COPY (
  WITH raw AS (
    SELECT *,
           regexp_replace(lower("text"), '[^a-z ]', ' ', 'g') AS _clean
    FROM read_csv_auto('{src}', header=True)
  ),
  tok AS (
    SELECT *, len(string_split(_clean, ' ')) AS _tok
    FROM raw
  ),
  dedup AS (
    SELECT *, row_number() OVER (PARTITION BY "text") AS _rn
    FROM tok
  )
  SELECT * EXCLUDE(_clean, _tok, _rn)
  FROM dedup
  WHERE _tok >= {min_tokens} AND _rn = 1
) TO '{dst}' (HEADER, DELIMITER ',');
"""

def get_columns(csv_path: str):
    # Inspect header only (LIMIT 0) — fast
    q = f"SELECT * FROM read_csv_auto('{csv_path}', header=True) LIMIT 0"
    return list(duckdb.sql(q).df().columns)

def ensure_required_columns(csv_path: str):
    cols = get_columns(csv_path)
    missing = [c for c in REQUIRED_COLS if c not in cols]
    if missing:
        print(
            "\n[ERROR] CSV is not standardized.\n"
            f"  Required columns: {REQUIRED_COLS}\n"
            f"  Found columns   : {cols}\n"
            "  → Please rename your headers to exactly these names "
            "(lowercase, no spaces): review_id, text, rating, timestamp\n",
            file=sys.stderr,
        )
        sys.exit(2)
    return cols

def main():
    ap = argparse.ArgumentParser(
        description="Fast CSV prefilter (DuckDB). Enforces columns: review_id, text, rating, timestamp."
    )
    ap.add_argument("--input",  required=True, help="Path to RAW CSV (UTF-8)")
    ap.add_argument("--output", required=True, help="Path to write FILTERED CSV")
    ap.add_argument("--min-tokens", type=int, default=4, help="Minimum tokens to keep (default: 4)")
    args = ap.parse_args()

    # Normalize Windows paths and ensure output dir exists
    src = os.path.normpath(args.input).replace("\\", "/")
    dst = os.path.normpath(args.output).replace("\\", "/")
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    # 1) Validate standardized headers exist
    ensure_required_columns(src)

    # 2) Build and run the SQL
    q = SQL_TEMPLATE.format(src=src, dst=dst, min_tokens=args.min_tokens)
    print(f"[duckdb] reading : {src}")
    print(f"[duckdb] writing : {dst}")
    print(f"[duckdb] filters : deduplicate by text, min_tokens={args.min_tokens}")
    duckdb.sql(q)
    print("[duckdb] done.")

if __name__ == "__main__":
    main()
