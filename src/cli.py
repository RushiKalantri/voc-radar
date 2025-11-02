# src/cli.py
from __future__ import annotations
import os
import sys
import argparse
from pathlib import Path

import pandas as pd
from rich import print

from config import load_config
from data_io import read_any, ensure_datetime, to_parquet
from preprocess import preprocess, filter_reviews
from modeling import train
from scoring import compute_rise
from stories import build_stories
from alerts import detect_emerging

def _exclude_outliers(df):
    if "topic" in df.columns:
        return df[df["topic"] != -1]
    return df


# ------------------ Config resolution ------------------

def _resolve_config_path(cli_value: str | None) -> Path:
    """
    Priority:
      1) --config <path>
      2) VOC_CONFIG env var
      3) repo-root config.yaml
      else -> error
    """
    if cli_value:
        p = Path(cli_value)
        if not p.exists():
            sys.exit(f"[red][ERROR][/red] --config file not found: {p}")
        return p

    env_val = os.environ.get("VOC_CONFIG", "").strip()
    if env_val:
        p = Path(env_val)
        if not p.exists():
            sys.exit(f"[red][ERROR][/red] VOC_CONFIG points to missing file: {p}")
        return p

    fallback = Path(__file__).resolve().parents[1] / "config.yaml"
    if fallback.exists():
        return fallback

    sys.exit("[red][ERROR][/red] No config provided. Use --config <file> or set VOC_CONFIG env var, "
             "or place a config.yaml in repo root.")


# ------------------ Subcommands ------------------

def cmd_ingest(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    df = read_any(args.input)
    # Canonicalize column names used downstream
    df = df.rename(columns={
        cfg.ingest.id_col: "review_id",
        cfg.ingest.datetime_col: "timestamp",
        cfg.ingest.text_col: "text",
        cfg.ingest.rating_col: "rating",
        cfg.ingest.source_col: "source",
        cfg.ingest.product_col: "product",
    })
    df = ensure_datetime(df, "timestamp")

    # In-pipeline filters: short text, stopword-heavy, dedup
    df = filter_reviews(df, cfg, min_tokens=4, stopword_ratio_thresh=0.80, dedup=True)

    # Core preprocessing (clean text, sentiment, etc.)
    df = preprocess(df, cfg)

    out = Path(cfg.paths.processed_reviews)
    out.parent.mkdir(parents=True, exist_ok=True)
    to_parquet(df, out.as_posix())
    print(f"[green]Ingested & saved:[/green] {out} with {len(df)} rows")


def cmd_train(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    df = pd.read_parquet(cfg.paths.processed_reviews)
    model_meta, df_tagged, topic_info = train(df, cfg)

    # Persist tagged dataset for downstream scoring
    to_parquet(df_tagged, cfg.paths.processed_reviews)

    outdir = Path(cfg.paths.exports_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    topic_csv = outdir / "topic_info.csv"
    topic_info.to_csv(topic_csv, index=False)

    print(f"[green]Model trained ({model_meta['backend']})[/green]; topic info -> {topic_csv}")
    print(f"[cyan]Model saved at:[/cyan] {model_meta['path']}")


def cmd_topics(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    if args.export:
        tinfo = pd.read_csv(Path(cfg.paths.exports_dir) / "topic_info.csv")
        out = Path(cfg.paths.exports_dir) / "topics_preview.csv"
        tinfo.head(50).to_csv(out, index=False)
        print(f"[green]Exported topic preview ->[/green] {out}")
    else:
        print(pd.read_csv(Path(cfg.paths.exports_dir) / "topic_info.csv").head())


def cmd_score(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    df = pd.read_parquet(cfg.paths.processed_reviews)
    df = _exclude_outliers(df)  # <<< drop -1 for scoring

    scored = compute_rise(df, cfg)
    out = Path(cfg.paths.exports_dir) / "topics_scored.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)
    print(f"[green]Scored topics ->[/green] {out}")



def cmd_stories(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    df = pd.read_parquet(cfg.paths.processed_reviews)
    df = _exclude_outliers(df)  # <<< drop -1 for stories

    topic_info_path = Path(cfg.paths.exports_dir) / "topic_info.csv"
    if not topic_info_path.exists():
        raise SystemExit("topic_info.csv missing. Run `train` first.")
    tinfo = pd.read_csv(topic_info_path)

    stories = build_stories(df, tinfo, cfg)
    out = Path(cfg.paths.exports_dir) / "jira_stories.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    stories.to_csv(out, index=False)
    print(f"[green]JIRA stories ->[/green] {out}")


def cmd_alerts(args):
    cfg_path = _resolve_config_path(args.config)
    cfg = load_config(cfg_path.as_posix())

    df = pd.read_parquet(cfg.paths.processed_reviews)
    df = _exclude_outliers(df)  # <<< drop -1 for alerts

    alerts = detect_emerging(df, cfg)
    out = Path(cfg.paths.alerts_dir) / "alerts.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(out, index=False)
    print(f"[green]Alerts ->[/green] {out}")



# ------------------ CLI ------------------

def main():
    ap = argparse.ArgumentParser(description="VOC Radar CLI")
    ap.add_argument(
        "--config",
        default=None,  # we resolve priority manually in _resolve_config_path
        help="Path to profile config YAML. If omitted, uses VOC_CONFIG or repo-root config.yaml",
    )
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sp.add_parser("ingest", help="Ingest & preprocess raw reviews")
    p_ing.add_argument("--input", required=True)
    p_ing.set_defaults(func=cmd_ingest)

    p_tr = sp.add_parser("train", help="Train topics model and save artifacts")
    p_tr.set_defaults(func=cmd_train)

    p_tp = sp.add_parser("topics", help="Preview or export topics")
    p_tp.add_argument("--export", action="store_true")
    p_tp.set_defaults(func=cmd_topics)

    p_sc = sp.add_parser("score", help="Compute RISE scores per topic")
    p_sc.add_argument("--export", action="store_true")
    p_sc.set_defaults(func=cmd_score)

    p_st = sp.add_parser("stories", help="Generate JIRA stories CSV")
    p_st.add_argument("--export", action="store_true")
    p_st.set_defaults(func=cmd_stories)

    p_al = sp.add_parser("alerts", help="Detect emerging issue alerts")
    p_al.add_argument("--export", action="store_true")
    p_al.set_defaults(func=cmd_alerts)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
