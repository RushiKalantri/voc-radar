from __future__ import annotations
import yaml
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    processed_reviews: str
    model_dir: str
    exports_dir: str
    alerts_dir: str

@dataclass
class IngestCfg:
    datetime_col: str
    text_col: str
    rating_col: str
    product_col: str
    source_col: str
    id_col: str
    min_chars: int
    drop_langs: list[str]
    lowercase: bool

@dataclass
class ModelingCfg:
    embedding_model: str
    clustering_backend: str
    min_topic_size: int
    umap_n_neighbors: int
    umap_n_components: int
    hdbscan_min_cluster_size: int
    nr_topics: object
    top_n_words: int

@dataclass
class ScoringCfg:
    weights: dict
    default_effort: int
    effort_mapping_csv: str
    vader_neg_threshold: float
    strong_language_terms: list[str]

@dataclass
class AlertsCfg:
    lookback_days: int
    zscore_threshold: float
    min_topic_count: int

@dataclass
class AppConfig:
    paths: Paths
    ingest: IngestCfg
    modeling: ModelingCfg
    scoring: ScoringCfg
    alerts: AlertsCfg

def load_config(path: str = "config.yaml") -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return AppConfig(
        paths=Paths(**cfg["paths"]),
        ingest=IngestCfg(**cfg["ingest"]),
        modeling=ModelingCfg(**cfg["modeling"]),
        scoring=ScoringCfg(**cfg["scoring"]),
        alerts=AlertsCfg(**cfg["alerts"]),
    )
