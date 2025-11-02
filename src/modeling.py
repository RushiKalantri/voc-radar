from __future__ import annotations
from pathlib import Path
from datetime import datetime
import math
import pandas as pd
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer

# These imports are only needed when using the BERTopic backend
from bertopic import BERTopic
import umap
import hdbscan


def _embed(texts: list[str], model_name: str):
    """Create sentence embeddings."""
    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True
    )
    return embeddings, embedder


def _auto_params_for_dataset(n_docs: int, cfg):
    """
    Derive safe, data-size-aware parameters for UMAP & HDBSCAN.

    Rules of thumb:
      - UMAP n_neighbors must be < n_docs, but not too tiny (>=5).
      - HDBSCAN min_cluster_size/min_samples must be <= n_docs and >= 2..5.
      - On very small datasets, prefer smaller clusters; on large, allow larger.
    """
    # --- UMAP ---
    # Start from config hint; clamp into [5, n_docs-1]
    nn_hint = getattr(cfg.modeling, "umap_n_neighbors", 15)
    n_neighbors = max(5, min(nn_hint, max(n_docs - 1, 5)))

    # --- HDBSCAN ---
    # Base desired value from config (if provided)
    base_mcs = getattr(cfg.modeling, "hdbscan_min_cluster_size", None)
    if base_mcs is None:
        # Heuristic: ~1–2% of dataset, clamped to [5, 100]
        base_mcs = max(5, min(100, max(2, n_docs // 75)))

    # Never exceed n_docs; never go below 2 on tiny sets
    min_cluster_size = max(2, min(base_mcs, n_docs))

    # min_samples default is min_cluster_size in HDBSCAN; we clamp explicitly
    # For stability, keep min_samples in [2, min(n_docs-1, min_cluster_size)]
    min_samples = max(2, min(min_cluster_size, max(n_docs - 1, 2)))

    return n_neighbors, min_cluster_size, min_samples


def train_kmeans(df: pd.DataFrame, cfg):
    """Simple KMeans fallback: clusters embeddings and writes basic topic info."""
    texts = df[cfg.ingest.text_col].tolist()
    embeddings, _ = _embed(texts, cfg.modeling.embedding_model)

    # Heuristic for K: one cluster per ~500 docs, at least 5
    k = max(5, len(df) // 500) or 5
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(embeddings)
    df = df.copy()
    df["topic"] = labels

    topic_info = (
        df.groupby("topic")
          .agg(count=("topic", "size"),
               avg_compound=("sent_compound", "mean"))
          .reset_index()
          .sort_values("count", ascending=False)
    )

    model_path = Path(cfg.paths.model_dir) / "kmeans" / datetime.now().strftime("%Y%m%d-%H%M%S")
    model_path.mkdir(parents=True, exist_ok=True)
    (model_path / "info.csv").write_text(topic_info.to_csv(index=False), encoding="utf-8")

    return {"backend": "kmeans", "path": str(model_path)}, df, topic_info


def train_bertopic(df: pd.DataFrame, cfg):
    """BERTopic pipeline with dynamic, dataset-size-aware UMAP/HDBSCAN params."""
    df = df.copy()
    texts = df[cfg.ingest.text_col].tolist()
    n_docs = len(texts)

    embeddings, _ = _embed(texts, cfg.modeling.embedding_model)

    # ---- Auto parameters that safely fit any dataset size ----
    n_neighbors, min_cluster_size, min_samples = _auto_params_for_dataset(n_docs, cfg)

    umap_model = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=cfg.modeling.umap_n_components,
        metric="cosine",
        random_state=42,
    )

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    # Respect nr_topics: "auto" -> None for BERTopic
    nr_topics = None if (getattr(cfg.modeling, "nr_topics", "auto") == "auto") else cfg.modeling.nr_topics

    topic_model = BERTopic(
        nr_topics=nr_topics,
        top_n_words=cfg.modeling.top_n_words,
        calculate_probabilities=True,
        verbose=True,
        low_memory=True,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
    )

    topics, probs = topic_model.fit_transform(texts, embeddings=embeddings)
    df["topic"] = topics

    info = topic_model.get_topic_info()

     # --- Save as a single .pkl file under models/bertopic ---
    base_dir = Path(cfg.paths.model_dir)  # e.g. "models/bertopic"
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_file = base_dir / f"{stamp}.pkl"          # e.g. models/bertopic/20250913-011908.pkl
    topic_model.save(model_file.as_posix())         # BERTopic expects a file path in your version

    info.to_csv(base_dir / f"topic_info_{stamp}.csv", index=False)

    return {"backend": "bertopic", "path": str(model_file)}, df, info


def train(df: pd.DataFrame, cfg):
    """Dispatcher based on config."""
    if getattr(cfg.modeling, "clustering_backend", "bertopic") == "kmeans":
        return train_kmeans(df, cfg)
    return train_bertopic(df, cfg)
