from __future__ import annotations
import pandas as pd
import numpy as np

def zscore(a: np.ndarray) -> np.ndarray:
    if len(a) < 2:
        return np.zeros_like(a, dtype=float)
    mu, sigma = a.mean(), a.std(ddof=0)
    if sigma == 0:
        return np.zeros_like(a, dtype=float)
    return (a - mu)/sigma

def detect_emerging(df: pd.DataFrame, cfg) -> pd.DataFrame:
    # daily counts per topic
    df = df.copy()
    df["date"] = df[cfg.ingest.datetime_col].dt.date
    counts = df.groupby(["date","topic"]).size().reset_index(name="cnt")
    alerts = []
    # recent window
    recent_start = df[cfg.ingest.datetime_col].max().date() - pd.Timedelta(days=cfg.alerts.lookback_days)
    for topic_id, g in counts.groupby("topic"):
        g_recent = g[g["date"] >= recent_start]
        if len(g_recent) < 7:
            continue
        zs = zscore(g_recent["cnt"].to_numpy())
        peak_idx = np.argmax(zs)
        if zs[peak_idx] >= cfg.alerts.zscore_threshold and g_recent["cnt"].iloc[peak_idx] >= cfg.alerts.min_topic_count:
            alerts.append({
                "topic": topic_id,
                "date": str(g_recent["date"].iloc[peak_idx]),
                "zscore": float(zs[peak_idx]),
                "count": int(g_recent["cnt"].iloc[peak_idx]),
                "message": "Spike detected vs. recent baseline"
            })
    return pd.DataFrame(alerts)
