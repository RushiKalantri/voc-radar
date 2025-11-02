from __future__ import annotations
import numpy as np
import pandas as pd

def _normalize(s: pd.Series) -> pd.Series:
    s = s.fillna(0)
    if s.max() == s.min():
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.min()) / (s.max() - s.min())

def compute_rise(df: pd.DataFrame, cfg) -> pd.DataFrame:
    # Aggregate per topic
    g = df.groupby("topic").agg(
        count=("topic","size"),
        avg_rating=("rating","mean"),
        avg_compound=("sent_compound","mean"),
        neg_share=("sent_neg", lambda x: (x > cfg.scoring.vader_neg_threshold).mean() if len(x)>0 else 0.0),
    )
    g["reach"] = g["count"] / g["count"].sum()
    # impact: intensity of negativity times rating shortfall (from 5)
    g["impact_raw"] = (g["neg_share"] * (5 - g["avg_rating"].fillna(3.0)))
    # severity: blend of negativity & language intensity (proxy via compound)
    g["severity_raw"] = (-g["avg_compound"].fillna(0)).clip(lower=0)
    # effort: default/mapped (not implemented mapping for brevity)
    g["effort_raw"] = cfg.scoring.default_effort

    # Normalize components
    g["reach_n"] = _normalize(g["reach"])
    g["impact_n"] = _normalize(g["impact_raw"])
    g["severity_n"] = _normalize(g["severity_raw"])
    # For effort, we want *lower effort better*; invert after normalize
    g["effort_n"] = 1 - _normalize(pd.Series(g["effort_raw"], index=g.index))

    w = cfg.scoring.weights
    wsum = sum(w.values()) if sum(w.values())>0 else 1.0
    for k in w:
        w[k] = w[k]/wsum

    g["RISE"] = (
        w["reach"]*g["reach_n"] +
        w["impact"]*g["impact_n"] +
        w["severity"]*g["severity_n"] +
        w["effort"]*g["effort_n"]
    )

    g = g.sort_values("RISE", ascending=False).reset_index()
    return g
