# src/dashboard.py
from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st
import yaml


# ---------------- Config loading ----------------

def _dict2ns(d):
    return SimpleNamespace(**{k: _dict2ns(v) if isinstance(v, dict) else v for k, v in d.items()})

def load_cfg():
    # Priority: VOC_CONFIG -> repo-root config.yaml -> error
    env = os.environ.get("VOC_CONFIG", "").strip()
    if env:
        p = Path(env)
        if not p.exists():
            st.stop()
        with open(p, "r", encoding="utf-8") as f:
            return _dict2ns(yaml.safe_load(f))
    fallback = Path(__file__).resolve().parents[1] / "config.yaml"
    if fallback.exists():
        with open(fallback, "r", encoding="utf-8") as f:
            return _dict2ns(yaml.safe_load(f))
    st.error("No config provided. Set VOC_CONFIG or place config.yaml in repo root.")
    st.stop()


# ---------------- Data helpers ----------------

@st.cache_data(show_spinner=False)
def load_processed(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)

@st.cache_data(show_spinner=False)
def load_topic_info(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_scored(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data(show_spinner=False)
def load_alerts(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def exclude_outliers(df: pd.DataFrame) -> pd.DataFrame:
    if "topic" in df.columns:
        return df[df["topic"] != -1].copy()
    return df.copy()


def build_topic_lookup(topic_info: pd.DataFrame | None):
    # Expect BERTopic-like columns: ["Topic","Name", ...]
    if topic_info is None:
        return {}
    # fallback if columns differ
    if "Topic" in topic_info.columns and "Name" in topic_info.columns:
        return dict(zip(topic_info["Topic"], topic_info["Name"]))
    # common alternatives: "topic", "label"
    if "topic" in topic_info.columns and "Name" in topic_info.columns:
        return dict(zip(topic_info["topic"], topic_info["Name"]))
    if "topic" in topic_info.columns and "name" in topic_info.columns:
        return dict(zip(topic_info["topic"], topic_info["name"]))
    # last resort: try first numeric col + first string col
    num_cols = [c for c in topic_info.columns if pd.api.types.is_integer_dtype(topic_info[c])]
    str_cols = [c for c in topic_info.columns if pd.api.types.is_string_dtype(topic_info[c])]
    if num_cols and str_cols:
        return dict(zip(topic_info[num_cols[0]], topic_info[str_cols[0]]))
    return {}


def merge_scores(df_topics: pd.DataFrame, scored: pd.DataFrame | None) -> pd.DataFrame:
    if scored is None:
        # Create placeholders so the UI still works
        df_topics = df_topics.copy()
        for col in ["reach", "impact_raw", "severity_raw", "effort_raw", "RISE",
                    "avg_compound", "negative_share"]:
            if col not in df_topics.columns:
                df_topics[col] = pd.NA
        return df_topics
    # Common join key assumptions:
    # - df_topics has "topic" (int)
    # - scored has either "topic" or "Topic"
    scored = scored.copy()
    key_scored = "topic" if "topic" in scored.columns else ("Topic" if "Topic" in scored.columns else None)
    if key_scored is None:
        return df_topics
    return df_topics.merge(
        scored,
        how="left",
        left_on="topic",
        right_on=key_scored,
        suffixes=("", "_scored")
    )


def summarize_topics(df_proc: pd.DataFrame) -> pd.DataFrame:
    # Base counts by topic (excluding -1 upstream)
    grp = df_proc.groupby("topic", dropna=False).agg(
        count=("topic", "size"),
        avg_rating=("rating", "mean")
    ).reset_index()
    total = float(len(df_proc)) if len(df_proc) > 0 else 1.0
    grp["share"] = grp["count"] / total
    return grp.sort_values("count", ascending=False)


# ---------------- Page ----------------

def main():
    st.set_page_config(page_title="VOC Radar", layout="wide")
    cfg = load_cfg()

    # Load data
    try:
        df = load_processed(cfg.paths.processed_reviews)
    except Exception as e:
        st.error(f"Failed to load processed parquet: {e}")
        st.stop()

    topic_info_path = Path(cfg.paths.exports_dir) / "topic_info.csv"
    scored_path     = Path(cfg.paths.exports_dir) / "topics_scored.csv"
    alerts_path     = Path(getattr(cfg.paths, "alerts_dir", Path(cfg.paths.exports_dir))) / "alerts.csv"

    tinfo  = load_topic_info(topic_info_path)
    scored = load_scored(scored_path)
    alerts = load_alerts(alerts_path)

    # Build topic name lookup & filtered DataFrame (drop -1)
    id2name = build_topic_lookup(tinfo)
    df_view = exclude_outliers(df)
    if "topic" not in df_view.columns:
        st.warning("No 'topic' column found. Train step may not have written df_tagged back.")
        st.dataframe(df.head(50))
        st.stop()

    df_view["topic_name"] = df_view["topic"].map(id2name).fillna("(topic name unavailable)")

    # Sidebar: Profile + Metrics dictionary
    st.sidebar.header("Profile")
    st.sidebar.write(f"**Config:** `{os.environ.get('VOC_CONFIG', 'repo-root config.yaml')}`")
    st.sidebar.write(f"**Rows (processed):** {len(df)}")
    st.sidebar.write(f"**Rows (excluding outliers):** {len(df_view)}")

    st.sidebar.markdown("---")
    st.sidebar.header("What do these metrics mean?")
    st.sidebar.markdown(
        """
**Topic**  
Numeric label assigned by clustering (HDBSCAN/BERTopic). We hide outliers (`-1`) in this app.

**Topic Name**  
Human-readable label from BERTopic’s representation (auto-extracted keywords).  

**Count / Share**  
How many reviews fall into this topic and the fraction among all non-outlier reviews.

**avg_rating**  
Mean star rating (1–5) within the topic (if present in your data).

**avg_compound**  
Average VADER sentiment (−1 to +1). Higher = more positive sentiment.

**negative_share**  
% of reviews in this topic that are negative (based on sentiment threshold).

**reach**  
Estimated number/weight of users affected (e.g., topic size or weighted by rating/platform).

**impact_raw**  
Business/product impact proxy (e.g., severity × frequency or a heuristic weight).

**severity_raw**  
How bad the issue is when it occurs (heuristic).

**effort_raw**  
Estimated effort to fix (higher = more effort).

**RISE**  
Overall prioritization score combining Reach, Impact, Severity, and Effort.
        """
    )

    # Topic selection (by name) and main KPIs
    st.title("VOC Radar")

    topics_summary = summarize_topics(df_view)
    topics_summary["topic_name"] = topics_summary["topic"].map(id2name).fillna("(topic name unavailable)")

    # Merge scores if available
    topics_summary = merge_scores(
        topics_summary.rename(columns={"avg_rating": "avg_rating"}),
        scored
    )

    # Topic selector
    default_pick = topics_summary["topic_name"].head(10).tolist()
    selected_names = st.multiselect(
        "Select topics to display",
        sorted(topics_summary["topic_name"].unique()),
        default=default_pick
    )
    sel_df = topics_summary[topics_summary["topic_name"].isin(selected_names)].copy()

    # KPIs row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Topics (shown)", len(sel_df))
    c2.metric("Reviews (shown)", int(sel_df["count"].sum()))
    outlier_count = int((df["topic"] == -1).sum()) if "topic" in df.columns else 0
    c3.metric("Outliers (hidden)", outlier_count)
    c4.metric("Total reviews", len(df))

    # Topics table (sortable)
    # Re-order columns nicely if present
    preferred = [
        "topic", "topic_name", "count", "share",
        "avg_rating",
        "avg_compound", "negative_share",
        "reach", "impact_raw", "severity_raw", "effort_raw", "RISE"
    ]
    cols = [c for c in preferred if c in sel_df.columns] + [c for c in sel_df.columns if c not in preferred]
    st.subheader("Topics")
    st.dataframe(sel_df[cols], use_container_width=True, hide_index=True)

    # Sample reviews for selected topics
    st.subheader("Sample Reviews")
    if not selected_names:
        st.info("Select at least one topic to preview sample reviews.")
    else:
        # show up to N per selected topic
        N = st.slider("Samples per topic", min_value=5, max_value=50, value=10, step=5)
        selected_ids = set(
            topics_summary[topics_summary["topic_name"].isin(selected_names)]["topic"].tolist()
        )
        samples = (
            df_view[df_view["topic"].isin(selected_ids)]
            .assign(topic_name=lambda x: x["topic"].map(id2name).fillna("(topic name unavailable)"))
            .loc[:, [c for c in ["review_id", "timestamp", "rating", "topic", "topic_name", "text"] if c in df_view.columns]]
            .groupby("topic", group_keys=True)
            .head(N)
        )
        st.dataframe(samples, use_container_width=True)

    # Alerts (if any)
    st.subheader("Emerging Topic Alerts")
    if alerts is None or alerts.empty:
        st.write("No alerts file found or alerts table is empty.")
    else:
        # Optional: hide outlier alerts just in case
        if "topic" in alerts.columns:
            alerts = alerts[alerts["topic"] != -1]
        st.dataframe(alerts, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
