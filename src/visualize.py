from __future__ import annotations
import pandas as pd
import plotly.express as px

def topic_bubble(df_topics: pd.DataFrame):
    # expects columns: 'Topic'|'topic', 'count', 'RISE' (optional), 'avg_compound' (optional)
    df = df_topics.copy()
    if "Topic" in df.columns and "topic" not in df.columns:
        df = df.rename(columns={"Topic":"topic"})
    size = df["count"] if "count" in df.columns else df.index.to_series().map(lambda _: 1)
    color = df["avg_compound"] if "avg_compound" in df.columns else None
    fig = px.scatter(df, x="topic", y="RISE" if "RISE" in df.columns else "count",
                     size=size, color=color, hover_data=df.columns, title="Topics Overview")
    return fig
