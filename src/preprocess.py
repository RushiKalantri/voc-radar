from __future__ import annotations
import re
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
# --- Additions for low-information filtering ---
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

SW = set(ENGLISH_STOP_WORDS)
TOKEN_RE = re.compile(r"[A-Za-z']+")

def _stopword_ratio(text: str) -> float:
    toks = TOKEN_RE.findall(str(text).lower())
    if not toks:
        return 1.0
    sw = sum(1 for t in toks if t in SW)
    return sw / len(toks)

def filter_reviews(df, cfg, min_tokens: int = 4, stopword_ratio_thresh: float = 0.80, dedup: bool = True):
    # drop NA text
    df = df.dropna(subset=[cfg.ingest.text_col]).copy()

    # length filter
    df = df[df[cfg.ingest.text_col].map(lambda s: len(TOKEN_RE.findall(str(s).lower())) ) >= min_tokens]

    # stopword-heavy filter
    df = df[df[cfg.ingest.text_col].map(_stopword_ratio) <= stopword_ratio_thresh]

    # deduplicate by text
    if dedup:
        df = df.drop_duplicates(subset=[cfg.ingest.text_col])

    return df


# Ensure VADER lexicon is available
try:
    _ = SentimentIntensityAnalyzer()
except Exception:
    nltk.download('vader_lexicon')
    _ = SentimentIntensityAnalyzer()

SIA = SentimentIntensityAnalyzer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")

def clean_text(text: str, lowercase: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    t = URL_RE.sub("", text)
    t = re.sub(r"[^\w\s\-\.,!?']", " ", t)
    t = WS_RE.sub(" ", t).strip()
    if lowercase:
        t = t.lower()
    return t

def add_sentiment(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    scores = df[text_col].fillna("").map(lambda x: SIA.polarity_scores(str(x)))
    df["sent_pos"] = [s["pos"] for s in scores]
    df["sent_neg"] = [s["neg"] for s in scores]
    df["sent_compound"] = [s["compound"] for s in scores]
    return df

def preprocess(df: pd.DataFrame, cfg) -> pd.DataFrame:
    # Filter minimal length
    df = df.copy()
    df[cfg.ingest.text_col] = df[cfg.ingest.text_col].astype(str).map(lambda t: clean_text(t, cfg.ingest.lowercase))
    df = df[df[cfg.ingest.text_col].str.len() >= cfg.ingest.min_chars].copy()
    # Timestamps & sentiment
    df = df.dropna(subset=[cfg.ingest.datetime_col])
    df = df.sort_values(cfg.ingest.datetime_col)
    df = add_sentiment(df, cfg.ingest.text_col)
    return df
