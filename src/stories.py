from __future__ import annotations
import pandas as pd
from textwrap import dedent

def _summarize_topic(df_topic: pd.DataFrame, text_col: str, n: int = 3) -> list[str]:
    examples = df_topic.sort_values("sent_compound").head(n)[text_col].tolist()
    return examples

def make_user_story(topic_id: int, topic_words: str, examples: list[str]) -> dict:
    summary = f"As a user, I want improvements related to '{topic_words}' so that my experience is better."
    acceptance = [
        "Given I am a user, when I use the feature, then it does not crash or freeze.",
        "Given I am on slow network, when I perform the action, then it completes within an acceptable time.",
        "Given I contact support, when I report this issue, then I receive a clear resolution path."
    ]
    if examples:
        acceptance.append(f"Representative feedback: '{examples[0]}'")
    description = dedent(f"""
    **Topic {topic_id}** — {topic_words}

    **Why**: Repeated complaints from users clustered under this theme.
    **Examples**:
    - {examples[0] if len(examples)>0 else ""}
    - {examples[1] if len(examples)>1 else ""}
    - {examples[2] if len(examples)>2 else ""}

    **Acceptance Criteria (excerpt)**:
    {chr(10).join([f"- {a}" for a in acceptance])}
    """)
    return {
        "Summary": f"[VOC] {topic_words}",
        "Description": description,
        "Issue Type": "Story",
        "Priority": "Medium",
        "Labels": "voc,auto-generated"
    }

def build_stories(df: pd.DataFrame, topic_info: pd.DataFrame, cfg) -> pd.DataFrame:
    stories = []
    text_col = cfg.ingest.text_col
    # topic words: for BERTopic we expect 'Name' column; for kmeans fallback to id
    words_col = "Name" if "Name" in topic_info.columns else "topic"
    for _, row in topic_info.iterrows():
        tid = int(row["Topic"]) if "Topic" in topic_info.columns else int(row["topic"])
        words = row[words_col]
        df_t = df[df["topic"]==tid]
        examples = _summarize_topic(df_t, text_col)
        stories.append(make_user_story(tid, str(words), examples))
    return pd.DataFrame(stories)
