# VOC Radar

VOC Radar is a Voice-of-Customer intelligence tool. It ingests tens of thousands of public app reviews,> auto-clusters them by theme using BERTopic (UMAP + HDBSCAN), ranks issues by business impact (RISE-style scoring), and surfaces them in a Streamlit dashboard for product decision-making.

## What it does

1. Ingest and clean reviews (DuckDB filtering, stopword heuristics)
2. Cluster similar feedback with sentence-transformers + UMAP + HDBSCAN (BERTopic)
3. Score topics with a RISE-style framework (Reach, Impact, Severity, Effort)
4. Surface insights, sentiment, and emerging alerts in a Streamlit dashboard

## Repo layout

src/ - core pipeline code (CLI, modeling, dashboard)
scripts/ - data prep helpers (DuckDB prefilter)
profiles/ - per-product configs (ChatGPT, Spotify, Uber)
sample\_results/ - screenshots and CSV snippets for recruiters
docs/ - architecture diagram, notes
launch\_\*.bat - one-click local demo launchers
environment.yml - reproducible conda environment

## Quickstart

1. conda env create -f environment.yml
2. conda activate voc-radar
3. Run one of the launch\_\*.bat files to open the dashboard for that profile.

## Notes

* Large data, trained models, and generated outputs are intentionally .gitignored so the repo stays lightweight.
* sample\_results/ contains example outputs so you (the reviewer) can see value without reproducing the full run.

## Author

Built by Rushikesh Kalantri \& Diksha Sehgal to help PMs move from "what are users saying?" to "what should we fix first?".

