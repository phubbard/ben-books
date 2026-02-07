# ben-books

## Project Overview

A book browser with Boolean-capable search supporting queries like *"Sci-fi, 1950 to 1970, with strong female characters. No Heinlein."* This repo is currently at the **POC stage** — a standalone Python data pipeline that validates whether local Ollama can generate useful thematic tags, summaries, and similarity clusters from book metadata.

## Current State

All pipeline scripts are implemented and dependencies install cleanly. **No pipeline steps have been run yet** — the scripts need to be executed sequentially on a machine with Ollama installed.

## Pipeline (run in order)

```bash
uv sync                           # Install dependencies
python scripts/import_isfdb.py    # Download ISFDB MySQL dump → data/isfdb.db
python scripts/select_sample.py   # Select 1000 novels → data/poc_sample.db
python scripts/ollama_tag.py      # Tag with qwen3:30b (~2-3 hours, resumable)
python scripts/embed_books.py     # Embed with mxbai-embed-large (resumable)
python scripts/analyze.py         # Cluster + report → output/
```

### Prerequisites

- Ollama running locally with models: `qwen3:30b`, `mxbai-embed-large`
- Python 3.12+ (3.13 recommended; 3.14 does not work with numba/llvmlite)
- `sqlite3` CLI available (used by import script)
- ~2GB disk for ISFDB dump + SQLite database

## Architecture

### Scripts

| Script | Input | Output | Notes |
|--------|-------|--------|-------|
| `import_isfdb.py` | Google Drive ISFDB dump | `data/isfdb.db` | Downloads zip, converts MySQL→SQLite via mysql2sqlite awk script |
| `select_sample.py` | `data/isfdb.db` | `data/poc_sample.db` | 1000 random novels with tags, prolific authors, pub dates |
| `ollama_tag.py` | `data/poc_sample.db` | `llm_tags` table in same db | Structured output via Pydantic `BookTags` schema, resumable |
| `embed_books.py` | `data/poc_sample.db` + `llm_tags` | `embeddings` table in same db | mxbai-embed-large, 1024-dim float32, resumable |
| `analyze.py` | `data/poc_sample.db` (all tables) | `output/clusters.png`, `output/report.txt` | UMAP + sklearn HDBSCAN, cosine similarity, author centroids |

### Key Design Decisions

- **No standalone `hdbscan` package** — it's stuck at 0.8.41 which pulls numba 0.53 (Python <3.10 only). Using `sklearn.cluster.HDBSCAN` instead (scikit-learn ≥1.3).
- **Ollama tagging uses `/no_think` suffix** in the prompt to disable qwen3's thinking mode (faster, no wasted tokens).
- **Resumable**: `ollama_tag.py` and `embed_books.py` skip already-processed books, so they can be interrupted and restarted.
- **ISFDB download link** is a known 2022-12-24 Google Drive snapshot. If it stops working, get the latest from https://isfdb.org/wiki/index.php/ISFDB_Downloads.

### BookTags Pydantic Schema

The LLM generates structured tags per book:
- `themes`: 3-7 tags (e.g. "colonialism", "identity")
- `mood`: 2-4 (e.g. "dark", "hopeful")
- `setting_type`, `time_period`, `protagonist_type`: free text
- `pacing`: "slow" | "moderate" | "fast"
- `literary_style`, `similar_authors`, `one_line_summary`, `content_warnings`

### Database Schema (`poc_sample.db`)

```sql
-- Denormalized book records from ISFDB
books (id, isfdb_title_id, title, author, author_id, year, series, existing_tags JSON, synopsis, awards JSON)

-- LLM-generated structured tags
llm_tags (book_id PK, tags_json, model, created_at)

-- Embedding vectors
embeddings (book_id PK, embedding BLOB float32×1024, embed_text)
```

## File Structure

```
pyproject.toml          # Dependencies (ollama, pydantic, numpy, sklearn, umap, matplotlib, gdown)
.python-version         # 3.13
scripts/
  import_isfdb.py
  select_sample.py
  ollama_tag.py
  embed_books.py
  analyze.py
data/                   # .gitignored — generated databases
output/                 # .gitignored — clusters.png, report.txt
```
