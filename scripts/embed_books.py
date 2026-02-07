#!/usr/bin/env python3
"""Generate embeddings for tagged books using mxbai-embed-large."""

import json
import os
import sqlite3
import sys
import time

import numpy as np
import ollama

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SAMPLE_DB = os.path.join(DATA_DIR, "poc_sample.db")
EMBED_MODEL = "mxbai-embed-large"
BATCH_SIZE = 50


def ensure_embeddings_table(conn: sqlite3.Connection):
    """Create the embeddings table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            book_id INTEGER PRIMARY KEY,
            embedding BLOB,
            embed_text TEXT,
            FOREIGN KEY (book_id) REFERENCES books(id)
        )
    """)
    conn.commit()


def compose_embed_text(book: dict, tags_json: str) -> str:
    """Compose a rich text string for embedding from book metadata and LLM tags."""
    tags = json.loads(tags_json)

    parts = [
        f"Title: {book['title']}",
        f"Author: {book['author']}",
    ]

    if book.get("year"):
        parts.append(f"Year: {book['year']}")

    if book.get("series"):
        parts.append(f"Series: {book['series']}")

    parts.append(f"Themes: {', '.join(tags.get('themes', []))}")
    parts.append(f"Mood: {', '.join(tags.get('mood', []))}")
    parts.append(f"Setting: {tags.get('setting_type', '')}")
    parts.append(f"Time period: {tags.get('time_period', '')}")
    parts.append(f"Protagonist: {tags.get('protagonist_type', '')}")
    parts.append(f"Pacing: {tags.get('pacing', '')}")
    parts.append(f"Style: {tags.get('literary_style', '')}")
    parts.append(f"Similar to: {', '.join(tags.get('similar_authors', []))}")
    parts.append(f"Summary: {tags.get('one_line_summary', '')}")

    return "\n".join(parts)


def get_books_to_embed(conn: sqlite3.Connection) -> list[dict]:
    """Get books with LLM tags that don't yet have embeddings."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT b.*, lt.tags_json
        FROM books b
        JOIN llm_tags lt ON b.id = lt.book_id
        LEFT JOIN embeddings e ON b.id = e.book_id
        WHERE e.book_id IS NULL
        ORDER BY b.id
    """).fetchall()
    return [dict(row) for row in rows]


def embed_batch(texts: list[str]) -> list[np.ndarray]:
    """Generate embeddings for a batch of texts."""
    results = []
    for text in texts:
        response = ollama.embed(model=EMBED_MODEL, input=text)
        embedding = np.array(response["embeddings"][0], dtype=np.float32)
        results.append(embedding)
    return results


def main():
    if not os.path.exists(SAMPLE_DB):
        sys.exit(f"ERROR: {SAMPLE_DB} not found. Run select_sample.py first.")

    conn = sqlite3.connect(SAMPLE_DB)
    ensure_embeddings_table(conn)

    books = get_books_to_embed(conn)
    total_tagged = conn.execute("SELECT COUNT(*) FROM llm_tags").fetchone()[0]
    total_embedded = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]

    print(f"Books to embed: {len(books)} (already embedded: {total_embedded}/{total_tagged})")
    if not books:
        print("All tagged books already have embeddings!")
        return

    start_time = time.time()

    for batch_start in range(0, len(books), BATCH_SIZE):
        batch = books[batch_start : batch_start + BATCH_SIZE]
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(books) + BATCH_SIZE - 1) // BATCH_SIZE

        elapsed = time.time() - start_time
        if batch_start > 0:
            rate = batch_start / elapsed
            eta = (len(books) - batch_start) / rate
            eta_str = f", ETA {eta / 60:.0f}m"
        else:
            eta_str = ""

        print(
            f"Batch {batch_num}/{total_batches} "
            f"(books {batch_start + 1}-{batch_start + len(batch)}"
            f"{eta_str})...",
            flush=True,
        )

        texts = []
        for book in batch:
            text = compose_embed_text(book, book["tags_json"])
            texts.append(text)

        embeddings = embed_batch(texts)

        for book, text, embedding in zip(batch, texts, embeddings):
            conn.execute(
                "INSERT INTO embeddings (book_id, embedding, embed_text) VALUES (?, ?, ?)",
                (book["id"], embedding.tobytes(), text),
            )
        conn.commit()

    elapsed = time.time() - start_time
    total_now = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    print(f"\nDone! {total_now} books now have embeddings. Time: {elapsed / 60:.1f} minutes.")

    conn.close()


if __name__ == "__main__":
    main()
