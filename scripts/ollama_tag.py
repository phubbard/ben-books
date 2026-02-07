#!/usr/bin/env python3
"""Run Ollama tagging on the 1000-book sample using qwen3:30b."""

import json
import os
import sqlite3
import sys
import time
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SAMPLE_DB = os.path.join(DATA_DIR, "poc_sample.db")
MODEL = "qwen3:30b"


class BookTags(BaseModel):
    themes: list[str]
    mood: list[str]
    setting_type: str
    time_period: str
    protagonist_type: str
    pacing: Literal["slow", "moderate", "fast"]
    literary_style: str
    similar_authors: list[str]
    one_line_summary: str
    content_warnings: list[str]


SYSTEM_PROMPT = """You are a literary analyst specializing in science fiction and fantasy.
Given information about a book, produce structured thematic tags.
Be specific and descriptive. Use lowercase for all tags.
If you don't have enough information, make reasonable inferences based on the author's
known style and the era the book was written in."""

USER_PROMPT_TEMPLATE = """Analyze this book and produce structured tags.

Title: {title}
Author: {author}
Year: {year}
{series_line}
{tags_line}
{synopsis_line}

Produce the structured tags as specified. /no_think"""


def ensure_llm_tags_table(conn: sqlite3.Connection):
    """Create the llm_tags table if it doesn't exist."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS llm_tags (
            book_id INTEGER PRIMARY KEY,
            tags_json TEXT,
            model TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (book_id) REFERENCES books(id)
        )
    """)
    conn.commit()


def get_books_to_process(conn: sqlite3.Connection) -> list[dict]:
    """Get books that haven't been tagged yet (supports resumption)."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT b.* FROM books b
        LEFT JOIN llm_tags lt ON b.id = lt.book_id
        WHERE lt.book_id IS NULL
        ORDER BY b.id
    """).fetchall()
    return [dict(row) for row in rows]


def build_prompt(book: dict) -> str:
    """Build the user prompt for a book."""
    series_line = f"Series: {book['series']}" if book["series"] else ""
    tags = json.loads(book["existing_tags"]) if book["existing_tags"] else []
    tags_line = f"ISFDB Tags: {', '.join(tags)}" if tags else ""

    synopsis = book.get("synopsis") or ""
    if synopsis:
        # Truncate very long synopses
        if len(synopsis) > 1000:
            synopsis = synopsis[:1000] + "..."
        synopsis_line = f"Synopsis: {synopsis}"
    else:
        synopsis_line = ""

    return USER_PROMPT_TEMPLATE.format(
        title=book["title"],
        author=book["author"],
        year=book["year"] or "unknown",
        series_line=series_line,
        tags_line=tags_line,
        synopsis_line=synopsis_line,
    )


def tag_book(book: dict) -> BookTags | None:
    """Call Ollama to generate tags for a single book."""
    prompt = build_prompt(book)

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            format=BookTags.model_json_schema(),
            options={"temperature": 0},
        )
        content = response["message"]["content"]
        tags = BookTags.model_validate_json(content)
        return tags
    except ValidationError as e:
        print(f"  Validation error for '{book['title']}': {e}")
        return None
    except Exception as e:
        print(f"  Ollama error for '{book['title']}': {e}")
        return None


def main():
    if not os.path.exists(SAMPLE_DB):
        sys.exit(f"ERROR: {SAMPLE_DB} not found. Run select_sample.py first.")

    conn = sqlite3.connect(SAMPLE_DB)
    ensure_llm_tags_table(conn)

    books = get_books_to_process(conn)
    total = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    already_done = total - len(books)

    print(f"Books to process: {len(books)} (already done: {already_done}/{total})")
    if not books:
        print("All books already tagged!")
        return

    failures = 0
    start_time = time.time()

    for i, book in enumerate(books, 1):
        elapsed = time.time() - start_time
        rate = i / elapsed if elapsed > 0 else 0
        eta = (len(books) - i) / rate if rate > 0 else 0

        print(
            f"[{already_done + i}/{total}] "
            f"({rate:.1f}/min, ETA {eta / 60:.0f}m) "
            f"{book['title'][:60]}...",
            end=" ",
            flush=True,
        )

        tags = tag_book(book)
        if tags:
            conn.execute(
                "INSERT INTO llm_tags (book_id, tags_json, model) VALUES (?, ?, ?)",
                (book["id"], tags.model_dump_json(), MODEL),
            )
            conn.commit()
            print("OK")
        else:
            failures += 1
            print("FAILED")

    elapsed = time.time() - start_time
    print(f"\nDone! Processed {len(books)} books in {elapsed / 60:.1f} minutes.")
    print(f"Failures: {failures}")

    conn.close()


if __name__ == "__main__":
    main()
