#!/usr/bin/env python3
"""Select 1000 random novels with good metadata from ISFDB and store in poc_sample.db."""

import json
import os
import sqlite3
import sys

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ISFDB_DB = os.path.join(DATA_DIR, "isfdb.db")
SAMPLE_DB = os.path.join(DATA_DIR, "poc_sample.db")
SAMPLE_SIZE = 1000


def create_sample_db(conn: sqlite3.Connection):
    """Create the books table in the sample database."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY,
            isfdb_title_id INTEGER,
            title TEXT,
            author TEXT,
            author_id INTEGER,
            year INTEGER,
            series TEXT,
            existing_tags TEXT,
            synopsis TEXT,
            awards TEXT
        )
    """)
    conn.commit()


def select_novels():
    """Query ISFDB for novels with good metadata and select a random sample."""
    if not os.path.exists(ISFDB_DB):
        sys.exit(f"ERROR: {ISFDB_DB} not found. Run import_isfdb.py first.")

    isfdb = sqlite3.connect(ISFDB_DB)
    isfdb.row_factory = sqlite3.Row

    # Find novels that have:
    # - At least one tag
    # - An author with multiple novels (for author centroid quality)
    # - A publication date
    print("Querying ISFDB for novels with good metadata...")

    query = """
        SELECT
            t.title_id,
            t.title_title,
            a.author_canonical,
            a.author_id,
            t.title_copyright,
            s.series_title,
            t.title_synopsis
        FROM titles t
        JOIN canonical_author ca ON t.title_id = ca.title_id
        JOIN authors a ON ca.author_id = a.author_id
        LEFT JOIN series s ON t.series_id = s.series_id
        WHERE t.title_ttype = 'NOVEL'
          AND t.title_copyright IS NOT NULL
          AND t.title_copyright != ''
          AND t.title_copyright != '0000-00-00'
          AND EXISTS (
              SELECT 1 FROM tag_mapping tm WHERE tm.title_id = t.title_id
          )
          AND (
              SELECT COUNT(*) FROM titles t2
              JOIN canonical_author ca2 ON t2.title_id = ca2.title_id
              WHERE ca2.author_id = a.author_id AND t2.title_ttype = 'NOVEL'
          ) >= 3
        ORDER BY RANDOM()
        LIMIT :limit
    """

    rows = isfdb.execute(query, {"limit": SAMPLE_SIZE}).fetchall()
    print(f"Selected {len(rows)} novels from pool.")

    if len(rows) < SAMPLE_SIZE:
        print(f"WARNING: Only found {len(rows)} novels matching criteria (wanted {SAMPLE_SIZE}).")

    # Gather tags, awards, and synopsis for each selected novel
    books = []
    for row in rows:
        title_id = row["title_id"]

        # Tags
        tags = isfdb.execute("""
            SELECT tg.tag_name FROM tags tg
            JOIN tag_mapping tm ON tg.tag_id = tm.tag_id
            WHERE tm.title_id = ?
        """, (title_id,)).fetchall()
        tag_list = [t["tag_name"] for t in tags]

        # Awards
        awards = isfdb.execute("""
            SELECT aw.award_type_name FROM title_awards ta
            JOIN awards aw ON ta.award_id = aw.award_id
            WHERE ta.title_id = ?
        """, (title_id,)).fetchall()
        award_list = [a["award_type_name"] for a in awards]

        # Synopsis from notes table
        synopsis = None
        if row["title_synopsis"]:
            note = isfdb.execute(
                "SELECT note_note FROM notes WHERE note_id = ?",
                (row["title_synopsis"],),
            ).fetchone()
            if note:
                synopsis = note["note_note"]

        # Parse year from copyright date (format: YYYY-MM-DD or just YYYY)
        year = None
        copyright_str = row["title_copyright"] or ""
        if copyright_str:
            try:
                year = int(copyright_str[:4])
                if year == 0:
                    year = None
            except (ValueError, IndexError):
                pass

        books.append({
            "isfdb_title_id": title_id,
            "title": row["title_title"],
            "author": row["author_canonical"],
            "author_id": row["author_id"],
            "year": year,
            "series": row["series_title"],
            "existing_tags": json.dumps(tag_list),
            "synopsis": synopsis,
            "awards": json.dumps(award_list),
        })

    isfdb.close()
    return books


def store_sample(books: list[dict]):
    """Store selected books in the sample database."""
    if os.path.exists(SAMPLE_DB):
        os.remove(SAMPLE_DB)
        print(f"Removed existing {SAMPLE_DB}")

    conn = sqlite3.connect(SAMPLE_DB)
    create_sample_db(conn)

    conn.executemany("""
        INSERT INTO books (isfdb_title_id, title, author, author_id, year, series,
                          existing_tags, synopsis, awards)
        VALUES (:isfdb_title_id, :title, :author, :author_id, :year, :series,
                :existing_tags, :synopsis, :awards)
    """, books)
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    print(f"\nStored {count} books in {SAMPLE_DB}")

    # Print some stats
    with_synopsis = conn.execute(
        "SELECT COUNT(*) FROM books WHERE synopsis IS NOT NULL"
    ).fetchone()[0]
    with_tags = conn.execute(
        "SELECT COUNT(*) FROM books WHERE existing_tags != '[]'"
    ).fetchone()[0]
    unique_authors = conn.execute(
        "SELECT COUNT(DISTINCT author_id) FROM books"
    ).fetchone()[0]

    print(f"  With synopsis: {with_synopsis}")
    print(f"  With tags: {with_tags}")
    print(f"  Unique authors: {unique_authors}")

    # Sample records
    print("\n--- Sample books ---")
    for row in conn.execute("SELECT id, title, author, year FROM books LIMIT 10"):
        print(f"  [{row[0]}] {row[1]} by {row[2]} ({row[3]})")

    conn.close()


def main():
    books = select_novels()
    store_sample(books)
    print("\nDone!")


if __name__ == "__main__":
    main()
