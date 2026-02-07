#!/usr/bin/env python3
"""Download and convert the ISFDB MySQL dump to SQLite."""

import glob
import os
import subprocess
import sys
import zipfile

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ISFDB_DB = os.path.join(DATA_DIR, "isfdb.db")
MYSQL2SQLITE_URL = (
    "https://raw.githubusercontent.com/dumblob/mysql2sqlite/master/mysql2sqlite"
)

# Known Google Drive link for ISFDB backup (2022-12-24).
# If this stops working, get the latest link from:
# https://isfdb.org/wiki/index.php/ISFDB_Downloads
ISFDB_GDRIVE_URL = "https://drive.google.com/file/d/1vtZkNVe0jfHo_4wouA4LZMIPlePAaFl2/view?usp=share_link"

EXPECTED_TABLES = [
    "titles",
    "authors",
    "canonical_author",
    "tags",
    "tag_mapping",
    "pubs",
    "awards",
    "title_awards",
    "notes",
    "series",
]


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def download_isfdb_backup():
    """Download the ISFDB MySQL backup zip from Google Drive using gdown."""
    zip_files = glob.glob(os.path.join(DATA_DIR, "backup-MySQL-55-*.zip"))
    if zip_files:
        print(f"Backup zip already exists: {zip_files[0]}")
        return zip_files[0]

    print("Downloading ISFDB backup from Google Drive...")
    import gdown

    output = gdown.download(
        url=ISFDB_GDRIVE_URL, output=os.path.join(DATA_DIR, "isfdb_backup.zip"), fuzzy=True
    )
    if output is None:
        sys.exit("ERROR: gdown failed to download the ISFDB backup.")
    print(f"Downloaded: {output}")
    return output


def extract_backup(zip_path: str) -> str:
    """Extract the zip and return the path to the SQL dump file."""
    # Check if already extracted
    dump_files = glob.glob(
        os.path.join(DATA_DIR, "cygdrive", "c", "ISFDB", "Backups", "backup-MySQL-55-*")
    )
    if dump_files:
        print(f"Dump already extracted: {dump_files[0]}")
        return dump_files[0]

    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    dump_files = glob.glob(
        os.path.join(DATA_DIR, "cygdrive", "c", "ISFDB", "Backups", "backup-MySQL-55-*")
    )
    if not dump_files:
        sys.exit("ERROR: Could not find SQL dump after extraction.")
    print(f"Extracted: {dump_files[0]}")
    return dump_files[0]


def download_mysql2sqlite() -> str:
    """Download the mysql2sqlite awk script."""
    script_path = os.path.join(DATA_DIR, "mysql2sqlite")
    if os.path.exists(script_path):
        print(f"mysql2sqlite already exists: {script_path}")
        return script_path

    print("Downloading mysql2sqlite...")
    import urllib.request

    urllib.request.urlretrieve(MYSQL2SQLITE_URL, script_path)
    os.chmod(script_path, 0o755)
    print(f"Downloaded: {script_path}")
    return script_path


def convert_to_sqlite(dump_path: str, mysql2sqlite_path: str):
    """Convert the MySQL dump to SQLite using mysql2sqlite pipe."""
    if os.path.exists(ISFDB_DB):
        print(f"SQLite database already exists: {ISFDB_DB}")
        return

    print(f"Converting MySQL dump to SQLite (this may take a while)...")
    print(f"  Dump: {dump_path}")
    print(f"  Output: {ISFDB_DB}")

    # mysql2sqlite dump.sql | sqlite3 output.db
    mysql2sqlite_proc = subprocess.Popen(
        [mysql2sqlite_path, dump_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    sqlite3_proc = subprocess.Popen(
        ["sqlite3", ISFDB_DB],
        stdin=mysql2sqlite_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    mysql2sqlite_proc.stdout.close()

    stdout, stderr = sqlite3_proc.communicate()
    rc = sqlite3_proc.returncode

    # mysql2sqlite may have stderr output too
    _, m2s_stderr = mysql2sqlite_proc.communicate()
    if m2s_stderr:
        print(f"mysql2sqlite stderr: {m2s_stderr.decode(errors='replace')[:500]}")
    if stderr:
        print(f"sqlite3 stderr: {stderr.decode(errors='replace')[:500]}")

    if rc != 0:
        sys.exit(f"ERROR: sqlite3 exited with code {rc}")

    print("Conversion complete!")


def print_summary():
    """Print row counts and sample records for key tables."""
    import sqlite3

    print("\n=== ISFDB SQLite Summary ===\n")

    conn = sqlite3.connect(ISFDB_DB)
    cur = conn.cursor()

    # List all tables
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    all_tables = [row[0] for row in cur.fetchall()]
    print(f"Total tables: {len(all_tables)}")
    print(f"Tables: {', '.join(all_tables[:30])}{'...' if len(all_tables) > 30 else ''}\n")

    # Row counts for key tables
    for table in EXPECTED_TABLES:
        if table in all_tables:
            cur.execute(f"SELECT COUNT(*) FROM [{table}]")
            count = cur.fetchone()[0]
            print(f"  {table}: {count:,} rows")
        else:
            print(f"  {table}: *** NOT FOUND ***")

    # Sample records
    print("\n--- Sample titles ---")
    cur.execute(
        "SELECT title_id, title_title, title_ttype, title_copyright FROM titles LIMIT 5"
    )
    for row in cur.fetchall():
        print(f"  {row}")

    print("\n--- Sample authors ---")
    cur.execute("SELECT author_id, author_canonical FROM authors LIMIT 5")
    for row in cur.fetchall():
        print(f"  {row}")

    conn.close()


def main():
    ensure_data_dir()
    zip_path = download_isfdb_backup()
    dump_path = extract_backup(zip_path)
    mysql2sqlite_path = download_mysql2sqlite()
    convert_to_sqlite(dump_path, mysql2sqlite_path)
    print_summary()
    print("\nDone! ISFDB imported to", ISFDB_DB)


if __name__ == "__main__":
    main()
