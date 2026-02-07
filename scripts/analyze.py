#!/usr/bin/env python3
"""Clustering, similarity analysis, and report generation."""

import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import umap

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
SAMPLE_DB = os.path.join(DATA_DIR, "poc_sample.db")
CLUSTERS_PNG = os.path.join(OUTPUT_DIR, "clusters.png")
REPORT_TXT = os.path.join(OUTPUT_DIR, "report.txt")


def load_data() -> tuple[list[dict], np.ndarray]:
    """Load books with tags and embeddings from the sample database."""
    conn = sqlite3.connect(SAMPLE_DB)
    conn.row_factory = sqlite3.Row

    rows = conn.execute("""
        SELECT b.*, lt.tags_json, e.embedding
        FROM books b
        JOIN llm_tags lt ON b.id = lt.book_id
        JOIN embeddings e ON b.id = e.book_id
        ORDER BY b.id
    """).fetchall()

    books = []
    embeddings = []

    for row in rows:
        book = dict(row)
        book["tags"] = json.loads(book["tags_json"])
        books.append(book)
        emb = np.frombuffer(row["embedding"], dtype=np.float32)
        embeddings.append(emb)

    conn.close()
    embeddings = np.stack(embeddings)
    print(f"Loaded {len(books)} books with embeddings (dim={embeddings.shape[1]})")
    return books, embeddings


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity."""
    print("Computing cosine similarity matrix...")
    return cosine_similarity(embeddings)


def compute_author_centroids(
    books: list[dict], embeddings: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute average embedding per author."""
    author_embeddings = defaultdict(list)
    for book, emb in zip(books, embeddings):
        author_embeddings[book["author"]].append(emb)

    centroids = {}
    for author, embs in author_embeddings.items():
        if len(embs) >= 2:  # Only compute centroids for authors with 2+ books
            centroids[author] = np.mean(embs, axis=0)

    print(f"Computed centroids for {len(centroids)} authors (with 2+ books)")
    return centroids


def run_clustering(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run UMAP dimensionality reduction and HDBSCAN clustering."""
    print("Running UMAP dimensionality reduction...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    coords_2d = reducer.fit_transform(embeddings)

    print("Running HDBSCAN clustering...")
    clusterer = HDBSCAN(min_cluster_size=10, min_samples=5)
    labels = clusterer.fit_predict(coords_2d)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    print(f"Found {n_clusters} clusters, {n_noise} noise points")

    return coords_2d, labels


def label_clusters(books: list[dict], labels: np.ndarray) -> dict[int, dict]:
    """For each cluster, find the most common themes and representative books."""
    cluster_info = {}

    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:
            continue

        mask = labels == cluster_id
        cluster_books = [b for b, m in zip(books, mask) if m]

        # Count themes
        theme_counts = Counter()
        mood_counts = Counter()
        style_counts = Counter()
        for book in cluster_books:
            for theme in book["tags"].get("themes", []):
                theme_counts[theme] += 1
            for mood in book["tags"].get("mood", []):
                mood_counts[mood] += 1
            style_counts[book["tags"].get("literary_style", "unknown")] += 1

        # Representative titles (pick 5)
        representatives = [b["title"] for b in cluster_books[:5]]

        cluster_info[cluster_id] = {
            "size": len(cluster_books),
            "top_themes": theme_counts.most_common(5),
            "top_moods": mood_counts.most_common(3),
            "top_style": style_counts.most_common(1)[0] if style_counts else ("unknown", 0),
            "representatives": representatives,
        }

    return cluster_info


def plot_clusters(coords_2d: np.ndarray, labels: np.ndarray, books: list[dict]):
    """Create a 2D UMAP visualization colored by cluster."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    # Color noise points grey
    unique_labels = sorted(set(labels))
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_labels), 1)))

    for i, cluster_id in enumerate(unique_labels):
        mask = labels == cluster_id
        if cluster_id == -1:
            ax.scatter(
                coords_2d[mask, 0], coords_2d[mask, 1],
                c="lightgrey", s=5, alpha=0.3, label="noise",
            )
        else:
            ax.scatter(
                coords_2d[mask, 0], coords_2d[mask, 1],
                c=[colors[i]], s=15, alpha=0.6, label=f"Cluster {cluster_id}",
            )

    ax.set_title("ISFDB Novels — UMAP + HDBSCAN Clusters", fontsize=14)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    # Only show legend if reasonable number of clusters
    if len(unique_labels) <= 25:
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(CLUSTERS_PNG, dpi=150, bbox_inches="tight")
    print(f"Saved cluster visualization to {CLUSTERS_PNG}")


def find_similar_books(
    target_idx: int, sim_matrix: np.ndarray, books: list[dict], n: int = 5
) -> list[tuple[dict, float]]:
    """Find the n most similar books to the target."""
    sims = sim_matrix[target_idx]
    # Exclude self
    sims[target_idx] = -1
    top_indices = np.argsort(sims)[-n:][::-1]
    return [(books[i], sims[i]) for i in top_indices]


def find_similar_authors(
    target_author: str,
    centroids: dict[str, np.ndarray],
    n: int = 5,
) -> list[tuple[str, float]]:
    """Find authors whose centroid is closest to the target author."""
    if target_author not in centroids:
        return []

    target = centroids[target_author].reshape(1, -1)
    results = []
    for author, centroid in centroids.items():
        if author == target_author:
            continue
        sim = cosine_similarity(target, centroid.reshape(1, -1))[0, 0]
        results.append((author, sim))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:n]


def find_dissimilar_authors(
    target_author: str,
    centroids: dict[str, np.ndarray],
    n: int = 5,
) -> list[tuple[str, float]]:
    """Find authors whose centroid is most distant from the target author."""
    if target_author not in centroids:
        return []

    target = centroids[target_author].reshape(1, -1)
    results = []
    for author, centroid in centroids.items():
        if author == target_author:
            continue
        sim = cosine_similarity(target, centroid.reshape(1, -1))[0, 0]
        results.append((author, sim))

    results.sort(key=lambda x: x[1])
    return results[:n]


def generate_report(
    books: list[dict],
    sim_matrix: np.ndarray,
    centroids: dict[str, np.ndarray],
    cluster_info: dict[int, dict],
    labels: np.ndarray,
):
    """Generate a text report with recommendations and cluster summaries."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    lines = []

    lines.append("=" * 70)
    lines.append("ISFDB POC — Semantic Tagging Validation Report")
    lines.append("=" * 70)
    lines.append("")

    # Cluster summaries
    lines.append("CLUSTER SUMMARIES")
    lines.append("-" * 40)
    for cid, info in sorted(cluster_info.items()):
        themes = ", ".join(f"{t[0]} ({t[1]})" for t in info["top_themes"])
        moods = ", ".join(f"{m[0]} ({m[1]})" for m in info["top_moods"])
        style = info["top_style"][0]
        reps = ", ".join(info["representatives"][:3])
        lines.append(f"\nCluster {cid} ({info['size']} books)")
        lines.append(f"  Style: {style}")
        lines.append(f"  Themes: {themes}")
        lines.append(f"  Moods: {moods}")
        lines.append(f"  Examples: {reps}")
    lines.append("")

    # Pick well-known books/authors for recommendations
    # Find them by searching titles and authors
    well_known_titles = [
        "Dune",
        "Neuromancer",
        "The Left Hand of Darkness",
        "Foundation",
        "Ender's Game",
        "The Hitchhiker's Guide to the Galaxy",
        "Brave New World",
        "Fahrenheit 451",
        "Snow Crash",
        "The Handmaid's Tale",
    ]

    well_known_authors = [
        "Robert A. Heinlein",
        "Isaac Asimov",
        "Ursula K. Le Guin",
        "Philip K. Dick",
        "Arthur C. Clarke",
    ]

    # Book recommendations
    lines.append("\nBOOK RECOMMENDATIONS (\"If you liked X...\")")
    lines.append("-" * 40)

    title_index = {b["title"]: i for i, b in enumerate(books)}
    for target_title in well_known_titles:
        if target_title not in title_index:
            # Try partial match
            matches = [t for t in title_index if target_title.lower() in t.lower()]
            if matches:
                target_title = matches[0]
            else:
                continue

        idx = title_index[target_title]
        book = books[idx]
        similar = find_similar_books(idx, sim_matrix.copy(), books, n=5)

        lines.append(f"\nIf you liked: {book['title']} by {book['author']} ({book['year']})")
        lines.append(f"  Tags: {', '.join(book['tags'].get('themes', []))}")
        lines.append(f"  Summary: {book['tags'].get('one_line_summary', 'N/A')}")
        lines.append("  You might also like:")
        for rec_book, score in similar:
            lines.append(
                f"    - {rec_book['title']} by {rec_book['author']} "
                f"({rec_book['year']}) [sim={score:.3f}]"
            )

    # Author similarity / anti-recommendations
    lines.append("\n\nAUTHOR SIMILARITY & ANTI-RECOMMENDATIONS")
    lines.append("-" * 40)

    for author in well_known_authors:
        similar = find_similar_authors(author, centroids, n=5)
        dissimilar = find_dissimilar_authors(author, centroids, n=5)

        if not similar:
            continue

        lines.append(f"\nAuthor: {author}")
        lines.append("  Similar authors (you might also like):")
        for a, score in similar:
            lines.append(f"    + {a} [sim={score:.3f}]")
        lines.append("  Dissimilar authors (if you dislike this author, try):")
        for a, score in dissimilar:
            lines.append(f"    - {a} [sim={score:.3f}]")

    # Sample LLM tag quality check
    lines.append("\n\nSAMPLE TAG QUALITY CHECK")
    lines.append("-" * 40)
    for target_title in well_known_titles[:5]:
        if target_title not in title_index:
            matches = [t for t in title_index if target_title.lower() in t.lower()]
            if matches:
                target_title = matches[0]
            else:
                continue

        idx = title_index[target_title]
        book = books[idx]
        tags = book["tags"]

        lines.append(f"\n{book['title']} by {book['author']} ({book['year']})")
        lines.append(f"  Themes: {tags.get('themes', [])}")
        lines.append(f"  Mood: {tags.get('mood', [])}")
        lines.append(f"  Setting: {tags.get('setting_type', '')}")
        lines.append(f"  Time period: {tags.get('time_period', '')}")
        lines.append(f"  Protagonist: {tags.get('protagonist_type', '')}")
        lines.append(f"  Pacing: {tags.get('pacing', '')}")
        lines.append(f"  Style: {tags.get('literary_style', '')}")
        lines.append(f"  Similar authors: {tags.get('similar_authors', [])}")
        lines.append(f"  Summary: {tags.get('one_line_summary', '')}")
        lines.append(f"  Content warnings: {tags.get('content_warnings', [])}")

    lines.append("\n" + "=" * 70)
    lines.append("END OF REPORT")
    lines.append("=" * 70)

    report = "\n".join(lines)
    with open(REPORT_TXT, "w") as f:
        f.write(report)
    print(f"Saved report to {REPORT_TXT}")
    return report


def main():
    if not os.path.exists(SAMPLE_DB):
        sys.exit(f"ERROR: {SAMPLE_DB} not found. Run the pipeline first.")

    books, embeddings = load_data()

    sim_matrix = compute_similarity_matrix(embeddings)
    centroids = compute_author_centroids(books, embeddings)
    coords_2d, labels = run_clustering(embeddings)
    cluster_info = label_clusters(books, labels)
    plot_clusters(coords_2d, labels, books)
    report = generate_report(books, sim_matrix, centroids, cluster_info, labels)

    # Print report to stdout too
    print("\n" + report)


if __name__ == "__main__":
    main()
