"""Hybrid search: BM25 keyword + ChromaDB vector semantic search."""

import json
from pathlib import Path
from typing import Optional

from .indexer import (
    _get_embed_model,
    _get_chroma_collection,
    _tokenize,
    load_bm25_index,
    _bm25_index,
    _bm25_ids,
)
from .database import get_conn


def search(
    query: str,
    top_k: int = 10,
    mode: str = "hybrid",  # "hybrid" | "vector" | "keyword"
    vector_weight: float = 0.6,
    keyword_weight: float = 0.4,
) -> list[dict]:
    """
    Search articles using hybrid BM25 + vector search.

    Args:
        query: Search query string
        top_k: Number of results to return
        mode: Search mode - "hybrid", "vector", or "keyword"
        vector_weight: Weight for vector similarity score (hybrid mode)
        keyword_weight: Weight for BM25 keyword score (hybrid mode)

    Returns:
        List of article dicts with search scores
    """
    conn = get_conn()

    if mode == "keyword":
        results = _keyword_search(query, top_k, conn)
    elif mode == "vector":
        results = _vector_search(query, top_k, conn)
    else:  # hybrid
        results = _hybrid_search(query, top_k, vector_weight, keyword_weight, conn)

    conn.close()
    return results


def _keyword_search(query: str, top_k: int, conn) -> list[dict]:
    """Pure BM25 keyword search."""
    load_bm25_index()

    if _bm25_index is None or not _bm25_ids:
        return []

    query_tokens = _tokenize(query)
    scores = _bm25_index.get_scores(query_tokens)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            break
        article_id = _bm25_ids[idx]
        article = _get_article_with_score(conn, article_id, float(scores[idx]), "keyword")
        if article:
            results.append(article)

    return results


def _vector_search(query: str, top_k: int, conn) -> list[dict]:
    """Pure vector semantic search."""
    model = _get_embed_model()
    collection = _get_chroma_collection()

    # Embed query
    query_embedding = model.encode([query], normalize_embeddings=True)

    # Search ChromaDB
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        include=["distances", "metadatas", "documents"],
    )

    search_results = []
    if results["ids"] and results["ids"][0]:
        for i, article_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            # Convert cosine distance to similarity score (0-1)
            score = max(0, 1 - distance)
            article = _get_article_with_score(conn, article_id, score, "vector")
            if article:
                # Add matched content preview
                if results["documents"] and results["documents"][0]:
                    article["match_preview"] = results["documents"][0][i][:200]
                search_results.append(article)

    return search_results


def _hybrid_search(
    query: str,
    top_k: int,
    vector_weight: float,
    keyword_weight: float,
    conn,
) -> list[dict]:
    """Hybrid search: combine BM25 and vector scores."""
    load_bm25_index()

    # Get results from both methods (fetch more to ensure good coverage)
    fetch_k = top_k * 3

    keyword_results = _keyword_search(query, fetch_k, conn)
    vector_results = _vector_search(query, fetch_k, conn)

    # Normalize scores
    kw_scores = {r["article_id"]: r["score"] for r in keyword_results}
    vec_scores = {r["article_id"]: r["score"] for r in vector_results}

    # Normalize to 0-1 range
    kw_max = max(kw_scores.values()) if kw_scores else 1
    vec_max = max(vec_scores.values()) if vec_scores else 1

    # Merge scores
    all_ids = set(kw_scores.keys()) | set(vec_scores.keys())
    merged = []
    for aid in all_ids:
        kw_norm = (kw_scores.get(aid, 0) / kw_max) if kw_max > 0 else 0
        vec_norm = (vec_scores.get(aid, 0) / vec_max) if vec_max > 0 else 0
        combined_score = keyword_weight * kw_norm + vector_weight * vec_norm
        merged.append((aid, combined_score))

    # Sort by combined score
    merged.sort(key=lambda x: x[1], reverse=True)

    results = []
    for aid, score in merged[:top_k]:
        article = _get_article_with_score(conn, aid, score, "hybrid")
        if article:
            # Add match preview from vector results
            for vr in vector_results:
                if vr["article_id"] == aid and "match_preview" in vr:
                    article["match_preview"] = vr["match_preview"]
                    break
            results.append(article)

    return results


def _get_article_with_score(
    conn, article_id: str, score: float, mode: str
) -> Optional[dict]:
    """Get article from DB and attach search score."""
    row = conn.execute(
        "SELECT * FROM articles WHERE article_id=?", (article_id,)
    ).fetchone()

    if not row:
        return None

    article = dict(row)
    article["score"] = round(score, 4)
    article["search_mode"] = mode

    # Parse tags
    if article.get("tags"):
        try:
            article["tags"] = json.loads(article["tags"])
        except json.JSONDecodeError:
            article["tags"] = []

    return article


def read_article_content(article_id: str) -> Optional[str]:
    """Read the full markdown content of an article."""
    md_path = Path(__file__).parent.parent / "articles" / f"{article_id}.md"
    if md_path.exists():
        content = md_path.read_text(encoding="utf-8")
        # Strip frontmatter
        if content.startswith("---"):
            end = content.find("---", 3)
            if end != -1:
                return content[end + 3:].strip()
        return content
    return None
