"""Hybrid search index: ChromaDB (vector) + BM25 (keyword)."""

import json
import os
from pathlib import Path
from typing import Optional

import chromadb
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "juejin_articles"

# Cache for embedding model (loaded once)
_embed_model = None


def _get_embed_model():
    """Lazy-load the embedding model."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        print("[indexer] Loading embedding model (bge-small-zh-v1.5)...")
        _embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
        print("[indexer] Model loaded.")
    return _embed_model


def _get_chroma_collection():
    """Get or create ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _build_document(article: dict, content: str = "") -> str:
    """Build a text document for embedding from article metadata + content."""
    parts = [
        article.get("title", ""),
        article.get("brief", ""),
    ]
    tags = article.get("tags", [])
    if isinstance(tags, str):
        tags = json.loads(tags)
    if tags:
        parts.append("标签: " + ", ".join(tags))

    if content:
        # Truncate content to ~2000 chars for embedding (model limit)
        parts.append(content[:2000])

    return "\n".join(parts)


def index_articles(articles: list[dict], force_reindex: bool = False):
    """Index articles into ChromaDB and build BM25 index."""
    from .database import get_conn

    conn = get_conn()
    collection = _get_chroma_collection()

    if force_reindex:
        # Clear existing index
        try:
            chromadb.PersistentClient(path=str(CHROMA_DIR)).delete_collection(COLLECTION_NAME)
            collection = _get_chroma_collection()
        except Exception:
            pass

    # Check what's already indexed
    existing = set()
    try:
        existing_data = collection.get()
        existing = set(existing_data["ids"]) if existing_data["ids"] else set()
    except Exception:
        pass

    model = _get_embed_model()
    docs_to_index = []
    ids_to_index = []
    metas_to_index = []

    for article in articles:
        aid = article["article_id"]
        if aid in existing and not force_reindex:
            continue

        # Read content from markdown if available
        content = ""
        md_path = article.get("md_path", "")
        if md_path and Path(md_path).exists():
            text = Path(md_path).read_text(encoding="utf-8")
            # Strip frontmatter
            if text.startswith("---"):
                end = text.find("---", 3)
                if end != -1:
                    content = text[end + 3:].strip()
            else:
                content = text

        doc_text = _build_document(article, content)
        docs_to_index.append(doc_text)
        ids_to_index.append(aid)
        metas_to_index.append({
            "title": article.get("title", ""),
            "author": article.get("author", ""),
            "category": article.get("category", ""),
            "url": article.get("url", ""),
        })

    if not docs_to_index:
        print(f"[indexer] All {len(articles)} articles already indexed.")
        conn.close()
        return

    print(f"[indexer] Indexing {len(docs_to_index)} articles...")

    # Batch embed
    embeddings = model.encode(docs_to_index, show_progress_bar=True, normalize_embeddings=True)

    # Batch insert into ChromaDB (max 500 per batch)
    batch_size = 500
    for i in range(0, len(ids_to_index), batch_size):
        end = min(i + batch_size, len(ids_to_index))
        collection.add(
            ids=ids_to_index[i:end],
            embeddings=embeddings[i:end].tolist(),
            documents=docs_to_index[i:end],
            metadatas=metas_to_index[i:end],
        )

    # Build and save BM25 index
    _build_bm25_index(articles, force_reindex)

    conn.close()
    print(f"[indexer] Done. {len(docs_to_index)} articles indexed.")


# BM25 index (built from all articles)
_BM25_DATA_FILE = Path(__file__).parent.parent / "bm25_index.json"
_bm25_corpus = None
_bm25_index = None
_bm25_ids = None


def _tokenize(text: str) -> list[str]:
    """Chinese tokenization with jieba."""
    # Remove common stopwords
    stopwords = {"的", "了", "是", "在", "我", "有", "和", "就", "不", "人",
                 "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
                 "你", "会", "着", "没有", "看", "好", "自己", "这"}
    words = jieba.lcut(text)
    return [w for w in words if len(w.strip()) > 1 and w not in stopwords]


def _build_bm25_index(articles: list[dict], force: bool = False):
    """Build BM25 index from all articles."""
    global _bm25_corpus, _bm25_index, _bm25_ids

    if not force and _bm25_index is not None:
        return

    # Load all articles
    from .database import get_conn
    conn = get_conn()
    all_articles = []
    rows = conn.execute("SELECT article_id, title, brief, tags FROM articles").fetchall()
    conn.close()

    corpus = []
    ids = []
    for row in rows:
        tags = json.loads(row["tags"]) if row["tags"] else []
        text = f"{row['title']} {row['brief']} {' '.join(tags)}"
        corpus.append(_tokenize(text))
        ids.append(row["article_id"])

    _bm25_corpus = corpus
    _bm25_ids = ids
    _bm25_index = BM25Okapi(corpus)

    # Save index data for persistence
    save_data = {"ids": ids, "corpus": ["".join(c) for c in corpus]}
    _BM25_DATA_FILE.write_text(json.dumps(save_data, ensure_ascii=False), encoding="utf-8")


def load_bm25_index():
    """Load BM25 index from saved data."""
    global _bm25_corpus, _bm25_index, _bm25_ids

    if _bm25_index is not None:
        return

    if not _BM25_DATA_FILE.exists():
        # Build from database
        from .database import get_conn
        conn = get_conn()
        rows = conn.execute("SELECT article_id, title, brief, tags FROM articles").fetchall()
        conn.close()
        articles = [dict(r) for r in rows]
        _build_bm25_index(articles, force=True)
        return

    data = json.loads(_BM25_DATA_FILE.read_text(encoding="utf-8"))
    _bm25_ids = data["ids"]
    _bm25_corpus = [_tokenize(text) for text in data["corpus"]]
    _bm25_index = BM25Okapi(_bm25_corpus)
