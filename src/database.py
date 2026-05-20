"""SQLite metadata storage for Juejin articles."""

import sqlite3
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).parent.parent / "metadata.db"


def get_conn(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or str(DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _init_tables(conn)
    return conn


def _init_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS articles (
            article_id  TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            brief       TEXT,
            author      TEXT,
            category    TEXT,
            tags        TEXT,          -- JSON array
            view_count  INTEGER DEFAULT 0,
            like_count  INTEGER DEFAULT 0,
            collect_count INTEGER DEFAULT 0,
            comment_count INTEGER DEFAULT 0,
            url         TEXT,
            md_path     TEXT,          -- local markdown file path
            content_len INTEGER DEFAULT 0,
            scraped_at  TEXT,          -- ISO timestamp
            updated_at  TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_articles_category ON articles(category);
        CREATE INDEX IF NOT EXISTS idx_articles_author ON articles(author);
    """)
    conn.commit()


def upsert_article(conn: sqlite3.Connection, article: dict):
    """Insert or update an article record."""
    import json
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).isoformat()
    conn.execute("""
        INSERT INTO articles (article_id, title, brief, author, category, tags,
            view_count, like_count, collect_count, comment_count, url, md_path,
            content_len, scraped_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(article_id) DO UPDATE SET
            title=excluded.title, brief=excluded.brief, author=excluded.author,
            category=excluded.category, tags=excluded.tags,
            view_count=excluded.view_count, like_count=excluded.like_count,
            collect_count=excluded.collect_count, comment_count=excluded.comment_count,
            md_path=excluded.md_path, content_len=excluded.content_len,
            updated_at=excluded.updated_at
    """, (
        article["article_id"],
        article["title"],
        article.get("brief", ""),
        article.get("author", ""),
        article.get("category", ""),
        json.dumps(article.get("tags", []), ensure_ascii=False),
        article.get("view_count", 0),
        article.get("like_count", 0),
        article.get("collect_count", 0),
        article.get("comment_count", 0),
        article.get("url", ""),
        article.get("md_path", ""),
        article.get("content_len", 0),
        article.get("scraped_at", now),
        now,
    ))
    conn.commit()


def get_article(conn: sqlite3.Connection, article_id: str) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM articles WHERE article_id=?", (article_id,)
    ).fetchone()
    return dict(row) if row else None


def get_all_articles(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM articles ORDER BY scraped_at DESC").fetchall()
    return [dict(r) for r in rows]


def search_articles(conn: sqlite3.Connection, keyword: str) -> list[dict]:
    """Simple SQL keyword search on title + brief."""
    pattern = f"%{keyword}%"
    rows = conn.execute(
        "SELECT * FROM articles WHERE title LIKE ? OR brief LIKE ? OR tags LIKE ?",
        (pattern, pattern, pattern),
    ).fetchall()
    return [dict(r) for r in rows]


def get_article_ids(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("SELECT article_id FROM articles").fetchall()
    return [r["article_id"] for r in rows]


def count_articles(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) as c FROM articles").fetchone()["c"]
