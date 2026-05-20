"""Juejin article scraper: API listing + Playwright content extraction."""

import json
import random
import time
from pathlib import Path
from typing import Optional

import requests

ARTICLES_DIR = Path(__file__).parent.parent / "articles"
ARTICLES_DIR.mkdir(exist_ok=True)

HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

# Juejin category IDs
CATEGORIES = {
    "前端": "6809637769959178254",
    "后端": "6809637767543259144",
    "Android": "6809637762440933384",
    "iOS": "6809637762692591623",
    "人工智能": "6809637776263217160",
    "开发工具": "6809637773935378440",
    "代码人生": "6809637771586519054",
    "阅读": "6809637772870270984",
}


def fetch_article_list(
    keyword: str = "",
    category: str = "",
    sort_type: int = 200,  # 200=hot, 300=new
    limit: int = 20,
    cursor: str = "0",
) -> list[dict]:
    """Fetch article list from Juejin API (metadata only, no content)."""
    if keyword:
        url = "https://api.juejin.cn/search_api/v1/search"
        payload = {
            "search_type": 2,
            "key_word": keyword,
            "cursor": cursor,
            "limit": limit,
            "search_id": "",
        }
    else:
        url = "https://api.juejin.cn/recommend_api/v1/article/recommend_all_feed"
        cat_id = CATEGORIES.get(category, category)
        payload = {
            "id_type": 2,
            "sort_type": sort_type,
            "cate_id": cat_id,
            "cursor": cursor,
            "limit": limit,
        }

    resp = requests.post(url, json=payload, headers=HEADERS, timeout=10)
    data = resp.json()

    if data.get("err_no") != 0:
        print(f"[scraper] API error: {data.get('err_msg')}")
        return []

    articles = []
    for item in data.get("data", []):
        if keyword:
            model = item.get("result_model", {})
        else:
            model = item.get("item_info", {})

        ai = model.get("article_info", {})
        author_info = model.get("author_user_info", {})

        # Extract tags
        tags = []
        for tag in model.get("tags", []):
            name = tag.get("tag_name", "")
            if name:
                tags.append(name)

        articles.append({
            "article_id": ai.get("article_id", ""),
            "title": ai.get("title", ""),
            "brief": ai.get("brief_content", ""),
            "author": author_info.get("user_name", ""),
            "category": model.get("category", {}).get("category_name", ""),
            "tags": tags,
            "view_count": ai.get("view_count", 0),
            "like_count": ai.get("digg_count", 0),
            "collect_count": ai.get("collect_count", 0),
            "comment_count": ai.get("comment_count", 0),
            "url": f"https://juejin.cn/post/{ai.get('article_id', '')}",
        })

    return articles


def fetch_article_content(article_id: str) -> Optional[str]:
    """Fetch full article content using Playwright (renders JS)."""
    from playwright.sync_api import sync_playwright

    url = f"https://juejin.cn/post/{article_id}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
            page = browser.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            # Wait for article content to load
            page.wait_for_selector(".article-content, .markdown-body", timeout=10000)

            content = page.evaluate("""() => {
                const el = document.querySelector('.article-content') ||
                           document.querySelector('.markdown-body');
                if (!el) return null;
                // Get the inner HTML and convert to rough markdown
                return el.innerText;
            }""")
            browser.close()

            if content and len(content) > 50:
                return content.strip()
            return None
    except Exception as e:
        print(f"[scraper] Playwright error for {article_id}: {e}")
        return None


def save_article_md(article_id: str, title: str, content: str, meta: dict) -> str:
    """Save article content as Markdown file. Returns file path."""
    import json

    md_path = ARTICLES_DIR / f"{article_id}.md"

    # Build markdown with frontmatter
    tags_str = ", ".join(meta.get("tags", []))
    md_content = f"""---
title: "{title}"
author: "{meta.get('author', '')}"
category: "{meta.get('category', '')}"
tags: [{tags_str}]
url: "{meta.get('url', '')}"
views: {meta.get('view_count', 0)}
likes: {meta.get('like_count', 0)}
scraped_at: "{meta.get('scraped_at', '')}"
---

# {title}

{content}
"""
    md_path.write_text(md_content, encoding="utf-8")
    return str(md_path)


def scrape_and_save(
    keyword: str = "",
    category: str = "",
    max_articles: int = 20,
    fetch_content: bool = True,
    delay_range: tuple = (1.0, 3.0),
    existing_ids: set = None,
) -> list[dict]:
    """Main scraping pipeline: fetch list -> fetch content -> save."""
    from datetime import datetime, timezone
    from .database import get_conn, upsert_article

    if existing_ids is None:
        existing_ids = set()

    conn = get_conn()
    results = []
    cursor = "0"
    fetched = 0

    while fetched < max_articles:
        batch_size = min(20, max_articles - fetched)
        articles = fetch_article_list(
            keyword=keyword,
            category=category,
            limit=batch_size,
            cursor=cursor,
        )

        if not articles:
            break

        for article in articles:
            aid = article["article_id"]
            if aid in existing_ids:
                print(f"  [skip] 已存在: {article['title'][:40]}")
                continue

            print(f"  [fetch] {article['title'][:50]}")

            # Fetch full content if requested
            if fetch_content:
                time.sleep(random.uniform(*delay_range))
                content = fetch_article_content(aid)
                if content:
                    article["content_len"] = len(content)
                    md_path = save_article_md(
                        aid, article["title"], content, article
                    )
                    article["md_path"] = md_path
                    print(f"    -> 已保存 {len(content)} 字")
                else:
                    print(f"    -> 内容获取失败，仅保存元数据")
                    article["content_len"] = 0

            article["scraped_at"] = datetime.now(timezone.utc).isoformat()
            upsert_article(conn, article)
            existing_ids.add(aid)
            results.append(article)
            fetched += 1

            if fetched >= max_articles:
                break

            time.sleep(random.uniform(*delay_range))

        # Move to next page
        cursor = str(int(cursor) + batch_size)

    conn.close()
    return results
