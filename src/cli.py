"""CLI entry point for Juejin Knowledge Base."""

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

console = Console()


@click.group()
def cli():
    """掘金文章抓取归档 + 关键词/语义搜索工具"""
    pass


@cli.command()
@click.argument("keyword", default="")
@click.option("--category", "-c", default="", help="文章分类（前端/后端/人工智能等）")
@click.option("--limit", "-n", default=20, help="抓取文章数量")
@click.option("--no-content", is_flag=True, help="仅抓取元数据，不抓正文")
def scrape(keyword, category, limit, no_content):
    """抓取掘金文章"""
    from .scraper import scrape_and_save
    from .database import get_conn, get_article_ids

    if not keyword and not category:
        console.print("[yellow]请指定关键词或分类，例如：[/]")
        console.print("  python -m src.cli scrape 'React性能优化'")
        console.print("  python -m src.cli scrape -c 前端 -n 10")
        return

    conn = get_conn()
    existing = set(get_article_ids(conn))
    conn.close()

    console.print(f"[bold]开始抓取：{'关键词=' + keyword if keyword else '分类=' + category}[/]")
    console.print(f"目标数量: {limit}, 已有: {len(existing)}, 抓取正文: {not no_content}")
    console.print()

    results = scrape_and_save(
        keyword=keyword,
        category=category,
        max_articles=limit,
        fetch_content=not no_content,
        existing_ids=existing,
    )

    console.print()
    console.print(f"[green]✓ 完成！新增 {len(results)} 篇文章[/]")

    if results:
        # Show summary table
        table = Table(title="抓取结果")
        table.add_column("标题", style="cyan", max_width=40)
        table.add_column("作者", style="green")
        table.add_column("阅读", justify="right")
        table.add_column("字数", justify="right")

        for a in results[:10]:
            table.add_row(
                a["title"][:40],
                a.get("author", "-"),
                str(a.get("view_count", 0)),
                str(a.get("content_len", 0)),
            )

        console.print(table)
        if len(results) > 10:
            console.print(f"  ... 还有 {len(results) - 10} 篇")


@cli.command()
@click.argument("query")
@click.option("--mode", "-m", default="hybrid", type=click.Choice(["hybrid", "vector", "keyword"]))
@click.option("--top-k", "-k", default=10, help="返回结果数量")
@click.option("--show-content", "-s", is_flag=True, help="显示文章内容摘要")
def search(query, mode, top_k, show_content):
    """搜索文章（支持关键词/语义/混合搜索）"""
    from .search import search as do_search, read_article_content

    console.print(f"[bold]搜索：[/] {query}  [dim](模式: {mode})[/]")
    console.print()

    results = do_search(query, top_k=top_k, mode=mode)

    if not results:
        console.print("[yellow]未找到相关文章[/]")
        return

    for i, article in enumerate(results, 1):
        score = article.get("score", 0)
        title = article.get("title", "")
        author = article.get("author", "")
        views = article.get("view_count", 0)
        likes = article.get("like_count", 0)
        tags = article.get("tags", [])
        url = article.get("url", "")
        aid = article.get("article_id", "")

        # Score bar
        score_pct = min(100, int(score * 100))
        bar = "█" * (score_pct // 5) + "░" * (20 - score_pct // 5)

        # Header
        console.print(f"[bold cyan]{i}. {title}[/]")
        console.print(f"   相关度: [{_score_color(score_pct)}]{bar} {score_pct}%[/]  "
                       f"👤 {author}  👁 {views}  👍 {likes}")
        if tags:
            tag_str = " ".join(f"[dim]#{t}[/]" for t in tags[:5])
            console.print(f"   {tag_str}")
        console.print(f"   [link={url}]{url}[/link]")

        if show_content:
            content = read_article_content(aid)
            if content:
                preview = content[:300].replace("\n", " ")
                console.print(f"   [dim]{preview}...[/]")

        console.print()


def _score_color(score_pct: int) -> str:
    if score_pct >= 80:
        return "green"
    elif score_pct >= 50:
        return "yellow"
    return "red"


@cli.command()
def index():
    """建立/重建搜索索引"""
    from .database import get_conn, get_all_articles
    from .indexer import index_articles

    conn = get_conn()
    articles = get_all_articles(conn)
    conn.close()

    if not articles:
        console.print("[yellow]数据库中没有文章，请先执行 scrape 命令[/]")
        return

    console.print(f"[bold]正在为 {len(articles)} 篇文章建立索引...[/]")
    index_articles(articles, force_reindex=True)
    console.print("[green]✓ 索引建立完成[/]")


@cli.command()
def stats():
    """显示数据库统计信息"""
    from .database import get_conn, count_articles
    from pathlib import Path

    conn = get_conn()
    count = count_articles(conn)

    # Category distribution
    rows = conn.execute(
        "SELECT category, COUNT(*) as c FROM articles GROUP BY category ORDER BY c DESC"
    ).fetchall()

    # Content stats
    content_rows = conn.execute(
        "SELECT COUNT(*) as total, SUM(content_len) as total_chars FROM articles WHERE content_len > 0"
    ).fetchone()
    conn.close()

    # Disk usage
    articles_dir = Path(__file__).parent.parent / "articles"
    md_count = len(list(articles_dir.glob("*.md"))) if articles_dir.exists() else 0
    chroma_dir = Path(__file__).parent.parent / "chroma_db"
    chroma_size = sum(f.stat().st_size for f in chroma_dir.rglob("*") if f.is_file()) if chroma_dir.exists() else 0

    console.print(Panel.fit(
        f"[bold]掘金知识库统计[/]\n\n"
        f"📄 文章总数: {count}\n"
        f"📝 有正文: {content_rows['total'] or 0} 篇\n"
        f"📊 总字数: {(content_rows['total_chars'] or 0):,}\n"
        f"💾 Markdown 文件: {md_count} 个\n"
        f"🔍 向量索引: {chroma_size / 1024 / 1024:.1f} MB",
        title="📊 统计",
    ))

    if rows:
        table = Table(title="分类分布")
        table.add_column("分类", style="cyan")
        table.add_column("数量", justify="right", style="green")
        for row in rows:
            table.add_row(row["category"] or "(未分类)", str(row["c"]))
        console.print(table)


@cli.command()
@click.argument("article_id")
def read(article_id):
    """读取文章完整内容"""
    from .search import read_article_content
    from .database import get_conn

    conn = get_conn()
    article = conn.execute(
        "SELECT * FROM articles WHERE article_id=? OR title LIKE ?",
        (article_id, f"%{article_id}%"),
    ).fetchone()
    conn.close()

    if not article:
        console.print(f"[red]未找到文章: {article_id}[/]")
        return

    article = dict(article)
    content = read_article_content(article["article_id"])

    if content:
        console.print(Panel(
            content[:5000],
            title=f"📄 {article['title']}",
            subtitle=f"👤 {article['author']}  👁 {article['view_count']}",
        ))
        if len(content) > 5000:
            console.print(f"[dim]... 内容已截断，完整内容: articles/{article['article_id']}.md[/]")
    else:
        console.print(f"[yellow]文章正文未保存，仅有元数据[/]")
        console.print(f"链接: {article['url']}")


if __name__ == "__main__":
    cli()
