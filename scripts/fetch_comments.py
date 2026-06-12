"""
fetch_comments.py
-----------------
Scrapes user comments from all trail pages and saves trail_comments.csv.
Run this after fetch_planinarenje.py.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "HikeApp/1.0 (portfolio project)",
    "Accept-Language": "hr,en;q=0.9",
})


def scrape_comments(url: str) -> list[dict]:
    try:
        resp = SESSION.get(url, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        print(f"  Error {url}: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")

    # Check if there are no comments
    if soup.find(string=lambda t: t and "ne postoji ni jedan komentar" in t.lower()):
        return []

    comments = []

    # Comments are in elements with author name + date + text
    # Try multiple selectors
    for block in soup.select(".user-comment, .comment-block, [class*='comment']"):
        author_tag = block.select_one("[class*='author'], [class*='name'], strong, b")
        date_tag   = block.select_one("[class*='date'], [class*='datum'], time")
        text_tag   = block.select_one("[class*='text'], [class*='body'], p")

        author = author_tag.get_text(strip=True) if author_tag else ""
        date   = date_tag.get_text(strip=True)   if date_tag   else ""
        text   = text_tag.get_text(strip=True)   if text_tag   else block.get_text(strip=True)

        if text and len(text) > 10:
            comments.append({"author": author, "date": date, "text": text})

    # Fallback: look for any paragraph-like text after "Komentari korisnika"
    if not comments:
        full_text = soup.get_text("\n", strip=True)
        marker = re.search(r"komentari korisnika", full_text, re.IGNORECASE)
        if marker:
            block = full_text[marker.end():]
            # Each comment tends to be separated by author name patterns
            chunks = re.split(r"\n{2,}", block)
            for chunk in chunks[:20]:
                chunk = chunk.strip()
                if len(chunk) > 20 and not chunk.lower().startswith("dodaj komentar"):
                    comments.append({"author": "", "date": "", "text": chunk})

    return comments


def main():
    df = pd.read_csv("../data/croatia_trails.csv")
    urls = df["url"].tolist()
    names = df["name"].tolist()

    rows = []
    total = len(urls)

    for i, (url, name) in enumerate(zip(urls, names), 1):
        print(f"[{i}/{total}] {name[:60]}", end="  ")
        comments = scrape_comments(url)
        print(f"{len(comments)} comment(s)")

        for c in comments:
            rows.append({
                "url":    url,
                "name":   name,
                "author": c["author"],
                "date":   c["date"],
                "text":   c["text"],
            })

        time.sleep(0.4)

    result = pd.DataFrame(rows)
    result.to_csv("../data/trail_comments.csv", index=False, encoding="utf-8-sig")
    trails_with_comments = result["url"].nunique() if not result.empty else 0
    print(f"\nSaved {len(result)} comments from {trails_with_comments} trails -> trail_comments.csv")


if __name__ == "__main__":
    main()
