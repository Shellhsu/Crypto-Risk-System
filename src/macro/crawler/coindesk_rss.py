# crawler/coindesk_rss.py
import feedparser
import json
import os
from tqdm import tqdm
try:
    from src.macro.utils import is_recent
except ImportError:
    from utils import is_recent

RSS_URL = "https://www.coindesk.com/arc/outboundfeeds/rss/"
OUTPUT_JSONL = "output/news_7days.jsonl"

def crawl(days=7):
    os.makedirs("output", exist_ok=True)

    feed = feedparser.parse(RSS_URL)
    print("Total fetched:", len(feed.entries))

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for e in tqdm(feed.entries):
            title = e.get("title", "")
            summary = e.get("summary", "")
            link = e.get("link", "")
            published = e.get("published", "")

            # 时间过滤
            if not is_recent(e, days):
                continue

            record = {
                "source": "coindesk",
                "title": title,
                "url": link,
                "publish_time": published,
                "content": summary
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("Saved JSONL:", OUTPUT_JSONL)
