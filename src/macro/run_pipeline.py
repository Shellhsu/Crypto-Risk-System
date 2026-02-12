# run_pipeline.py
import pandas as pd
from crawler.coindesk_rss import crawl

JSONL_FILE = "output/news_7days.jsonl"
CSV_FILE = "output/news_7days.csv"

def jsonl_to_csv():
    records = []
    with open(JSONL_FILE, encoding="utf-8") as f:
        for line in f:
            records.append(eval(line))  # 或 json.loads(line)

    df = pd.DataFrame(records)
    df.to_csv(CSV_FILE, index=False)
    print("Saved CSV:", CSV_FILE)


if __name__ == "__main__":
    crawl()
    jsonl_to_csv()
