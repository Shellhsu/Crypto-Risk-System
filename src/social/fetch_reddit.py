import os
import praw
import pandas as pd
from datetime import datetime, timezone
from tqdm import tqdm
from dotenv import load_dotenv

# ===============================
# Reddit API 配置
# ===============================

# 加载 .env
load_dotenv()

# 从环境变量读取
CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
USER_AGENT = os.getenv("REDDIT_USER_AGENT")

# 防御式检查
if not all([CLIENT_ID, CLIENT_SECRET, USER_AGENT]):
    print("Warning: Reddit API keys not fully configured in .env file.")
    reddit = None
else:
    # 初始化 Reddit
    try:
        reddit = praw.Reddit(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            user_agent=USER_AGENT
        )
        print("Reddit Auth OK:", reddit.read_only)
    except Exception as e:
        print(f"Reddit Auth Failed: {e}")
        reddit = None

# 1. 定义七大类定向关键词 (使用 Reddit 搜索语法)
TOPIC_QUERIES = {
    # 1. 诱导性语言与疑似喊单 (新增类：核心用于捕捉非理性亢奋和推广)
    "Shill_Alert": "moon OR gem OR 100x OR 1000x OR pump OR 'pump it' OR 'next big thing' OR 'undervalued' OR presale OR 'get in early' OR 'financial freedom' OR 'not financial advice' OR DYOR OR whitelist OR airdrop OR 'don't miss out' OR FOMO",

    # 2. 恐慌情绪增强 (Security与Economic的交集，强化极端负面词汇)
    "Panic_FUD": "crash OR collapse OR dump OR 'going to zero' OR liquidated OR liquidation OR 'sell everything' OR GTFO OR 'it's over' OR scam OR rugpull OR 'bank run' OR insolvent OR insolvency OR 'dead coin' OR FUD",

    # 3. 市场 (增加大鲸鱼、现货/合约等动向词)
    "Market": "Tesla OR MicroStrategy OR BlackRock OR Fidelity OR institution OR whale OR 'buy the dip' OR 'spot price' OR ETF OR listing OR 'short squeeze' OR 'long squeeze' OR leverage OR 'funding rate'",

    # 4. 政策 (增加更具体的监管和法律词汇)
    "Policy": "regulation OR SEC OR ban OR legal OR government OR FED OR FOMC OR 'capital gains' OR 'Gary Gensler' OR CBDC OR 'tax law' OR 'enforcement action' OR subpoena",

    # 5. 技术 (保持专业，增加底层升级词汇)
    "Technology": "protocol OR consensus OR upgrade OR scalability OR fork OR 'layer 2' OR L2 OR mainnet OR dev OR 'smart contract' OR interoperability OR 'zero knowledge' OR ZK OR rollup OR EIP",

    # 6. 经济与宏观 (增加流动性、失业率等指标)
    "Economic": "inflation OR 'interest rates' OR recession OR CPI OR macro OR 'bull market' OR 'bear market' OR liquidity OR unemployment OR 'quantitative easing' OR QE OR 'yield curve'",

    # 7. 观点 (增加影响力人物)
    "Views": "Elon Musk OR Saylor OR Vitalik OR Buterin OR CZ OR 'Cathie Wood' OR tweet OR opinion OR 'X.com' OR analysis OR prediction OR 'technical analysis' OR TA",

    # 8. 安全（增加安全事件的具体表达）
    "Security": "hack OR exploit OR attack OR security OR scam OR drained OR phishing OR rugpull OR 'not your keys'",

    # 9. 其他 (突发黑天鹅)
    "Others": "black swan OR war OR crisis OR 'breaking news' OR 'halving' OR bankruptcy OR Chapter 11 OR hack OR exploit"
}

SUBREDDITS = "CryptoCurrency+Bitcoin" # 合并搜索范围
LIMIT_PER_TOPIC = 200 # 每个分类抓取的上限

RAW_OUTFILE = "data/reddit_posts_raw.csv"
HOURLY_OUTFILE = "data/reddit_posts_hourly.csv"

# ===============================
# 抓取 Reddit 帖子
# ===============================
def fetch_posts(start_time=None, end_time=None):
    if reddit is None:
        print("Reddit API not initialized. Skipping fetch.")
        return pd.DataFrame()
    rows = []
    
    # 根据时间范围决定 Reddit 的 time_filter
    t_filter = "week"
    if start_time:
        days_diff = (datetime.now(timezone.utc) - start_time).days
        if days_diff > 7: t_filter = "month"
        if days_diff > 30: t_filter = "year"
        if days_diff > 365: t_filter = "all"

    # 遍历七大类关键词进行定向搜索
    for category, query in TOPIC_QUERIES.items():
        print(f"Searching for {category}...")
        search_results = reddit.subreddit(SUBREDDITS).search(
            query, 
            sort="new", 
            time_filter=t_filter,
            limit=LIMIT_PER_TOPIC
        )
        
        for post in tqdm(search_results, desc=f"Fetching {category}", total=LIMIT_PER_TOPIC):
            dt = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
            
            # 时间过滤
            if start_time and dt < start_time: continue
            if end_time and dt > end_time: continue

            rows.append({
                "created_utc": post.created_utc,
                "datetime": dt,
                "title": post.title,
                "text": post.selftext,
                "score": post.score,
                "num_comments": post.num_comments,
                "subreddit": post.subreddit.display_name,
                "category_tag": category,
                "url": post.url
            })

    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset=['url'])
    return df


# ===============================
# 按小时聚合文本（Step 2 核心）
# ===============================
def aggregate_by_hour(df: pd.DataFrame):
    df = df.copy()

    # 向下取整到小时（UTC）
    df["hour"] = df["datetime"].dt.floor("1H")

    # 拼接 title + text
    df["full_text"] = (
        df["title"].fillna("") + ". " + df["text"].fillna("")
    )

    # 按小时聚合
    hourly_df = (
        df.groupby("hour")
          .agg({
              "full_text": lambda x: "\n".join(x),
              "score": "sum",
              "num_comments": "sum"
          })
          .reset_index()
          .rename(columns={
              "full_text": "text",
              "score": "total_score",
              "num_comments": "total_comments"
          })
    )

    return hourly_df


# ===============================
# Main
# ===============================
if __name__ == "__main__":
    print("Start fetching Reddit posts...")
    df_raw = fetch_posts()

    print(f"Fetched {len(df_raw)} posts")

    # 保存原始帖子级数据（强烈建议保留）
    df_raw.to_csv(RAW_OUTFILE, index=False)
    print(f"Saved raw posts to {RAW_OUTFILE}")

    # 按小时聚合
    df_hourly = aggregate_by_hour(df_raw)

    # 保存小时级文本（Step 2 → Step 3 的输入）
    df_hourly.to_csv(HOURLY_OUTFILE, index=False)
    print(f"Saved hourly aggregated posts to {HOURLY_OUTFILE}")

    print("\nDone.")
    print(f"Hourly windows: {len(df_hourly)}")
    print("Columns:", list(df_hourly.columns))
