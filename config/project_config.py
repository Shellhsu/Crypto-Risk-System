import os
from datetime import datetime, timedelta
from pathlib import Path

# ==========================================
# 1. 时间管理模块 (核心控制)
# ==========================================
# 是否开启自动在线抓取数据 (开启后，系统将根据设定的时间主动从网络获取最新数据)
AUTO_FETCH_DATA = True 

# 默认检测范围：从 3 天前到当前时刻
# 您可以直接在这里修改时间字符串，格式为 "YYYY-MM-DD HH:MM:SS"
DETECTION_END_TIME = "2024-12-31 23:59:59"  # 默认当前时刻，回测时可设为具体日期
DETECTION_START_TIME = (datetime.strptime(DETECTION_END_TIME, "%Y-%m-%d %H:%M:%S") - timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S")

# 各板块回溯时长配置 (基于 DETECTION_START_TIME 往前推)
LOOKBACK_CONFIG = {
    'social': timedelta(days=1),    # 社交媒体多看 1 天
    'market': timedelta(hours=2),   # 交易数据多看 2 小时 (用于计算指标)
    'macro': timedelta(days=7)      # 宏观新闻多看 7 天
}

# ==========================================
# 2. 路径配置
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

PATHS = {
    "social_data": DATA_DIR / "social" / "reddit_posts_hourly.csv",
    "market_raw": DATA_DIR / "market" / "raw",
    "market_model": DATA_DIR / "market" / "final_model_pro.pkl",
    "news_data": DATA_DIR / "news" / "news_7days.csv",
    "reports": OUTPUT_DIR / "reports",
    "logs": OUTPUT_DIR / "logs",
    "predictions": OUTPUT_DIR / "predictions"
}

# 确保目录存在
for p in PATHS.values():
    if p.suffix == "": # 是目录
        p.mkdir(parents=True, exist_ok=True)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. Ollama 全局配置
# ==========================================
OLLAMA_CONFIG = {
    "base_url": "http://localhost:11434",
    "model": "qwen2.5:0.5b", # 本地建议使用 qwen2.5:7b，此处为演示使用小模型
    "timeout": 120
}
