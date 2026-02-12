import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

# 配置
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "ElKulako/cryptobert"
RAW_FILE = "data/reddit_posts_raw.csv"
HOURLY_OUTFILE = "data/reddit_posts_hourly.csv"

# 1. 加载模型（注意这里改成了 SequenceClassification）
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)

def analyze_sentiment_batch(texts):
    """
    返回三个概率值：[Bearish, Neutral, Bullish]
    """
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    return probs.cpu().numpy()

def run_pipeline():
    df = pd.read_csv(RAW_FILE)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # 2. 逐条打分（不再拼接文本）
    print("Analyzing sentiment for each post...")
    titles = df['title'].astype(str).tolist()
    batch_size = 16
    all_probs = []
    
    for i in tqdm(range(0, len(titles), batch_size)):
        batch = titles[i:i+batch_size]
        probs = analyze_sentiment_batch(batch)
        all_probs.extend(probs)
    
    probs_np = np.array(all_probs)
    df['prob_bearish'] = probs_np[:, 0]
    df['prob_neutral'] = probs_np[:, 1]
    df['prob_bullish'] = probs_np[:, 2]

    # === 修改这部分 (计算自定义指标) ===
    # 1. 恐慌指数
    df['panic_score'] = df['prob_bearish'] 
    
    # 2. 基础喊单嫌疑（仅看概率）
    df['shill_suspect'] = (df['prob_bullish'] > 0.7).astype(int)

    # 3. 【新增】高危诱导识别（结合你刚新增的 Shill_Alert 类别）
    # 逻辑：属于定向抓取的喊单类词库，且模型判定极其看涨
    df['high_risk_shill'] = ((df['category_tag'] == 'Shill_Alert') & (df['prob_bullish'] > 0.85)).astype(int)

    # 4. 【新增】协同喊单检测基础指标 (低分但高情绪)
    # 如果一条贴子极其看涨但没人点赞(score < 2)，标记为疑似机器水军
    df['coordinated_bot_hint'] = ((df['prob_bullish'] > 0.8) & (df['score'] < 2)).astype(int)
    
    # === 修改结束 ===

    # 4. 按小时聚合
    print("Aggregating to hourly metrics...")
    df['hour'] = df['datetime'].dt.floor('h') # 使用小写 'h' 避免警告
    
    hourly_df = df.groupby('hour').agg({
        'prob_bearish': 'mean',   # 平均恐慌度
        'prob_bullish': 'mean',   # 平均看涨度
        'panic_score': 'max',     # 该小时内最极端的恐慌
        'shill_suspect': 'sum',   # 该小时内疑似喊单贴数
        'score': 'sum',
        'num_comments': 'sum',
        'title': lambda x: " | ".join(x[:5]) # 保留前5个标题作为摘要
    }).reset_index()

    hourly_df.to_csv(HOURLY_OUTFILE, index=False)
    print(f"Hourly analysis saved to {HOURLY_OUTFILE}")

if __name__ == "__main__":
    run_pipeline()