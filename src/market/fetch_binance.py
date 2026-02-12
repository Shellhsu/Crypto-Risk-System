import requests
import pandas as pd
from datetime import datetime
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def fetch_kline_data(symbol, interval, start_time, end_time, save_path):
    """
    从 Binance API 抓取 K 线数据
    start_time, end_time: datetime objects
    """
    url = "https://api.binance.com/api/v3/klines"
    
    start_ms = int(start_time.timestamp() * 1000)
    end_ms = int(end_time.timestamp() * 1000)
    
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 1000
    }
    
    all_data = []
    current_start = start_ms
    
    while current_start < end_ms:
        params["startTime"] = current_start
        response = requests.get(url, params=params)
        data = response.json()
        
        if not data:
            break
            
        all_data.extend(data)
        current_start = data[-1][0] + 1
        
        if len(data) < 1000:
            break
            
    if not all_data:
        return None
        
    df = pd.DataFrame(all_data, columns=[
        'open_time', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ])
    
    # 转换类型
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)
        
    df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
    
    # 保存
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"已抓取并保存交易数据至: {save_path}, 共 {len(df)} 条记录")
    return df

if __name__ == "__main__":
    # 测试用
    start = datetime(2024, 12, 28)
    end = datetime(2024, 12, 31)
    fetch_kline_data("BTCUSDT", "1m", start, end, "data/market/raw/BTCUSDT-fetch-test.csv")
