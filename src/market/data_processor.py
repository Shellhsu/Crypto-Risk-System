"""
数据处理模块 - 鲁棒性时间戳重构版
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Union, List, Tuple, Optional
from scipy import stats
from config.market_settings import DATA_PATHS

logger = logging.getLogger(__name__)

class DataProcessor:
    """数据处理类 - 鲁棒性时间戳处理"""
    
    def __init__(self, data_dir: Union[str, Path] = None):
        self.data_dir = Path(data_dir) if data_dir else DATA_PATHS['raw']
        logger.info(f"数据处理器初始化，数据目录: {self.data_dir}")
    
    def load_data(self, file_names: Union[str, List[str]] = None) -> pd.DataFrame:
        if file_names is None:
            csv_files = list(self.data_dir.glob("*.csv"))
        elif isinstance(file_names, str):
            csv_files = [self.data_dir / file_names]
        else:
            csv_files = [self.data_dir / f for f in file_names]
        
        csv_files = [f for f in csv_files if "BTCUSDT" in f.name]
        
        if not csv_files:
            logger.warning("未找到 BTCUSDT 格式的文件，尝试加载所有 CSV")
            csv_files = list(self.data_dir.glob("*.csv"))

        logger.info(f"找到 {len(csv_files)} 个CSV文件: {[f.name for f in csv_files]}")
        
        dfs = []
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                # 鲁棒性时间戳处理
                if 'datetime' in df.columns:
                    df['datetime'] = pd.to_datetime(df['datetime'])
                elif 'open_time' in df.columns:
                    # 检查是否已经是字符串格式
                    if df['open_time'].dtype == object:
                        df['datetime'] = pd.to_datetime(df['open_time'])
                    else:
                        df['datetime'] = pd.to_datetime(df['open_time'], unit='ms')
                elif 'timestamp' in df.columns:
                    if df['timestamp'].dtype == object:
                        df['datetime'] = pd.to_datetime(df['timestamp'])
                    else:
                        unit = 'ms' if df['timestamp'].iloc[0] > 1e12 else 's'
                        df['datetime'] = pd.to_datetime(df['timestamp'], unit=unit)
                else:
                    # 假设第一列是时间
                    first_col = df.columns[0]
                    if df[first_col].dtype == object:
                        df['datetime'] = pd.to_datetime(df[first_col])
                    else:
                        unit = 'ms' if df[first_col].iloc[0] > 1e12 else 's'
                        df['datetime'] = pd.to_datetime(df[first_col], unit=unit)
                
                # 确保基础列存在
                cols = ['open', 'high', 'low', 'close', 'volume']
                for c in cols:
                    if c not in df.columns:
                        # 尝试通过位置匹配
                        col_idx = {'open': 1, 'high': 2, 'low': 3, 'close': 4, 'volume': 5}
                        df[c] = df.iloc[:, col_idx[c]]
                
                dfs.append(df[['datetime', 'open', 'high', 'low', 'close', 'volume']])
                logger.info(f"成功加载文件: {csv_file.name}, 形状: {df.shape}")
            except Exception as e:
                logger.error(f"加载文件 {csv_file} 失败: {e}")
        
        if not dfs:
            raise ValueError("没有成功加载任何数据")

        combined_df = pd.concat(dfs, ignore_index=True)
        combined_df['datetime'] = pd.to_datetime(combined_df['datetime'])
        combined_df = combined_df.sort_values('datetime').drop_duplicates().reset_index(drop=True)
        
        logger.info(f"合并后数据形状: {combined_df.shape}")
        return combined_df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("开始科研级微观结构特征工程")
        df = df.copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)
        
        # 基础特征
        df['returns_1m'] = df['close'].pct_change()
        for w in [5, 15, 60, 240]:
            df[f'returns_{w}m'] = df['close'].pct_change(w)
            df[f'volatility_{w}m'] = df['returns_1m'].rolling(window=w).std()
        
        # 默认使用 30m 波动率作为核心参考
        df['volatility_30m'] = df['returns_1m'].rolling(window=30).std()
        
        # 1. 价格冲击代理
        df['price_impact_proxy'] = df['returns_1m'].abs() / (df['volume'] + 1e-9)
        
        # 2. 成交量冲击指数
        df['volume_mean_30'] = df['volume'].rolling(window=30).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_mean_30'] + 1e-9)
        df['volume_shock_index'] = df['volume_ratio'] / (df['volume_ratio'].rolling(window=30).mean() + 1e-9)
        
        # 3. 波动率跳跃比
        df['volatility_jump_ratio'] = df['volatility_30m'] / (df['volatility_30m'].shift(30) + 1e-9)
        
        # 4. 日内反转得分
        df['intraday_reversal_score'] = (df['returns_5m'].shift(1) * df['returns_1m']).apply(lambda x: -x if x < 0 else 0)
        
        # 5. 价格聚类得分
        df['price_clustering_score'] = (df['close'] * 100 % 10 == 0).astype(int).rolling(15).mean()
        
        # 6. 统计显著性代理 (优化性能，使用简化的 percentile)
        df['p_value_volume'] = df['volume'].rolling(100).rank(pct=True).apply(lambda x: 1-x)
        df['p_value_volatility'] = df['volatility_30m'].rolling(100).rank(pct=True).apply(lambda x: 1-x)
        
        # 7. 连续性特征
        df['continuous_downtrend'] = df['returns_1m'].rolling(window=5).apply(
            lambda x: 1 if all(i < 0 for i in x) else 0, raw=True
        )
        
        # 8. 区间振幅
        df['price_range_2h'] = (df['high'].rolling(120).max() - df['low'].rolling(120).min())
        df['price_amplitude'] = df['price_range_2h'] / (df['close'] + 1e-9)
        
        df = df.ffill().bfill().fillna(0)
        logger.info(f"特征工程完成，总特征数: {len(df.columns)}")
        return df

    def save_processed_data(self, df: pd.DataFrame, filename: str = "processed_data.csv"):
        output_path = DATA_PATHS['processed'] / filename
        df.to_csv(output_path, index=False)
        return output_path
