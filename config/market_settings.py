"""
系统配置文件
"""

import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 数据路径配置
DATA_PATHS = {
    'raw': BASE_DIR / 'data' / 'market' / 'raw',
    'processed': BASE_DIR / 'data' / 'market' / 'processed',
    'models': BASE_DIR / 'data' / 'market',
    'outputs': BASE_DIR / 'outputs',
}

# 确保目录存在
for path in DATA_PATHS.values():
    path.mkdir(parents=True, exist_ok=True)

# 规则引擎配置
RULES_CONFIG = {
    # 洗盘交易规则阈值
    'wash_trading': {
        'price_drop_60m': -0.03,      # 60分钟跌幅超过3%
        'volume_ratio_min': 3.0,      # 成交量至少放大3倍
        'volatility_percentile': 0.8, # 波动率百分位数
    },
    
    # 大额出逃规则阈值
    'capital_flight': {
        'continuous_periods': 3,      # 连续下跌周期数
        'volume_ratio_min': 2.0,      # 成交量放大倍数
        'total_drop_60m': -0.05,      # 60分钟总跌幅
    },
    
    # 价格锚约规则阈值
    'price_anchoring': {
        'price_amplitude_max': 0.005, # 价格振幅小于0.5%
        'volume_ratio_min': 5.0,      # 成交量放大倍数
        'low_liquidity_hours': [0, 1, 2, 3, 4, 5, 23], # 低流动性时段
    },
    
    # 通用配置
    'general': {
        'lookback_window_2h': 120,    # 2小时回溯窗口
        'volatility_window': 30,      # 波动率计算窗口
    }
}

# 机器学习模型配置
ML_MODEL_CONFIG = {
    'lightgbm': {
        'objective': 'multiclass',
        'num_class': 4,  # 0:正常, 1:洗盘, 2:出逃, 3:锚约
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': 42,
        'num_boost_round': 100,
        'early_stopping_rounds': 10,
    },
    
    'feature_columns': [
        'returns_1m',
        'returns_5m', 
        'returns_15m',
        'returns_60m',
        'volume_ratio',
        'volume_ratio_30',
        'volatility_30m',
        'price_pct_change_window',
        'hour',
        'minute'
    ],
    
    'categorical_features': ['hour']
}

# 标签映射
LABEL_MAPPING = {
    0: "正常",
    1: "洗盘交易", 
    2: "大额出逃",
    3: "价格锚约"
}

# 日志配置
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': DATA_PATHS['outputs'] / 'logs' / 'system.log'
}

# 确保日志目录存在
LOG_CONFIG['file'].parent.mkdir(parents=True, exist_ok=True)