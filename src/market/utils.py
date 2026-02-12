"""
工具函数模块 - 修复 X 轴时间显示并增强多异常展示
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from config.market_settings import DATA_PATHS, LABEL_MAPPING

plt.rcParams['font.sans-serif'] = ['DejaVu Sans'] 
plt.rcParams['axes.unicode_minus'] = False

def setup_logging(log_level: str = "INFO", log_file: Optional[Path] = None):
    import logging.config
    log_config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'standard': {'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'},
        },
        'handlers': {
            'console': {'class': 'logging.StreamHandler', 'formatter': 'standard', 'level': log_level, 'stream': 'ext://sys.stdout'},
        },
        'loggers': {'': {'handlers': ['console'], 'level': log_level, 'propagate': True}}
    }
    if log_file:
        log_config['handlers']['file'] = {'class': 'logging.FileHandler', 'formatter': 'standard', 'level': log_level, 'filename': str(log_file), 'mode': 'a', 'encoding': 'utf-8'}
        log_config['loggers']['']['handlers'].append('file')
    logging.config.dictConfig(log_config)

def plot_detection_results(results_df: pd.DataFrame, save_path: Optional[Path] = None):
    if results_df.empty:
        return
    
    # 确保 timestamp 是 datetime 格式
    results_df['timestamp'] = pd.to_datetime(results_df['timestamp'])
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 15))
    
    # 1. 价格曲线标注 - 动态选取包含三类异常的片段
    best_start = 0
    max_unique_labels = 0
    # 搜索 1000 分钟的窗口，寻找包含最多异常类型的片段
    for i in range(0, len(results_df) - 1000, 500):
        unique_count = results_df.iloc[i:i+1000]['label_code'].nunique()
        if unique_count > max_unique_labels:
            max_unique_labels = unique_count
            best_start = i
        if unique_count == 4: # 已找到所有类型（正常+3种异常）
            break
            
    subset = results_df.iloc[best_start:best_start+1000].copy()
    axes[0, 0].plot(subset['timestamp'], subset['price'], label='BTC Price', color='blue', alpha=0.3)
    
    colors = {1: 'red', 2: 'orange', 3: 'green'}
    for code, color in colors.items():
        pts = subset[subset['label_code'] == code]
        if not pts.empty:
            axes[0, 0].scatter(pts['timestamp'], pts['price'], color=color, label=LABEL_MAPPING[code], s=100, edgecolors='black', zorder=5)
    
    axes[0, 0].set_title('Detection Samples (X-Axis: Real Timestamp)', fontsize=14)
    axes[0, 0].legend()
    # 格式化 X 轴为时间戳
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    axes[0, 0].tick_params(axis='x', rotation=30)
    
    # 2. 异常类型分布
    label_counts = results_df['final_label'].value_counts()
    label_counts.plot(kind='pie', ax=axes[0, 1], autopct='%1.1f%%', startangle=140, colors=plt.cm.Set3.colors)
    axes[0, 1].set_title('Anomaly Type Distribution (Full Backtest)', fontsize=14)
    
    # 3. 收益率 vs 成交量比 (散点图)
    sns.scatterplot(data=results_df, x='returns_60m_pct', y='volume_ratio', hue='final_label', ax=axes[1, 0], palette='bright', alpha=0.5)
    axes[1, 0].set_title('Manipulation Clusters (Returns vs Volume Ratio)', fontsize=14)
    axes[1, 0].set_yscale('log')
    
    # 4. 置信度分布
    sns.histplot(results_df['confidence'], bins=20, ax=axes[1, 1], kde=True, color='teal')
    axes[1, 1].set_title('Detection Confidence Distribution', fontsize=14)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
