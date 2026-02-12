"""
规则引擎模块 - 标签统一版
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import logging

logger = logging.getLogger(__name__)

class RuleEngine:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config
        logger.info("科研级市场环境规则引擎初始化完成")
    
    def apply_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        识别 Market Regime Labels (科研级标签)
        """
        df = df.copy()
        df['regime_label'] = "Normal"
        df['rule_based_label'] = 0 # 保持与 MLModel 兼容的列名
        df['anomaly_score'] = 0.0
        
        # 1. Liquidity_Shock: volume_ratio↑ + volatility↑
        liq_shock_mask = (df['volume_ratio'] > 3.0) & (df['volatility_30m'] > df['volatility_30m'].rolling(100).mean() * 2)
        df.loc[liq_shock_mask, 'regime_label'] = "Liquidity_Shock"
        df.loc[liq_shock_mask, 'rule_based_label'] = 1
        
        # 2. Distribution_Phase: long-term negative drift + volume↑
        dist_mask = (df['returns_60m'] < -0.015) & (df['volume_ratio'] > 1.2) & (df['continuous_downtrend'] == 1)
        df.loc[dist_mask, 'regime_label'] = "Distribution"
        df.loc[dist_mask, 'rule_based_label'] = 2
        
        # 3. PumpDump: returns_x↑ + volatility↑
        pd_mask = (df['returns_5m'].abs() > 0.01) & (df['volatility_30m'] > df['volatility_30m'].rolling(100).mean() * 3)
        df.loc[pd_mask, 'regime_label'] = "PumpDump"
        df.loc[pd_mask, 'rule_based_label'] = 3
        
        # 4. Anchoring_Regime: Low Volatility + Price Clustering + High Volume
        anchor_mask = (df['price_amplitude'] < 0.001) & (df['price_clustering_score'] > 0.6) & (df['volume_ratio'] > 2.0)
        df.loc[anchor_mask, 'regime_label'] = "Anchoring_Regime"
        df.loc[anchor_mask, 'rule_based_label'] = 4
        
        # 计算综合异常得分
        df['anomaly_score'] = (
            df['volume_shock_index'].clip(0, 5) / 5 * 0.3 + 
            df['volatility_jump_ratio'].clip(0, 5) / 5 * 0.3 + 
            df['price_impact_proxy'].rank(pct=True) * 0.4
        ).clip(0, 1)
        
        return df

    def get_manipulation_mapping(self, row: pd.Series) -> Dict[str, Any]:
        regime = row['regime_label']
        mapping = {
            "likely_behavior": "Normal_Trading",
            "mapping_rule": "Standard_Market_Microstructure",
            "behavior_confidence": 0.5
        }
        
        if regime == "Liquidity_Shock":
            if row['returns_1m'] < 0:
                mapping = {
                    "likely_behavior": "Whale_Exit",
                    "mapping_rule": "Liquidity_Shock + Negative_Trend + Volatility_Jump",
                    "behavior_confidence": 0.78
                }
            else:
                mapping = {
                    "likely_behavior": "Aggressive_Accumulation",
                    "mapping_rule": "Liquidity_Shock + Positive_Trend",
                    "behavior_confidence": 0.72
                }
        elif regime == "Distribution":
            mapping = {
                "likely_behavior": "Institutional_Selloff",
                "mapping_rule": "Negative_Drift + Continuous_Volume_Pressure",
                "behavior_confidence": 0.82
            }
        elif regime == "Anchoring_Regime":
            mapping = {
                "likely_behavior": "Price_Manipulation_Anchoring",
                "mapping_rule": "Low_Volatility + Price_Clustering + Iceberg_Orders",
                "behavior_confidence": 0.88
            }
        elif regime == "PumpDump":
            mapping = {
                "likely_behavior": "Wash_Trading_Spoofing",
                "mapping_rule": "Extreme_Volatility + Noise_Pump",
                "behavior_confidence": 0.75
            }
            
        return mapping
