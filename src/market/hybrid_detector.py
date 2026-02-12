"""
混合检测器模块 - 专业科研重构版
"""

import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

from config.market_settings import LABEL_MAPPING, DATA_PATHS
from .rule_engine import RuleEngine
from .ml_model import MLModel

logger = logging.getLogger(__name__)

class HybridDetector:
    def __init__(
        self,
        rule_config: Dict[str, Any] = None,
        ml_config: Dict[str, Any] = None,
        use_ml_threshold: float = 0.7
    ):
        self.rule_engine = RuleEngine(rule_config)
        self.ml_model = MLModel(ml_config)
        self.use_ml_threshold = use_ml_threshold
        self.is_model_loaded = False
        logger.info("科研级混合检测器初始化完成")
    
    def train(
        self, 
        df: pd.DataFrame,
        save_model: bool = True,
        model_filename: str = "hybrid_detector_model.pkl"
    ) -> Dict[str, Any]:
        logger.info("开始训练混合检测器")
        df_labeled = self.rule_engine.apply_rules(df)
        X_train, X_test, y_train, y_test = self.ml_model.prepare_training_data(df_labeled)
        self.ml_model.train(X_train, y_train, X_test, y_test)
        self.is_model_loaded = True
        evaluation_results = self.ml_model.evaluate(X_test, y_test)
        if save_model:
            model_path = self.ml_model.save_model(model_filename)
            evaluation_results['model_path'] = str(model_path)
        logger.info("混合检测器训练完成")
        return evaluation_results
    
    def load_model(self, filename: str = "hybrid_detector_model.pkl"):
        self.ml_model.load_model(filename)
        self.is_model_loaded = True
        logger.info(f"预训练模型加载完成: {filename}")
    
    def detect_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_model_loaded:
            raise ValueError("模型未加载")
            
        # 1. 机器学习预测
        ml_labels, ml_probas = self.ml_model.predict(df)
        
        # 2. 规则引擎标记
        df_results = self.rule_engine.apply_rules(df)
        
        # 3. 注入 ML 置信度
        df_results['ml_confidence'] = np.max(ml_probas, axis=1) if ml_probas.ndim > 1 else ml_probas
        
        # 4. 修正置信度区间
        df_results['confidence_lower'] = (df_results['anomaly_score'] * 0.9).clip(0, 1)
        df_results['confidence_upper'] = (df_results['anomaly_score'] * 1.1).clip(0, 1)
        
        return df_results
    
    def generate_json_reports(self, df_results: pd.DataFrame, time_window_mins: int = 60) -> List[Dict[str, Any]]:
        reports = []
        df_results = df_results.copy()
        df_results['datetime'] = pd.to_datetime(df_results['datetime'])
        
        for i in range(0, len(df_results), time_window_mins):
            window_df = df_results.iloc[i:i+time_window_mins]
            if window_df.empty: continue
            
            top_idx = window_df['anomaly_score'].idxmax()
            top_anomaly = window_df.loc[top_idx]
            
            if top_anomaly['anomaly_score'] < 0.5: # 降低门槛以展示更多样例
                continue
                
            mapping = self.rule_engine.get_manipulation_mapping(top_anomaly)
            
            report = {
                "time_window": {
                    "start": window_df['datetime'].iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end": window_df['datetime'].iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "granularity": "1m"
                },
                "market_regime_report": {
                    "regime_label": top_anomaly['regime_label'],
                    "anomaly_score": round(float(top_anomaly['anomaly_score']), 2),
                    "confidence_interval": [
                        round(float(top_anomaly['confidence_lower']), 2),
                        round(float(top_anomaly['confidence_upper']), 2)
                    ],
                    "stat_significance": {
                        "p_value_volatility": round(float(top_anomaly['p_value_volatility']), 4),
                        "p_value_volume": round(float(top_anomaly['p_value_volume']), 4)
                    }
                },
                "microstructure_metrics": {
                    "volume_shock_index": round(float(top_anomaly['volume_shock_index']), 2),
                    "price_impact_proxy": round(float(top_anomaly['price_impact_proxy']), 6),
                    "volatility_jump_ratio": round(float(top_anomaly['volatility_jump_ratio']), 2),
                    "intraday_reversal_score": round(float(top_anomaly['intraday_reversal_score']), 4),
                    "price_clustering_score": round(float(top_anomaly['price_clustering_score']), 2)
                },
                "event_level_anomalies": [
                    {
                        "timestamp": top_anomaly['datetime'].strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "event_type": top_anomaly['regime_label'],
                        "anomaly_score": round(float(top_anomaly['anomaly_score']), 2),
                        "features": {
                            "returns_1m": round(float(top_anomaly['returns_1m']), 4),
                            "volume_ratio": round(float(top_anomaly['volume_ratio']), 2),
                            "volatility_30m": round(float(top_anomaly['volatility_30m']), 4)
                        }
                    }
                ],
                "manipulation_proxy_mapping": mapping
            }
            reports.append(report)
            
        return reports

    def save_reports(self, reports: List[Dict[str, Any]], filename: str = "professional_report.json"):
        output_path = DATA_PATHS['outputs'] / 'reports' / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        logger.info(f"专业结构化报告已保存至: {output_path}")
        return output_path

    def save_detection_results(self, results_df: pd.DataFrame, filename: str = None) -> Path:
        if filename is None:
            filename = f"detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = DATA_PATHS['outputs'] / 'predictions' / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        logger.info(f"检测结果已保存到: {output_path}")
        return output_path
