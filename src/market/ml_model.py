"""
机器学习模型模块 - LightGBM模型训练和预测
"""

import lightgbm as lgb
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import pickle
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from config.market_settings import DATA_PATHS, ML_MODEL_CONFIG, LABEL_MAPPING

logger = logging.getLogger(__name__)

class MLModel:
    """机器学习模型类"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or ML_MODEL_CONFIG
        self.model = None
        self.feature_columns = self.config['feature_columns']
        self.categorical_features = self.config['categorical_features']
        logger.info("机器学习模型初始化完成")
    
    def prepare_training_data(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        logger.info("开始准备训练数据")
        # 自动获取存在的特征
        available_features = [col for col in self.feature_columns if col in df.columns]
        if not available_features:
            # 如果配置中的特征不存在，则使用所有数值列
            available_features = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'rule_based_label' in available_features:
                available_features.remove('rule_based_label')
        
        self.feature_columns = available_features
        X = df[self.feature_columns].fillna(0)
        y = df['rule_based_label'].astype(int)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if len(y.unique()) > 1 else None
        )
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("开始训练LightGBM模型")
        
        # 处理单类别标签
        num_classes = len(np.unique(y_train))
        params = self.config['lightgbm'].copy()
        if num_classes < 2:
            logger.warning("训练数据中只有一种标签，模型可能无法有效学习")
        
        train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=[f for f in self.categorical_features if f in X_train.columns])
        valid_sets = [train_data]
        if X_val is not None:
            valid_data = lgb.Dataset(X_val, label=y_val)
            valid_sets.append(valid_data)
            
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=params.get('num_boost_round', 100),
            valid_sets=valid_sets,
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(period=20)]
        )
        return self.model
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("模型未训练")
        X_input = X[self.feature_columns].fillna(0)
        proba = self.model.predict(X_input)
        if proba.ndim == 1:
            # 二分类或回归模式
            labels = (proba > 0.5).astype(int)
        else:
            labels = np.argmax(proba, axis=1)
        return labels, proba
    
    def evaluate(self, X_test, y_test):
        y_pred, y_proba = self.predict(X_test)
        
        # 获取实际存在的标签
        present_labels = sorted(np.unique(np.concatenate([y_test, y_pred])))
        target_names = [LABEL_MAPPING.get(i, f"Class {i}") for i in present_labels]
        
        report = classification_report(
            y_test, 
            y_pred, 
            labels=present_labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )
        
        accuracy = np.mean(y_pred == y_test.values)
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
    
    def save_model(self, filename: str = "crypto_anomaly_model.pkl"):
        model_path = DATA_PATHS['models'] / filename
        with open(model_path, 'wb') as f:
            pickle.dump({'model': self.model, 'feature_columns': self.feature_columns}, f)
        return model_path

    def load_model(self, filename: str = "crypto_anomaly_model.pkl"):
        model_path = DATA_PATHS['models'] / filename
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_columns = data['feature_columns']
        return self
    
    def get_feature_importance(self):
        return pd.DataFrame({
            'feature': self.model.feature_name(),
            'importance': self.model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)
