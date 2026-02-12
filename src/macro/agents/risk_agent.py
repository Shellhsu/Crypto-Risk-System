import json
import pandas as pd
from datetime import datetime
from .base_agent import BaseLLMAgent

class RiskAgent(BaseLLMAgent):
    """风控Agent - 综合所有分析结果进行最终风险评估"""
    
    def __init__(self, config=None):
        super().__init__(config)
        
        # 风险阈值配置
        self.risk_thresholds = {
            "high_risk": 70,
            "medium_risk": 40,
            "low_risk": 20
        }
        
        # 攻击模式特征
        self.attack_patterns = {
            "wash_trading": {
                "indicators": ["price_recovery", "volume_spike", "v_shape"],
                "weight": 0.3
            },
            "capital_flight": {
                "indicators": ["price_decline", "volume_increase", "no_recovery"],
                "weight": 0.4
            },
            "price_anchoring": {
                "indicators": ["high_volume", "flat_price", "narrow_range"],
                "weight": 0.2
            },
            "macro_shock": {
                "indicators": ["fed_news", "regulation_news", "negative_sentiment"],
                "weight": 0.4
            },
            "social_manipulation": {
                "indicators": ["fud", "pump_signal", "coordinated_action"],
                "weight": 0.3
            }
        }
    
    def analyze_risk(self, inputs):
        """
        综合分析所有输入，进行风险评估
        
        参数:
            inputs: dict，包含以下字段：
                - trade_analysis: 交易数据分析结果
                - social_analysis: 社交新闻分析结果  
                - macro_analysis: 宏观经济分析结果
                - time_period: 分析时段
        
        返回:
            dict: 风险评估报告
        """
        print("风控Agent开始综合风险评估...")
        
        # 验证输入
        if not self._validate_inputs(inputs):
            return self._create_error_report("输入数据不完整")
        
        # 提取各个维度的分析结果
        trade_data = inputs.get("trade_analysis", {})
        social_data = inputs.get("social_analysis", {})
        macro_data = inputs.get("macro_analysis", {})
        time_period = inputs.get("time_period", {})
        
        # 计算各维度风险分数
        trade_risk = self._calculate_trade_risk(trade_data)
        social_risk = self._calculate_social_risk(social_data)
        macro_risk = self._calculate_macro_risk(macro_data)
        
        # 时间因素调整
        time_factor = self._calculate_time_factor(time_period)
        
        # 综合风险评估
        final_risk = self._integrate_risks(trade_risk, social_risk, macro_risk, time_factor)
        
        # 检测攻击模式
        attack_detection = self._detect_attack_patterns(
            trade_data, social_data, macro_data, final_risk
        )
        
        # 生成详细报告
        report = self._generate_risk_report(
            trade_risk, social_risk, macro_risk, final_risk, 
            attack_detection, time_period
        )
        
        # 添加AI解释
        report["ai_explanation"] = self._generate_ai_explanation(report)
        
        print(f"风险评估完成: {report.get('risk_level', '未知')}")
        return report
    
    def _validate_inputs(self, inputs):
        """验证输入数据"""
        required_keys = ["trade_analysis", "macro_analysis"]
        for key in required_keys:
            if key not in inputs:
                print(f"错误: 缺少必要输入: {key}")
                return False
        return True
    
    def _calculate_trade_risk(self, trade_data):
        """计算交易数据风险"""
        if not trade_data:
            return {"score": 0, "confidence": 0, "indicators": []}
        
        # 提取异常检测结果（根据你的LightGBM输出格式）
        anomalies = trade_data.get("anomalies", [])
        anomaly_score = trade_data.get("anomaly_score", 0)
        
        # 计算风险分数
        risk_score = min(anomaly_score * 10, 100)  # 假设anomaly_score是0-10
        
        indicators = []
        for anomaly in anomalies[:3]:  # 取前3个异常
            indicators.append({
                "type": anomaly.get("type", "unknown"),
                "confidence": anomaly.get("confidence", 0),
                "timestamp": anomaly.get("timestamp", "")
            })
        
        return {
            "score": risk_score,
            "confidence": trade_data.get("confidence", 70),
            "indicators": indicators,
            "anomaly_count": len(anomalies)
        }
    
    def _calculate_social_risk(self, social_data):
        """计算社交新闻风险"""
        if not social_data:
            return {"score": 0, "confidence": 0, "indicators": []}
        
        # 提取社交分析结果（根据你的CryptoBERT输出格式）
        manipulation_score = social_data.get("manipulation_score", 0)
        panic_level = social_data.get("panic_level", 0)
        pump_signals = social_data.get("pump_signals", [])
        
        # 计算风险分数
        base_score = (manipulation_score + panic_level) / 2
        pump_bonus = min(len(pump_signals) * 10, 30)
        risk_score = min(base_score + pump_bonus, 100)
        
        indicators = []
        if manipulation_score > 50:
            indicators.append({"type": "manipulation", "score": manipulation_score})
        if panic_level > 50:
            indicators.append({"type": "panic", "score": panic_level})
        if pump_signals:
            indicators.append({"type": "pump_signals", "count": len(pump_signals)})
        
        return {
            "score": risk_score,
            "confidence": social_data.get("confidence", 70),
            "indicators": indicators,
            "panic_level": panic_level
        }
    
    def _calculate_macro_risk(self, macro_data):
        """计算宏观经济风险"""
        if not macro_data:
            return {"score": 0, "confidence": 0, "indicators": []}
        
        macro_summary = macro_data.get("macro_analysis_summary", {})
        
        # 提取影响分数
        fed_impact = macro_summary.get("fed_impact", 0)
        policy_impact = macro_summary.get("crypto_policy_impact", 0)
        sentiment = macro_summary.get("overall_sentiment", "neutral")
        
        # 计算风险分数
        base_score = (fed_impact + policy_impact) / 2
        
        # 情感调整
        sentiment_multiplier = {
            "negative": 1.3,
            "neutral": 1.0,
            "positive": 0.7
        }
        risk_score = min(base_score * sentiment_multiplier.get(sentiment, 1.0), 100)
        
        indicators = []
        if fed_impact > 40:
            indicators.append({"type": "fed_impact", "score": fed_impact})
        if policy_impact > 40:
            indicators.append({"type": "policy_impact", "score": policy_impact})
        
        key_events = macro_summary.get("key_events", [])
        for event in key_events[:2]:
            indicators.append({
                "type": "key_event",
                "title": event.get("title", "")[:50],
                "score": event.get("impact_score", 0)
            })
        
        return {
            "score": risk_score,
            "confidence": 80,  # 宏观经济数据通常置信度较高
            "indicators": indicators,
            "sentiment": sentiment
        }
    
    def _calculate_time_factor(self, time_period):
        """计算时间因素"""
        if not time_period:
            return 1.0
        
        # 检查是否在交易高峰时段
        start_hour = time_period.get("start_hour", 0)
        end_hour = time_period.get("end_hour", 0)
        
        # 交易高峰时段（UTC时间）
        peak_hours = [13, 14, 15, 16, 17]  # 亚洲下午+欧洲上午
        
        is_peak = any(start_hour <= hour <= end_hour for hour in peak_hours)
        
        return 1.2 if is_peak else 1.0
    
    def _integrate_risks(self, trade_risk, social_risk, macro_risk, time_factor):
        """整合各维度风险"""
        # 权重分配
        weights = {
            "trade": 0.35,
            "social": 0.25,
            "macro": 0.40
        }
        
        # 计算加权分数
        trade_score = trade_risk.get("score", 0) * weights["trade"]
        social_score = social_risk.get("score", 0) * weights["social"]
        macro_score = macro_risk.get("score", 0) * weights["macro"]
        
        # 应用时间因子
        raw_score = (trade_score + social_score + macro_score) * time_factor
        
        # 置信度调整
        confidence_avg = (
            trade_risk.get("confidence", 70) * weights["trade"] +
            social_risk.get("confidence", 70) * weights["social"] +
            macro_risk.get("confidence", 70) * weights["macro"]
        ) / sum(weights.values())
        
        # 最终风险分数
        final_score = min(raw_score, 100)
        
        # 确定风险等级
        risk_level = self._determine_risk_level(final_score)
        
        return {
            "score": final_score,
            "level": risk_level,
            "confidence": confidence_avg,
            "components": {
                "trade": trade_risk,
                "social": social_risk,
                "macro": macro_risk
            }
        }
    
    def _determine_risk_level(self, score):
        """确定风险等级"""
        if score >= self.risk_thresholds["high_risk"]:
            return "high"
        elif score >= self.risk_thresholds["medium_risk"]:
            return "medium"
        elif score >= self.risk_thresholds["low_risk"]:
            return "low"
        else:
            return "normal"
    
    def _detect_attack_patterns(self, trade_data, social_data, macro_data, final_risk):
        """检测攻击模式"""
        patterns = []
        
        # 检查洗盘交易
        if self._check_wash_trading_pattern(trade_data, final_risk):
            patterns.append({
                "type": "wash_trading",
                "confidence": 75,
                "description": "检测到洗盘交易特征：快速V型反转伴随高成交量"
            })
        
        # 检查大额出逃
        if self._check_capital_flight_pattern(trade_data, macro_data):
            patterns.append({
                "type": "capital_flight",
                "confidence": 80,
                "description": "检测到大额资金出逃：趋势性下跌伴随政策利空"
            })
        
        # 检查社交操纵
        if self._check_social_manipulation_pattern(social_data, trade_data):
            patterns.append({
                "type": "social_manipulation",
                "confidence": 70,
                "description": "检测到社交操纵：恐慌情绪与异常交易同步出现"
            })
        
        # 检查宏观冲击
        if self._check_macro_shock_pattern(macro_data, final_risk):
            patterns.append({
                "type": "macro_shock",
                "confidence": 85,
                "description": "检测到宏观冲击：政策变化与市场异常同时发生"
            })
        
        # 检查做空攻击（综合模式）
        short_attack = self._check_short_attack_pattern(
            trade_data, social_data, macro_data, final_risk
        )
        if short_attack:
            patterns.append(short_attack)
        
        return patterns
    
    def _check_wash_trading_pattern(self, trade_data, final_risk):
        """检查洗盘交易模式"""
        if not trade_data:
            return False
        
        anomalies = trade_data.get("anomalies", [])
        wash_count = sum(1 for a in anomalies if a.get("type") == "wash_trading")
        
        return wash_count >= 2 and final_risk["score"] > 50
    
    def _check_capital_flight_pattern(self, trade_data, macro_data):
        """检查大额出逃模式"""
        if not trade_data or not macro_data:
            return False
        
        # 交易数据中的出逃信号
        anomalies = trade_data.get("anomalies", [])
        flight_count = sum(1 for a in anomalies if a.get("type") == "capital_flight")
        
        # 宏观经济负面消息
        macro_sentiment = macro_data.get("macro_analysis_summary", {}).get("overall_sentiment", "neutral")
        
        return flight_count >= 1 and macro_sentiment == "negative"
    
    def _check_social_manipulation_pattern(self, social_data, trade_data):
        """检查社交操纵模式"""
        if not social_data:
            return False
        
        # 高操纵分数
        manipulation_score = social_data.get("manipulation_score", 0)
        panic_level = social_data.get("panic_level", 0)
        
        # 配合异常交易
        trade_anomalies = trade_data.get("anomalies", []) if trade_data else []
        
        return (manipulation_score > 60 or panic_level > 70) and len(trade_anomalies) > 0
    
    def _check_macro_shock_pattern(self, macro_data, final_risk):
        """检查宏观冲击模式"""
        if not macro_data:
            return False
        
        macro_summary = macro_data.get("macro_analysis_summary", {})
        fed_impact = macro_summary.get("fed_impact", 0)
        policy_impact = macro_summary.get("crypto_policy_impact", 0)
        
        return (fed_impact > 70 or policy_impact > 70) and final_risk["score"] > 60
    
    def _check_short_attack_pattern(self, trade_data, social_data, macro_data, final_risk):
        """检查做空攻击模式（综合多种信号）"""
        signals = []
        
        # 信号1: 交易异常 + 社交恐慌
        if trade_data and social_data:
            trade_anomalies = trade_data.get("anomalies", [])
            panic_level = social_data.get("panic_level", 0)
            if len(trade_anomalies) >= 2 and panic_level > 60:
                signals.append("异常交易+社交恐慌")
        
        # 信号2: 宏观利空 + 大额出逃
        if macro_data and trade_data:
            macro_sentiment = macro_data.get("macro_analysis_summary", {}).get("overall_sentiment", "neutral")
            anomalies = trade_data.get("anomalies", [])
            flight_count = sum(1 for a in anomalies if a.get("type") == "capital_flight")
            if macro_sentiment == "negative" and flight_count >= 1:
                signals.append("宏观利空+资金出逃")
        
        # 信号3: 高置信度异常
        if final_risk["confidence"] > 75 and final_risk["score"] > 65:
            signals.append("高置信度风险")
        
        # 如果满足多个信号，判定为做空攻击
        if len(signals) >= 2:
            return {
                "type": "short_attack",
                "confidence": min(80 + len(signals) * 5, 95),
                "description": f"检测到做空攻击模式: {' + '.join(signals)}",
                "signals": signals
            }
        
        return None
    
    def _generate_risk_report(self, trade_risk, social_risk, macro_risk, 
                             final_risk, attack_patterns, time_period):
        """生成风险评估报告"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "time_period": time_period,
            "final_risk_assessment": final_risk,
            "component_risks": {
                "trade": trade_risk,
                "social": social_risk,
                "macro": macro_risk
            },
            "attack_patterns_detected": attack_patterns,
            "recommendations": self._generate_recommendations(final_risk, attack_patterns),
            "alert_level": self._determine_alert_level(final_risk, attack_patterns)
        }
        
        return report
    
    def _generate_recommendations(self, final_risk, attack_patterns):
        """生成风控建议"""
        recommendations = []
        risk_level = final_risk.get("level", "normal")
        risk_score = final_risk.get("score", 0)
        
        # 基础建议
        if risk_level == "high":
            recommendations.append("⚠️ 高风险警报：建议立即降低仓位，设置严格止损")
            recommendations.append("监控大额转账和交易所资金流出")
        elif risk_level == "medium":
            recommendations.append("⚠️ 中等风险：建议减少高风险交易，增加对冲")
            recommendations.append("密切关注市场深度和订单簿变化")
        elif risk_level == "low":
            recommendations.append("ℹ️ 低风险：可维持当前策略，但保持警惕")
        
        # 根据攻击模式的具体建议
        for pattern in attack_patterns:
            pattern_type = pattern.get("type", "")
            
            if pattern_type == "short_attack":
                recommendations.append("🚨 检测到做空攻击风险：避免追涨，考虑反向对冲")
                recommendations.append("关注衍生品市场空头仓位变化")
            elif pattern_type == "wash_trading":
                recommendations.append("🔄 检测到洗盘交易：避免在价格剧烈波动时交易")
                recommendations.append("关注真实成交量而非总量")
            elif pattern_type == "capital_flight":
                recommendations.append("💸 检测到大额出逃：警惕流动性风险")
                recommendations.append("关注稳定币流出和交易所储备")
        
        # 根据风险分数添加量化建议
        if risk_score > 70:
            recommendations.append(f"📊 风险分数 {risk_score:.1f}：建议仓位控制在30%以下")
        elif risk_score > 50:
            recommendations.append(f"📊 风险分数 {risk_score:.1f}：建议仓位控制在50%以下")
        
        if not recommendations:
            recommendations.append("✅ 风险可控：可正常进行交易活动")
        
        return recommendations
    
    def _determine_alert_level(self, final_risk, attack_patterns):
        """确定警报级别"""
        risk_level = final_risk.get("level", "normal")
        
        # 检查是否有攻击模式
        has_attack = len(attack_patterns) > 0
        has_short_attack = any(p.get("type") == "short_attack" for p in attack_patterns)
        
        if has_short_attack:
            return "critical"
        elif risk_level == "high" and has_attack:
            return "high"
        elif risk_level == "high" or (risk_level == "medium" and has_attack):
            return "medium"
        elif risk_level == "medium" or (risk_level == "low" and has_attack):
            return "low"
        else:
            return "normal"
    
    def _generate_ai_explanation(self, report):
        """使用LLM生成风险解释"""
        risk_level = report.get("final_risk_assessment", {}).get("level", "normal")
        risk_score = report.get("final_risk_assessment", {}).get("score", 0)
        attack_patterns = report.get("attack_patterns_detected", [])
        
        prompt = f"""
作为加密货币风控专家，请解释以下风险评估：

风险等级: {risk_level}
风险分数: {risk_score}/100

检测到的攻击模式: {json.dumps(attack_patterns, ensure_ascii=False)}

请提供：
1. 简要的风险概述
2. 主要风险因素分析
3. 对交易者的具体影响
4. 市场预期（价格、波动率等）

用中文回复，简明扼要，突出重点。
"""
        
        response = self.call_llm(
            prompt, 
            system_role="你是一位专业的加密货币风险管理分析师，擅长解释复杂的市场风险。",
            temperature=0.1
        )
        
        return response if response else "AI解释生成失败"
    
    def _create_error_report(self, error_message):
        """创建错误报告"""
        return {
            "timestamp": datetime.now().isoformat(),
            "error": True,
            "error_message": error_message,
            "final_risk_assessment": {
                "score": 0,
                "level": "unknown",
                "confidence": 0
            },
            "recommendations": ["系统错误，请检查输入数据"],
            "alert_level": "normal"
        }