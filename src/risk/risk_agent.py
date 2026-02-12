import json
import logging
from datetime import datetime
from config.llm_config import LLMConfig
from src.macro.agents.base_agent import BaseLLMAgent

logger = logging.getLogger(__name__)

class RiskAgent(BaseLLMAgent):
    """
    风控 Agent
    核心职责：整合社交、交易、宏观三大板块报告，进行最终的攻击检测与风险评估
    """
    
    def __init__(self, config=None):
        if config is None:
            config = LLMConfig.get_ollama_config()
        super().__init__(config)
        logger.info("风控 Agent 初始化完成")

    def analyze_risk(self, 
                     time_window: dict,
                     social_sentiment: dict,
                     anomaly_report: dict,
                     macro_report: dict) -> dict:
        """
        综合分析风控风险
        """
        prompt = f"""
请作为一名资深的加密货币风控专家，对以下整合数据进行深度安全评估：

【1. 分析时段】
开始: {time_window.get('start')}
结束: {time_window.get('end')}

【2. 舆情数据 (社交媒体)】
看跌/恐慌比例: {social_sentiment.get('bearish_ratio', 'N/A')}
看涨比例: {social_sentiment.get('bullish_ratio', 'N/A')}
疑似喊单贴数: {social_sentiment.get('shill_count', 0)}
舆情摘要: {social_sentiment.get('summary', '无')}

【3. 交易异常报告 (LightGBM检测)】
识别类型: {anomaly_report.get('regime_label')}
异常得分: {anomaly_report.get('anomaly_score')}
置信区间: {anomaly_report.get('confidence_interval')}
操作映射: {json.dumps(anomaly_report.get('manipulation_proxy_mapping', {}), ensure_ascii=False)}
微观指标: {json.dumps(anomaly_report.get('microstructure_metrics', {}), ensure_ascii=False)}

【4. 宏观经济报告 (宏观Agent)】
美联储影响得分: {macro_report.get('fed_impact_score', 0)}
监管政策影响得分: {macro_report.get('crypto_policy_score', 0)}
宏观建议: {macro_report.get('recommendations', [])}

请给出最终检测结果，判断是否存在如“做空攻击”、“洗盘操纵”、“机构抛售”等风险行为，并给出完整且清晰的文字分析。

要求返回 JSON 格式：
{{
    "detection_result": "攻击类型名称",
    "risk_level": "高/中/低",
    "explanation": "详细的文字分析，需包含上述所有维度的综合论证",
    "action_recommendation": "处置建议"
}}
"""
        system_role = "你是一位专业的加密货币风控分析师，擅长从多维数据中识别复杂的操纵行为。请只输出 JSON 格式。"
        
        logger.info("正在调用 Ollama 进行风控综合分析...")
        response = self.call_llm(prompt, system_role, temperature=0.2)
        return self._parse_json_response(response)

    def analyze(self, data):
        # 实现基类的抽象方法
        return self.analyze_risk(
            data.get('time_window'),
            data.get('social_sentiment'),
            data.get('anomaly_report'),
            data.get('macro_report')
        )
