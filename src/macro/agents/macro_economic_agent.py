import json
import pandas as pd
from datetime import datetime
from .base_agent import BaseLLMAgent

class MacroEconomicAgent(BaseLLMAgent):
    """
    宏观经济分析 Agent
    专门负责分析美联储政策、宏观经济数据以及加密货币监管政策
    """
    
    def __init__(self, config=None):
        """
        初始化宏观经济 Agent
        定义美联储和加密货币政策的相关关键词
        """
        super().__init__(config)
        # 美联储相关关键词
        self.fed_keywords = [
            'fed', 'federal reserve', 'interest rate', 'rate hike',
            'monetary policy', 'jerome powell', 'inflation', 'cpi',
            'unemployment', 'jobs report', 'quantitative tightening',
            'balance sheet', 'fomc', 'dot plot'
        ]
        
        # 加密货币政策相关关键词
        self.crypto_policy_keywords = [
            'regulation', 'sec', 'cftc', 'bitcoin etf', 'crypto ban',
            'digital asset', 'stablecoin', 'cbdc', 'tax', 'aml',
            'kucoin', 'binance', 'coinbase', 'legal', 'law'
        ]
    
    def analyze(self, news_data):
        """
        主分析方法：识别宏观经济和加密货币政策事件
        :param news_data: 列表或 DataFrame，包含新闻标题和内容
        :return: 包含详细分析、得分和建议的字典
        """
        # 统一转换为 DataFrame 处理
        if isinstance(news_data, list):
            df = pd.DataFrame(news_data)
        else:
            df = news_data
        
        print(f"开始宏观经济分析，待处理新闻条数: {len(df)}")
        
        # 逐条分析新闻
        analyzed_news = []
        for idx, row in df.iterrows():
            analysis = self._analyze_single_news(row)
            analyzed_news.append(analysis)
        
        # 汇总所有分析结果
        summary = self._generate_summary(analyzed_news)
        
        return {
            "timestamp": datetime.now().isoformat(),
            "total_news": len(df),
            "analyzed_news": analyzed_news,
            "summary": summary,
            "fed_impact_score": self._calculate_fed_impact(analyzed_news),
            "crypto_policy_score": self._calculate_crypto_policy_impact(analyzed_news),
            "recommendations": self._generate_recommendations(summary)
        }
    
    def _analyze_single_news(self, news_row):
        """
        分析单条新闻：结合关键词过滤和 LLM 深度理解
        """
        title = news_row.get('title', '')
        content = news_row.get('content', '')
        
        # 1. 调用 LLM 进行深度分析
        llm_analysis = self._llm_news_analysis(title, content)
        
        # 2. 本地关键词启发式分析
        local_analysis = {
            "contains_fed_news": self._contains_fed_news(title, content),
            "contains_crypto_policy": self._contains_crypto_policy(title, content),
            "sentiment": self._analyze_sentiment(title),
            "urgency_level": self._analyze_urgency(title, content)
        }
        
        return {
            "title": title,
            "source": news_row.get('source', ''),
            "publish_time": news_row.get('publish_time', ''),
            "url": news_row.get('url', ''),
            "local_analysis": local_analysis,
            "llm_analysis": llm_analysis,
            "impact_score": self._calculate_impact_score(local_analysis, llm_analysis)
        }
    
    def _contains_fed_news(self, title, content):
        """检查是否包含美联储相关新闻"""
        text = (str(title) + " " + str(content)).lower()
        return any(keyword in text for keyword in self.fed_keywords)
    
    def _contains_crypto_policy(self, title, content):
        """检查是否包含加密货币政策新闻"""
        text = (str(title) + " " + str(content)).lower()
        return any(keyword in text for keyword in self.crypto_policy_keywords)
    
    def _analyze_sentiment(self, title):
        """基于关键词的快速情感分类"""
        negative_words = ['crash', 'drop', 'fall', 'plunge', 'sink', 'loss', 'decline', 'bear', 'risk', 'warning']
        positive_words = ['rally', 'gain', 'rise', 'surge', 'boost', 'profit', 'growth', 'bull', 'opportunity']
        
        title_lower = str(title).lower()
        neg_count = sum(1 for word in negative_words if word in title_lower)
        pos_count = sum(1 for word in positive_words if word in title_lower)
        
        if neg_count > pos_count: return "negative"
        if pos_count > neg_count: return "positive"
        return "neutral"
    
    def _analyze_urgency(self, title, content):
        """分析新闻紧急程度"""
        urgent_words = ['urgent', 'breaking', 'alert', 'warning', 'crisis', 'emergency']
        text = (str(title) + " " + str(content)).lower()
        urgent_count = sum(1 for word in urgent_words if word in text)
        
        if urgent_count >= 2: return "high"
        if urgent_count == 1: return "medium"
        return "low"
    
    def _llm_news_analysis(self, title, content):
        """
        使用 Ollama 模型进行新闻深度分析
        """
        prompt = f"""
请作为一名资深的宏观经济和加密货币市场分析师，分析以下新闻：

标题: {title}
内容: {str(content)[:500]}...

请从以下角度分析并以 JSON 格式返回：
1. category: 新闻类别（美联储政策/加密货币监管/宏观经济/其他）
2. impact_direction: 对加密货币市场的潜在影响方向（利好/利空/中性）
3. impact_level: 影响程度（高/中/低）
4. duration: 影响持续时间（短期/中期/长期）
5. key_points: 核心要点（列表）
6. market_implication: 简要的市场影响说明

JSON 格式示例：
{{
    "category": "美联储政策",
    "impact_direction": "利空",
    "impact_level": "高",
    "duration": "中期",
    "key_points": ["美联储暗示加息", "通胀压力依然存在"],
    "market_implication": "市场流动性预期收紧，对比特币等风险资产构成压力"
}}
"""
        system_role = "你是一位专业的金融分析师，只输出 JSON 格式的分析结果。"
        
        response = self.call_llm(prompt, system_role, temperature=0.1)
        return self._parse_json_response(response)
    
    def _calculate_impact_score(self, local_analysis, llm_analysis):
        """
        计算新闻的综合影响分数 (0-100)
        """
        score = 0
        # 类别权重
        if local_analysis["contains_fed_news"]: score += 30
        if local_analysis["contains_crypto_policy"]: score += 20
        
        # 情感与紧急度权重
        if local_analysis["sentiment"] == "negative": score += 15
        elif local_analysis["sentiment"] == "positive": score += 10
        if local_analysis["urgency_level"] == "high": score += 25
        
        # LLM 评估权重
        llm_level = str(llm_analysis.get("impact_level", ""))
        if "高" in llm_level: score += 30
        elif "中" in llm_level: score += 20
        elif "低" in llm_level: score += 10
        
        return min(score, 100)
    
    def _generate_summary(self, analyzed_news):
        """生成整体分析摘要"""
        if not analyzed_news: return {}
        
        fed_news = [n for n in analyzed_news if n["local_analysis"]["contains_fed_news"]]
        crypto_policy_news = [n for n in analyzed_news if n["local_analysis"]["contains_crypto_policy"]]
        
        return {
            "fed_news_count": len(fed_news),
            "crypto_policy_news_count": len(crypto_policy_news),
            "avg_impact_score": sum(n["impact_score"] for n in analyzed_news) / len(analyzed_news),
            "sentiment_distribution": {
                "positive": len([n for n in analyzed_news if n["local_analysis"]["sentiment"] == "positive"]),
                "neutral": len([n for n in analyzed_news if n["local_analysis"]["sentiment"] == "neutral"]),
                "negative": len([n for n in analyzed_news if n["local_analysis"]["sentiment"] == "negative"])
            },
            "top_news": sorted(analyzed_news, key=lambda x: x["impact_score"], reverse=True)[:3]
        }
    
    def _calculate_fed_impact(self, analyzed_news):
        """计算美联储相关影响的平均分"""
        fed_news = [n for n in analyzed_news if n["local_analysis"]["contains_fed_news"]]
        return sum(n["impact_score"] for n in fed_news) / len(fed_news) if fed_news else 0
    
    def _calculate_crypto_policy_impact(self, analyzed_news):
        """计算加密货币政策影响的平均分"""
        crypto_news = [n for n in analyzed_news if n["local_analysis"]["contains_crypto_policy"]]
        return sum(n["impact_score"] for n in crypto_news) / len(crypto_news) if crypto_news else 0
    
    def _generate_recommendations(self, summary):
        """根据摘要生成投资建议"""
        if not summary: return ["暂无数据，建议保持观察"]
        
        recs = []
        if summary.get("fed_news_count", 0) > 0:
            recs.append("美联储政策动向是当前核心驱动力，建议关注流动性变化")
        if summary.get("crypto_policy_news_count", 0) > 0:
            recs.append("监管政策进入活跃期，注意合规性风险和准入变化")
        
        sent = summary.get("sentiment_distribution", {})
        if sent.get("negative", 0) > sent.get("positive", 0):
            recs.append("市场舆情偏向悲观，操作上建议保守，关注支撑位")
        else:
            recs.append("市场情绪相对积极，可关注回调后的布局机会")
            
        return recs
