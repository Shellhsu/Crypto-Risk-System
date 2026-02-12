import os
import sys
import logging
import json
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path

# 添加搜索路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), ".")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src/macro/crawler")))

from config.project_config import DETECTION_START_TIME, DETECTION_END_TIME, LOOKBACK_CONFIG, PATHS, OLLAMA_CONFIG, AUTO_FETCH_DATA
from src.market.data_processor import DataProcessor
from src.market.hybrid_detector import HybridDetector
from src.macro.processors.news_processor import NewsProcessor
from src.macro.agents.macro_economic_agent import MacroEconomicAgent
from src.risk.risk_agent import RiskAgent

# 导入抓取模块
from src.market.fetch_binance import fetch_kline_data
from src.social.fetch_reddit import fetch_posts as fetch_reddit_posts, aggregate_by_hour as aggregate_reddit_by_hour
from src.macro.crawler.coindesk_rss import crawl as crawl_news

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(PATHS["logs"] / "system_main.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("MainSystem")

def run_social_module(start_time, end_time):
    """
    1. 社交新闻板块 - 获取评分数据
    """
    logger.info(">>> 正在分析社交舆情...")
    if not PATHS["social_data"].exists():
        logger.warning(f"未找到社交数据文件: {PATHS['social_data']}，跳过该模块")
        return {"bearish_ratio": 0.5, "bullish_ratio": 0.5, "shill_count": 0, "summary": "数据缺失"}
    
    df = pd.read_csv(PATHS["social_data"])
    df['hour'] = pd.to_datetime(df['hour'], utc=True)
    start_time_utc = pd.Timestamp(start_time).tz_localize('UTC')
    end_time_utc = pd.Timestamp(end_time).tz_localize('UTC')
    
    mask = (df['hour'] >= start_time_utc) & (df['hour'] <= end_time_utc)
    df_filtered = df.loc[mask]
    
    if df_filtered.empty:
        return {"bearish_ratio": 0.5, "bullish_ratio": 0.5, "shill_count": 0, "summary": "时段内无数据"}
    
    res = {
        "bearish_ratio": round(df_filtered['prob_bearish'].mean(), 4),
        "bullish_ratio": round(df_filtered['prob_bullish'].mean(), 4),
        "shill_count": int(df_filtered['shill_suspect'].sum()),
        "summary": " | ".join(df_filtered['title'].iloc[0].split(" | ")[:3]) if isinstance(df_filtered['title'].iloc[0], str) else ""
    }
    return res

def run_market_module(start_time, end_time):
    """
    2. 交易数据板块 - 识别异常
    """
    logger.info(">>> 正在分析交易异常...")
    processor = DataProcessor()
    detector = HybridDetector()
    
    try:
        detector.load_model(str(PATHS["market_model"]))
    except:
        logger.error("未找到市场模型文件")
        return []

    # 优先加载抓取的文件，如果没有则尝试按月寻找
    market_fetch_file = PATHS["market_raw"] / f"BTCUSDT-fetch-{start_time.strftime('%Y%m%d')}.csv"
    if market_fetch_file.exists():
        file_path = market_fetch_file
    else:
        month_str = start_time.strftime("%Y-%m")
        file_path = PATHS["market_raw"] / f"BTCUSDT-1m-{month_str}.csv"
    
    if not file_path.exists():
        backtest_files = list(PATHS["market_raw"].glob("*.csv"))
        if not backtest_files: return []
        file_path = backtest_files[0]

    logger.info(f"使用交易数据文件: {file_path.name}")
    df_raw = pd.read_csv(file_path)
    if 'open_time' in df_raw.columns:
        df_raw['datetime'] = pd.to_datetime(df_raw['open_time'], unit='ms')
    
    df_processed = processor.preprocess_data(df_raw)
    market_start = start_time - LOOKBACK_CONFIG['market']
    df_target = df_processed[(df_processed['datetime'] >= market_start) & (df_processed['datetime'] <= end_time)]
    
    if df_target.empty:
        logger.error(f"在文件 {file_path.name} 中未找到对应时段数据")
        return []
        
    results = detector.detect_batch(df_target)
    df_final = results[results['datetime'] >= start_time]
    reports = detector.generate_json_reports(df_final)
    detector.save_reports(reports, filename=f"market_report_{start_time.strftime('%Y%m%d')}.json")
    
    return reports

def run_macro_module(start_time, end_time):
    """
    3. 政策新闻模块 - 宏观分析
    """
    logger.info(">>> 正在进行宏观经济分析...")
    processor = NewsProcessor()
    agent = MacroEconomicAgent(OLLAMA_CONFIG)
    
    if not PATHS["news_data"].exists():
        logger.warning("未找到新闻数据")
        return {"fed_impact_score": 0, "crypto_policy_score": 0, "recommendations": ["数据缺失"]}

    df = processor.load_news_from_csv(str(PATHS["news_data"]))
    news_for_analysis = processor.prepare_for_agent(df, max_news=5)
    
    try:
        return agent.analyze(news_for_analysis)
    except Exception as e:
        logger.error(f"宏观分析失败: {e}")
        return {"fed_impact_score": 0, "crypto_policy_score": 0, "recommendations": ["分析异常"]}

def main():
    logger.info("==========================================")
    logger.info("   加密货币异常检测与风控系统 - 统一运行平台   ")
    logger.info("==========================================")
    
    start_dt = datetime.strptime(DETECTION_START_TIME, "%Y-%m-%d %H:%M:%S")
    end_dt = datetime.strptime(DETECTION_END_TIME, "%Y-%m-%d %H:%M:%S")
    
    logger.info(f"检测时段设定: {DETECTION_START_TIME} 至 {DETECTION_END_TIME}")

    # 0. 主动获取数据
    if AUTO_FETCH_DATA:
        logger.info(">>> 正在根据设定时间主动获取在线数据...")
        
        # A. 抓取交易数据
        try:
            market_fetch_start = start_dt - LOOKBACK_CONFIG['market']
            market_file_name = f"BTCUSDT-fetch-{start_dt.strftime('%Y%m%d')}.csv"
            market_save_path = PATHS["market_raw"] / market_file_name
            fetch_kline_data("BTCUSDT", "1m", market_fetch_start, end_dt, str(market_save_path))
        except Exception as e:
            logger.warning(f"交易数据在线抓取失败: {e}")
        
        # B. 抓取社交舆情
        try:
            social_fetch_start = start_dt - LOOKBACK_CONFIG['social']
            s_start_utc = social_fetch_start.replace(tzinfo=timezone.utc)
            s_end_utc = end_dt.replace(tzinfo=timezone.utc)
            
            df_social_raw = fetch_reddit_posts(s_start_utc, s_end_utc)
            if not df_social_raw.empty:
                df_social_hourly = aggregate_reddit_by_hour(df_social_raw)
                df_social_hourly.to_csv(PATHS["social_data"], index=False)
                logger.info(f"社交数据已更新: {PATHS['social_data']}")
        except Exception as e:
            logger.warning(f"社交数据在线抓取失败 (请检查 API Key): {e}")

        # C. 抓取宏观新闻
        try:
            news_days = (datetime.now() - start_dt).days + 7
            crawl_news(days=max(news_days, 7))
            records = []
            jsonl_path = Path("src/macro/output/news_7days.jsonl")
            if jsonl_path.exists():
                with open(jsonl_path, encoding="utf-8") as f:
                    for line in f: records.append(json.loads(line))
                pd.DataFrame(records).to_csv(PATHS["news_data"], index=False)
                logger.info(f"新闻数据已更新: {PATHS['news_data']}")
        except Exception as e:
            logger.warning(f"新闻数据在线抓取失败: {e}")

    # 1. 运行分析
    social_res = run_social_module(start_dt, end_dt)
    market_reports = run_market_module(start_dt, end_dt)
    macro_res = run_macro_module(start_dt, end_dt)

    # 2. 风控研判
    logger.info(">>> 正在整合数据并调用风控 Agent...")
    risk_agent = RiskAgent(OLLAMA_CONFIG)
    final_results = []
    
    if not market_reports:
        dummy_anomaly = {"regime_label": "Normal", "anomaly_score": 0.1, "confidence_interval": [0, 0.2], "manipulation_proxy_mapping": {}, "microstructure_metrics": {}}
        final_risk = risk_agent.analyze_risk({"start": DETECTION_START_TIME, "end": DETECTION_END_TIME}, social_res, dummy_anomaly, macro_res)
        final_results.append(final_risk)
    else:
        sorted_reports = sorted(market_reports, key=lambda x: x['market_regime_report']['anomaly_score'], reverse=True)
        for report in sorted_reports[:3]:
            final_risk = risk_agent.analyze_risk(report['time_window'], social_res, report, macro_res)
            final_results.append({"window": report['time_window'], "risk_analysis": final_risk})

    # 3. 输出报告
    output_file = PATHS["reports"] / f"final_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    logger.info(f"!!! 最终风控报告已生成: {output_file}")
    
    print("\n" + "="*50)
    print("最终风控检测结论:")
    for idx, item in enumerate(final_results):
        risk = item.get('risk_analysis', item)
        print(f"[{idx+1}] 结果: {risk.get('detection_result')} (风险等级: {risk.get('risk_level')})")
        print(f"    分析: {risk.get('explanation')[:150]}...")
    print("="*50)

if __name__ == "__main__":
    main()
