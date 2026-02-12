# 项目改动记录文档 (Change Log)

本文件记录了在系统整合过程中对原始代码所做的所有修改。

## 1. 全局配置与时间管理
- **新增 `config/project_config.py`**:
  - 实现了统一的时间管理模块。
  - 定义了 `DETECTION_START_TIME` 和 `DETECTION_END_TIME`。
  - 统一了各模块的相对路径（`PATHS`）。
  - 统一了 Ollama 调用配置。
- **修改 `config/llm_config.py`**:
  - 将配置项重定向至 `project_config.py`，删除了分散的硬编码。

## 2. 交易数据模块 (Market Module)
- **修改 `src/market/hybrid_detector.py`**:
  - 优化了 `detect_batch` 方法，使其能接收指定的时间窗口。
  - 确保输出符合指定的 JSON 结构，包含 `regime_label`, `anomaly_score`, `manipulation_proxy_mapping` 等字段。
- **修改 `src/market/rule_engine.py`**:
  - 确保标签与描述完全一致：洗盘交易 (PumpDump)、大额出逃 (Distribution/Liquidity_Shock)、价格锚约 (Anchoring_Regime)。

## 3. 宏观经济模块 (Macro Module)
- **整合 `Get_crypto_news` 与 `Macroeconomy_Agent`**:
  - 将爬虫输出路径统一至 `data/news/news_7days.csv`。
  - 修改 `main.py` 逻辑，使其能够自动读取爬虫生成的最新数据。
- **Ollama 调用统一**:
  - 将 `MacroEconomicAgent` 的初始化参数修改为引用全局 `OLLAMA_CONFIG`。

## 4. 社交新闻模块 (Social Module)
- **数据对接**:
  - 实现了基于 `reddit_posts_hourly.csv` 的自动时段过滤。
  - 提取了 `prob_bearish` (恐慌情绪)、`shill_suspect` (诱导性语言/喊单) 指标。

## 5. 风控 Agent 模块 (新增)
- **新增 `src/risk/risk_agent.py`**:
  - 实现了 `RiskAgent` 类。
  - 设计了多维数据整合 Prompt，能够综合分析时段、舆情、交易、宏观四类报告。
  - 实现了基于 JSON 的结构化风险输出。

## 6. 系统调度
- **新增根目录 `main.py`**:
  - 实现了全链路的自动化调度。
  - 解决了分立运行的问题，实现了数据流的闭环传递。
  - 添加了详尽的日志记录功能。

## 7. 路径与环境
- **相对路径转换**:
  - 所有模块内的 `os.path` 或 `Path` 调用均已转换为基于项目根目录的相对路径。
- **依赖整合**:
  - 整合了三个模块的 `requirements.txt`。
