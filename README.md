# 加密货币异常检测与风控系统 - 整合版

本系统整合了社交媒体舆情分析、交易数据异常检测（LightGBM）以及宏观经济新闻分析，通过统一的风控 Agent 给出最终的风险识别结果。

## 1. 目录结构
- `config/`: 统一配置文件，包括时间管理 (`project_config.py`) 和 LLM 配置 (`llm_config.py`)。
- `data/`: 原始数据存放处。
  - `social/`: 存放 Reddit 评分数据。
  - `market/`: 存放 K 线原始数据和预训练模型。
  - `news/`: 存放政策新闻数据。
- `src/`: 各模块核心代码。
  - `social/`, `market/`, `macro/`: 三大子模块。
  - `risk/`: 核心风控 Agent 实现。
- `outputs/`: 运行结果输出。
  - `reports/`: 最终风控报告 JSON。
  - `logs/`: 系统运行日志。
- `main.py`: 统一启动脚本。

## 2. 环境配置
### 2.1 安装依赖
推荐使用 Python 3.10+。在项目根目录下运行：
```bash
pip install -r requirements.txt
```
*注：`requirements.txt` 已包含 pandas, numpy, lightgbm, requests, pytz 等核心库。*

### 2.2 配置 Ollama
1. 安装 [Ollama](https://ollama.com/)。
2. 启动 Ollama 服务。
3. 下载所需模型（默认使用 `qwen2.5:0.5b` 以保证低功耗运行，建议本地使用 `qwen2.5:7b`）：
   ```bash
   ollama pull qwen2.5:0.5b
   ```

## 3. 运行指南
### 3.1 时间管理与主动抓取
您可以直接在 `config/project_config.py` 文件中修改检测时间：
- `AUTO_FETCH_DATA`: **核心功能**。设为 `True` 时，系统将根据您设定的时间，自动通过 Binance API 抓取交易数据，通过 RSS 抓取新闻，并尝试抓取 Reddit 舆情。
- `DETECTION_END_TIME`: 检测的结束时刻。
- `DETECTION_START_TIME`: 系统会自动计算前 3 天，您也可以手动指定。

*注：社交舆情抓取需要您在 `.env` 文件中配置 Reddit API Key。如果未配置，系统将自动跳过抓取并使用本地缓存数据。*

### 3.2 启动系统
在项目根目录下执行：
```bash
python main.py
```
系统将自动依次运行：
1. 社交媒体舆情筛选。
2. 交易数据异常检测（识别洗盘、出逃、锚约）。
3. 宏观经济 Agent 分析。
4. **风控 Agent 综合研判**：输出最终的检测结果（如“做空攻击”）及详细文字解释。

## 4. 输出说明
最终的风控报告将保存在 `outputs/reports/final_risk_report_*.json` 中。该报告整合了：
- 异常发生的精确时段。
- 当时的舆情氛围。
- 交易异常的具体类型与得分。
- 宏观背景下的专家级解释。
