import pandas as pd
import json
from datetime import datetime, timedelta
import pytz

class NewsProcessor:
    """新闻数据处理器"""
    
    def __init__(self):
        pass
    
    def load_news_from_csv(self, filepath):
        """从CSV加载新闻数据"""
        try:
            # 读取CSV，确保正确处理空值
            df = pd.read_csv(filepath, keep_default_na=False)
            print(f"成功加载 {len(df)} 条新闻")
            return df
        except Exception as e:
            print(f"加载新闻数据失败: {e}")
            return None
    
    def preprocess_data(self, df):
        """预处理数据，确保字段类型正确"""
        # 确保所有列都是字符串类型
        for col in ['title', 'content', 'source', 'url', 'publish_time']:
            if col in df.columns:
                df[col] = df[col].astype(str).replace('nan', '').replace('None', '')
        
        # 移除完全空白的行
        df = df.dropna(subset=['title'], how='all')
        
        print(f"预处理后数据: {len(df)} 条")
        return df
    
    def filter_recent_news(self, df, hours=24):
        """过滤最近指定小时内的新闻"""
        if 'publish_time' not in df.columns:
            print("警告: 数据中没有 publish_time 列，返回所有数据")
            return df
        
        # 预处理时间数据
        df = self.preprocess_data(df)
        
        # 解析发布时间 - 修复格式问题
        try:
            df['publish_datetime'] = pd.to_datetime(df['publish_time'], errors='coerce', utc=True)
            
            # 检查转换结果
            nan_count = df['publish_datetime'].isna().sum()
            if nan_count > 0:
                print(f"警告: {nan_count} 条新闻的时间解析失败")
        except Exception as e:
            print(f"时间解析错误: {e}")
            # 尝试其他格式
            df['publish_datetime'] = pd.to_datetime(df['publish_time'], errors='coerce')
        
        # 过滤最近24小时
        cutoff_time = datetime.now(pytz.UTC) - timedelta(hours=hours)
        recent_df = df[df['publish_datetime'] >= cutoff_time].copy()
        
        print(f"过滤后得到最近{hours}小时内 {len(recent_df)} 条新闻")
        return recent_df
    
    def process_news_data(self, df, days=7):
        """处理新闻数据 - 简化版本，避免时区问题"""
        if len(df) == 0:
            print("警告: 数据为空")
            return df
        
        # 预处理数据
        df = self.preprocess_data(df)
        
        if 'publish_time' not in df.columns:
            print("警告: 数据中没有 publish_time 列")
            return df.head(50)  # 只取前50条
        
        # 尝试解析时间，但不进行时区转换
        try:
            df['parsed_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        except Exception as e:
            print(f"时间解析失败，使用原始数据: {e}")
            return df.head(50)
        
        # 按时间排序
        df = df.sort_values('parsed_time', ascending=False)
        
        # 获取最近的数据
        if days > 0:
            # 获取最新的时间戳
            latest_time = df['parsed_time'].max()
            if pd.notna(latest_time):
                cutoff_time = latest_time - pd.Timedelta(days=days)
                df = df[df['parsed_time'] >= cutoff_time].copy()
        
        print(f"处理后得到 {len(df)} 条新闻")
        return df
    
    def categorize_news(self, df):
        """对新闻进行初步分类"""
        if len(df) == 0:
            print("警告: 数据为空，无法分类")
            return df
        
        # 确保数据已经预处理
        df = self.preprocess_data(df)
        
        categories = []
        
        fed_keywords = ['fed', 'federal reserve', 'interest rate', 'fomc', 'jerome powell', 'inflation']
        crypto_keywords = ['bitcoin', 'crypto', 'blockchain', 'ethereum', 'xrp', 'solana', 'trx']
        regulation_keywords = ['regulation', 'sec', 'cftc', 'law', 'legal', 'doj', 'house', 'probe']
        market_keywords = ['market', 'price', 'trade', 'exchange', 'crash', 'rally', 'drop', 'plunge']
        
        for idx, row in df.iterrows():
            title = row.get('title', '').lower()
            content = row.get('content', '').lower()
            text = title + " " + content
            
            cat = []
            if any(kw in text for kw in fed_keywords):
                cat.append("fed_policy")
            if any(kw in text for kw in crypto_keywords):
                cat.append("crypto")
            if any(kw in text for kw in regulation_keywords):
                cat.append("regulation")
            if any(kw in text for kw in market_keywords):
                cat.append("market")
            
            categories.append(cat if cat else ["other"])
        
        df['categories'] = categories
        return df
    
    def prepare_for_agent(self, df, max_news=30):
        """为Agent准备数据格式"""
        if len(df) == 0:
            print("错误: 没有数据可供分析")
            return []
        
        # 预处理数据
        df = self.preprocess_data(df)
        
        # 限制新闻数量，避免处理太多
        df = df.head(max_news)
        
        # 准备记录
        records = []
        for _, row in df.iterrows():
            title = row.get('title', '')
            content = row.get('content', '')
            
            # 处理content字段
            if not content or content.lower() in ['nan', 'none', '']:
                content = title  # 如果没有内容，使用标题
            else:
                # 确保content是字符串且长度合适
                content_str = str(content)
                if len(content_str) > 500:
                    content = content_str[:500] + "..."
                else:
                    content = content_str
            
            record = {
                'title': str(title),
                'content': content,
                'source': str(row.get('source', 'unknown')),
                'url': str(row.get('url', '')),
                'publish_time': str(row.get('publish_time', ''))
            }
            records.append(record)
        
        print(f"准备分析 {len(records)} 条新闻")
        return records