import json
import requests
import re
from abc import ABC, abstractmethod

class BaseLLMAgent(ABC):
    """
    基础 LLM Agent 类
    负责与 Ollama 进行交互，提供通用的 LLM 调用接口
    """
    
    def __init__(self, config=None):
        """
        初始化 Agent
        :param config: 配置字典，包含 Ollama 的相关配置
        """
        self.config = config or {}
        
    def call_llm(self, prompt, system_role=None, temperature=0.1):
        """
        调用 LLM 接口 (仅支持 Ollama)
        :param prompt: 用户提示词
        :param system_role: 系统角色设定
        :param temperature: 生成温度
        :return: 模型返回的字符串内容
        """
        return self._call_ollama(prompt, system_role, temperature)

    def _call_ollama(self, prompt, system_role, temperature):
        """
        调用本地 Ollama 接口
        :param prompt: 用户提示词
        :param system_role: 系统角色设定
        :param temperature: 生成温度
        :return: 模型生成的文本内容
        """
        base_url = self.config.get('base_url', 'http://localhost:11434')
        model = self.config.get('model', 'qwen2.5:0.5b')
        
        print(f"正在调用 Ollama 模型: {model}...")
        
        url = f"{base_url}/api/chat"
        
        # 构建消息列表
        messages = []
        if system_role:
            messages.append({"role": "system", "content": system_role})
        messages.append({"role": "user", "content": prompt})
        
        # 构建请求数据
        data = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 1000  # 限制生成长度
            }
        }
        
        try:
            # 发送 POST 请求到 Ollama API
            response = requests.post(url, json=data, timeout=self.config.get('timeout', 120))
            if response.status_code == 200:
                result = response.json()
                content = result.get('message', {}).get('content', '')
                return content
            else:
                print(f"Ollama API 返回错误: {response.status_code}")
                return None
        except requests.exceptions.Timeout:
            print("Ollama 调用超时，请检查服务状态或增加超时时间")
            return None
        except Exception as e:
            print(f"Ollama 调用发生异常: {e}")
            return None
    
    def _parse_json_response(self, response_text):
        """
        解析 LLM 返回的 JSON 响应
        支持直接解析和从 Markdown 代码块中提取
        :param response_text: 模型返回的原始文本
        :return: 解析后的字典对象
        """
        if not response_text:
            return {}
        
        try:
            # 1. 尝试直接解析
            return json.loads(response_text)
        except json.JSONDecodeError:
            try:
                # 2. 尝试从 Markdown 代码块中提取 JSON
                json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(1))
                
                # 3. 尝试匹配最外层的花括号
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(0))
            except Exception as e:
                print(f"JSON 解析失败: {e}")
        
        # 如果解析失败，返回原始文本
        return {"raw_response": response_text}
    
    @abstractmethod
    def analyze(self, data):
        """
        分析数据的方法，子类必须实现此方法
        :param data: 待分析的数据
        """
        pass
