from .project_config import OLLAMA_CONFIG

class LLMConfig:
    """
    LLM 配置文件 - 统一调用全局配置
    """
    
    @staticmethod
    def get_ollama_config():
        """
        获取 Ollama 配置信息
        """
        return OLLAMA_CONFIG
