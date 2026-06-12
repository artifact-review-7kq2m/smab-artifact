"""
LLM 模块 - 独立的大语言模型接口
支持讯飞星火等多种 LLM API
"""

from .llm_config import LLMConfig, LLMType
from .spark_llm import SparkLLM

__all__ = ['LLMConfig', 'LLMType', 'SparkLLM']
