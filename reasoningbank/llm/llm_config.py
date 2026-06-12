#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 配置类
支持多种 LLM 提供商的配置
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel


class LLMType(Enum):
    """LLM 类型枚举"""
    OPENAI = "openai"
    SPARK = "spark"  # 讯飞星火
    ANTHROPIC = "anthropic"
    ZHIPUAI = "zhipuai"
    QIANFAN = "qianfan"  # 百度千帆
    DASHSCOPE = "dashscope"  # 阿里灵积
    
    def __missing__(self, key):
        return self.OPENAI


class LLMConfig(BaseModel):
    """
    LLM 配置类
    
    适用于各种 LLM API 的通用配置
    """
    # 基础配置
    api_key: str = "sk-"
    api_type: LLMType = LLMType.OPENAI
    base_url: str = "https://api.openai.com/v1"
    api_version: Optional[str] = None
    
    model: Optional[str] = None
    
    # 讯飞星火专用配置
    app_id: Optional[str] = None
    api_secret: Optional[str] = None
    domain: Optional[str] = None  # generalv3.5, generalv3, etc.
    
    # 生成参数
    max_token: int = 8192
    temperature: float = 0.5
    top_p: float = 1.0
    top_k: int = 4
    timeout: int = 60
    
    class Config:
        use_enum_values = True
