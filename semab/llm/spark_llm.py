#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
讯飞星火 LLM 客户端
基于 WebSocket 协议的异步调用实现
"""
import _thread as thread
import base64
import datetime
import hashlib
import hmac
import json
import ssl
from time import mktime
from urllib.parse import urlencode, urlparse
from wsgiref.handlers import format_date_time

import websocket  # 需要安装 websocket-client

from .llm_config import LLMConfig


class SparkLLM:
    """
    讯飞星火大模型客户端
    
    支持讯飞星火 v3.5、v3.0 等版本
    """
    
    def __init__(self, config: LLMConfig):
        """
        初始化 SparkLLM 客户端
        
        Args:
            config: LLM 配置对象
        """
        self.config = config
        self.app_id = config.app_id
        self.api_key = config.api_key
        self.api_secret = config.api_secret
        self.domain = config.domain or "generalv3.5"
        self.base_url = config.base_url or "wss://spark-api.xf-yun.com/v3.5/chat"
    
    async def aask(self, prompt: str, system_msgs: list = None, max_tokens: int = None) -> str:
        """
        异步请求 LLM（使用asyncio.to_thread包装同步调用实现真正异步）
        
        每次调用创建独立的websocket连接，支持多个Agent并发调用
        
        Args:
            prompt: 用户提示
            system_msgs: 系统消息列表（可选）
            max_tokens: 最大生成token数（可选），None表示使用config默认值
            
        Returns:
            LLM 响应文本
        """
        import asyncio
        
        # 构建消息列表
        messages = []
        if system_msgs:
            for msg in system_msgs:
                messages.append({"role": "system", "content": msg})
        messages.append({"role": "user", "content": prompt})
        
        # 在独立线程中运行websocket连接，实现真正的并发
        # 直接传递max_tokens给handler，避免修改共享的config（并发安全）
        handler = _SparkWebSocketHandler(
            messages=messages,
            config=self.config,
            max_tokens_override=max_tokens  # 独立的max_tokens，不修改共享config
        )
        # 使用asyncio.to_thread在独立线程中执行，避免阻塞事件循环
        return await asyncio.to_thread(handler.run)
    
    def ask(self, prompt: str, system_msgs: list = None) -> str:
        """
        同步请求 LLM
        
        Args:
            prompt: 用户提示
            system_msgs: 系统消息列表（可选）
            
        Returns:
            LLM 响应文本
        """
        # 构建消息列表
        messages = []
        if system_msgs:
            for msg in system_msgs:
                messages.append({"role": "system", "content": msg})
        messages.append({"role": "user", "content": prompt})
        
        # 调用同步方法
        handler = _SparkWebSocketHandler(
            messages=messages,
            config=self.config
        )
        return handler.run()


class _SparkWebSocketHandler:
    """
    讯飞星火 WebSocket 处理器（内部使用）
    """
    
    class _WsParam:
        """
        WebSocket 参数生成器
        生成符合讯飞星火鉴权规范的 URL
        """
        
        def __init__(self, app_id, api_key, api_secret, spark_url):
            self.app_id = app_id
            self.api_key = api_key
            self.api_secret = api_secret
            self.host = urlparse(spark_url).netloc
            self.path = urlparse(spark_url).path
            self.spark_url = spark_url
        
        def create_url(self):
            """生成鉴权 URL"""
            # 生成 RFC1123 格式的时间戳
            now = datetime.datetime.now()
            date = format_date_time(mktime(now.timetuple()))
            
            # 拼接签名字符串
            signature_origin = "host: " + self.host + "\n"
            signature_origin += "date: " + date + "\n"
            signature_origin += "GET " + self.path + " HTTP/1.1"
            
            # HMAC-SHA256 加密
            signature_sha = hmac.new(
                self.api_secret.encode("utf-8"),
                signature_origin.encode("utf-8"),
                digestmod=hashlib.sha256
            ).digest()
            
            signature_sha_base64 = base64.b64encode(signature_sha).decode(encoding="utf-8")
            
            authorization_origin = (
                f'api_key="{self.api_key}", '
                f'algorithm="hmac-sha256", '
                f'headers="host date request-line", '
                f'signature="{signature_sha_base64}"'
            )
            
            authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode(encoding="utf-8")
            
            # 组装鉴权参数
            v = {"authorization": authorization, "date": date, "host": self.host}
            url = self.spark_url + "?" + urlencode(v)
            return url
    
    def __init__(self, messages: list, config: LLMConfig, max_tokens_override: int = None):
        """
        初始化 WebSocket 处理器
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]
            config: LLM 配置对象
            max_tokens_override: 覆盖config中的max_token（可选）
        """
        self.messages = messages
        self.config = config
        self.response = ""  # 存储完整响应
        
        # 使用独立的max_tokens，优先使用override值，否则使用config默认值
        self.max_tokens = max_tokens_override if max_tokens_override is not None else config.max_token
        
        self.app_id = config.app_id
        self.api_key = config.api_key
        self.api_secret = config.api_secret
        self.domain = config.domain or "generalv3.5"
        self.base_url = config.base_url or "wss://spark-api.xf-yun.com/v3.5/chat"
    
    def on_message(self, ws, message):
        """处理收到的消息"""
        data = json.loads(message)
        code = data["header"]["code"]
        
        if code != 0:
            ws.close()
            error_msg = f"API 调用失败，错误码: {code}, 响应: {data}"
            print(f"❌ {error_msg}")
            return
        
        choices = data["payload"]["choices"]
        status = choices["status"]  # 0: 首个结果, 1: 中间结果, 2: 最后一个结果
        # 安全提取 content
        try:
            content = choices["text"][0]["content"]
        except (KeyError, IndexError) as e:
            # 如果没有 content 字段，尝试其他可能的字段
            if "text" in choices and len(choices["text"]) > 0:
                content = choices["text"][0].get("content", "")
            else:
                content = ""
        
        self.response += content
        
        if status == 2:
            ws.close()
    
    def on_error(self, ws, error):
        """处理错误"""
        print(f"❌ WebSocket 连接错误: {error}")
    
    def on_close(self, ws, close_status_code, close_msg):
        """处理连接关闭"""
        pass
    
    def on_open(self, ws):
        """连接建立后发送请求"""
        thread.start_new_thread(self._send, (ws,))
    
    def _send(self, ws):
        """发送请求数据"""
        data = json.dumps(self._gen_params())
        ws.send(data)
    
    def _gen_params(self):
        """生成请求参数"""
        return {
            "header": {
                "app_id": self.app_id,
                "uid": "1234"
            },
            "parameter": {
                "chat": {
                    "domain": self.domain,
                    "max_tokens": self.max_tokens,  # 使用实例的max_tokens，并发安全
                    "temperature": self.config.temperature,
                    "top_k": self.config.top_k,
                }
            },
            "payload": {
                "message": {
                    "text": self.messages
                }
            }
        }
    
    def run(self):
        """运行 WebSocket 连接"""
        ws_param = self._WsParam(
            self.app_id,
            self.api_key,
            self.api_secret,
            self.base_url
        )
        ws_url = ws_param.create_url()
        
        websocket.enableTrace(False)
        ws = websocket.WebSocketApp(
            ws_url,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close,
            on_open=self.on_open
        )
        ws.run_forever(sslopt={"cert_reqs": ssl.CERT_NONE})
        
        return self.response
