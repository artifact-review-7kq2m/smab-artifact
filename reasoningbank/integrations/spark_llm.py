"""
讯飞星火 LLM 客户端包装器
支持 GPU 加速的云端推理
"""

from reasoningbank.llm import SparkLLM as BaseSparkLLM, LLMConfig, LLMType


class SparkLLMClient:
    """
    讯飞星火 LLM 客户端
    
    自动使用云端 GPU 进行推理加速
    """
    
    def __init__(
        self,
        app_id: str,
        api_key: str,
        api_secret: str,
        domain: str = "generalv3.5",
        base_url: str = "wss://spark-api.xf-yun.com/v3.5/chat"
    ):
        """
        初始化讯飞星火 LLM 客户端
        
        Args:
            app_id: 讯飞开放平台应用ID
            api_key: API密钥
            api_secret: API密钥
            domain: 模型域（generalv3.5, generalv3, etc.）
            base_url: WebSocket API地址
        """
        # 创建 LLMConfig
        self.config = LLMConfig(
            api_type=LLMType.SPARK,
            app_id=app_id,
            api_key=api_key,
            api_secret=api_secret,
            domain=domain,
            base_url=base_url
        )
        
        # 创建 SparkLLM 实例
        self.llm = BaseSparkLLM(self.config)
        
        self.app_id = app_id
        self.domain = domain
    
    async def aask(self, prompt: str, system_prompt: str = None, max_tokens: int = None) -> str:
        """
        异步请求 LLM
        
        Args:
            prompt: 用户提示
            system_prompt: 系统提示（可选）
            max_tokens: 最大生成token数（可选）
            
        Returns:
            LLM 响应文本
        """
        system_msgs = [system_prompt] if system_prompt else []
        
        # 如果指定了 max_tokens，临时修改配置
        if max_tokens is not None:
            original_max_token = self.config.max_token
            self.config.max_token = max_tokens
            try:
                response = await self.llm.aask(prompt, system_msgs=system_msgs)
            finally:
                # 恢复原始配置
                self.config.max_token = original_max_token
            return response
        else:
            response = await self.llm.aask(prompt, system_msgs=system_msgs)
            return response
    
    def ask(self, prompt: str, system_msgs: list = None, max_tokens: int = None) -> str:
        """
        同步请求 LLM（兼容 ReasoningBank distill 接口）
        
        Args:
            prompt: 用户提示
            system_msgs: 系统消息列表（可选）
            max_tokens: 最大生成token数（可选），如果不指定则使用配置中的默认值
            
        Returns:
            LLM 响应文本
        """
        # 如果指定了 max_tokens，临时修改配置
        if max_tokens is not None:
            original_max_token = self.config.max_token
            self.config.max_token = max_tokens
            try:
                result = self.llm.ask(prompt, system_msgs=system_msgs)
            finally:
                # 恢复原始配置
                self.config.max_token = original_max_token
            return result
        else:
            # 直接调用底层 SparkLLM 的同步 ask 方法
            return self.llm.ask(prompt, system_msgs=system_msgs)
    
    def invoke(self, prompt: str, max_tokens: int = None) -> str:
        """
        同步调用 LLM（兼容 LangChain 接口）
        
        这是 ask() 的别名，为了兼容 LangChain 风格的代码。
        功能完全相同，最终都调用讯飞星火 WebSocket API。
        
        Args:
            prompt: 用户提示
            max_tokens: 最大生成token数（可选）
            
        Returns:
            LLM 响应文本
        """
        return self.ask(prompt, max_tokens=max_tokens)
    
    async def ainvoke(self, prompt: str, max_tokens: int = None) -> str:
        """
        异步调用 LLM（兼容 LangChain 接口）
        
        Args:
            prompt: 用户提示
            max_tokens: 最大生成token数（可选）
            
        Returns:
            LLM 响应文本
        """
        return await self.aask(prompt, max_tokens=max_tokens)
    
    async def acall(self, prompt: str) -> str:
        """
        异步调用 LLM（兼容旧接口）
        
        Args:
            prompt: 用户提示
            
        Returns:
            LLM 响应文本
        """
        return await self.aask(prompt)
    
    def __call__(self, prompt: str) -> str:
        """
        同步调用 LLM（阻塞调用，不推荐）
        
        Args:
            prompt: 用户提示
            
        Returns:
            LLM 响应文本
        """
        import asyncio
        try:
            # 尝试获取当前事件循环
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已经在运行循环中，创建新任务
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, self.aask(prompt))
                    return future.result()
            else:
                # 否则直接运行
                return asyncio.run(self.aask(prompt))
        except Exception:
            # 如果出错，创建新的事件循环
            return asyncio.run(self.aask(prompt))
    
    def __repr__(self):
        return f"SparkLLMClient(app_id={self.app_id}, domain={self.domain})"
