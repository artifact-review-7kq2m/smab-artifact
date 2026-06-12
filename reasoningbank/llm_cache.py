"""
LLM调用缓存优化器
提供缓存机制以加速重复查询，减少LLM调用成本
"""

import hashlib
import json
import logging
from typing import Any, Dict, Optional, Callable
from functools import wraps
import time

logger = logging.getLogger(__name__)


class LLMCache:
    """
    LLM调用缓存
    
    功能：
    1. 基于prompt的哈希缓存
    2. TTL (Time To Live) 支持
    3. 缓存统计
    4. 可配置的缓存大小
    """
    
    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        """
        初始化LLM缓存
        
        Args:
            max_size: 最大缓存条目数
            ttl: 缓存有效期(秒)，默认1小时
        """
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.ttl = ttl
        
        # 统计信息
        self.hits = 0
        self.misses = 0
        self.total_time_saved = 0.0
        
        logger.info(f"LLMCache initialized with max_size={max_size}, ttl={ttl}s")
    
    def _compute_hash(self, prompt: str, **kwargs) -> str:
        """
        计算prompt和参数的哈希值
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            str: 哈希值
        """
        # 将prompt和kwargs转为字符串
        content = f"{prompt}|{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, prompt: str, **kwargs) -> Optional[Any]:
        """
        从缓存获取结果
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            Optional[Any]: 缓存的结果，如果不存在或过期则返回None
        """
        cache_key = self._compute_hash(prompt, **kwargs)
        
        if cache_key in self.cache:
            entry = self.cache[cache_key]
            
            # 检查是否过期
            if time.time() - entry['timestamp'] < self.ttl:
                self.hits += 1
                self.total_time_saved += entry.get('time_cost', 0)
                logger.debug(f"Cache HIT for key: {cache_key[:8]}...")
                return entry['result']
            else:
                # 过期，删除
                del self.cache[cache_key]
                logger.debug(f"Cache entry expired: {cache_key[:8]}...")
        
        self.misses += 1
        logger.debug(f"Cache MISS for key: {cache_key[:8]}...")
        return None
    
    def set(self, prompt: str, result: Any, time_cost: float = 0, **kwargs):
        """
        设置缓存
        
        Args:
            prompt: 提示文本
            result: LLM响应结果
            time_cost: LLM调用耗时(秒)
            **kwargs: 其他参数
        """
        cache_key = self._compute_hash(prompt, **kwargs)
        
        # 如果缓存已满，删除最旧的条目（简单LRU）
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k]['timestamp'])
            del self.cache[oldest_key]
            logger.debug(f"Cache full, removed oldest entry: {oldest_key[:8]}...")
        
        self.cache[cache_key] = {
            'result': result,
            'timestamp': time.time(),
            'time_cost': time_cost
        }
        logger.debug(f"Cached result for key: {cache_key[:8]}...")
    
    def clear(self):
        """清空缓存"""
        self.cache.clear()
        logger.info("Cache cleared")
    
    def get_stats(self) -> Dict:
        """
        获取缓存统计信息
        
        Returns:
            Dict: 统计信息
        """
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0
        
        return {
            "total_requests": total_requests,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "cache_size": len(self.cache),
            "max_size": self.max_size,
            "total_time_saved_seconds": self.total_time_saved
        }
    
    def print_stats(self):
        """打印缓存统计信息"""
        stats = self.get_stats()
        print("\n" + "=" * 50)
        print("LLM Cache Statistics")
        print("=" * 50)
        print(f"Total Requests:    {stats['total_requests']}")
        print(f"Cache Hits:        {stats['hits']}")
        print(f"Cache Misses:      {stats['misses']}")
        print(f"Hit Rate:          {stats['hit_rate']:.2%}")
        print(f"Cache Size:        {stats['cache_size']}/{stats['max_size']}")
        print(f"Time Saved:        {stats['total_time_saved_seconds']:.2f}s")
        print("=" * 50 + "\n")


def cached_llm_call(cache: LLMCache):
    """
    装饰器：为LLM调用添加缓存
    
    使用示例:
        @cached_llm_call(my_cache)
        def my_llm_invoke(prompt, **kwargs):
            return llm.invoke(prompt, **kwargs)
    
    Args:
        cache: LLMCache实例
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(prompt: str, **kwargs):
            # 尝试从缓存获取
            cached_result = cache.get(prompt, **kwargs)
            if cached_result is not None:
                return cached_result
            
            # 缓存未命中，调用实际函数
            start_time = time.time()
            result = func(prompt, **kwargs)
            time_cost = time.time() - start_time
            
            # 缓存结果
            cache.set(prompt, result, time_cost, **kwargs)
            
            return result
        
        return wrapper
    return decorator


# 全局缓存实例（可选）
_global_cache = None

def get_global_cache(max_size: int = 1000, ttl: int = 3600) -> LLMCache:
    """
    获取全局缓存实例（单例模式）
    
    Args:
        max_size: 最大缓存大小
        ttl: 缓存有效期(秒)
        
    Returns:
        LLMCache: 全局缓存实例
    """
    global _global_cache
    if _global_cache is None:
        _global_cache = LLMCache(max_size=max_size, ttl=ttl)
    return _global_cache
