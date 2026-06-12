"""
Multi-Agent Bidding System
基于大模型的多智能体自动出价系统

包含三类智能体：
1. BalanceAgent - 平衡智能体：控制竞争与合作的温度参数
2. BarAgent - Bar智能体：输出竞争基准bar的调整因子
3. BiddingAgent - 出价智能体：输出出价参数的调整因子

所有智能体通过自进化机制进行学习和优化
"""

from .agents import BalanceAgent, BarAgent, BiddingAgent

__all__ = [
    'BalanceAgent',
    'BarAgent', 
    'BiddingAgent',
]
