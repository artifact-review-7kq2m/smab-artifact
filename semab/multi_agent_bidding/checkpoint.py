"""
训练检查点管理
支持保存和加载智能体记忆，实现断点续训
"""

import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
from collections import deque


class CheckpointManager:
    """训练检查点管理器"""
    
    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save_checkpoint(
        self,
        period_idx: int,
        balance_agent: Any,
        bar_agents: Dict[int, Any],
        bidding_agents: Dict[int, Any],
        total_social_welfare: float,
        total_platform_revenue: float,
        training_history: list
    ) -> str:
        """
        保存训练检查点
        
        Args:
            period_idx: 当前完成的 period 索引
            balance_agent: BalanceAgent 对象
            bar_agents: {group_id: BarAgent} 字典
            bidding_agents: {group_id: BiddingAgent} 字典
            total_social_welfare: 累积社会福利
            total_platform_revenue: 累积平台收入
            training_history: 训练历史记录
            
        Returns:
            checkpoint_path: 检查点文件路径
        """
        checkpoint_data = {
            'period_idx': period_idx,
            'total_social_welfare': total_social_welfare,
            'total_platform_revenue': total_platform_revenue,
            'training_history': training_history,
            
            # 保存 BalanceAgent 的状态
            'balance_agent': {
                'decision_history': getattr(balance_agent, 'decision_history', []),
                'best_experiences': getattr(balance_agent, 'best_experiences', [])
            },
            
            # 保存每个 BarAgent 的状态
            'bar_agents': {
                group_id: {
                    'memory': list(getattr(agent, 'memory', [])),
                    'decision_history': agent.decision_history,
                    'best_experiences': getattr(agent, 'best_experiences', [])
                }
                for group_id, agent in bar_agents.items()
            },
            
            # 保存每个 BiddingAgent 的状态
            'bidding_agents': {
                group_id: {
                    'memory': list(getattr(agent, 'memory', [])),
                    'decision_history': agent.decision_history,
                    'best_experiences': getattr(agent, 'best_experiences', [])
                }
                for group_id, agent in bidding_agents.items()
            }
        }
        
        # 保存为 pickle 文件（支持复杂对象）
        checkpoint_path = self.checkpoint_dir / f"checkpoint_period_{period_idx}.pkl"
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        # 同时保存一个 JSON 版本（便于查看）
        json_path = self.checkpoint_dir / f"checkpoint_period_{period_idx}.json"
        
        # 计算该period的决策参数统计
        period_history = [h for h in training_history if h.get('period', 0) == period_idx]
        
        import numpy as np
        avg_alpha = np.mean([h['alpha_t'] for h in period_history]) if period_history else 0
        avg_tau = np.mean([h['tau_t'] for h in period_history]) if period_history else 0
        
        # beta和gamma是字典，需要特殊处理
        all_beta = []
        all_gamma = []
        for h in period_history:
            beta = h.get('beta_t', {})
            gamma = h.get('gamma_t', {})
            if isinstance(beta, dict):
                all_beta.extend(beta.values())
            if isinstance(gamma, dict):
                all_gamma.extend(gamma.values())
        
        avg_beta = np.mean(all_beta) if all_beta else 0
        avg_gamma = np.mean(all_gamma) if all_gamma else 0
        
        json_data = {
            'period_idx': period_idx,
            'total_social_welfare': total_social_welfare,
            'total_platform_revenue': total_platform_revenue,
            'num_training_history': len(training_history),
            # 修复: 使用reasoning_bank.get_memory_count()而不是getattr(agent, 'memory')
            'balance_agent_memory_size': balance_agent.reasoning_bank.get_memory_count() if hasattr(balance_agent, 'reasoning_bank') and balance_agent.reasoning_bank else 0,
            'bar_agents_memory_size': {k: (v.reasoning_bank.get_memory_count() if hasattr(v, 'reasoning_bank') and v.reasoning_bank else 0) for k, v in bar_agents.items()},
            'bidding_agents_memory_size': {k: (v.reasoning_bank.get_memory_count() if hasattr(v, 'reasoning_bank') and v.reasoning_bank else 0) for k, v in bidding_agents.items()},
            # 新增：决策参数统计
            'avg_alpha': float(avg_alpha),
            'avg_beta': float(avg_beta),
            'avg_gamma': float(avg_gamma),
            'avg_tau': float(avg_tau)
        }
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        print(f"✓ Checkpoint saved: {checkpoint_path}")
        print(f"  Period: {period_idx}")
        print(f"  Social Welfare: {total_social_welfare:.2f}")
        print(f"  Platform Revenue: {total_platform_revenue:.2f}")
        
        return str(checkpoint_path)
    
    def load_checkpoint(self, period_idx: int) -> Optional[Dict[str, Any]]:
        """
        加载训练检查点
        
        Args:
            period_idx: 要加载的 period 索引
            
        Returns:
            checkpoint_data: 检查点数据，如果不存在返回 None
        """
        checkpoint_path = self.checkpoint_dir / f"checkpoint_period_{period_idx}.pkl"
        
        if not checkpoint_path.exists():
            return None
        
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        print(f"✓ Checkpoint loaded: {checkpoint_path}")
        print(f"  Period: {checkpoint_data['period_idx']}")
        print(f"  Social Welfare: {checkpoint_data['total_social_welfare']:.2f}")
        print(f"  Platform Revenue: {checkpoint_data['total_platform_revenue']:.2f}")
        
        return checkpoint_data
    
    def restore_agent_state(
        self,
        checkpoint_data: Dict[str, Any],
        balance_agent: Any,
        bar_agents: Dict[int, Any],
        bidding_agents: Dict[int, Any]
    ):
        """
        恢复所有智能体的状态
        
        Args:
            checkpoint_data: 检查点数据
            balance_agent: BalanceAgent 对象
            bar_agents: BarAgent 字典 {group_id: agent}
            bidding_agents: BiddingAgent 字典 {group_id: agent}
        """
        # 恢复 BalanceAgent
        balance_data = checkpoint_data['balance_agent']
        if hasattr(balance_agent, 'memory') and 'memory' in balance_data:
            balance_agent.memory = deque(balance_data['memory'], maxlen=balance_agent.memory.maxlen)
        balance_agent.decision_history = balance_data['decision_history']
        if 'best_experiences' in balance_data and hasattr(balance_agent, 'best_experiences'):
            balance_agent.best_experiences = balance_data['best_experiences']
        
        # 恢复 BarAgents
        for group_id, agent_data in checkpoint_data['bar_agents'].items():
            agent = bar_agents[int(group_id)]
            if hasattr(agent, 'memory') and 'memory' in agent_data:
                agent.memory = deque(agent_data['memory'], maxlen=agent.memory.maxlen)
            agent.decision_history = agent_data['decision_history']
            if 'best_experiences' in agent_data and hasattr(agent, 'best_experiences'):
                agent.best_experiences = agent_data['best_experiences']
        
        # 恢复 BiddingAgents
        for group_id, agent_data in checkpoint_data['bidding_agents'].items():
            agent = bidding_agents[int(group_id)]
            if hasattr(agent, 'memory') and 'memory' in agent_data:
                agent.memory = deque(agent_data['memory'], maxlen=agent.memory.maxlen)
            agent.decision_history = agent_data['decision_history']
            if 'best_experiences' in agent_data and hasattr(agent, 'best_experiences'):
                agent.best_experiences = agent_data['best_experiences']
    
    def list_checkpoints(self) -> list:
        """列出所有可用的检查点"""
        checkpoints = sorted(self.checkpoint_dir.glob("checkpoint_period_*.pkl"))
        return [
            {
                'period': int(cp.stem.split('_')[-1]),
                'path': str(cp),
                'size_mb': cp.stat().st_size / (1024 * 1024)
            }
            for cp in checkpoints
        ]
    
    def get_latest_checkpoint(self) -> Optional[int]:
        """获取最新的检查点 period 索引"""
        checkpoints = self.list_checkpoints()
        if not checkpoints:
            return None
        return max(cp['period'] for cp in checkpoints)
