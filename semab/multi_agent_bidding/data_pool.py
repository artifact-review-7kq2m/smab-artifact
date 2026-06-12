"""
共享数据池 - SharedDataPool
存储所有智能体可访问的公开数据，包括历史状态、出价、奖励等
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class TimeStepData:
    """单个时间步的数据"""
    timestep: int
    episode: int
    
    # 状态数据（按组存储）
    group_states: Dict[int, np.ndarray] = field(default_factory=dict)  # {group_id: mean_state}
    advertiser_states: Dict[int, Dict[int, np.ndarray]] = field(default_factory=lambda: defaultdict(dict))  # {group_id: {adv_id: state}}
    
    # 预估价值
    group_values: Dict[int, float] = field(default_factory=dict)  # {group_id: mean_value}
    advertiser_values: Dict[int, Dict[int, float]] = field(default_factory=lambda: defaultdict(dict))  # {group_id: {adv_id: value}}
    
    # 出价相关
    lambda_base: Dict[int, float] = field(default_factory=dict)  # {group_id: lambda_base}
    alpha_t: Optional[float] = None  # 温度参数调整因子
    beta_t: Dict[int, float] = field(default_factory=dict)  # {group_id: beta_t}
    gamma_t: Dict[int, float] = field(default_factory=dict)  # {group_id: gamma_t}
    
    # 计算得到的参数
    tau_t: Optional[float] = None  # 实际温度参数
    lambda_t: Dict[int, float] = field(default_factory=dict)  # {group_id: lambda_t}
    bar_lambda_t: Dict[int, float] = field(default_factory=dict)  # {group_id: bar_lambda_t}
    
    # 出价数据
    group_bids: Dict[int, float] = field(default_factory=dict)  # {group_id: group_bid}
    advertiser_bids: Dict[int, Dict[int, float]] = field(default_factory=lambda: defaultdict(dict))  # {group_id: {adv_id: bid}}
    
    # 拍卖结果
    winners: List[int] = field(default_factory=list)  # 获胜广告主ID列表
    payments: Dict[int, float] = field(default_factory=dict)  # {adv_id: payment}
    group_total_payments: Dict[int, float] = field(default_factory=dict)  # {group_id: total_payment}
    
    # 奖励
    bar_rewards: Dict[int, float] = field(default_factory=dict)  # {group_id: bar_reward}
    bidding_rewards: Dict[int, float] = field(default_factory=dict)  # {group_id: bidding_reward}
    reward_continuous: Dict[int, float] = field(default_factory=dict)  # {group_id: continuous_reward (sum of pValues)}
    
    # 累积指标（截止当前timestep）
    realAllCost: Dict[int, float] = field(default_factory=dict)  # {group_id: cumulative_cost}
    realAllConversion: Dict[int, float] = field(default_factory=dict)  # {group_id: cumulative_conversion}
    realAllValue: Dict[int, float] = field(default_factory=dict)  # {group_id: cumulative_value}
    budget_left_ratio: Dict[int, float] = field(default_factory=dict)  # {group_id: remaining_budget_ratio}
    
    # 约束条件
    budget: Dict[int, float] = field(default_factory=dict)  # {group_id: total_budget}
    cpa_constraint: Dict[int, float] = field(default_factory=dict)  # {group_id: max_cpa}
    

class SharedDataPool:
    """
    公共数据池
    存储所有历史trajectory的状态、出价、奖励等信息
    """
    
    def __init__(self, n_groups: int, tau_base: float = 2.0):
        """
        Args:
            n_groups: 广告主分组数量
            tau_base: 基准温度参数
        """
        self.n_groups = n_groups
        self.tau_base = tau_base
        
        # 存储所有时间步的数据
        self.history: List[TimeStepData] = []
        
        # 当前时间步数据
        self.current_data: Optional[TimeStepData] = None
        
        # 统计信息
        self.total_timesteps = 0
        self.total_episodes = 0
        
    def new_timestep(self, timestep: int, episode: int) -> TimeStepData:
        """创建新的时间步数据"""
        self.current_data = TimeStepData(timestep=timestep, episode=episode)
        return self.current_data
    
    def commit_timestep(self):
        """提交当前时间步数据到历史记录"""
        if self.current_data is not None:
            self.history.append(self.current_data)
            self.total_timesteps += 1
            self.current_data = None
    
    def update_group_states(self, group_id: int, mean_state: np.ndarray, 
                           advertiser_states: Dict[int, np.ndarray]):
        """更新组的状态信息"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.group_states[group_id] = mean_state
        self.current_data.advertiser_states[group_id] = advertiser_states
    
    def update_group_values(self, group_id: int, mean_value: float,
                           advertiser_values: Dict[int, float]):
        """更新组的预估价值信息"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.group_values[group_id] = mean_value
        self.current_data.advertiser_values[group_id] = advertiser_values
    
    def update_lambda_base(self, group_id: int, lambda_base: float):
        """更新GAVE预测的基准出价参数"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.lambda_base[group_id] = lambda_base
    
    def update_cumulative_metrics(self, group_id: int, 
                                 realAllCost: float,
                                 realAllConversion: float,
                                 budget: float,
                                 cpa_constraint: float,
                                 budget_left_ratio: Optional[float] = None,
                                 realAllValue: float = 0.0):
        """更新组的累积指标和约束条件"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.realAllCost[group_id] = realAllCost
        self.current_data.realAllConversion[group_id] = realAllConversion
        self.current_data.realAllValue[group_id] = realAllValue
        self.current_data.budget[group_id] = budget
        self.current_data.cpa_constraint[group_id] = cpa_constraint
        
        # 如果提供了budget_left_ratio，直接使用；否则自动计算
        if budget_left_ratio is not None:
            self.current_data.budget_left_ratio[group_id] = budget_left_ratio
        else:
            # 自动计算：(budget - realAllCost) / budget
            if budget > 0:
                self.current_data.budget_left_ratio[group_id] = max(0.0, (budget - realAllCost) / budget)
            else:
                self.current_data.budget_left_ratio[group_id] = 0.0
    
    def update_adjustment_factors(self, alpha_t: Optional[float] = None,
                                  beta_t: Optional[Dict[int, float]] = None,
                                  gamma_t: Optional[Dict[int, float]] = None):
        """更新三类智能体输出的调整因子"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        if alpha_t is not None:
            self.current_data.alpha_t = alpha_t
            self.current_data.tau_t = self.tau_base * (1 + alpha_t)
        
        if beta_t is not None:
            for group_id, beta in beta_t.items():
                self.current_data.beta_t[group_id] = beta
                if group_id in self.current_data.lambda_base:
                    self.current_data.lambda_t[group_id] = (
                        self.current_data.lambda_base[group_id] * (1 + beta)
                    )
        
        if gamma_t is not None:
            for group_id, gamma in gamma_t.items():
                self.current_data.gamma_t[group_id] = gamma
                if group_id in self.current_data.lambda_base:
                    self.current_data.bar_lambda_t[group_id] = (
                        self.current_data.lambda_base[group_id] * (1 + gamma)
                    )
    
    def update_bids(self, group_bids: Dict[int, float],
                    advertiser_bids: Dict[int, Dict[int, float]]):
        """更新出价信息"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.group_bids = group_bids
        self.current_data.advertiser_bids = advertiser_bids
    
    def update_auction_results(self, winners: List[int], 
                               payments: Dict[int, float],
                               group_total_payments: Dict[int, float]):
        """更新拍卖结果"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.winners = winners
        self.current_data.payments = payments
        self.current_data.group_total_payments = group_total_payments
    
    def update_rewards(self, bar_rewards: Dict[int, float],
                      bidding_rewards: Dict[int, float],
                      reward_continuous: Dict[int, float]):
        """更新奖励信息"""
        if self.current_data is None:
            raise ValueError("No current timestep data. Call new_timestep first.")
        
        self.current_data.bar_rewards = bar_rewards
        self.current_data.bidding_rewards = bidding_rewards
        self.current_data.reward_continuous = reward_continuous
    
    def get_recent_history(self, n_steps: int = 10) -> List[TimeStepData]:
        """获取最近n步的历史数据"""
        return self.history[-n_steps:] if len(self.history) >= n_steps else self.history
    
    def get_group_history(self, group_id: int, n_steps: int = 10) -> List[TimeStepData]:
        """获取特定组的最近历史"""
        group_history = [
            data for data in self.history 
            if group_id in data.group_states
        ]
        return group_history[-n_steps:] if len(group_history) >= n_steps else group_history
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.history:
            return {"total_timesteps": 0, "total_episodes": 0}
        
        stats = {
            "total_timesteps": self.total_timesteps,
            "total_episodes": self.total_episodes,
            "avg_alpha_t": np.mean([d.alpha_t for d in self.history if d.alpha_t is not None]),
        }
        
        # 收集所有beta和gamma值用于计算全局平均
        all_beta_values = []
        all_gamma_values = []
        
        # 计算每组的平均统计
        for group_id in range(self.n_groups):
            group_data = [d for d in self.history if group_id in d.beta_t]
            if group_data:
                group_betas = [d.beta_t[group_id] for d in group_data]
                group_gammas = [d.gamma_t[group_id] for d in group_data]
                
                stats[f"group_{group_id}_avg_beta_t"] = np.mean(group_betas)
                stats[f"group_{group_id}_avg_gamma_t"] = np.mean(group_gammas)
                stats[f"group_{group_id}_avg_reward"] = np.mean([d.bidding_rewards.get(group_id, 0) for d in group_data])
                
                # 收集到全局列表
                all_beta_values.extend(group_betas)
                all_gamma_values.extend(group_gammas)
        
        # 计算全局平均（所有group的平均）
        if all_beta_values:
            stats["avg_beta"] = np.mean(all_beta_values)
        if all_gamma_values:
            stats["avg_gamma"] = np.mean(all_gamma_values)
        
        return stats
    
    def format_for_llm_context(self, n_steps: int = 5, group_id: Optional[int] = None) -> str:
        """
        格式化历史数据为LLM可读的上下文
        
        Args:
            n_steps: 包含的历史步数
            group_id: 如果指定，只返回该组的历史；否则返回全局历史
        """
        if group_id is not None:
            history = self.get_group_history(group_id, n_steps)
        else:
            history = self.get_recent_history(n_steps)
        
        if not history:
            return "No historical data available."
        
        context_parts = []
        context_parts.append(f"Historical data from the last {len(history)} timesteps:\n")
        
        for i, data in enumerate(history, 1):
            context_parts.append(f"\n--- Timestep {data.timestep} (Episode {data.episode}) ---")
            
            if group_id is not None:
                # 组特定的历史
                if group_id in data.beta_t:
                    context_parts.append(f"Lambda_base: {data.lambda_base.get(group_id, 'N/A'):.4f}")
                    context_parts.append(f"Beta (bidding adjustment): {data.beta_t[group_id]:.4f}")
                    context_parts.append(f"Gamma (bar adjustment): {data.gamma_t.get(group_id, 'N/A'):.4f}")
                    context_parts.append(f"Lambda (actual bidding param): {data.lambda_t.get(group_id, 'N/A'):.4f}")
                    context_parts.append(f"Group payment: {data.group_total_payments.get(group_id, 0):.4f}")
                    context_parts.append(f"Bidding reward: {data.bidding_rewards.get(group_id, 0):.4f}")
                    context_parts.append(f"Bar reward: {data.bar_rewards.get(group_id, 0):.4f}")
            else:
                # 全局历史（用于BalanceAgent）
                context_parts.append(f"Alpha (temperature adjustment): {data.alpha_t if data.alpha_t is not None else 'N/A'}")
                context_parts.append(f"Tau (actual temperature): {data.tau_t if data.tau_t is not None else 'N/A'}")
                context_parts.append(f"Number of groups with bids: {len(data.beta_t)}")
                if data.group_total_payments:
                    avg_payment = np.mean(list(data.group_total_payments.values()))
                    context_parts.append(f"Average group payment: {avg_payment:.4f}")
        
        return "\n".join(context_parts)
