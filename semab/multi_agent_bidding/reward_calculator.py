"""
奖励计算模块
为三类智能体计算训练奖励
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


class RewardCalculator:
    """
    奖励计算器
    
    为三类智能体计算奖励：
    1. BalanceAgent: 无明确奖励，通过整体系统表现评估
    2. BarAgent: r_bar = z * p_l，其中 z = 1 if β_t > γ_t else 0
    3. BiddingAgent: r_bidding = z * r_TRCA，其中 r_TRCA = a_l * r_tot
    """
    
    def __init__(self):
        pass
    
    def calculate_bar_agent_rewards(
        self,
        groups: Dict[int, List[int]],
        beta_t: Dict[int, float],
        gamma_t: Dict[int, float],
        group_payments: Dict[int, float]
    ) -> Dict[int, float]:
        """
        计算Bar Agent的奖励
        
        公式：r_bar_l = z_l * p_l
        其中：z_l = 1 if β_t > γ_t else 0
              p_l 是群组l的总支付
        
        Args:
            groups: {group_id: [advertiser_ids]}
            beta_t: {group_id: beta_value}
            gamma_t: {group_id: gamma_value}
            group_payments: {group_id: total_payment}
            
        Returns:
            {group_id: reward}
        """
        rewards = {}
        
        for group_id in groups.keys():
            # 判断β > γ
            beta = beta_t.get(group_id, 0)
            gamma = gamma_t.get(group_id, 0)
            z = 1.0 if beta > gamma else 0.0
            
            # 获取群组支付
            p_l = group_payments.get(group_id, 0.0)
            
            # 计算奖励
            reward = z * p_l
            rewards[group_id] = reward
        
        return rewards
    
    def calculate_bidding_agent_rewards(
        self,
        groups: Dict[int, List[int]],
        beta_t: Dict[int, float],
        gamma_t: Dict[int, float],
        group_continuous_rewards: Dict[int, float],
        tau_t: float
    ) -> Dict[int, float]:
        """
        计算Bidding Agent的奖励
        
        公式：r_bidding_l = z_l * r_TRCA_l
        其中：z_l = 1 if β_t > γ_t else 0
              r_TRCA_l = a_l * r_tot
              a_l = exp(p_l / τ) / Σ_k exp(p_k / τ)  (温度调节的信用分配)
              r_tot = Σ_l p_l  (总的连续奖励，即社会福利)
        
        Args:
            groups: {group_id: [advertiser_ids]}
            beta_t: {group_id: beta_value}
            gamma_t: {group_id: gamma_value}
            group_continuous_rewards: {group_id: p_l} (群组的连续奖励/价值)
            tau_t: 温度参数
            
        Returns:
            {group_id: reward}
        """
        # 计算每个群组的z值
        z_values = {}
        for group_id in groups.keys():
            beta = beta_t.get(group_id, 0)
            gamma = gamma_t.get(group_id, 0)
            z_values[group_id] = 1.0 if beta > gamma else 0.0
        
        # 计算温度调节的信用分配系数 a_l
        # a_l = exp(p_l / τ) / Σ_k exp(p_k / τ)
        p_values = list(group_continuous_rewards.values())
        group_ids = list(group_continuous_rewards.keys())
        
        # 为了数值稳定性，先减去最大值
        p_max = max(p_values) if p_values else 0
        exp_values = [np.exp((p - p_max) / (tau_t + 1e-10)) for p in p_values]
        sum_exp = sum(exp_values)
        
        a_values = {}
        for i, group_id in enumerate(group_ids):
            a_values[group_id] = exp_values[i] / (sum_exp + 1e-10)
        
        # 计算总奖励
        r_tot = sum(p_values)
        
        # 计算每个群组的TRCA奖励
        r_trca = {}
        for group_id in groups.keys():
            a_l = a_values.get(group_id, 0)
            r_trca[group_id] = a_l * r_tot
        
        # 计算最终奖励（乘以z）
        rewards = {}
        for group_id in groups.keys():
            z_l = z_values.get(group_id, 0)
            rewards[group_id] = z_l * r_trca.get(group_id, 0)
        
        return rewards
    
    def calculate_balance_agent_feedback(
        self,
        social_welfare: float,
        platform_revenue: float,
        target_ratio: float = 0.5
    ) -> Dict[str, float]:
        """
        计算Balance Agent的反馈信号
        
        虽然Balance Agent没有明确的奖励函数，但可以通过系统指标评估其表现：
        - 社会福利（总价值）
        - 平台收入（总支付）
        - 两者的比例
        
        目标：平衡社会福利和平台收入
        
        Args:
            social_welfare: 社会福利（总价值）
            platform_revenue: 平台收入（总支付）
            target_ratio: 目标收入/福利比例
            
        Returns:
            反馈指标字典
        """
        ratio = platform_revenue / (social_welfare + 1e-10)
        
        # 计算偏差
        ratio_deviation = abs(ratio - target_ratio)
        
        # 计算平衡分数（越接近target_ratio越好）
        balance_score = 1.0 - min(ratio_deviation / target_ratio, 1.0)
        
        return {
            'social_welfare': social_welfare,
            'platform_revenue': platform_revenue,
            'revenue_ratio': ratio,
            'target_ratio': target_ratio,
            'ratio_deviation': ratio_deviation,
            'balance_score': balance_score  # 0-1之间，1最好
        }
    
    def aggregate_group_statistics(
        self,
        auction_results: Dict[str, any],
        groups: Dict[int, List[int]]
    ) -> Dict[int, Dict[str, float]]:
        """
        聚合群组统计数据
        
        Args:
            auction_results: 拍卖引擎返回的结果
            groups: {group_id: [advertiser_ids]}
            
        Returns:
            {group_id: {
                'total_payment': float,
                'total_value': float,
                'total_conversions': int,
                'win_count': int
            }}
        """
        advertiser_stats = auction_results['advertiser_stats']
        
        group_stats = {}
        for group_id, advertiser_ids in groups.items():
            total_payment = 0.0
            total_value = 0.0
            total_conversions = 0
            win_count = 0
            
            for adv_id in advertiser_ids:
                if adv_id in advertiser_stats:
                    stats = advertiser_stats[adv_id]
                    total_payment += stats['total_cost']
                    total_value += stats['total_value']
                    total_conversions += stats['total_conversions']
                    win_count += stats['win_count']
            
            group_stats[group_id] = {
                'total_payment': total_payment,
                'total_value': total_value,
                'total_conversions': total_conversions,
                'win_count': win_count
            }
        
        return group_stats


def main():
    """测试奖励计算器"""
    calculator = RewardCalculator()
    
    # 模拟数据
    groups = {
        0: [0, 1, 2],
        1: [3, 4, 5],
        2: [6, 7, 8]
    }
    
    beta_t = {0: 0.2, 1: 0.15, 2: 0.1}
    gamma_t = {0: 0.15, 1: 0.18, 2: 0.08}
    
    group_payments = {0: 50.0, 1: 30.0, 2: 40.0}
    group_values = {0: 100.0, 1: 80.0, 2: 90.0}
    
    tau_t = 2.0
    
    # 测试Bar Agent奖励
    print("="*60)
    print("Bar Agent Rewards")
    print("="*60)
    
    bar_rewards = calculator.calculate_bar_agent_rewards(
        groups, beta_t, gamma_t, group_payments
    )
    
    for group_id in sorted(bar_rewards.keys()):
        beta = beta_t[group_id]
        gamma = gamma_t[group_id]
        payment = group_payments[group_id]
        reward = bar_rewards[group_id]
        
        print(f"\nGroup {group_id}:")
        print(f"  β_t = {beta:.3f}, γ_t = {gamma:.3f}")
        print(f"  β > γ: {beta > gamma}")
        print(f"  Payment: ${payment:.2f}")
        print(f"  Reward: ${reward:.2f}")
    
    # 测试Bidding Agent奖励
    print("\n" + "="*60)
    print("Bidding Agent Rewards (TRCA)")
    print("="*60)
    
    bidding_rewards = calculator.calculate_bidding_agent_rewards(
        groups, beta_t, gamma_t, group_values, tau_t
    )
    
    total_value = sum(group_values.values())
    
    for group_id in sorted(bidding_rewards.keys()):
        beta = beta_t[group_id]
        gamma = gamma_t[group_id]
        value = group_values[group_id]
        reward = bidding_rewards[group_id]
        
        print(f"\nGroup {group_id}:")
        print(f"  β_t = {beta:.3f}, γ_t = {gamma:.3f}")
        print(f"  β > γ: {beta > gamma}")
        print(f"  Value (p_l): ${value:.2f}")
        print(f"  Reward: ${reward:.2f}")
        print(f"  Share of total: {reward/total_value*100:.1f}%")
    
    print(f"\nTotal value (r_tot): ${total_value:.2f}")
    print(f"Sum of rewards: ${sum(bidding_rewards.values()):.2f}")
    
    # 测试Balance Agent反馈
    print("\n" + "="*60)
    print("Balance Agent Feedback")
    print("="*60)
    
    social_welfare = sum(group_values.values())
    platform_revenue = sum(group_payments.values())
    
    feedback = calculator.calculate_balance_agent_feedback(
        social_welfare, platform_revenue, target_ratio=0.5
    )
    
    print(f"\nSocial Welfare: ${feedback['social_welfare']:.2f}")
    print(f"Platform Revenue: ${feedback['platform_revenue']:.2f}")
    print(f"Revenue Ratio: {feedback['revenue_ratio']:.3f}")
    print(f"Target Ratio: {feedback['target_ratio']:.3f}")
    print(f"Deviation: {feedback['ratio_deviation']:.3f}")
    print(f"Balance Score: {feedback['balance_score']:.3f}")


if __name__ == "__main__":
    main()
