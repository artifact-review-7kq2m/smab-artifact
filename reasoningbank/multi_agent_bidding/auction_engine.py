"""
拍卖引擎
整合AuctionNet的多广告位拍卖规则
计算个性化出价、确定获胜者、计算支付金额
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.stats import truncnorm


class AuctionEngine:
    """
    多广告位拍卖引擎
    基于AuctionNet的BiddingEnv实现
    """
    
    def __init__(
        self,
        n_slots: int = 3,
        reserve_price: float = 0.01,
        slot_coefficients: Optional[np.ndarray] = None,
        seed: int = 1
    ):
        """
        Args:
            n_slots: 广告位数量
            reserve_price: 保留价格（底价）
            slot_coefficients: 每个广告位的展示系数（影响曝光概率）
            seed: 随机种子
        """
        self.n_slots = n_slots
        self.reserve_price = reserve_price
        self.slot_coefficients = slot_coefficients or np.array([1.0, 0.8, 0.6])
        self.seed = seed
        
        np.random.seed(seed)
    
    def compute_personalized_bids(
        self,
        group_bids: Dict[int, float],  # {group_id: b_t}
        advertiser_values: Dict[int, Dict[int, float]],  # {group_id: {adv_id: value}}
        group_values: Dict[int, float],  # {group_id: mean_value}
        value_clip_range: Tuple[float, float] = (0.0, 3.0)
    ) -> Tuple[Dict[int, float], Dict[int, Dict[int, float]]]:
        """
        计算个性化出价
        
        公式：b_{l,k} = b_t * clip(A_{l,k})
        其中 A_{l,k} = v_{l,k} / v_l (价值优势)
        
        Args:
            group_bids: 每组的基准出价 b_t
            advertiser_values: 每个广告主的预估价值
            group_values: 每组的平均价值
            value_clip_range: 优势值的裁剪范围
            
        Returns:
            (group_advantages, advertiser_bids)
            - group_advantages: {group_id: {adv_id: advantage}}
            - advertiser_bids: {adv_id: bid}
        """
        group_advantages = {}
        advertiser_bids = {}
        
        for group_id, group_bid in group_bids.items():
            if group_id not in advertiser_values or group_id not in group_values:
                continue
            
            group_mean_value = group_values[group_id]
            if group_mean_value == 0:
                group_mean_value = 1e-6  # 避免除零
            
            group_advantages[group_id] = {}
            
            for adv_id, adv_value in advertiser_values[group_id].items():
                # 计算价值优势
                advantage = adv_value / group_mean_value
                
                # 裁剪到指定范围
                clipped_advantage = np.clip(advantage, value_clip_range[0], value_clip_range[1])
                
                # 计算个性化出价
                personalized_bid = group_bid * clipped_advantage
                
                group_advantages[group_id][adv_id] = clipped_advantage
                advertiser_bids[adv_id] = personalized_bid
        
        return group_advantages, advertiser_bids
    
    def run_auction(
        self,
        advertiser_bids: Dict[int, float],  # {adv_id: bid}
        advertiser_to_group: Dict[int, int],  # {adv_id: group_id}
        pv_values: Optional[Dict[int, float]] = None,  # {adv_id: pv_value}
        return_detailed: bool = False
    ) -> Dict:
        """
        运行多广告位拍卖
        
        使用二价拍卖（Generalized Second Price, GSP）规则：
        - 按出价从高到低排序
        - 前n_slots个广告主获胜
        - 每个获胜者支付下一位的出价（市场价格）
        
        Args:
            advertiser_bids: 所有广告主的出价
            advertiser_to_group: 广告主到组的映射
            pv_values: 每个广告主的真实价值（用于计算效用）
            return_detailed: 是否返回详细信息
            
        Returns:
            结果字典，包含：
            - winners: 获胜者ID列表
            - slots: {adv_id: slot_index} (1-indexed, 0表示未获胜)
            - payments: {adv_id: payment}
            - group_payments: {group_id: total_payment}
            - market_prices: 每个广告位的市场价格
            - utilities: {adv_id: utility} (value - payment)
        """
        if not advertiser_bids:
            return {
                "winners": [],
                "slots": {},
                "payments": {},
                "group_payments": {},
                "market_prices": [],
                "utilities": {}
            }
        
        # 按出价排序
        sorted_advertisers = sorted(
            advertiser_bids.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 提取广告主ID和出价
        adv_ids = [adv_id for adv_id, _ in sorted_advertisers]
        bids = [bid for _, bid in sorted_advertisers]
        
        # 确定获胜者（前n_slots个）
        n_winners = min(self.n_slots, len(adv_ids))
        winners = adv_ids[:n_winners]
        
        # 计算市场价格（每个获胜者支付下一位的出价）
        market_prices = []
        for i in range(n_winners):
            if i + 1 < len(bids):
                market_price = max(bids[i + 1], self.reserve_price)
            else:
                market_price = self.reserve_price
            market_prices.append(market_price)
        
        # 分配广告位和计算支付
        slots = {}
        payments = {}
        
        for i, adv_id in enumerate(adv_ids):
            if i < n_winners:
                # 获胜者
                slot_index = i + 1  # 1-indexed
                payment = market_prices[i]
                
                # Unsold逻辑：如果payment等于reserve_price，视为未售出
                # 这与AuctionNet的逻辑保持一致
                if payment == self.reserve_price:
                    # 视为未售出，取消该交易
                    slots[adv_id] = 0
                    payments[adv_id] = 0.0
                else:
                    slots[adv_id] = slot_index
                    payments[adv_id] = payment
            else:
                # 未获胜者
                slots[adv_id] = 0
                payments[adv_id] = 0.0
        
        # 按组汇总支付
        group_payments = {}
        for adv_id, payment in payments.items():
            if adv_id in advertiser_to_group:
                group_id = advertiser_to_group[adv_id]
                group_payments[group_id] = group_payments.get(group_id, 0.0) + payment
        
        # 计算效用（如果提供了真实价值）
        utilities = {}
        if pv_values is not None:
            for adv_id in adv_ids:
                if adv_id in pv_values:
                    value = pv_values[adv_id]
                    payment = payments.get(adv_id, 0.0)
                    # 只有获胜者才有效用
                    if adv_id in winners:
                        utilities[adv_id] = value - payment
                    else:
                        utilities[adv_id] = 0.0
        
        result = {
            "winners": winners,
            "slots": slots,
            "payments": payments,
            "group_payments": group_payments,
            "market_prices": market_prices,
            "utilities": utilities
        }
        
        if return_detailed:
            result["sorted_advertisers"] = sorted_advertisers
            result["all_bids"] = advertiser_bids
        
        return result
    
    def calculate_trca_rewards(
        self,
        group_ids: List[int],
        group_bids: Dict[int, float],
        temperature: float,
        total_value: float
    ) -> Dict[int, float]:
        """
        计算Temperature-Regularized Credit Assignment (TRCA) 奖励
        
        公式：r_TRCA_l = a_l * r_tot
        其中：a_l = exp(b_l/τ) / Σ_k exp(b_k/τ)
        
        Args:
            group_ids: 所有组的ID列表
            group_bids: 每组的出价 {group_id: bid}
            temperature: 温度参数 τ
            total_value: 总价值 r_tot
            
        Returns:
            {group_id: reward}
        """
        if temperature <= 0:
            temperature = 1e-6  # 避免除零
        
        # 计算softmax权重
        exp_terms = {}
        for group_id in group_ids:
            bid = group_bids.get(group_id, 0.0)
            exp_terms[group_id] = np.exp(bid / temperature)
        
        sum_exp = sum(exp_terms.values())
        if sum_exp == 0:
            sum_exp = 1e-6
        
        # 计算每组的奖励分配
        rewards = {}
        for group_id in group_ids:
            weight = exp_terms[group_id] / sum_exp
            rewards[group_id] = weight * total_value
        
        return rewards
    
    def calculate_rewards(
        self,
        beta_t: Dict[int, float],  # {group_id: beta}
        gamma_t: Dict[int, float],  # {group_id: gamma}
        group_payments: Dict[int, float],  # {group_id: payment}
        trca_rewards: Dict[int, float]  # {group_id: trca_reward}
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """
        计算bar agent和bidding agent的奖励
        
        Bar agent奖励: r_bar_l = z_l * p_l
        Bidding agent奖励: r_bidding_l = z_l * r_TRCA_l
        其中 z_l = 1 if β_t > γ_t else 0
        
        Args:
            beta_t: 出价智能体的调整因子
            gamma_t: bar智能体的调整因子
            group_payments: 每组的总支付
            trca_rewards: TRCA奖励
            
        Returns:
            (bar_rewards, bidding_rewards)
        """
        bar_rewards = {}
        bidding_rewards = {}
        
        for group_id in beta_t.keys():
            # 计算z（是否超过bar）
            beta = beta_t.get(group_id, 0.0)
            gamma = gamma_t.get(group_id, 0.0)
            z = 1.0 if beta > gamma else 0.0
            
            # Bar agent奖励
            payment = group_payments.get(group_id, 0.0)
            bar_rewards[group_id] = z * payment
            
            # Bidding agent奖励
            trca = trca_rewards.get(group_id, 0.0)
            bidding_rewards[group_id] = z * trca
        
        return bar_rewards, bidding_rewards


def create_advertiser_groups(
    advertiser_ids: List[int],
    n_groups: int,
    method: str = "round_robin"
) -> Dict[int, int]:
    """
    将广告主分组
    
    Args:
        advertiser_ids: 广告主ID列表
        n_groups: 分组数量
        method: 分组方法 ("round_robin", "random", "sequential")
        
    Returns:
        {adv_id: group_id}
    """
    advertiser_to_group = {}
    
    if method == "round_robin":
        for i, adv_id in enumerate(advertiser_ids):
            group_id = i % n_groups
            advertiser_to_group[adv_id] = group_id
    
    elif method == "random":
        np.random.shuffle(advertiser_ids)
        for i, adv_id in enumerate(advertiser_ids):
            group_id = i % n_groups
            advertiser_to_group[adv_id] = group_id
    
    elif method == "sequential":
        group_size = len(advertiser_ids) // n_groups
        for i, adv_id in enumerate(advertiser_ids):
            group_id = min(i // group_size, n_groups - 1)
            advertiser_to_group[adv_id] = group_id
    
    else:
        raise ValueError(f"Unknown grouping method: {method}")
    
    return advertiser_to_group


def aggregate_group_states(
    advertiser_states: Dict[int, np.ndarray],
    advertiser_to_group: Dict[int, int],
    n_groups: int
) -> Dict[int, np.ndarray]:
    """
    聚合每组广告主的状态（取均值）
    
    Args:
        advertiser_states: {adv_id: state_vector}
        advertiser_to_group: {adv_id: group_id}
        n_groups: 分组数量
        
    Returns:
        {group_id: mean_state_vector}
    """
    group_states = {i: [] for i in range(n_groups)}
    
    for adv_id, state in advertiser_states.items():
        if adv_id in advertiser_to_group:
            group_id = advertiser_to_group[adv_id]
            group_states[group_id].append(state)
    
    group_mean_states = {}
    for group_id, states in group_states.items():
        if states:
            group_mean_states[group_id] = np.mean(states, axis=0)
        else:
            # 如果组内没有广告主，使用零向量
            state_dim = len(next(iter(advertiser_states.values()))) if advertiser_states else 10
            group_mean_states[group_id] = np.zeros(state_dim)
    
    return group_mean_states


def aggregate_group_values(
    advertiser_values: Dict[int, float],
    advertiser_to_group: Dict[int, int],
    n_groups: int
) -> Dict[int, float]:
    """
    聚合每组广告主的预估价值（取均值）
    
    Args:
        advertiser_values: {adv_id: value}
        advertiser_to_group: {adv_id: group_id}
        n_groups: 分组数量
        
    Returns:
        {group_id: mean_value}
    """
    group_values_dict = {i: [] for i in range(n_groups)}
    
    for adv_id, value in advertiser_values.items():
        if adv_id in advertiser_to_group:
            group_id = advertiser_to_group[adv_id]
            group_values_dict[group_id].append(value)
    
    group_mean_values = {}
    for group_id, values in group_values_dict.items():
        if values:
            group_mean_values[group_id] = np.mean(values)
        else:
            group_mean_values[group_id] = 0.0
    
    return group_mean_values
