"""
拍卖引擎 - 完全基于AuctionNet的拍卖规则
实现广告位拍卖，确定赢家和支付（支持多slot）
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.stats import truncnorm


@dataclass
class AuctionResult:
    """单次拍卖结果（多slot版本，与AuctionNet完全一致）"""
    # 每个广告主的结果
    xi: Dict[int, int]  # {advertiser_id: xi} 是否赢得slot (0 or 1)
    slot: Dict[int, int]  # {advertiser_id: slot_number} 赢得的slot编号 (1,2,3 or 0)
    cost: Dict[int, float]  # {advertiser_id: cost} 支付金额
    is_exposed: Dict[int, int]  # {advertiser_id: exposure} 是否曝光 (0 or 1)
    conversion_action: Dict[int, int]  # {advertiser_id: conversion} 是否转化 (0 or 1)
    values: Dict[int, float]  # {advertiser_id: true_value} 真实转化价值
    least_winning_cost: float  # 最低中标成本（第4高价）


class AuctionEngine:
    """
    拍卖引擎 - 完全对齐AuctionNet
    
    实现GSP多slot拍卖（3个广告位）
    - 前3名出价者获胜
    - 支付第二价格（slot1支付第2高价，slot2支付第3高价，slot3支付第4高价）
    - 曝光概率：slot1=1.0, slot2=0.8, slot3=0.6
    - 转化基于truncnorm采样的真实value + binomial采样
    """
    
    def __init__(
        self,
        reserve_pv_price: float = 0.01,
        num_slots: int = 3,
        seed: int = 1
    ):
        """
        Args:
            reserve_pv_price: 底价（最低支付价格）
            num_slots: 广告位数量（与AuctionNet一致：3）
            seed: 随机种子（与AuctionNet一致：1）
        """
        self.reserve_pv_price = reserve_pv_price
        self.num_slots = num_slots
        self.slot_coefficients = np.array([1.0, 0.8, 0.6])  # 与AuctionNet完全一致
        self.rng = np.random.RandomState(seed)
        # truncnorm截断范围（与AuctionNet一致）
        self.trunc_value_low = 1.0
        self.trunc_value_high = 0.01
    
    def run_auction(
        self,
        bids: Dict[int, float],
        values: Dict[int, float],
        budgets: Dict[int, float],
        value_sigmas: Optional[Dict[int, float]] = None
    ) -> Optional[AuctionResult]:
        """
        运行单次拍卖（完全对齐AuctionNet的simulate_ad_bidding逻辑）
        
        Args:
            bids: {advertiser_id: bid_price}
            values: {advertiser_id: pValue}
            budgets: {advertiser_id: remaining_budget}
            value_sigmas: {advertiser_id: pValueSigma}
            
        Returns:
            AuctionResult or None（如果没有有效出价）
        """
        if value_sigmas is None:
            value_sigmas = {}
        
        # 过滤出价有效且预算充足的广告主
        valid_bidders = []
        adv_ids = []
        for adv_id, bid in bids.items():
            if bid > 0 and budgets.get(adv_id, 0) > 0:
                valid_bidders.append(bid)
                adv_ids.append(adv_id)
        
        if len(valid_bidders) == 0:
            return None
        
        # 转换为numpy数组以便向量化操作（与AuctionNet一致）
        bids_array = np.array(valid_bidders)
        n_bidders = len(bids_array)
        
        # 1. 获取排序后的出价和市场价格（与AuctionNet._get_sorted_bids_and_market_prices一致）
        sorted_bid_indices = np.argsort(-bids_array)[:self.num_slots]
        sorted_bids = -np.sort(-bids_array)[:self.num_slots + 1]
        
        # 市场价格：第2到第4高的出价
        if len(sorted_bids) > self.num_slots:
            market_prices = sorted_bids[1:self.num_slots + 1]
        else:
            # 出价者不足4个，补齐
            market_prices = np.zeros(self.num_slots)
            if len(sorted_bids) > 1:
                market_prices[:len(sorted_bids)-1] = sorted_bids[1:]
        
        # 底价保护
        market_prices[market_prices < self.reserve_pv_price] = self.reserve_pv_price
        
        # 2. 分配slot和xi（与AuctionNet._assign_slots_and_xi一致）
        slot_dict = {}
        xi_dict = {}
        for adv_id in adv_ids:
            slot_dict[adv_id] = 0
            xi_dict[adv_id] = 0
        
        for slot_idx, bid_idx in enumerate(sorted_bid_indices):
            if slot_idx < len(adv_ids):
                adv_id = adv_ids[bid_idx]
                slot_dict[adv_id] = slot_idx + 1  # slot编号1,2,3
                xi_dict[adv_id] = 1
        
        # 3. 计算成本（与AuctionNet._calculate_cost一致）
        cost_dict = {}
        for adv_id in adv_ids:
            slot_num = slot_dict[adv_id]
            if slot_num > 0:
                cost_dict[adv_id] = market_prices[slot_num - 1]
            else:
                cost_dict[adv_id] = 0.0
        
        # 4. 计算曝光（与AuctionNet._calculate_exposure + _enforce_slot_continuity一致）
        is_exposed_dict = {}
        for adv_id in adv_ids:
            slot_num = slot_dict[adv_id]
            if slot_num > 0:
                prob = self.slot_coefficients[slot_num - 1]
                is_exposed_dict[adv_id] = self.rng.binomial(n=1, p=prob)
            else:
                is_exposed_dict[adv_id] = 0
        
        # 强制slot连续性：如果slot2未曝光，则slot3也不曝光
        slot2_exposed = any(is_exposed_dict.get(aid, 0) == 0 and slot_dict.get(aid, 0) == 2 for aid in adv_ids)
        if slot2_exposed:
            for adv_id in adv_ids:
                if slot_dict.get(adv_id, 0) == 3:
                    is_exposed_dict[adv_id] = 0
        
        # 5. 生成真实value（与AuctionNet._generate_values_matrix一致）
        values_dict = {}
        for adv_id in adv_ids:
            pvalue = values.get(adv_id, 0.0)
            pvalue_sigma = value_sigmas.get(adv_id, 0.0)
            
            if pvalue_sigma > 0:
                a_standardized = -2 * self.trunc_value_low
                b_standardized = 2 * self.trunc_value_high
                true_value = truncnorm.rvs(
                    a_standardized, b_standardized,
                    loc=pvalue, scale=pvalue_sigma,
                    random_state=self.rng
                )
                true_value = np.clip(true_value, 0, 1)
            else:
                true_value = pvalue
            
            values_dict[adv_id] = true_value
        
        # 6. 计算转化（与AuctionNet._calculate_conversion_action一致）
        conversion_dict = {}
        for adv_id in adv_ids:
            true_value = values_dict[adv_id]
            is_exposed = is_exposed_dict.get(adv_id, 0)
            
            conversion_action = self.rng.binomial(n=1, p=np.clip(true_value, 0, 1))
            conversion_dict[adv_id] = conversion_action * is_exposed
        
        # 7. 处理未售出slot（与AuctionNet._handle_unsold_slots一致）
        for adv_id in adv_ids:
            if cost_dict.get(adv_id, 0) == self.reserve_pv_price:
                xi_dict[adv_id] = 0
                slot_dict[adv_id] = 0
                cost_dict[adv_id] = 0.0
                is_exposed_dict[adv_id] = 0
                conversion_dict[adv_id] = 0
        
        # least_winning_cost: 第4高价（最低中标成本）
        least_winning_cost = market_prices[-1]
        
        return AuctionResult(
            xi=xi_dict,
            slot=slot_dict,
            cost=cost_dict,
            is_exposed=is_exposed_dict,
            conversion_action=conversion_dict,
            values=values_dict,
            least_winning_cost=least_winning_cost
        )
    
    def run_timestep_auctions(
        self,
        traffic_data: pd.DataFrame,
        advertiser_bids: Dict[int, Dict[int, float]],
        remaining_budgets: Dict[int, float]
    ) -> Dict[str, any]:
        """
        运行一个时间步内所有展示机会的拍卖（多slot版本）
        
        Args:
            traffic_data: 当前时间步的traffic数据
            advertiser_bids: {advertiser_id: {pv_index: bid_price}}
            remaining_budgets: {advertiser_id: remaining_budget}
            
        Returns:
            拍卖结果汇总
        """
        results = {
            'pv_results': [],  # 每个展示机会的结果
            'advertiser_stats': {},  # 每个广告主的统计
            'total_social_welfare': 0.0,  # 社会福利（总价值）
            'total_platform_revenue': 0.0  # 平台收入（总支付）
        }
        
        # 初始化广告主统计
        for adv_id in advertiser_bids.keys():
            results['advertiser_stats'][adv_id] = {
                'total_cost': 0.0,
                'total_value': 0.0,
                'total_conversions': 0,
                'win_count': 0,
                'total_bids': 0,
                'total_exposure': 0
            }
        
        # 获取所有展示机会
        pv_indices = traffic_data['pvIndex'].unique()
        
        # 为每个展示机会运行拍卖
        for pv_idx in pv_indices:
            # 获取该展示机会的数据
            pv_data = traffic_data[traffic_data['pvIndex'] == pv_idx]
            
            # 收集所有广告主对该展示的出价和价值
            adv_ids = pv_data['advertiserNumber'].astype(int).values
            pvalues = pv_data['pValue'].values
            # 尝试获取pValueSigma（如果数据中有）
            if 'pValueSigma' in pv_data.columns:
                pvalue_sigmas = pv_data['pValueSigma'].values
            else:
                pvalue_sigmas = np.zeros_like(pvalues)
            
            bids = {}
            values = {}
            value_sigmas = {}
            
            for adv_id, pvalue, pvalue_sigma in zip(adv_ids, pvalues, pvalue_sigmas):
                # 获取该广告主对该展示的出价
                if adv_id in advertiser_bids and pv_idx in advertiser_bids[adv_id]:
                    bid = advertiser_bids[adv_id][pv_idx]
                    bids[adv_id] = bid
                    values[adv_id] = pvalue
                    value_sigmas[adv_id] = pvalue_sigma
                    
                    results['advertiser_stats'][adv_id]['total_bids'] += 1
            
            # 运行拍卖
            auction_result = self.run_auction(bids, values, remaining_budgets, value_sigmas)
            
            if auction_result:
                # 处理每个参与的广告主
                for adv_id in bids.keys():
                    xi = auction_result.xi.get(adv_id, 0)
                    cost = auction_result.cost.get(adv_id, 0.0)
                    is_exposed = auction_result.is_exposed.get(adv_id, 0)
                    conversion = auction_result.conversion_action.get(adv_id, 0)
                    true_value = auction_result.values.get(adv_id, 0.0)
                    
                    if xi > 0:  # 赢得了slot
                        # 更新预算（只有实际曝光才扣费）
                        if is_exposed:
                            actual_cost = cost
                            remaining_budgets[adv_id] -= actual_cost
                            remaining_budgets[adv_id] = max(remaining_budgets[adv_id], 0)
                        else:
                            actual_cost = 0.0
                        
                        # 更新统计
                        stats = results['advertiser_stats'][adv_id]
                        stats['total_cost'] += actual_cost
                        stats['total_value'] += true_value if is_exposed else 0.0
                        stats['total_conversions'] += conversion
                        stats['win_count'] += 1
                        stats['total_exposure'] += is_exposed
                        
                        # 更新总体指标
                        results['total_social_welfare'] += true_value if is_exposed else 0.0
                        results['total_platform_revenue'] += actual_cost
                
                # 记录展示结果（汇总所有赢家）
                winners = {adv_id: {
                    'slot': auction_result.slot.get(adv_id, 0),
                    'cost': auction_result.cost.get(adv_id, 0.0),
                    'is_exposed': auction_result.is_exposed.get(adv_id, 0),
                    'conversion': auction_result.conversion_action.get(adv_id, 0),
                    'value': auction_result.values.get(adv_id, 0.0)
                } for adv_id in bids.keys() if auction_result.xi.get(adv_id, 0) > 0}
                
                if winners:
                    results['pv_results'].append({
                        'pv_index': pv_idx,
                        'winners': winners,
                        'least_winning_cost': auction_result.least_winning_cost
                    })
        
        return results


def calculate_individual_bids(
    traffic_data: pd.DataFrame,
    advertiser_lambdas: Dict[int, float]
) -> Dict[int, Dict[int, float]]:
    """
    根据lambda计算每个广告主对每个展示机会的出价
    
    公式：bid^e_{l,k} = lambda_{l,k} * pValue^e_{l,k}
    
    Args:
        traffic_data: traffic数据
        advertiser_lambdas: {advertiser_id: lambda_value}
        
    Returns:
        {advertiser_id: {pv_index: bid_price}}
    """
    advertiser_bids = {}
    
    for adv_id, lambda_val in advertiser_lambdas.items():
        adv_data = traffic_data[traffic_data['advertiserNumber'] == adv_id]
        
        # 向量化操作：避免iterrows()
        pv_indices = adv_data['pvIndex'].astype(int).values
        pvalues = adv_data['pValue'].values
        bids = lambda_val * pvalues
        
        # 使用字典推导式构建pv_bids
        pv_bids = {int(pv_idx): float(bid) for pv_idx, bid in zip(pv_indices, bids)}
        
        advertiser_bids[adv_id] = pv_bids
    
    return advertiser_bids


def main():
    """测试拍卖引擎（多slot版本）"""
    # 创建拍卖引擎
    engine = AuctionEngine(seed=1)
    
    # 模拟一次简单拍卖（多slot）
    print("="*60)
    print("Test 1: Multi-slot auction with 5 bidders (3 slots)")
    print("="*60)
    
    bids = {0: 0.5, 1: 0.8, 2: 0.6, 3: 0.7, 4: 0.4}
    values = {0: 0.01, 1: 0.015, 2: 0.012, 3: 0.013, 4: 0.008}
    value_sigmas = {0: 0.001, 1: 0.002, 2: 0.001, 3: 0.0015, 4: 0.0008}
    budgets = {i: 100.0 for i in range(5)}
    
    result = engine.run_auction(bids, values, budgets, value_sigmas)
    
    if result:
        print(f"\nAuction results:")
        print(f"Least winning cost: ${result.least_winning_cost:.4f}")
        print(f"\nWinners:")
        for adv_id in bids.keys():
            if result.xi.get(adv_id, 0) > 0:
                print(f"  Advertiser {adv_id}:")
                print(f"    - Slot: {result.slot[adv_id]}")
                print(f"    - Cost: ${result.cost[adv_id]:.4f}")
                print(f"    - Exposed: {result.is_exposed[adv_id]}")
                print(f"    - Converted: {result.conversion_action[adv_id]}")
                print(f"    - True value: {result.values[adv_id]:.6f}")
    else:
        print("No valid auction (all bids at reserve price)")
    
    # 模拟一个时间步的多次拍卖
    print("\n" + "="*60)
    print("Test 2: Multiple auctions in one timestep (multi-slot)")
    print("="*60)
    
    # 创建模拟的traffic数据
    n_advertisers = 10
    n_pvs = 20
    
    traffic_records = []
    for adv_id in range(n_advertisers):
        for pv_idx in range(n_pvs):
            traffic_records.append({
                'advertiserNumber': adv_id,
                'pvIndex': pv_idx,
                'pValue': np.random.uniform(0.001, 0.01),
                'pValueSigma': np.random.uniform(0.0001, 0.001)
            })
    
    traffic_df = pd.DataFrame(traffic_records)
    
    # 生成lambdas和bids
    advertiser_lambdas = {i: np.random.uniform(5, 15) for i in range(n_advertisers)}
    advertiser_bids = calculate_individual_bids(traffic_df, advertiser_lambdas)
    
    # 初始预算
    budgets = {i: 100.0 for i in range(n_advertisers)}
    
    # 运行拍卖
    results = engine.run_timestep_auctions(traffic_df, advertiser_bids, budgets)
    
    print(f"\nTotal auctions: {len(results['pv_results'])}")
    print(f"Total social welfare: ${results['total_social_welfare']:.4f}")
    print(f"Total platform revenue: ${results['total_platform_revenue']:.4f}")
    
    print("\nAdvertiser statistics:")
    print(f"{'ID':<4} {'Wins':<6} {'Expos':<6} {'Cost':<10} {'Value':<10} {'Conv':<6} {'ROI':<8}")
    print("-" * 70)
    
    for adv_id in sorted(results['advertiser_stats'].keys()):
        stats = results['advertiser_stats'][adv_id]
        roi = (stats['total_value'] / stats['total_cost'] - 1) * 100 if stats['total_cost'] > 0 else 0
        
        print(f"{adv_id:<4} {stats['win_count']:<6} {stats['total_exposure']:<6} "
              f"${stats['total_cost']:<9.4f} ${stats['total_value']:<9.6f} "
              f"{stats['total_conversions']:<6} {roi:>6.1f}%")


if __name__ == "__main__":
    main()
