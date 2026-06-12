"""
Trajectory转换器 - 增量版本
训练过程中逐步构建trajectory数据
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from collections import defaultdict


class TrajectoryConverter:
    """增量构建trajectory数据"""
    
    def __init__(self, num_timesteps: int = 48):
        self.num_timesteps = num_timesteps
        self.history = defaultdict(lambda: {
            'timestep_volumes': [],
            'avg_bid': [],
            'avg_leastWinningCost': [],
            'avg_pValue': [],
            'avg_conversionAction': [],
            'avg_xi': [],
        })
    
    def reset_for_period(self, delivery_period_index: int):
        """重置新period的历史数据"""
        keys = [k for k in self.history.keys() if k[0] == delivery_period_index]
        for key in keys:
            del self.history[key]
    
    def convert_traffic_to_state(self, traffic_df, period_idx, timestep_idx):
        """步骤1: 从traffic转换为state"""
        current_data = traffic_df[
            (traffic_df['deliveryPeriodIndex'] == period_idx) &
            (traffic_df['timeStepIndex'] == timestep_idx)
        ].copy()
        
        records = []
        for adv_num in current_data['advertiserNumber'].unique():
            adv_data = current_data[current_data['advertiserNumber'] == adv_num]
            
            budget = adv_data['budget'].iloc[0]
            cpa = adv_data['CPAConstraint'].iloc[0]
            adv_cat = adv_data['advertiserCategoryIndex'].iloc[0]
            remaining = adv_data['remainingBudget'].iloc[0]
            is_end = adv_data['isEnd'].iloc[0]
            
            pValue_agg = adv_data['pValue'].mean()
            volume = len(adv_data)
            
            hist_key = (period_idx, int(adv_num))
            hist = self.history[hist_key]
            
            historical_volume = sum(hist['timestep_volumes'])
            last_3_volumes = sum(hist['timestep_volumes'][-3:]) if hist['timestep_volumes'] else 0
            
            timeleft = (self.num_timesteps - timestep_idx) / self.num_timesteps
            bgtleft = remaining / budget if budget > 0 else 0.0
            
            state = (
                timeleft, bgtleft,
                np.mean(hist['avg_bid']) if hist['avg_bid'] else 0.0,
                np.mean(hist['avg_bid'][-3:]) if hist['avg_bid'] else 0.0,
                np.mean(hist['avg_leastWinningCost']) if hist['avg_leastWinningCost'] else 0.0,
                np.mean(hist['avg_pValue']) if hist['avg_pValue'] else 0.0,
                np.mean(hist['avg_conversionAction']) if hist['avg_conversionAction'] else 0.0,
                np.mean(hist['avg_xi']) if hist['avg_xi'] else 0.0,
                np.mean(hist['avg_leastWinningCost'][-3:]) if hist['avg_leastWinningCost'] else 0.0,
                np.mean(hist['avg_pValue'][-3:]) if hist['avg_pValue'] else 0.0,
                np.mean(hist['avg_conversionAction'][-3:]) if hist['avg_conversionAction'] else 0.0,
                np.mean(hist['avg_xi'][-3:]) if hist['avg_xi'] else 0.0,
                pValue_agg,
                volume,
                last_3_volumes,
                historical_volume
            )
            
            done = 1 if timestep_idx == self.num_timesteps - 1 or is_end == 1.0 else 0
            
            records.append({
                'deliveryPeriodIndex': period_idx,
                'advertiserNumber': int(adv_num),
                'advertiserCategoryIndex': adv_cat,
                'budget': budget,
                'CPAConstraint': cpa,
                'timeStepIndex': timestep_idx,
                'state': state,
                'done': done,
                'action': None,
                'reward': None,
                'reward_continuous': None,
                'realAllCost': None,
                'realAllConversion': None
            })
        
        return pd.DataFrame(records)
    
    def fill_rewards_from_traffic(self, trajectory_df, traffic_df, period_idx, timestep_idx):
        """步骤4: 从完整traffic计算reward - 向量化优化版本（无循环）"""
        trajectory_df = trajectory_df.copy()

        # ─────────────────────────────────────────────────────────────────────────
        # 第 1 步：筛选当前时间步的 traffic 数据
        # ─────────────────────────────────────────────────────────────────────────
        current_traffic = traffic_df[
            (traffic_df['deliveryPeriodIndex'] == period_idx) &
            (traffic_df['timeStepIndex'] == timestep_idx)
        ]

        # ─────────────────────────────────────────────────────────────────────────
        # 第 2 步：计算每个广告主的 reward（向量化）
        # ─────────────────────────────────────────────────────────────────────────
        # 2a. 筛选出曝光的记录
        exposed_traffic = current_traffic[current_traffic['isExposed'] == 1.0]

        # 2b. 按广告主分组，计算聚合指标
        if len(exposed_traffic) > 0:
            reward_stats = exposed_traffic.groupby('advertiserNumber').agg({
                'conversionAction': 'sum',  # reward
                'pValue': 'sum'  # reward_continuous
            }).rename(columns={
                'conversionAction': 'reward',
                'pValue': 'reward_continuous'
            })
        else:
            reward_stats = pd.DataFrame(columns=['reward', 'reward_continuous'])

        # ─────────────────────────────────────────────────────────────────────────
        # 第 3 步：计算每个广告主的历史统计（向量化）
        # ─────────────────────────────────────────────────────────────────────────
        if len(current_traffic) > 0:
            adv_stats = current_traffic.groupby('advertiserNumber').agg({
                'bid': 'mean',
                'leastWinningCost': 'mean',
                'pValue': 'mean',
                'conversionAction': 'mean',
                'xi': 'mean'
            })

            # 计算每个广告主的流量数量
            adv_volumes = current_traffic.groupby('advertiserNumber').size()
        else:
            adv_stats = pd.DataFrame()
            adv_volumes = pd.Series()

        # ─────────────────────────────────────────────────────────────────────────
        # 第 4 步：✅ 向量化更新 trajectory_df（核心优化，无循环）
        # ─────────────────────────────────────────────────────────────────────────
        mask_ts = trajectory_df['timeStepIndex'] == timestep_idx
        trajectory_df_ts = trajectory_df[mask_ts]

        # 4a. ✅ 使用 pandas.map() 向量化映射 reward
        #     优点：O(1) 时间复杂度，无循环
        #     vs 原方法：O(N) 循环，每次都要创建 boolean mask
        trajectory_df.loc[mask_ts, 'reward'] = trajectory_df_ts['advertiserNumber'].map(
            reward_stats.get('reward', pd.Series())
        ).fillna(0.0)

        trajectory_df.loc[mask_ts, 'reward_continuous'] = trajectory_df_ts['advertiserNumber'].map(
            reward_stats.get('reward_continuous', pd.Series())
        ).fillna(0.0)

        # 4b. ✅ 向量化更新历史统计（仍需1次循环，但只循环distinct广告主数量）
        #         而不是trajectory表的所有行数（大幅减少循环次数）
        for adv_num in trajectory_df_ts['advertiserNumber'].unique():
            hist_key = (period_idx, int(adv_num))
            hist = self.history[hist_key]

            # 从已计算的向量化结果中直接取值
            volume = adv_volumes.get(adv_num, 0) if len(adv_volumes) > 0 else 0
            hist['timestep_volumes'].append(int(volume))

            if adv_num in adv_stats.index:
                hist['avg_bid'].append(float(adv_stats.loc[adv_num, 'bid']))
                hist['avg_leastWinningCost'].append(float(adv_stats.loc[adv_num, 'leastWinningCost']))
                hist['avg_pValue'].append(float(adv_stats.loc[adv_num, 'pValue']))
                hist['avg_conversionAction'].append(float(adv_stats.loc[adv_num, 'conversionAction']))
                hist['avg_xi'].append(float(adv_stats.loc[adv_num, 'xi']))
            else:
                hist['avg_bid'].append(0.0)
                hist['avg_leastWinningCost'].append(0.0)
                hist['avg_pValue'].append(0.0)
                hist['avg_conversionAction'].append(0.0)
                hist['avg_xi'].append(0.0)

        return trajectory_df
    
    def update_traffic_with_bids(self, traffic_df, period_idx, timestep_idx, bid_details):
        """步骤3a: 将出价写回traffic - 优化版：直接在小 DataFrame 上操作
        
        注意：现在 traffic_df 只包含当前 timestep 的数据（约 1M 行），避免了大 DataFrame 的慢速 .loc 操作
        """
        # 确保列存在
        for col in ['bid', 'xi', 'bid_base', 'lambda_base', 'lambda_lk']:
            if col not in traffic_df.columns:
                traffic_df[col] = 0.0
        
        # 将 bid_details 展平为 DataFrame
        bid_records = []
        for adv_num, pv_bids in bid_details.items():
            for pv_bid in pv_bids:
                record = {
                    'advertiserNumber': adv_num,
                    'pvIndex': pv_bid['pvIndex'],
                    'bid': pv_bid['bid'],
                    'xi': pv_bid['xi']
                }
                # 添加新字段（如果存在）
                if 'bid_base' in pv_bid:
                    record['bid_base'] = pv_bid['bid_base']
                if 'lambda_base' in pv_bid:
                    record['lambda_base'] = pv_bid['lambda_base']
                if 'lambda_lk' in pv_bid:
                    record['lambda_lk'] = pv_bid['lambda_lk']
                bid_records.append(record)
        
        if len(bid_records) == 0:
            return traffic_df
        
        bid_df = pd.DataFrame(bid_records)
        
        # 🚀 优化：traffic_df 现在已经只包含当前 timestep，无需再过滤
        # 直接 merge 更新即可（在小数据集上很快）
        drop_cols = ['bid', 'xi', 'bid_base', 'lambda_base', 'lambda_lk']
        traffic_df = traffic_df.drop(columns=drop_cols, errors='ignore')
        traffic_df = traffic_df.merge(
            bid_df,
            on=['advertiserNumber', 'pvIndex'],
            how='left'
        )
        # 填充缺失值 - 优化版本：一次性填充所有列
        fill_values = {col: 0.0 for col in drop_cols if col in traffic_df.columns}
        if fill_values:
            traffic_df.fillna(fill_values, inplace=True)
        
        return traffic_df
    
    def update_traffic_with_auction_results(self, traffic_df, period_idx, timestep_idx, auction_results):
        """步骤3b: 将拍卖结果写回traffic - 优化版：直接在小 DataFrame 上操作
        
        注意：现在 traffic_df 只包含当前 timestep 的数据（约 1M 行）
        """
        # 确保列存在
        for col in ['adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']:
            if col not in traffic_df.columns:
                traffic_df[col] = 0.0
        
        # 将 auction_results 展平为 DataFrame
        result_records = []
        for adv_num, pv_results in auction_results.items():
            for pv_result in pv_results:
                result_records.append({
                    'advertiserNumber': adv_num,
                    'pvIndex': pv_result['pvIndex'],
                    'adSlot': pv_result['adSlot'],
                    'cost': pv_result['cost'],
                    'isExposed': pv_result['isExposed'],
                    'conversionAction': pv_result['conversionAction'],
                    'leastWinningCost': pv_result['leastWinningCost']
                })
        
        if len(result_records) == 0:
            return traffic_df
        
        result_df = pd.DataFrame(result_records)
        
        # 🚀 优化：traffic_df 现在已经只包含当前 timestep，无需再过滤
        # 直接 merge 更新即可（在小数据集上很快）
        drop_cols = ['adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']
        traffic_df = traffic_df.drop(columns=drop_cols, errors='ignore')
        traffic_df = traffic_df.merge(
            result_df,
            on=['advertiserNumber', 'pvIndex'],
            how='left'
        )
        
        # 填充缺失值
        fill_values = {col: 0.0 for col in drop_cols if col in traffic_df.columns}
        if fill_values:
            traffic_df.fillna(fill_values, inplace=True)
        
        return traffic_df
    
    def finalize_trajectory(self, trajectory_df, traffic_df, period_idx):
        """完成trajectory: 填充realAllCost和realAllConversion"""
        trajectory_df = trajectory_df.copy()
        period_traffic = traffic_df[traffic_df['deliveryPeriodIndex'] == period_idx]
        
        for adv_num in trajectory_df['advertiserNumber'].unique():
            adv_traffic = period_traffic[period_traffic['advertiserNumber'] == adv_num]
            realAllCost = (adv_traffic['isExposed'] * adv_traffic['cost']).sum()
            realAllConversion = adv_traffic['conversionAction'].sum()
            
            mask = (trajectory_df['advertiserNumber'] == adv_num) & (trajectory_df['deliveryPeriodIndex'] == period_idx)
            trajectory_df.loc[mask, 'realAllCost'] = realAllCost
            trajectory_df.loc[mask, 'realAllConversion'] = realAllConversion
        
        return trajectory_df
    
    def add_next_state(self, trajectory_df):
        """添加next_state列"""
        trajectory_df = trajectory_df.copy()
        trajectory_df = trajectory_df.sort_values(by=['deliveryPeriodIndex', 'advertiserNumber', 'timeStepIndex'])
        trajectory_df['next_state'] = trajectory_df.groupby(['deliveryPeriodIndex', 'advertiserNumber'])['state'].shift(-1)
        trajectory_df.loc[trajectory_df['done'] == 1, 'next_state'] = None
        return trajectory_df
