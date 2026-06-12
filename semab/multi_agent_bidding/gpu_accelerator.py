"""
GPU 加速模块
将关键的计算密集型操作迁移到 GPU 上执行
支持多GPU并行处理多个广告主组
"""

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    print("⚠️  torch未安装, GPU加速功能不可用")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import math

warnings.filterwarnings('ignore')

try:
    from .bid_guard import (
        apply_advertiser_spendout_bid_boost,
        apply_cpa_aware_bid_guard,
        estimate_market_cpa_proxy_from_state,
    )
except ImportError:
    from bid_guard import (
        apply_advertiser_spendout_bid_boost,
        apply_cpa_aware_bid_guard,
        estimate_market_cpa_proxy_from_state,
    )


class GPUAccelerator:
    """
    GPU 加速器 - 支持多GPU并行处理
    
    新增功能: 
    - 支持多GPU并行处理不同的广告主组
    - 每个组分配到独立的GPU, 避免竞争
    - 自动负载均衡
    """
    
    def __init__(self, device: Optional[str] = None, gpu_ids: Optional[List[int]] = None):
        """
        初始化 GPU 加速器
        
        Args:
            device: 设备名称 (如 'cuda:0'), 如果为None则自动选择
            gpu_ids: GPU编号列表 (如 [0, 1, 2]), 用于多GPU并行
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch未安装, 无法使用GPU加速. 请安装: pip install torch")
        
        self.available_gpus = []
        self.group_to_gpu = {}  # 组ID到GPU的映射
        self.gpu_locks = {}  # 每个GPU的锁, 防止竞争
        
        if device is None:
            if torch.cuda.is_available():
                # 获取可用的GPU列表
                device_count = torch.cuda.device_count()
                
                # 如果指定了gpu_ids, 只使用这些GPU
                if gpu_ids is not None:
                    self.available_gpus = [i for i in gpu_ids if i < device_count]
                    if not self.available_gpus:
                        print(f"⚠️  指定的GPU {gpu_ids} 不可用, 使用所有GPU")
                        self.available_gpus = list(range(device_count))
                else:
                    self.available_gpus = list(range(device_count))
                
                # 为每个GPU创建锁
                for gpu_id in self.available_gpus:
                    self.gpu_locks[gpu_id] = threading.Lock()
                
                # 从可用GPU中选择显存最多的作为默认设备
                max_memory = 0
                best_device = self.available_gpus[0]
                
                print(f"📊 扫描可用GPU ({len(self.available_gpus)}块):")
                for i in self.available_gpus:
                    props = torch.cuda.get_device_properties(i)
                    free_memory = props.total_memory - torch.cuda.memory_allocated(i)
                    free_gb = free_memory / 1024**3
                    print(f"   GPU {i}: {props.name} - {free_gb:.1f} GB 可用")
                    
                    if free_memory > max_memory:
                        max_memory = free_memory
                        best_device = i
                
                self.device = torch.device(f'cuda:{best_device}')
                print(f"✓ GPU 加速器已初始化, 主设备: {self.device} "
                      f"(可用显存: {max_memory / 1024**3:.1f} GB)")
                
                if len(self.available_gpus) > 1:
                    print(f"✓ 多GPU模式启用！检测到 {len(self.available_gpus)} 块可用GPU")
                    print(f"   可用GPU列表: {self.available_gpus}")
                    print(f"   支持并行处理 {len(self.available_gpus)} 个广告主组")
            else:
                self.device = torch.device('cpu')
                print("⚠️  CUDA 不可用, 使用 CPU")
        else:
            self.device = torch.device(device)
            # 提取GPU编号
            if 'cuda' in str(device):
                gpu_id = int(str(device).split(':')[1]) if ':' in str(device) else 0
                self.available_gpus = [gpu_id]
                self.gpu_locks[gpu_id] = threading.Lock()
            print(f"✓ GPU 加速器已初始化在 {self.device}")
    
    def assign_groups_to_gpus(self, n_groups: int):
        """
        将广告主组分配到GPU
        
        Args:
            n_groups: 广告主组的数量
        """
        if not self.available_gpus:
            print("⚠️  没有可用的GPU, 跳过组分配")
            return
        
        # 循环分配: group_i -> gpu_(i % num_gpus)
        for group_id in range(n_groups):
            gpu_id = self.available_gpus[group_id % len(self.available_gpus)]
            self.group_to_gpu[group_id] = gpu_id
        
        print(f"\n📌 广告主组到GPU的分配:")
        for group_id, gpu_id in self.group_to_gpu.items():
            print(f"   组 {group_id} -> GPU {gpu_id}")
        print()
    
    def get_device_for_group(self, group_id: int):
        """
        获取指定组应该使用的GPU设备
        
        Args:
            group_id: 组ID
            
        Returns:
            device: 该组应该使用的设备
        """
        if group_id in self.group_to_gpu:
            gpu_id = self.group_to_gpu[group_id]
            return torch.device(f'cuda:{gpu_id}')
        return self.device
    
    def _compute_bids_for_group(
        self,
        group_id: int,
        group_advertisers: List[int],
        current_traffic: pd.DataFrame,
        trajectory_df: pd.DataFrame,
        lambda_t: float,
        lambda_base: float,
        value_clip_range: Tuple[float, float],
        cumulative_stats: Dict = None,
        cpa_bid_guard_config: Optional[Dict[str, float]] = None
    ) -> Tuple[Dict[int, float], pd.DataFrame]:
        """
        为单个组计算个性化出价(在指定GPU上执行)
        
        Args:
            group_id: 组ID
            group_advertisers: 该组的广告主列表
            current_traffic: 当前时间步的流量数据
            trajectory_df: 轨迹数据
            lambda_t: 该组的出价参数
            lambda_base: 该组的基准出价参数
            value_clip_range: 价值裁剪范围
            
        Returns:
            (advertiser_lambdas, updated_traffic)
        """
        # 获取该组应该使用的设备
        device = self.get_device_for_group(group_id)
        
        # 筛选该组的轨迹数据
        group_traj = trajectory_df[
            trajectory_df['advertiserNumber'].isin(group_advertisers)
        ]
        
        if len(group_traj) == 0:
            return {}, current_traffic
        
        # 计算组平均价值 v_l
        v_l = group_traj['state'].apply(lambda s: s[12]).mean()
        # if v_l < 1e-8:
        #     # v_l 极小时直接使用 lambda_t 作为 lambda_lk（不做个性化调整）
        #     v_l = 1e-8
        
        # 均值广告主的出价 b_t
        b_t = lambda_t * v_l
        
        # 创建广告主到价值的映射
        advertiser_lambdas = {}
        adv_to_lambda_lk = {}
        adv_to_lambda_base = {}
        
        for adv_num in group_advertisers:
            adv_traj = group_traj[group_traj['advertiserNumber'] == adv_num]
            if len(adv_traj) > 0:
                v_lk = adv_traj['state'].iloc[0][12]

                # 价值优势
                # v_l_safe = max(v_l, 1e-8)
                A_lk = v_lk / v_l if v_l > 0 else 1.0
                A_lk_clipped = np.clip(A_lk, value_clip_range[0], value_clip_range[1])
                
                # 候选出价参数
                b_lk = b_t * A_lk_clipped

                candidate_lambda_lk = b_lk / v_lk if v_lk > 0 else 0.0
                historical = (cumulative_stats or {}).get(int(adv_num), {})
                cpa_constraint = (
                    float(adv_traj['CPAConstraint'].iloc[0])
                    if 'CPAConstraint' in adv_traj.columns
                    else 0.0
                )
                state = adv_traj['state'].iloc[0]
                boosted_lambda_lk, _ = apply_advertiser_spendout_bid_boost(
                    candidate_lambda=candidate_lambda_lk,
                    base_lambda=lambda_base,
                    timeleft=state[0] if len(state) > 0 else None,
                    budget_left_ratio=state[1] if len(state) > 1 else None,
                    historical_cost=historical.get('cost', 0.0),
                    historical_value=historical.get('value', 0.0),
                    cpa_constraint=cpa_constraint,
                    guard_config=cpa_bid_guard_config or {"spendout_boost_enabled": False},
                    market_cpa_proxy=estimate_market_cpa_proxy_from_state(state),
                    value_advantage=A_lk,
                )
                lambda_lk, _ = apply_cpa_aware_bid_guard(
                    candidate_lambda=boosted_lambda_lk,
                    base_lambda=lambda_base,
                    historical_cost=historical.get('cost', 0.0),
                    historical_value=historical.get('value', 0.0),
                    cpa_constraint=cpa_constraint,
                    guard_config=cpa_bid_guard_config or {"enabled": False},
                )

                adv_to_lambda_lk[adv_num] = lambda_lk
                adv_to_lambda_base[adv_num] = lambda_base
                advertiser_lambdas[adv_num] = lambda_lk
        
        # 转换为 Tensor (在该组的GPU上)
        adv_numbers = torch.tensor(current_traffic['advertiserNumber'].values, 
                                   dtype=torch.int64, device=device)
        pvalues = torch.tensor(current_traffic['pValue'].values, 
                              dtype=torch.float32, device=device)
        
        # GPU 加速: 向量化计算所有 PV 的出价
        group_mask = torch.tensor([
            adv.item() in group_advertisers for adv in adv_numbers
        ], dtype=torch.bool, device=device)
        
        if not group_mask.any():
            return advertiser_lambdas, current_traffic
        
        # 创建 lambda 映射的 Tensor
        lambda_lk_tensor = torch.zeros(len(current_traffic), dtype=torch.float32, device=device)
        lambda_base_tensor = torch.zeros(len(current_traffic), dtype=torch.float32, device=device)
        
        for adv_num, lambda_val in adv_to_lambda_lk.items():
            mask = (adv_numbers == adv_num) & group_mask
            lambda_lk_tensor[mask] = lambda_val
            lambda_base_tensor[mask] = adv_to_lambda_base[adv_num]
        
        # 批量计算出价
        bid_base_tensor = lambda_base_tensor * pvalues
        bid_tensor = lambda_lk_tensor * pvalues
        
        # 转回 CPU 并更新 DataFrame(创建副本避免冲突)
        traffic_copy = current_traffic.copy()
        group_indices = group_mask.cpu().numpy()
        traffic_copy.loc[group_indices, 'lambda_lk'] = lambda_lk_tensor[group_mask].cpu().numpy()
        traffic_copy.loc[group_indices, 'lambda_base'] = lambda_base_tensor[group_mask].cpu().numpy()
        traffic_copy.loc[group_indices, 'bid_base'] = bid_base_tensor[group_mask].cpu().numpy()
        traffic_copy.loc[group_indices, 'bid'] = bid_tensor[group_mask].cpu().numpy()
        traffic_copy.loc[group_indices, 'xi'] = bid_tensor[group_mask].cpu().numpy()
        
        return advertiser_lambdas, traffic_copy
    
    def compute_personalized_bids_gpu(
        self,
        traffic_df: pd.DataFrame,
        trajectory_df: pd.DataFrame,
        advertiser_groups: Dict[str, List[int]],
        lambda_t: Dict[int, float],
        lambda_base: Dict[int, float],
        period_idx: int,
        timestep_idx: int,
        n_groups: int,
        value_clip_range: Tuple[float, float],
        cumulative_stats: Dict = None,
        cpa_bid_guard_config: Optional[Dict[str, float]] = None
    ) -> Tuple[Dict[int, float], pd.DataFrame]:
        """
        GPU 加速的个性化出价计算(支持多GPU并行)
        
        主要优化: 
        1. 将 DataFrame 转换为 Tensor
        2. 在 GPU 上执行向量化计算
        3. 批量处理避免循环
        4. 多GPU并行处理不同的组
        """
        # 筛选当前时间步的数据
        current_traffic = traffic_df[
            (traffic_df['deliveryPeriodIndex'] == period_idx) &
            (traffic_df['timeStepIndex'] == timestep_idx)
        ].copy()
        
        if len(current_traffic) == 0:
            return {}, current_traffic
        
        # 准备输出
        all_advertiser_lambdas = {}
        
        # 如果有多个GPU, 并行处理
        if len(self.available_gpus) >= n_groups:
            # 使用线程池并行处理各组
            with ThreadPoolExecutor(max_workers=n_groups) as executor:
                futures = {}
                
                for group_id in range(n_groups):
                    group_advertisers = advertiser_groups[f'group_{group_id}']
                    
                    # 提交任务到线程池
                    future = executor.submit(
                        self._compute_bids_for_group,
                        group_id,
                        group_advertisers,
                        current_traffic,
                        trajectory_df,
                        lambda_t[group_id],
                        lambda_base[group_id],
                        value_clip_range,
                        cumulative_stats,
                        cpa_bid_guard_config
                    )
                    futures[future] = group_id
                
                # 收集结果
                traffic_updates = {}
                for future in as_completed(futures):
                    group_id = futures[future]
                    try:
                        advertiser_lambdas, traffic_copy = future.result()
                        all_advertiser_lambdas.update(advertiser_lambdas)
                        traffic_updates[group_id] = traffic_copy
                    except Exception as e:
                        print(f"⚠️  组 {group_id} 计算出价时出错: {e}")
                
                # 合并traffic更新(使用最后一个组的完整数据作为基础)
                if traffic_updates:
                    # 从任意一个组的副本开始
                    final_traffic = list(traffic_updates.values())[0].copy()
                    # 确保所有组的更新都被应用
                    for group_id, traffic_copy in traffic_updates.items():
                        group_advertisers = advertiser_groups[f'group_{group_id}']
                        mask = final_traffic['advertiserNumber'].isin(group_advertisers)
                        for col in ['lambda_lk', 'lambda_base', 'bid_base', 'bid', 'xi']:
                            if col in traffic_copy.columns:
                                final_traffic.loc[mask, col] = traffic_copy.loc[mask, col]
                    
                    # 更新原始DataFrame
                    for col in ['lambda_lk', 'lambda_base', 'bid_base', 'bid', 'xi']:
                        if col in final_traffic.columns:
                            current_traffic[col] = final_traffic[col]
        else:
            # 单GPU或少量GPU, 顺序处理
            for group_id in range(n_groups):
                group_advertisers = advertiser_groups[f'group_{group_id}']
                
                advertiser_lambdas, current_traffic = self._compute_bids_for_group(
                    group_id,
                    group_advertisers,
                    current_traffic,
                    trajectory_df,
                    lambda_t[group_id],
                    lambda_base[group_id],
                    value_clip_range,
                    cumulative_stats,
                    cpa_bid_guard_config
                )
                
                all_advertiser_lambdas.update(advertiser_lambdas)
        
        return all_advertiser_lambdas, current_traffic
    
    def _run_auction_for_group(
        self,
        group_id: int,
        group_advertisers: List[int],
        current_traffic: pd.DataFrame,
        n_slots: int,
        reserve_price: float
    ) -> pd.DataFrame:
        """
        为单个组运行GSP拍卖(在指定GPU上执行)
        
        Args:
            group_id: 组ID
            group_advertisers: 该组的广告主列表
            current_traffic: 当前时间步的流量数据
            n_slots: 广告位数量
            reserve_price: 保留价格
            
        Returns:
            updated_traffic
        """
        # 获取该组应该使用的设备
        device = self.get_device_for_group(group_id)
        
        # 筛选该组的流量
        group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
        group_traffic = current_traffic[group_mask].copy()
        
        if len(group_traffic) == 0:
            return current_traffic
        
        # 确保必要列存在
        if 'bid' not in group_traffic.columns:
            group_traffic['bid'] = 0.0
        if 'xi' not in group_traffic.columns:
            group_traffic['xi'] = 0.0
        
        # 与AuctionNet保持一致：出价前检查 remaining_budget >= min_remaining_budget
        MIN_REMAINING_BUDGET = 0.1
        if 'remainingBudget' in group_traffic.columns:
            remaining_budget_map_grp = {
                int(adv): float(group_traffic[group_traffic['advertiserNumber'] == adv]['remainingBudget'].iloc[0])
                for adv in group_advertisers
                if len(group_traffic[group_traffic['advertiserNumber'] == adv]) > 0
            }
        else:
            remaining_budget_map_grp = {int(adv): float('inf') for adv in group_advertisers}

        for adv_num, rb in remaining_budget_map_grp.items():
            if rb < MIN_REMAINING_BUDGET:
                group_traffic.loc[group_traffic['advertiserNumber'] == adv_num, 'bid'] = 0.0

        # AuctionNet风格的超支重试循环（GPU加速的拍卖计算 + CPU的超支纠正）
        rng_grp = np.random.default_rng(seed=1)

        while True:
            group_traffic = group_traffic.sort_values(['pvIndex', 'bid'], ascending=[True, False])
            group_traffic['rank'] = group_traffic.groupby('pvIndex').cumcount()
            group_traffic['next_bid'] = group_traffic.groupby('pvIndex')['bid'].shift(-1).fillna(reserve_price)

            def get_nth_bid(group):
                if len(group) >= n_slots:
                    return group.iloc[n_slots - 1]['bid']
                else:
                    return reserve_price

            least_winning_costs = group_traffic.groupby('pvIndex').apply(get_nth_bid)
            group_traffic['leastWinningCost'] = group_traffic['pvIndex'].map(least_winning_costs)

            # GPU 加速拍卖计算（不含预算预检，与AuctionNet一致）
            ranks_gpu = torch.tensor(group_traffic['rank'].values, dtype=torch.int32, device=device)
            bids_gpu = torch.tensor(group_traffic['bid'].values, dtype=torch.float32, device=device)
            next_bids_gpu = torch.tensor(group_traffic['next_bid'].values, dtype=torch.float32, device=device)
            pvalues_gpu = torch.tensor(group_traffic['pValue'].values, dtype=torch.float32, device=device)

            won_auction = (ranks_gpu < n_slots) & (bids_gpu >= reserve_price)
            adslot_gpu = torch.where(won_auction, ranks_gpu, torch.tensor(-1, device=device))
            cost_gpu = torch.where(
                won_auction,
                torch.maximum(next_bids_gpu, torch.tensor(reserve_price, device=device)),
                torch.tensor(0.0, device=device)
            )
            is_unsold = (cost_gpu == reserve_price)
            won_auction = won_auction & (~is_unsold)
            adslot_gpu = torch.where(is_unsold, torch.tensor(-1, device=device), adslot_gpu)
            cost_gpu = torch.where(is_unsold, torch.tensor(0.0, device=device), cost_gpu)
            is_exposed_gpu = won_auction.float()
            random_samples = torch.rand(len(group_traffic), device=device)
            conversion_gpu = torch.where(
                won_auction,
                (random_samples < pvalues_gpu).float(),
                torch.tensor(0.0, device=device)
            )

            group_traffic['adSlot'] = adslot_gpu.cpu().numpy()
            group_traffic['cost'] = cost_gpu.cpu().numpy()
            group_traffic['isExposed'] = is_exposed_gpu.cpu().numpy()
            group_traffic['conversionAction'] = conversion_gpu.cpu().numpy()

            # 计算超支比例（与AuctionNet的over_cost_ratio一致）
            adv_costs = (
                group_traffic[group_traffic['isExposed'] == 1.0]
                .groupby('advertiserNumber')['cost'].sum()
            )
            over_cost_ratios_grp = {}
            has_overcost_grp = False
            for adv_num, remaining in remaining_budget_map_grp.items():
                total_cost = float(adv_costs.get(adv_num, 0.0))
                ratio = max(0.0, (total_cost - remaining) / (total_cost + 1e-4))
                if ratio > 0:
                    over_cost_ratios_grp[int(adv_num)] = ratio
                    has_overcost_grp = True

            if not has_overcost_grp:
                break

            # 随机丢弃胜出PV（与AuctionNet的adjust_over_cost一致）
            for adv_num, ratio in over_cost_ratios_grp.items():
                winning_pvs = group_traffic[
                    (group_traffic['advertiserNumber'] == adv_num) &
                    (group_traffic['isExposed'] == 1.0)
                ]['pvIndex'].values
                num_to_drop = math.ceil(len(winning_pvs) * ratio)
                if num_to_drop > 0:
                    dropped_pvs = set(rng_grp.choice(winning_pvs, min(num_to_drop, len(winning_pvs)), replace=False))
                    drop_mask = (
                        (group_traffic['advertiserNumber'] == adv_num) &
                        (group_traffic['pvIndex'].isin(dropped_pvs))
                    )
                    group_traffic.loc[drop_mask, 'bid'] = 0.0

        # 更新原始DataFrame
        traffic_copy = current_traffic.copy()
        traffic_copy.loc[group_mask, 'adSlot'] = group_traffic['adSlot'].values
        traffic_copy.loc[group_mask, 'cost'] = group_traffic['cost'].values
        traffic_copy.loc[group_mask, 'isExposed'] = group_traffic['isExposed'].values
        traffic_copy.loc[group_mask, 'conversionAction'] = group_traffic['conversionAction'].values
        if 'leastWinningCost' in group_traffic.columns:
            traffic_copy.loc[group_mask, 'leastWinningCost'] = group_traffic['leastWinningCost'].values
        
        return traffic_copy
    
    def run_gsp_auction_gpu(
        self,
        traffic_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
        n_advertisers: int,
        n_slots: int,
        reserve_price: float,
        advertiser_groups: Optional[Dict[str, List[int]]] = None
    ) -> pd.DataFrame:
        """
        GPU 加速的 GSP 拍卖(支持多GPU并行)
        
        主要优化: 
        1. 使用 GPU 排序
        2. 向量化转化计算
        3. 减少 CPU-GPU 数据传输
        4. 多GPU并行处理不同的组
        """
        current_traffic = traffic_df[
            (traffic_df['deliveryPeriodIndex'] == period_idx) &
            (traffic_df['timeStepIndex'] == timestep_idx)
        ].copy()
        
        if len(current_traffic) == 0:
            return current_traffic
        
        # 如果提供了分组信息且有多个GPU, 并行处理
        if advertiser_groups and len(self.available_gpus) >= len(advertiser_groups):
            n_groups = len(advertiser_groups)
            
            # 使用线程池并行处理各组
            with ThreadPoolExecutor(max_workers=n_groups) as executor:
                futures = {}
                
                for group_id in range(n_groups):
                    group_advertisers = advertiser_groups[f'group_{group_id}']
                    
                    # 提交任务到线程池
                    future = executor.submit(
                        self._run_auction_for_group,
                        group_id,
                        group_advertisers,
                        current_traffic,
                        n_slots,
                        reserve_price
                    )
                    futures[future] = group_id
                
                # 收集结果
                for future in as_completed(futures):
                    group_id = futures[future]
                    try:
                        traffic_copy = future.result()
                        group_advertisers = advertiser_groups[f'group_{group_id}']
                        group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
                        for col in ['adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']:
                            if col in traffic_copy.columns:
                                current_traffic.loc[group_mask, col] = traffic_copy.loc[group_mask, col].values
                    except Exception as e:
                        print(f"⚠️  组 {group_id} 拍卖时出错: {e}")
        else:
            # 单GPU或不分组, 统一处理
            device = self.device
            
            # 确保必要列存在
            if 'bid' not in current_traffic.columns:
                current_traffic['bid'] = 0.0
            if 'xi' not in current_traffic.columns:
                current_traffic['xi'] = 0.0
            
            # 与AuctionNet保持一致：出价前检查 remaining_budget >= min_remaining_budget
            MIN_REMAINING_BUDGET = 0.1
            if 'remainingBudget' in current_traffic.columns:
                remaining_budget_map_sg = (
                    current_traffic.groupby('advertiserNumber')['remainingBudget']
                    .first().astype(float)
                )
                remaining_budget_map_sg = {int(k): v for k, v in remaining_budget_map_sg.items()}
            else:
                remaining_budget_map_sg = {int(adv): float('inf') for adv in current_traffic['advertiserNumber'].unique()}

            for adv_num, rb in remaining_budget_map_sg.items():
                if rb < MIN_REMAINING_BUDGET:
                    current_traffic.loc[current_traffic['advertiserNumber'] == adv_num, 'bid'] = 0.0

            # AuctionNet风格的超支重试循环（单GPU路径）
            rng_sg = np.random.default_rng(seed=1)

            while True:
                current_traffic = current_traffic.sort_values(['pvIndex', 'bid'], ascending=[True, False])
                current_traffic['rank'] = current_traffic.groupby('pvIndex').cumcount()
                current_traffic['next_bid'] = current_traffic.groupby('pvIndex')['bid'].shift(-1).fillna(reserve_price)

                def get_nth_bid_sg(group):
                    if len(group) >= n_slots:
                        return group.iloc[n_slots - 1]['bid']
                    else:
                        return reserve_price

                least_winning_costs = current_traffic.groupby('pvIndex').apply(get_nth_bid_sg)
                current_traffic['leastWinningCost'] = current_traffic['pvIndex'].map(least_winning_costs)

                # GPU 加速拍卖计算（不含预算预检，与AuctionNet一致）
                ranks_gpu = torch.tensor(current_traffic['rank'].values, dtype=torch.int32, device=device)
                bids_gpu = torch.tensor(current_traffic['bid'].values, dtype=torch.float32, device=device)
                next_bids_gpu = torch.tensor(current_traffic['next_bid'].values, dtype=torch.float32, device=device)
                pvalues_gpu = torch.tensor(current_traffic['pValue'].values, dtype=torch.float32, device=device)

                won_auction = (ranks_gpu < n_slots) & (bids_gpu >= reserve_price)
                adslot_gpu = torch.where(won_auction, ranks_gpu, torch.tensor(-1, device=device))
                cost_gpu = torch.where(
                    won_auction,
                    torch.maximum(next_bids_gpu, torch.tensor(reserve_price, device=device)),
                    torch.tensor(0.0, device=device)
                )
                is_unsold = (cost_gpu == reserve_price)
                won_auction = won_auction & (~is_unsold)
                adslot_gpu = torch.where(is_unsold, torch.tensor(-1, device=device), adslot_gpu)
                cost_gpu = torch.where(is_unsold, torch.tensor(0.0, device=device), cost_gpu)
                is_exposed_gpu = won_auction.float()
                random_samples = torch.rand(len(current_traffic), device=device)
                conversion_gpu = torch.where(
                    won_auction,
                    (random_samples < pvalues_gpu).float(),
                    torch.tensor(0.0, device=device)
                )

                current_traffic['adSlot'] = adslot_gpu.cpu().numpy()
                current_traffic['cost'] = cost_gpu.cpu().numpy()
                current_traffic['isExposed'] = is_exposed_gpu.cpu().numpy()
                current_traffic['conversionAction'] = conversion_gpu.cpu().numpy()

                # 计算超支比例（与AuctionNet的over_cost_ratio一致）
                adv_costs = (
                    current_traffic[current_traffic['isExposed'] == 1.0]
                    .groupby('advertiserNumber')['cost'].sum()
                )
                over_cost_ratios_sg = {}
                has_overcost_sg = False
                for adv_num, remaining in remaining_budget_map_sg.items():
                    total_cost = float(adv_costs.get(adv_num, 0.0))
                    ratio = max(0.0, (total_cost - remaining) / (total_cost + 1e-4))
                    if ratio > 0:
                        over_cost_ratios_sg[int(adv_num)] = ratio
                        has_overcost_sg = True

                if not has_overcost_sg:
                    break

                # 随机丢弃胜出PV（与AuctionNet的adjust_over_cost一致）
                for adv_num, ratio in over_cost_ratios_sg.items():
                    winning_pvs = current_traffic[
                        (current_traffic['advertiserNumber'] == adv_num) &
                        (current_traffic['isExposed'] == 1.0)
                    ]['pvIndex'].values
                    num_to_drop = math.ceil(len(winning_pvs) * ratio)
                    if num_to_drop > 0:
                        dropped_pvs = set(rng_sg.choice(winning_pvs, min(num_to_drop, len(winning_pvs)), replace=False))
                        drop_mask = (
                            (current_traffic['advertiserNumber'] == adv_num) &
                            (current_traffic['pvIndex'].isin(dropped_pvs))
                        )
                        current_traffic.loc[drop_mask, 'bid'] = 0.0

        return current_traffic
    
    def clear_cache(self):
        """清理 GPU 缓存"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def get_memory_info(self) -> Dict[str, float]:
        """获取 GPU 内存信息"""
        if torch.cuda.is_available() and self.device.type == 'cuda':
            device_id = self.device.index if self.device.index is not None else 0
            allocated = torch.cuda.memory_allocated(device_id) / 1024**3
            reserved = torch.cuda.memory_reserved(device_id) / 1024**3
            total = torch.cuda.get_device_properties(device_id).total_memory / 1024**3
            
            return {
                'allocated_gb': allocated,
                'reserved_gb': reserved,
                'total_gb': total,
                'free_gb': total - allocated
            }
        return {}
