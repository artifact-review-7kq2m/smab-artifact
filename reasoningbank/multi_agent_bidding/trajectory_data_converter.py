"""
Trajectory数据转换器
将traffic数据转换为trajectory格式，用于训练
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from pathlib import Path


class TrajectoryDataConverter:
    """
    将traffic数据转换为trajectory格式
    
    Trajectory格式包含：
    - deliveryPeriodIndex
    - advertiserNumber  
    - advertiserCategoryIndex
    - budget
    - CPAConstraint
    - realAllCost: 累积成本
    - realAllConversion: 累积转化
    - timeStepIndex
    - state: 状态向量（16维）
    - action: 出价参数（初始为0，后续由智能体决定）
    - reward: 即时奖励（初始为0）
    - reward_continuous: 连续奖励（初始为0）
    - done: 是否结束
    - next_state: 下一状态
    """
    
    def __init__(self):
        pass
    
    def convert_timestep_to_trajectory(
        self,
        traffic_df: pd.DataFrame,
        delivery_period_index: int,
        timestep_index: int
    ) -> pd.DataFrame:
        """
        将特定时间步的traffic数据转换为trajectory格式
        
        Args:
            traffic_df: traffic数据
            delivery_period_index: 周期索引
            timestep_index: 时间步索引
            
        Returns:
            48个广告主的trajectory数据（48行）
        """
        # 筛选指定周期和时间步的数据
        mask = (
            (traffic_df['deliveryPeriodIndex'] == delivery_period_index) &
            (traffic_df['timeStepIndex'] == timestep_index)
        )
        timestep_data = traffic_df[mask].copy()
        
        if len(timestep_data) == 0:
            raise ValueError(
                f"No data found for period {delivery_period_index}, "
                f"timestep {timestep_index}"
            )
        
        # 按广告主分组，计算聚合特征
        trajectory_records = []
        
        for adv_num in sorted(timestep_data['advertiserNumber'].unique()):
            adv_data = timestep_data[timestep_data['advertiserNumber'] == adv_num]
            
            # 构建state向量
            state = self._build_state_vector(adv_data, timestep_index)
            
            # 构建trajectory记录
            record = {
                'deliveryPeriodIndex': delivery_period_index,
                'advertiserNumber': adv_num,
                'advertiserCategoryIndex': adv_data['advertiserCategoryIndex'].iloc[0],
                'budget': adv_data['budget'].iloc[0],
                'CPAConstraint': adv_data['CPAConstraint'].iloc[0],
                'realAllCost': 0.0,  # 初始累积成本为0
                'realAllConversion': 0.0,  # 初始累积转化为0
                'timeStepIndex': timestep_index,
                'state': str(state),  # 转为字符串存储
                'action': 0.0,  # 初始action为0，后续由智能体填充
                'reward': 0.0,  # 初始reward为0
                'reward_continuous': 0.0,  # 初始连续奖励为0
                'done': 0,  # 未结束
                'next_state': ""  # 下一状态暂空
            }
            
            trajectory_records.append(record)
        
        return pd.DataFrame(trajectory_records)
    
    def _build_state_vector(
        self,
        adv_data: pd.DataFrame,
        timestep_index: int,
        total_timesteps: int = 48
    ) -> Tuple:
        """
        构建状态向量（16维）
        
        根据现有trajectory数据的格式，state包含：
        1. timeStepIndex / total_timesteps (归一化时间)
        2. remainingBudget / budget (归一化剩余预算)
        3. pValue_mean (当前时间步平均预估价值)
        4. pValue_std (当前时间步预估价值标准差)
        5. pValue_max (最大预估价值)
        6. pValue_agg (聚合预估价值，如总和或加权平均)
        7-12. 历史指标（成本、转化等，初始为0）
        13-16. 统计特征（如历史pValue等，初始为0）
        
        简化版本（前期没有历史数据）：
        """
        # 基本特征
        time_norm = timestep_index / total_timesteps
        remaining_budget = adv_data['remainingBudget'].iloc[0]
        budget = adv_data['budget'].iloc[0]
        budget_norm = remaining_budget / budget
        
        # pValue统计
        pvalues = adv_data['pValue'].values
        pvalue_mean = np.mean(pvalues)
        pvalue_std = np.std(pvalues)
        pvalue_max = np.max(pvalues)
        pvalue_sum = np.sum(pvalues)
        pvalue_median = np.median(pvalues)
        
        # 预算充足度（剩余预算能支持多少个平均pValue）
        avg_cost_per_impression = pvalue_mean * 10  # 假设平均支付是pValue的某个倍数
        impressions_affordable = remaining_budget / (avg_cost_per_impression + 1e-10)
        
        # 构建16维状态向量
        state = (
            time_norm,                    # 0: 归一化时间
            budget_norm,                  # 1: 归一化剩余预算
            pvalue_mean,                  # 2: 平均pValue
            pvalue_std,                   # 3: pValue标准差
            pvalue_max,                   # 4: 最大pValue
            pvalue_sum,                   # 5: pValue总和（聚合价值）
            0.0,                          # 6: 历史累积成本（初始为0）
            0.0,                          # 7: 历史累积转化（初始为0）
            0.0,                          # 8: 历史平均CPA（初始为0）
            pvalue_median,                # 9: pValue中位数
            impressions_affordable,       # 10: 可负担展示数
            0.0,                          # 11: 历史胜率（初始为0）
            0.0,                          # 12: 历史平均出价（初始为0）
            len(pvalues),                 # 13: 当前时间步的展示机会数
            adv_data['budget'].iloc[0],   # 14: 初始预算（绝对值）
            adv_data['CPAConstraint'].iloc[0]  # 15: CPA约束
        )
        
        return state
    
    def update_trajectory_with_results(
        self,
        trajectory_df: pd.DataFrame,
        auction_results: Dict[int, Dict],
        next_states: Optional[Dict[int, Tuple]] = None
    ) -> pd.DataFrame:
        """
        用拍卖结果更新trajectory数据
        
        Args:
            trajectory_df: 待更新的trajectory数据
            auction_results: {advertiser_id: {
                'total_cost': float,
                'total_conversions': int,
                'reward': float,
                'reward_continuous': float,
                'done': bool
            }}
            next_states: {advertiser_id: state_tuple}
            
        Returns:
            更新后的trajectory数据
        """
        updated_df = trajectory_df.copy()
        
        # 向量化更新 - 使用 map 和 apply 替代 iterrows
        adv_nums = updated_df['advertiserNumber'].astype(int)
        
        # 创建映射函数
        def get_result_field(adv_num, field, default=0.0):
            if adv_num in auction_results:
                return auction_results[adv_num].get(field, default)
            return default
        
        # 批量更新结果字段
        updated_df['realAllCost'] = adv_nums.map(lambda x: get_result_field(x, 'total_cost'))
        updated_df['realAllConversion'] = adv_nums.map(lambda x: get_result_field(x, 'total_conversions'))
        updated_df['reward'] = adv_nums.map(lambda x: get_result_field(x, 'reward'))
        updated_df['reward_continuous'] = adv_nums.map(lambda x: get_result_field(x, 'reward_continuous'))
        updated_df['done'] = adv_nums.map(lambda x: int(get_result_field(x, 'done', False)))
        
        # 批量更新下一状态
        if next_states:
            updated_df['next_state'] = adv_nums.map(
                lambda x: str(next_states[x]) if x in next_states else updated_df.loc[updated_df['advertiserNumber'] == x, 'next_state'].iloc[0]
            )
        
        return updated_df
    
    def update_trajectory_with_actions(
        self,
        trajectory_df: pd.DataFrame,
        actions: Dict[int, float]
    ) -> pd.DataFrame:
        """
        用智能体的动作更新trajectory数据
        
        Args:
            trajectory_df: 待更新的trajectory数据
            actions: {advertiser_id: lambda_value}
            
        Returns:
            更新后的trajectory数据
        """
        updated_df = trajectory_df.copy()
        
        # 向量化更新 - 使用 map 替代 iterrows
        updated_df['action'] = updated_df['advertiserNumber'].astype(int).map(
            lambda x: actions.get(x, updated_df.loc[updated_df['advertiserNumber'] == x, 'action'].iloc[0] if len(updated_df[updated_df['advertiserNumber'] == x]) > 0 else 0.0)
        )
        
        return updated_df
    
    def save_trajectory(
        self,
        trajectory_df: pd.DataFrame,
        output_path: str,
        append: bool = False
    ):
        """
        保存trajectory数据
        
        Args:
            trajectory_df: trajectory数据
            output_path: 输出文件路径
            append: 是否追加到现有文件
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if output_file.suffix == ".parquet":
            if append and output_file.exists():
                existing_df = pd.read_parquet(output_file)
                trajectory_df = pd.concat([existing_df, trajectory_df], ignore_index=True)
            trajectory_df.to_parquet(output_file, compression="snappy", index=False)
        elif append and output_file.exists():
            trajectory_df.to_csv(output_file, mode='a', header=False, index=False)
        else:
            trajectory_df.to_csv(output_file, index=False)
        
        print(f"Trajectory data saved to {output_path}")
        print(f"  Records: {len(trajectory_df)}")


def main():
    """测试转换器"""
    # 加载traffic数据
    project_root = Path(__file__).resolve().parents[2]
    traffic_path = os.environ.get(
        "REASONINGBANK_TRAFFIC_SAMPLE",
        str(project_root / "data" / "traffic_generated" / "period-28.csv"),
    )
    
    if not Path(traffic_path).exists():
        print(f"Traffic data not found: {traffic_path}")
        print("Please run traffic_data_generator.py first")
        return
    
    print(f"Loading traffic data from {traffic_path}...")
    traffic_df = pd.read_csv(traffic_path)
    print(f"Loaded {len(traffic_df)} records")
    
    # 创建转换器
    converter = TrajectoryDataConverter()
    
    # 转换第一个时间步的数据
    print("\nConverting timestep 0 to trajectory format...")
    trajectory_df = converter.convert_timestep_to_trajectory(
        traffic_df,
        delivery_period_index=28,
        timestep_index=0
    )
    
    print(f"\nTrajectory data shape: {trajectory_df.shape}")
    print(f"Number of advertisers: {len(trajectory_df)}")
    print("\nSample trajectory data:")
    print(trajectory_df.head())
    
    # 保存初始trajectory数据
    output_path = os.environ.get(
        "REASONINGBANK_TRAJECTORY_SAMPLE",
        str(project_root / "data" / "trajectory_generated" / "initial_trajectory.parquet"),
    )
    converter.save_trajectory(trajectory_df, output_path)
    
    # 测试：用虚拟动作更新
    print("\nTesting action update...")
    test_actions = {i: np.random.uniform(5, 15) for i in range(48)}
    trajectory_with_actions = converter.update_trajectory_with_actions(
        trajectory_df, test_actions
    )
    print("Updated trajectory with actions:")
    print(trajectory_with_actions[['advertiserNumber', 'action']].head())


if __name__ == "__main__":
    main()
