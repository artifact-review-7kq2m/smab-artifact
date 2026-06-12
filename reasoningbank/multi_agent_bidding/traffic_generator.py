"""
Traffic数据生成器
使用AuctionNet的NeurIPSPvGen生成traffic数据
保留除出价和拍卖结果以外的所有数据
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add the AuctionNet path. Reviewers can override this for artifact runs.
AUCTIONNET_PATH = os.environ.get(
    "AUCTIONNET_PATH",
    str(PROJECT_ROOT.parent / "AuctionNet"),
)
if os.path.isdir(AUCTIONNET_PATH) and AUCTIONNET_PATH not in sys.path:
    sys.path.insert(0, AUCTIONNET_PATH)

try:
    from simul_bidding_env.PvGenerator.NeurIPSPvGen import NeurIPSPvGen
except ImportError:
    NeurIPSPvGen = None


class TrafficGenerator:
    """
    Traffic数据生成器
    
    生成包含完整广告主和PV信息的traffic数据
    删除的字段（出价和拍卖结果）：bid, xi, adSlot, cost, isExposed, conversionAction, leastWinningCost
    保留的字段：deliveryPeriodIndex, advertiserNumber, advertiserCategoryIndex, budget, 
               CPAConstraint, timeStepIndex, remainingBudget, pvIndex, pValue, pValueSigma, isEnd
    """
    
    def __init__(
        self,
        num_ticks: int = 48,  # 每个deliveryPeriod的时间步数
        num_agents: int = 48,  # 广告主数量
        num_agent_category: int = 8,  # 每类广告主数量
        num_category: int = 6,  # 类别数
        pv_num: int = 500000,  # 每个时间步的PV总数
        initial_budgets: Optional[Dict[int, float]] = None,
        initial_cpa_constraints: Optional[Dict[int, float]] = None,
        seed: int = 1019
    ):
        """
        if NeurIPSPvGen is None:
            raise RuntimeError(
                "AuctionNet NeurIPSPvGen is unavailable. Set AUCTIONNET_PATH "
                "to the AuctionNet checkout before generating synthetic traffic."
            )

        Args:
            num_ticks: 时间步数（timeStepIndex范围）
            num_agents: 广告主数量（advertiserNumber范围）
            num_agent_category: 每类广告主数量
            num_category: 广告主类别数
            pv_num: 每个时间步的总PV数
            initial_budgets: 每个广告主的初始预算 {adv_id: budget}
            initial_cpa_constraints: 每个广告主的CPA约束 {adv_id: cpa}
            seed: 随机种子
        """
        self.num_ticks = num_ticks
        self.num_agents = num_agents
        self.num_agent_category = num_agent_category
        self.num_category = num_category
        self.pv_num = pv_num
        self.seed = seed
        
        # 初始化广告主预算和CPA约束
        if initial_budgets is None:
            # 使用固定的budget数组
            budget_array = np.array([
                750, 1350, 2250, 900, 750, 600, 5250, 5100, 1500, 2700, 2850, 11850, 
                1350, 2250, 4350, 1950, 8250, 9750, 600, 1650, 5250, 1950, 2250, 900, 
                3750, 2700, 1500, 5250, 2400, 4500, 3750, 2850, 6750, 600, 5550, 1800, 
                4200, 1050, 5700, 450, 600, 750, 3600, 2400, 5400, 2100, 5550, 450
            ])
            self.initial_budgets = {i: float(budget_array[i]) for i in range(num_agents)}
        else:
            self.initial_budgets = initial_budgets
        
        if initial_cpa_constraints is None:
            # 使用固定的CPA约束数组
            cpa_array = np.array([
                8, 7, 7, 10, 9, 10, 8, 7, 7, 8, 8, 8, 10, 7, 8, 7, 7, 8, 9, 7, 7, 6, 
                8, 10, 9, 8, 7, 9, 7, 8, 7, 6, 8, 10, 7, 9, 7, 11, 8, 12, 11, 10, 7, 
                9, 7, 9, 8, 12
            ])
            self.initial_cpa_constraints = {i: float(cpa_array[i]) for i in range(num_agents)}
        else:
            self.initial_cpa_constraints = initial_cpa_constraints
        
        # 广告主类别索引
        self.advertiser_categories = {
            i: i // num_agent_category for i in range(num_agents)
        }
        
        np.random.seed(seed)
    
    def generate_delivery_period(
        self,
        delivery_period_index: int
    ) -> pd.DataFrame:
        """
        生成一个deliveryPeriod的完整traffic数据
        
        Args:
            delivery_period_index: deliveryPeriod索引（episode）
            
        Returns:
            DataFrame with columns:
            - deliveryPeriodIndex, advertiserNumber, advertiserCategoryIndex
            - budget, CPAConstraint, timeStepIndex, remainingBudget
            - pvIndex, pValue, pValueSigma, isEnd
        """
        # 使用NeurIPSPvGen生成PV数据
        # 注意：需要手动设置pvalue_mean_base为0.005以匹配GAVE数据的数量级
        pv_gen = NeurIPSPvGen(
            episode=delivery_period_index,
            num_tick=self.num_ticks,
            num_agent=self.num_agents,
            num_agent_category=self.num_agent_category,
            num_category=self.num_category,
            pv_num=self.pv_num
        )
        
        # 修正pvalue_mean_base（默认0.0005改为0.005）
        pv_gen.pvalue_mean_base = 0.005
        # 重新生成数据
        pv_gen.pv_values, pv_gen.pValueSigmas = pv_gen.generate()
        
        pv_values = pv_gen.pv_values  # List of [num_pvs, num_agents] arrays
        
        # 将pValueSigma设为0以匹配GAVE数据（GAVE数据中pValueSigma全是0）
        pv_sigmas = [np.zeros_like(sigma) for sigma in pv_gen.pValueSigmas]
        
        # 构建完整的traffic数据
        records = []
        
        # 初始化每个广告主的状态
        remaining_budgets = self.initial_budgets.copy()
        
        for timestep_idx in range(self.num_ticks):
            pv_vals = pv_values[timestep_idx]  # [num_pvs, num_agents]
            pv_sigs = pv_sigmas[timestep_idx]
            num_pvs = pv_vals.shape[0]
            
            for pv_idx in range(num_pvs):
                for adv_num in range(self.num_agents):
                    # 判断是否为最后一个timestep
                    is_end = 1.0 if timestep_idx == self.num_ticks - 1 else 0.0
                    
                    record = {
                        'deliveryPeriodIndex': float(delivery_period_index),
                        'advertiserNumber': float(adv_num),
                        'advertiserCategoryIndex': float(self.advertiser_categories[adv_num]),
                        'budget': self.initial_budgets[adv_num],
                        'CPAConstraint': self.initial_cpa_constraints[adv_num],
                        'timeStepIndex': float(timestep_idx),
                        'remainingBudget': remaining_budgets[adv_num],
                        'pvIndex': float(pv_idx),
                        'pValue': pv_vals[pv_idx, adv_num],
                        'pValueSigma': pv_sigs[pv_idx, adv_num],
                        'isEnd': is_end
                    }
                    
                    records.append(record)
        
        df = pd.DataFrame(records)
        return df
    
    def save_to_csv(
        self,
        traffic_df: pd.DataFrame,
        delivery_period_index: int,
        output_dir: str = str(PROJECT_ROOT / "data" / "traffic")
    ):
        """
        将traffic数据保存为CSV文件
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"period-{delivery_period_index}.csv"
        traffic_df.to_csv(output_file, index=False)
        
        num_records = len(traffic_df)
        num_timesteps = traffic_df['timeStepIndex'].nunique()
        num_advertisers = traffic_df['advertiserNumber'].nunique()
        num_pvs_per_timestep = len(traffic_df[traffic_df['timeStepIndex'] == 0]) // num_advertisers
        
        print(f"Saved traffic data to {output_file}")
        print(f"  - {num_records} records")
        print(f"  - {num_timesteps} timesteps")
        print(f"  - {num_advertisers} advertisers")
        print(f"  - ~{num_pvs_per_timestep} PVs per timestep")
        
        return output_file

    def save_to_parquet(
        self,
        traffic_df: pd.DataFrame,
        delivery_period_index: int,
        output_dir: str = str(PROJECT_ROOT / "data" / "traffic"),
        compression: str = "snappy",
    ):
        """
        将traffic数据保存为Parquet文件
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"period-{delivery_period_index}.parquet"
        traffic_df.to_parquet(output_file, compression=compression, index=False)

        num_records = len(traffic_df)
        num_timesteps = traffic_df['timeStepIndex'].nunique()
        num_advertisers = traffic_df['advertiserNumber'].nunique()
        num_pvs_per_timestep = len(traffic_df[traffic_df['timeStepIndex'] == 0]) // num_advertisers

        print(f"Saved traffic data to {output_file}")
        print(f"  - {num_records} records")
        print(f"  - {num_timesteps} timesteps")
        print(f"  - {num_advertisers} advertisers")
        print(f"  - ~{num_pvs_per_timestep} PVs per timestep")

        return output_file

    def save_to_file(
        self,
        traffic_df: pd.DataFrame,
        delivery_period_index: int,
        output_dir: str = str(PROJECT_ROOT / "data" / "traffic"),
        output_format: str = "parquet",
        compression: str = "snappy",
    ):
        if output_format == "csv":
            return self.save_to_csv(traffic_df, delivery_period_index, output_dir)
        if output_format == "parquet":
            return self.save_to_parquet(traffic_df, delivery_period_index, output_dir, compression)
        if output_format == "both":
            self.save_to_csv(traffic_df, delivery_period_index, output_dir)
            return self.save_to_parquet(traffic_df, delivery_period_index, output_dir, compression)
        raise ValueError(f"Unsupported output_format: {output_format}")
    
    def load_from_csv(
        self,
        delivery_period_index: int,
        input_dir: str = str(PROJECT_ROOT / "data" / "traffic")
    ) -> pd.DataFrame:
        """
        从CSV文件加载traffic数据
        
        Returns:
            DataFrame with traffic data
        """
        input_dir = Path(input_dir)
        input_file = input_dir / f"period-{delivery_period_index}.csv"
        
        if not input_file.exists():
            raise FileNotFoundError(f"Traffic file not found: {input_file}")
        
        df = pd.read_csv(input_file)
        
        print(f"Loaded traffic data from {input_file}")
        print(f"  - {len(df)} records")
        print(f"  - {df['timeStepIndex'].nunique()} timesteps")
        print(f"  - {df['advertiserNumber'].nunique()} advertisers")
        
        return df


def _generate_single_period(args):
    """单个period生成函数（用于多进程）"""
    period_idx, output_dir, output_format, compression, generator_kwargs = args
    
    generator = TrafficGenerator(**generator_kwargs)
    
    print(f"\n=== Generating delivery period {period_idx} ===")
    traffic_df = generator.generate_delivery_period(period_idx)
    
    output_file = generator.save_to_file(
        traffic_df,
        period_idx,
        output_dir,
        output_format=output_format,
        compression=compression,
    )
    
    return output_file


def generate_multiple_periods(
    n_periods: int = 2,
    output_dir: str = str(PROJECT_ROOT / "data" / "traffic"),
    start_index: int = 0,
    n_processes: int = 4,
    output_format: str = "parquet",
    compression: str = "snappy",
    **generator_kwargs
):
    """
    生成多个deliveryPeriod的traffic数据（支持多进程并行）
    
    Args:
        n_periods: 生成的period数量
        output_dir: 输出目录
        start_index: 起始period索引（默认0）
        n_processes: 并行进程数（默认4）
        output_format: parquet/csv/both
        compression: Parquet压缩算法
        **generator_kwargs: TrafficGenerator的参数
    """
    from multiprocessing import Pool
    import time
    
    start_time = time.time()
    print(f"Generating {n_periods} periods (index {start_index} to {start_index + n_periods - 1}) using {n_processes} processes...")
    
    # 准备参数
    args_list = [
        (start_index + i, output_dir, output_format, compression, generator_kwargs)
        for i in range(n_periods)
    ]
    
    # 多进程并行生成
    with Pool(processes=n_processes) as pool:
        generated_files = pool.map(_generate_single_period, args_list)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ Generated {n_periods} delivery periods in {elapsed/60:.1f} minutes")
    print(f"✓ Average: {elapsed/n_periods:.1f}s per period")
    print(f"✓ Files saved to {output_dir}")
    print(f"✓ Output format: {output_format}")
    
    return generated_files


if __name__ == '__main__':
    import sys
    
    # 从命令行参数获取: n_periods [start_index]
    # 用法: python traffic_generator.py 30        # 生成0-29
    #      python traffic_generator.py 30 30     # 生成30-59
    n_periods = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    start_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    
    print(f"Generating traffic data for {n_periods} delivery periods (starting from period-{start_index})...")
    
    files = generate_multiple_periods(
        n_periods=n_periods,
        start_index=start_index,
        num_ticks=48,
        num_agents=48,
        pv_num=500000
    )
    
    print("\nGenerated files:")
    for f in files:
        print(f"  - {f}")
    
    # 显示一些样本数据
    print("\nSample data from first file:")
    import pandas as pd
    if Path(files[0]).suffix == ".parquet":
        df = pd.read_parquet(files[0])
    else:
        df = pd.read_csv(files[0])
    print(df.head(10))
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData shape: {df.shape}")
