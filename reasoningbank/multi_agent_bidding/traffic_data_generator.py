"""
Traffic数据生成器
仅生成广告位信息（pValue等），不包含出价和拍卖结果
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from pathlib import Path


class TrafficDataGenerator:
    """
    生成traffic数据
    
    数据包含：
    - deliveryPeriodIndex: 投放周期索引
    - advertiserNumber: 广告主编号 (0-47)
    - advertiserCategoryIndex: 广告主类别索引
    - budget: 预算
    - CPAConstraint: CPA约束
    - timeStepIndex: 时间步索引
    - remainingBudget: 剩余预算
    - pvIndex: 展示机会索引
    - pValue: 预估价值
    - pValueSigma: 预估价值方差
    
    不包含：
    - bid: 出价
    - cost: 支付成本
    - isExposed: 是否曝光
    - conversionAction: 是否转化
    """
    
    def __init__(
        self,
        n_advertisers: int = 48,
        n_categories: int = 6,
        n_timesteps_per_period: int = 48,
        n_pvs_per_timestep: int = 2000,
        seed: int = 42
    ):
        """
        Args:
            n_advertisers: 广告主数量
            n_categories: 类别数量
            n_timesteps_per_period: 每个周期的时间步数
            n_pvs_per_timestep: 每个时间步的展示机会数
            seed: 随机种子
        """
        self.n_advertisers = n_advertisers
        self.n_categories = n_categories
        self.n_timesteps_per_period = n_timesteps_per_period
        self.n_pvs_per_timestep = n_pvs_per_timestep
        
        self.rng = np.random.RandomState(seed)
        
        # 初始化广告主属性
        self.advertiser_info = self._initialize_advertisers()
    
    def _initialize_advertisers(self) -> pd.DataFrame:
        """初始化广告主属性"""
        advertisers = []
        
        # 每个类别8个广告主
        advertisers_per_category = self.n_advertisers // self.n_categories
        
        for adv_id in range(self.n_advertisers):
            category = adv_id // advertisers_per_category
            
            # 预算范围：500-3000
            budget = self.rng.uniform(500, 3000)
            
            # CPA约束范围：5-15
            cpa_constraint = self.rng.uniform(5, 15)
            
            advertisers.append({
                'advertiserNumber': adv_id,
                'advertiserCategoryIndex': category,
                'budget': budget,
                'CPAConstraint': cpa_constraint
            })
        
        return pd.DataFrame(advertisers)
    
    def generate_period_traffic(
        self,
        delivery_period_index: int
    ) -> pd.DataFrame:
        """
        生成一个delivery period的traffic数据
        
        Args:
            delivery_period_index: 周期索引
            
        Returns:
            包含所有时间步和广告主的traffic数据
        """
        all_records = []
        
        # 为每个广告主维护剩余预算
        remaining_budgets = {
            adv_id: self.advertiser_info.loc[adv_id, 'budget']
            for adv_id in range(self.n_advertisers)
        }
        
        for timestep in range(self.n_timesteps_per_period):
            timestep_records = self._generate_timestep_traffic(
                delivery_period_index,
                timestep,
                remaining_budgets
            )
            all_records.extend(timestep_records)
        
        return pd.DataFrame(all_records)
    
    def _generate_timestep_traffic(
        self,
        delivery_period_index: int,
        timestep_index: int,
        remaining_budgets: Dict[int, float]
    ) -> List[Dict]:
        """生成一个时间步的traffic数据"""
        records = []
        
        # 为每个广告主生成记录
        for adv_id in range(self.n_advertisers):
            adv_info = self.advertiser_info.loc[adv_id]
            
            # 为每个展示机会生成pValue
            for pv_idx in range(self.n_pvs_per_timestep):
                # 生成预估价值（CTR * CVR类的预估）
                # 使用对数正态分布，更符合真实情况
                pvalue = self.rng.lognormal(mean=-5.5, sigma=1.2)
                pvalue = np.clip(pvalue, 0.0001, 0.05)  # 限制在合理范围
                
                # pValue的方差（不确定性）
                pvalue_sigma = pvalue * self.rng.uniform(0.05, 0.2)
                
                record = {
                    'deliveryPeriodIndex': delivery_period_index,
                    'advertiserNumber': adv_id,
                    'advertiserCategoryIndex': adv_info['advertiserCategoryIndex'],
                    'budget': adv_info['budget'],
                    'CPAConstraint': adv_info['CPAConstraint'],
                    'timeStepIndex': timestep_index,
                    'remainingBudget': remaining_budgets[adv_id],
                    'pvIndex': pv_idx,
                    'pValue': pvalue,
                    'pValueSigma': pvalue_sigma,
                    # 出价和拍卖结果字段留空
                    'bid': 0.0,
                    'xi': 0.0,
                    'adSlot': 0.0,
                    'cost': 0.0,
                    'isExposed': 0.0,
                    'conversionAction': 0.0,
                    'leastWinningCost': 0.0,
                    'isEnd': 0.0
                }
                
                records.append(record)
        
        return records
    
    def generate_multiple_periods(
        self,
        n_periods: int = 2,
        start_period_index: int = 28,
        output_dir: str = None,
        output_format: str = "parquet",
        compression: str = "snappy",
    ) -> List[pd.DataFrame]:
        """
        生成多个delivery period的数据
        
        Args:
            n_periods: 生成的周期数
            start_period_index: 起始周期索引
            output_dir: 输出目录路径
            
        Returns:
            每个周期的DataFrame列表
        """
        dataframes = []
        
        for i in range(n_periods):
            period_idx = start_period_index + i
            print(f"Generating traffic data for period {period_idx}...")
            
            df = self.generate_period_traffic(period_idx)
            dataframes.append(df)
            
            # 保存到文件
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                
                if output_format == "parquet":
                    filename = output_path / f"period-{period_idx}.parquet"
                    df.to_parquet(filename, compression=compression, index=False)
                elif output_format == "csv":
                    filename = output_path / f"period-{period_idx}.csv"
                    df.to_csv(filename, index=False)
                elif output_format == "both":
                    csv_file = output_path / f"period-{period_idx}.csv"
                    df.to_csv(csv_file, index=False)
                    filename = output_path / f"period-{period_idx}.parquet"
                    df.to_parquet(filename, compression=compression, index=False)
                else:
                    raise ValueError(f"Unsupported output_format: {output_format}")
                print(f"  Saved to {filename}")
                print(f"  Shape: {df.shape}")
                print(f"  Total records: {len(df)}")
                print(f"  Advertisers: {df['advertiserNumber'].nunique()}")
                print(f"  Timesteps: {df['timeStepIndex'].nunique()}")
                print()
        
        return dataframes
    
    def get_advertiser_info(self) -> pd.DataFrame:
        """获取广告主信息"""
        return self.advertiser_info.copy()


def main():
    """测试生成器"""
    # 创建生成器
    generator = TrafficDataGenerator(
        n_advertisers=48,
        n_categories=6,
        n_timesteps_per_period=48,
        n_pvs_per_timestep=2000,
        seed=42
    )
    
    # 生成2个周期的数据
    project_root = Path(__file__).resolve().parents[2]
    output_dir = os.environ.get(
        "REASONINGBANK_TRAFFIC_OUTPUT_DIR",
        str(project_root / "data" / "traffic_generated"),
    )
    dataframes = generator.generate_multiple_periods(
        n_periods=2,
        start_period_index=28,
        output_dir=output_dir
    )
    
    # 显示广告主信息
    print("Advertiser Information:")
    print(generator.get_advertiser_info())
    
    # 显示第一个周期的示例数据
    print("\nSample data from first period:")
    print(dataframes[0].head(10))
    print("\nData statistics:")
    print(dataframes[0].describe())


if __name__ == "__main__":
    main()
