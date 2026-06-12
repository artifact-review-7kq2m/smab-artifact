"""Mock Traffic生成器 - 用于快速测试"""

import pandas as pd
import numpy as np


def generate_mock_traffic(num_periods=1, num_timesteps=3, num_advertisers=48):
    """
    生成简化的mock traffic数据用于测试
    
    Returns:
        DataFrame with 11 columns (初始traffic字段)
    """
    np.random.seed(42)
    
    records = []
    pv_index = 0
    
    for period_idx in range(num_periods):
        for timestep_idx in range(num_timesteps):
            # 每个timestep生成一些PV
            num_pvs_per_adv = np.random.randint(5, 15, size=num_advertisers)
            
            for adv_num in range(num_advertisers):
                num_pvs = num_pvs_per_adv[adv_num]
                
                # 广告主基本信息
                budget = np.random.uniform(5000, 20000)
                cpa = np.random.uniform(10, 50)
                adv_cat = adv_num % 3  # 3 groups
                
                # 剩余预算（简化计算）
                time_ratio = timestep_idx / max(num_timesteps, 1)
                remaining = budget * (1 - time_ratio * 0.8)
                
                # 该广告主的所有PV
                for _ in range(num_pvs):
                    records.append({
                        'deliveryPeriodIndex': period_idx,
                        'advertiserNumber': adv_num,
                        'advertiserCategoryIndex': adv_cat,
                        'budget': budget,
                        'CPAConstraint': cpa,
                        'timeStepIndex': timestep_idx,
                        'remainingBudget': remaining,
                        'pvIndex': pv_index,
                        'pValue': np.random.uniform(1, 100),
                        'pValueSigma': np.random.uniform(0.1, 1.0),
                        'isEnd': 1.0 if timestep_idx == num_timesteps - 1 else 0.0
                    })
                    pv_index += 1
    
    return pd.DataFrame(records)
