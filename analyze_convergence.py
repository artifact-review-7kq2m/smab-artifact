#!/usr/bin/env python3
"""
分析增量测试的收敛趋势
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 读取结果
result_file = "checkpoints/incremental_test_results_20260129_063822.json"
with open(result_file, 'r') as f:
    results = json.load(f)

# 提取数据
data = []
for r in results:
    data.append({
        '训练Periods': r['num_periods'],
        '训练SW': r['training_sw'],
        '训练PR': r['training_pr'],
        '测试SW': r['test_result']['avg_social_welfare'],
        '测试PR': r['test_result']['avg_platform_revenue']
    })

df = pd.DataFrame(data)

# 计算相对于baseline (period 0)的提升
baseline_sw = df.iloc[0]['测试SW']
baseline_pr = df.iloc[0]['测试PR']

df['SW提升(%)'] = ((df['测试SW'] - baseline_sw) / baseline_sw * 100).round(2)
df['PR提升(%)'] = ((df['测试PR'] - baseline_pr) / baseline_pr * 100).round(2)

print("\n" + "="*100)
print("📊 增量测试收敛分析报告")
print("="*100)
print(f"测试集: Period 50-59 (10个periods的平均)")
print(f"训练集: 逐步累积 Period 0, 0-20, 0-40, 0-49")
print("="*100 + "\n")

print("📈 测试性能随训练数据增加的变化:\n")
print(df.to_string(index=False))
print()

# 计算增量提升
print("\n" + "="*100)
print("📊 增量提升分析")
print("="*100)
for i in range(1, len(df)):
    prev = df.iloc[i-1]
    curr = df.iloc[i]
    
    sw_delta = curr['测试SW'] - prev['测试SW']
    pr_delta = curr['测试PR'] - prev['测试PR']
    sw_pct = (sw_delta / prev['测试SW'] * 100) if prev['测试SW'] > 0 else 0
    pr_pct = (pr_delta / prev['测试PR'] * 100) if prev['测试PR'] > 0 else 0
    
    print(f"\n从 {prev['训练Periods']} periods → {curr['训练Periods']} periods:")
    print(f"  测试SW变化: {sw_delta:+.2f} ({sw_pct:+.3f}%)")
    print(f"  测试PR变化: {pr_delta:+.2f} ({pr_pct:+.3f}%)")

# 关键发现
print("\n" + "="*100)
print("🔍 关键发现")
print("="*100)

max_sw = df['测试SW'].max()
min_sw = df['测试SW'].min()
sw_range = max_sw - min_sw
sw_range_pct = (sw_range / baseline_sw * 100)

max_pr = df['测试PR'].max()
min_pr = df['测试PR'].min()
pr_range = max_pr - min_pr
pr_range_pct = (pr_range / baseline_pr * 100)

print(f"\n1. 性能波动范围:")
print(f"   - 社会福利: [{min_sw:.2f}, {max_sw:.2f}], 波动 {sw_range:.2f} ({sw_range_pct:.2f}%)")
print(f"   - 平台收入: [{min_pr:.2f}, {max_pr:.2f}], 波动 {pr_range:.2f} ({pr_range_pct:.2f}%)")

print(f"\n2. 最佳性能:")
best_sw_idx = df['测试SW'].idxmax()
best_pr_idx = df['测试PR'].idxmax()
print(f"   - 最佳SW: {df.iloc[best_sw_idx]['训练Periods']} periods训练 → SW={df.iloc[best_sw_idx]['测试SW']:.2f}")
print(f"   - 最佳PR: {df.iloc[best_pr_idx]['训练Periods']} periods训练 → PR={df.iloc[best_pr_idx]['测试PR']:.2f}")

print(f"\n3. 收敛情况:")
total_improvement_sw = df.iloc[-1]['测试SW'] - df.iloc[0]['测试SW']
total_improvement_pr = df.iloc[-1]['测试PR'] - df.iloc[0]['测试PR']
total_improvement_sw_pct = (total_improvement_sw / df.iloc[0]['测试SW'] * 100)
total_improvement_pr_pct = (total_improvement_pr / df.iloc[0]['测试PR'] * 100)

print(f"   - 总体提升 (0→49 periods):")
print(f"     SW: {total_improvement_sw:+.2f} ({total_improvement_sw_pct:+.2f}%)")
print(f"     PR: {total_improvement_pr:+.2f} ({total_improvement_pr_pct:+.2f}%)")

if abs(total_improvement_sw_pct) < 1.0 and abs(total_improvement_pr_pct) < 1.0:
    print(f"\n   ⚠️  性能提升<1%，说明:")
    print(f"      - 训练数据量对测试性能影响很小")
    print(f"      - 可能模型已在少量数据上达到性能瓶颈")
    print(f"      - 或训练集与测试集分布差异较大")

# 检查过拟合
if df.iloc[-1]['测试SW'] < df.iloc[-2]['测试SW']:
    print(f"\n   ⚠️  从40→49 periods性能下降，可能存在:")
    print(f"      - 轻微过拟合")
    print(f"      - 或训练数据后期质量问题")

print("\n" + "="*100)
print("💡 建议")
print("="*100)
print("1. 检查训练集和测试集的数据分布差异")
print("2. 分析不同period的数据特征（流量模式、广告主行为等）")
print("3. 考虑增强学习机制，更好地利用历史经验")
print("4. 尝试不同的测试集划分方式")
print("="*100 + "\n")

# 保存CSV
csv_file = "checkpoints/convergence_analysis.csv"
df.to_csv(csv_file, index=False, encoding='utf-8')
print(f"✓ 详细数据已保存到: {csv_file}\n")
