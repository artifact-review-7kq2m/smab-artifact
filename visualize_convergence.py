#!/usr/bin/env python3
"""
可视化增量测试的收敛趋势

使用方法：
python visualize_convergence.py --input test_results.csv --output convergence_analysis.png
python visualize_convergence.py --input results.json --output convergence_analysis.png
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import argparse
from pathlib import Path
matplotlib.use('Agg')  # 无显示环境

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 命令行参数
parser = argparse.ArgumentParser(description="可视化测试收敛趋势")
parser.add_argument('--input', type=str, required=True, help="输入文件 (JSON或CSV)")
parser.add_argument('--output', type=str, default='convergence_analysis.png', help="输出PNG文件")
args = parser.parse_args()

# 读取结果
input_file = args.input
print(f"📖 正在读取: {input_file}")

if input_file.endswith('.json'):
    with open(input_file, 'r') as f:
        results = json.load(f)
    # JSON格式：合并测试的结果
    df = pd.DataFrame([r for r in results if r.get('test_result', {}).get('success', False)])
    if df.empty:
        print("❌ JSON文件中没有成功的测试结果")
        exit(1)
    test_data = [{
        'periods': r['num_training_periods'],
        'avg_social_welfare': r['test_result']['avg_social_welfare'],
        'avg_platform_revenue': r['test_result']['avg_platform_revenue'],
        'training_sw': r['training_sw'],
        'training_pr': r['training_pr']
    } for r in results if r.get('test_result', {}).get('success')]
elif input_file.endswith('.csv'):
    df = pd.read_csv(input_file)
    test_data = [{
        'periods': row['num_training_periods'],
        'avg_social_welfare': row['avg_social_welfare'],
        'avg_platform_revenue': row['avg_platform_revenue'],
        'training_sw': row.get('total_social_welfare', 0),
        'training_pr': row.get('total_platform_revenue', 0)
    } for _, row in df.iterrows()]
else:
    print("❌ 不支持的文件格式，请使用JSON或CSV")
    exit(1)

print(f"✓ 成功读取 {len(test_data)} 个测试结果")

# 提取数据
periods = [d['periods'] for d in test_data]
test_sw = [d['avg_social_welfare'] for d in test_data]
test_pr = [d['avg_platform_revenue'] for d in test_data]
train_sw = [d['training_sw'] for d in test_data]
train_pr = [d['training_pr'] for d in test_data]

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Incremental Training Convergence Analysis\n(Test Set: Period 50-59)', 
             fontsize=16, fontweight='bold')

# 图1: 测试集社会福利
ax1 = axes[0, 0]
ax1.plot(periods, test_sw, 'o-', linewidth=2, markersize=8, color='#2E86AB', label='Test SW')
ax1.set_xlabel('Number of Training Periods', fontsize=12)
ax1.set_ylabel('Avg Social Welfare (Test Set)', fontsize=12)
ax1.set_title('Test Set: Social Welfare vs Training Data Size', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=11)
# 标注数值
for i, (x, y) in enumerate(zip(periods, test_sw)):
    ax1.annotate(f'{y:.0f}', xy=(x, y), xytext=(0, 10), 
                textcoords='offset points', ha='center', fontsize=9)

# 图2: 测试集平台收入
ax2 = axes[0, 1]
ax2.plot(periods, test_pr, 's-', linewidth=2, markersize=8, color='#A23B72', label='Test PR')
ax2.set_xlabel('Number of Training Periods', fontsize=12)
ax2.set_ylabel('Avg Platform Revenue (Test Set)', fontsize=12)
ax2.set_title('Test Set: Platform Revenue vs Training Data Size', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=11)
# 标注数值
for i, (x, y) in enumerate(zip(periods, test_pr)):
    ax2.annotate(f'{y:.0f}', xy=(x, y), xytext=(0, 10), 
                textcoords='offset points', ha='center', fontsize=9)

# 图3: 相对提升百分比
baseline_sw = test_sw[0]
baseline_pr = test_pr[0]
sw_improvement = [(x - baseline_sw) / baseline_sw * 100 for x in test_sw]
pr_improvement = [(x - baseline_pr) / baseline_pr * 100 for x in test_pr]

ax3 = axes[1, 0]
x_pos = range(len(periods))
width = 0.35
bars1 = ax3.bar([x - width/2 for x in x_pos], sw_improvement, width, 
               label='SW Improvement', color='#2E86AB', alpha=0.7)
bars2 = ax3.bar([x + width/2 for x in x_pos], pr_improvement, width, 
               label='PR Improvement', color='#A23B72', alpha=0.7)
ax3.set_xlabel('Number of Training Periods', fontsize=12)
ax3.set_ylabel('Improvement vs Baseline (%)', fontsize=12)
ax3.set_title('Performance Improvement Relative to Baseline (1 Period)', fontsize=13, fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(periods)
ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax3.grid(True, alpha=0.3, axis='y')
ax3.legend(fontsize=11)

# 标注数值
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -15),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=9)

# 图4: 训练集累积指标
ax4 = axes[1, 1]
ax4_twin = ax4.twinx()

line1 = ax4.plot(periods, train_sw, 'o-', linewidth=2, markersize=8, 
                color='#2E86AB', label='Cumulative Training SW')
ax4.set_xlabel('Number of Training Periods', fontsize=12)
ax4.set_ylabel('Cumulative Training SW', fontsize=12, color='#2E86AB')
ax4.tick_params(axis='y', labelcolor='#2E86AB')

line2 = ax4_twin.plot(periods, train_pr, 's-', linewidth=2, markersize=8, 
                     color='#A23B72', label='Cumulative Training PR')
ax4_twin.set_ylabel('Cumulative Training PR', fontsize=12, color='#A23B72')
ax4_twin.tick_params(axis='y', labelcolor='#A23B72')

ax4.set_title('Training Set: Cumulative Metrics Growth', fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3)

# 合并图例
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax4.legend(lines, labels, loc='upper left', fontsize=11)

plt.tight_layout()
output_file = args.output
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"✓ 可视化图表已保存到: {output_file}")

# 生成总结报告
print("\n" + "="*100)
print("📊 收敛趋势总结")
print("="*100)
print(f"\n训练数据从 1 period 增加到 50 periods：")
print(f"  • 测试集平均社会福利:  {test_sw[0]:.2f} → {test_sw[-1]:.2f}  (变化 {test_sw[-1]-test_sw[0]:+.2f}, {sw_improvement[-1]:+.2f}%)")
print(f"  • 测试集平均平台收入:  {test_pr[0]:.2f} → {test_pr[-1]:.2f}  (变化 {test_pr[-1]-test_pr[0]:+.2f}, {pr_improvement[-1]:+.2f}%)")

print(f"\n最佳性能点：")
best_sw_idx = test_sw.index(max(test_sw))
best_pr_idx = test_pr.index(max(test_pr))
print(f"  • 最高社会福利: {periods[best_sw_idx]} periods训练 → SW={test_sw[best_sw_idx]:.2f}")
print(f"  • 最高平台收入: {periods[best_pr_idx]} periods训练 → PR={test_pr[best_pr_idx]:.2f}")

print(f"\n结论：")
if abs(sw_improvement[-1]) < 1.0:
    print(f"  ⚠️  性能提升不到1%，表明训练数据量增加对测试性能影响极小")
    print(f"  ⚠️  建议分析训练集和测试集的数据分布差异")

if test_sw[-1] < test_sw[best_sw_idx]:
    print(f"  ⚠️  过度训练导致性能下降 (从{test_sw[best_sw_idx]:.2f}降至{test_sw[-1]:.2f})")
    print(f"  ⚠️  建议在{periods[best_sw_idx]} periods停止训练")

print("="*100 + "\n")
