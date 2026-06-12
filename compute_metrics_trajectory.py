#!/usr/bin/env python3
"""
计算 ReasoningBank 指标 - Trajectory 极速版（与 MAAB 格式对标）

关键改进：
- 使用 trajectory.parquet 而不是 complete.parquet
- Trajectory 只有 2,304 行（48 timesteps × 48 advertisers）
- Complete 有 2400万+ 行（每个 PV）
- 性能：complete 需要 2-3 秒，trajectory 只需 0.01 秒
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import time

PROJECT_ROOT = Path(__file__).resolve().parent


def compute_period_metrics(
    period_idx: int,
    data_dir: str = str(PROJECT_ROOT / "data" / "trajectory"),
    welfare_mode: str = "cpa-penalized",
) -> dict:
    """
    计算单个 period 的 P, R, C 指标（使用 Trajectory Parquet - 极速版）

    Args:
        period_idx: period 索引（50-59）
        data_dir: trajectory 数据目录

    Returns:
        {
            'period': int,
            'status': 'complete' / 'incomplete' / 'missing',
        'social_welfare_P': float,
        'raw_social_welfare_value': float,
            'platform_revenue_R': float,
            'total_conversion_C': float,
            'p_r_ratio': float,
            'read_time': float,
            'file_format': 'parquet' / 'csv',
        }
    """
    result = {
        'period': period_idx,
        'social_welfare_P': 0.0,
        'raw_social_welfare_value': 0.0,
        'platform_revenue_R': 0.0,
        'total_conversion_C': 0.0,
        'p_r_ratio': 0.0,
        'read_time': 0.0,
        'status': 'missing',
        'file_format': None,
        'welfare_mode': None,
    }

    data_dir_path = Path(data_dir)

    traj_file = None
    file_format = None

    # 优先使用标准 trajectory 文件；兼容 MAAB 的 trajectory-test 命名。
    for candidate, candidate_format in (
        (data_dir_path / f"period-{period_idx}-trajectory.parquet", "parquet"),
        (data_dir_path / f"period-{period_idx}-trajectory-test.parquet", "parquet"),
        (data_dir_path / f"period-{period_idx}-trajectory.csv", "csv"),
        (data_dir_path / f"period-{period_idx}-trajectory-test.csv", "csv"),
    ):
        if candidate.exists():
            traj_file = candidate
            file_format = candidate_format
            break

    if traj_file is None:
        print(f"⚠️  Period-{period_idx}: trajectory 文件不存在")
        return result

    try:
        # 📍 时间统计：开始读取
        start_read = time.time()

        # ✅ 关键改进：使用 trajectory（只有 2,304 行）
        if file_format == 'parquet':
            df = pd.read_parquet(traj_file)
        else:
            df = pd.read_csv(traj_file)

        read_time = time.time() - start_read

        print(f"✓ Period-{period_idx}: 已读取 trajectory {len(df):,} 行 ({file_format.upper()}, {read_time:.3f}s)")

        # 检查必要列
        required_cols = ['timeStepIndex', 'realAllCost', 'realAllValue', 'realAllConversion']
        if not all(c in df.columns for c in required_cols):
            print(f"  ⚠️  缺少必要列: {[c for c in required_cols if c not in df.columns]}")
            result['status'] = 'incomplete'
            return result

        # 获取最后一个 timestep（累积到整个 period 的值）
        max_timestep = df['timeStepIndex'].max()
        final_step = df[df['timeStepIndex'] == max_timestep]

        # raw value = 最后 timestep 的 realAllValue 之和
        raw_value_P = float(final_step['realAllValue'].sum())

        welfare_cols = ['CPAConstraint', 'reward_continuous']
        if welfare_mode == "cpa-penalized" and all(c in df.columns for c in welfare_cols):
            # 与 main_test_gave.py / TrainingOrchestrator 对齐的 CPA penalty 口径
            actual_cpa = df['realAllCost'] / (df['realAllValue'] + 1e-10)
            penalty = np.where(
                (df['realAllValue'] > 0) & (actual_cpa > df['CPAConstraint']),
                (df['CPAConstraint'] / (actual_cpa + 1e-10)) ** 2,
                1.0,
            )
            P = float((penalty * df['reward_continuous'].fillna(0)).sum())
            actual_welfare_mode = 'cpa_penalized_reward'
        elif welfare_mode == "cpa-penalized":
            missing = [c for c in welfare_cols if c not in df.columns]
            print(f"  ⚠️  缺少 CPA penalty 列 {missing}，回退到 raw realAllValue 口径")
            P = raw_value_P
            actual_welfare_mode = 'raw_realAllValue'
        else:
            P = raw_value_P
            actual_welfare_mode = 'raw_realAllValue'

        # R (平台收益) = 最后 timestep 的 realAllCost 之和
        R = float(final_step['realAllCost'].sum())

        # C (总转化数) = 最后 timestep 的 realAllConversion 之和
        C = float(final_step['realAllConversion'].sum())

        # P/R 比率
        ratio = P / R if R > 0 else 0.0

        result.update({
            'social_welfare_P': P,
            'raw_social_welfare_value': raw_value_P,
            'platform_revenue_R': R,
            'total_conversion_C': C,
            'p_r_ratio': ratio,
            'read_time': read_time,
            'status': 'complete',
            'file_format': file_format,
            'welfare_mode': actual_welfare_mode,
        })

        print(f"  📊 P={P:,.4f} ({actual_welfare_mode}), R={R:,.4f}, C={C:,.2f}, rawValue={raw_value_P:,.4f}, P/R={ratio:.4f}")

    except Exception as e:
        print(f"  ❌ 读取失败: {e}")
        result['status'] = 'error'

    return result


def _parse_periods(periods_arg: str, start_period: int, periods_count: int):
    if periods_arg:
        parsed = []
        for part in periods_arg.split(','):
            part = part.strip()
            if not part:
                continue
            if '-' in part:
                left, right = part.split('-', 1)
                parsed.extend(range(int(left), int(right) + 1))
            else:
                parsed.append(int(part))
        return parsed
    return list(range(start_period, start_period + periods_count))


def main():
    parser = argparse.ArgumentParser(description="计算 ReasoningBank trajectory 聚合指标")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data" / "trajectory"))
    parser.add_argument("--start-period", type=int, default=50)
    parser.add_argument("--periods-count", type=int, default=10)
    parser.add_argument("--periods", type=str, default="", help="逗号/范围格式，例如: 0,1,5-9")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument(
        "--welfare-mode",
        type=str,
        choices=["raw", "cpa-penalized"],
        default="cpa-penalized",
        help="社会福利口径：raw 使用最终 realAllValue；cpa-penalized 与 main_test_gave.py 日志口径对齐",
    )
    args = parser.parse_args()

    periods = _parse_periods(args.periods, args.start_period, args.periods_count)
    data_dir = args.data_dir
    period_label = f"{min(periods)}-{max(periods)}" if periods else "none"

    print("=" * 100)
    print("⚡ ReasoningBank 聚合指标计算（Trajectory 高速版）")
    print("=" * 100)
    print(f"\n计算 periods: {periods}")
    print(f"数据目录: {data_dir}\n")

    all_results = []
    total_read_time = 0

    overall_start = time.time()

    for p in periods:
        result = compute_period_metrics(p, data_dir, args.welfare_mode)
        all_results.append(result)
        if result['status'] == 'complete':
            total_read_time += result['read_time']

    overall_time = time.time() - overall_start

    # 筛选成功的结果
    complete_results = [r for r in all_results if r['status'] == 'complete']
    incomplete_results = [r for r in all_results if r['status'] in ['incomplete', 'missing', 'error']]

    print("\n" + "=" * 100)
    print("计算结果")
    print("=" * 100)

    if not complete_results:
        print("❌ 没有成功读取的 period 数据")
        return

    print(f"\n✅ 成功读取: {len(complete_results)} / {len(all_results)} periods")
    if incomplete_results:
        incomplete_periods = [r['period'] for r in incomplete_results]
        print(f"⚠️  未成功读取: {incomplete_periods}")

    # 提取数值
    p_values = [float(r['social_welfare_P']) for r in complete_results]
    raw_p_values = [float(r['raw_social_welfare_value']) for r in complete_results]
    r_values = [float(r['platform_revenue_R']) for r in complete_results]
    c_values = [float(r['total_conversion_C']) for r in complete_results]
    ratio_values = [float(r['p_r_ratio']) for r in complete_results]
    read_times = [float(r['read_time']) for r in complete_results]

    # 统计
    summary = {
        'test_summary': {
            'total_periods': len(all_results),
            'complete_periods': len(complete_results),
            'incomplete_periods': len(incomplete_results),
            'period_range': f"{min(periods)}-{max(periods)}",
            'complete_period_list': [r['period'] for r in complete_results],
            'incomplete_period_list': [r['period'] for r in incomplete_results],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        },
        'social_welfare_P': {
            'mean': float(np.mean(p_values)),
            'std': float(np.std(p_values)),
            'min': float(np.min(p_values)),
            'max': float(np.max(p_values)),
            'sum': float(np.sum(p_values)),
            'mode': complete_results[0].get('welfare_mode'),
        },
        'raw_social_welfare_value': {
            'mean': float(np.mean(raw_p_values)),
            'std': float(np.std(raw_p_values)),
            'min': float(np.min(raw_p_values)),
            'max': float(np.max(raw_p_values)),
            'sum': float(np.sum(raw_p_values)),
        },
        'platform_revenue_R': {
            'mean': float(np.mean(r_values)),
            'std': float(np.std(r_values)),
            'min': float(np.min(r_values)),
            'max': float(np.max(r_values)),
            'sum': float(np.sum(r_values)),
        },
        'total_conversion_C': {
            'mean': float(np.mean(c_values)),
            'std': float(np.std(c_values)),
            'min': float(np.min(c_values)),
            'max': float(np.max(c_values)),
            'sum': float(np.sum(c_values)),
        },
        'p_r_ratio': {
            'mean': float(np.mean(ratio_values)),
            'std': float(np.std(ratio_values)),
            'min': float(np.min(ratio_values)),
            'max': float(np.max(ratio_values)),
        },
        'performance': {
            'total_read_time': float(total_read_time),
            'total_elapsed_time': float(overall_time),
            'avg_read_time_per_period': float(total_read_time / len(complete_results)),
        },
        'period_details': [
            {
                'period': r['period'],
                'social_welfare_P': float(r['social_welfare_P']),
                'raw_social_welfare_value': float(r['raw_social_welfare_value']),
                'platform_revenue_R': float(r['platform_revenue_R']),
                'total_conversion_C': float(r['total_conversion_C']),
                'p_r_ratio': float(r['p_r_ratio']),
                'read_time': float(r['read_time']),
                'file_format': r['file_format'],
                'welfare_mode': r.get('welfare_mode'),
                'status': r['status'],
            }
            for r in all_results
        ],
    }

    # 输出统计
    print("\n📊 各 Period 详细结果:")
    print("  Period     P(社会福利)      R(平台收益)     C(转化数)      P/R      读取时间")
    print("  " + "-" * 90)
    for r in all_results:
        status_icon = "✓" if r['status'] == 'complete' else "✗" if r['status'] == 'missing' else "~"
        if r['status'] == 'complete':
            print(
                f"  {status_icon} {int(r['period']):>6}  {float(r['social_welfare_P']):>12.4f}  "
                f"{float(r['platform_revenue_R']):>12.4f}  {float(r['total_conversion_C']):>10.2f}  "
                f"{float(r['p_r_ratio']):>8.4f}  {float(r['read_time']):>6.3f}s"
            )
        else:
            print(f"  {status_icon} {int(r['period']):>6}  {'N/A':>12}  {'N/A':>12}  {'N/A':>10}  {'N/A':>8}  {'N/A':>6}")
    print("  " + "-" * 90)
    print(f"  {'均值':>6}  {summary['social_welfare_P']['mean']:>12.4f}  "
          f"{summary['platform_revenue_R']['mean']:>12.4f}  "
          f"{summary['total_conversion_C']['mean']:>10.2f}  "
          f"{summary['p_r_ratio']['mean']:>8.4f}")
    print(f"  {'标准差':>6}  {summary['social_welfare_P']['std']:>12.4f}  "
          f"{summary['platform_revenue_R']['std']:>12.4f}  "
          f"{summary['total_conversion_C']['std']:>10.2f}  "
          f"{summary['p_r_ratio']['std']:>8.4f}")

    print("\n📈 指标汇总:")
    print(f"  社会福利 P:")
    print(f"    口径: {summary['social_welfare_P']['mode']}")
    print(f"    平均值: {summary['social_welfare_P']['mean']:.4f}")
    print(f"    标准差: {summary['social_welfare_P']['std']:.4f}")
    print(f"    范围: [{summary['social_welfare_P']['min']:.4f}, {summary['social_welfare_P']['max']:.4f}]")
    print(f"    总和: {summary['social_welfare_P']['sum']:.4f}")
    print(f"    raw realAllValue 平均值: {summary['raw_social_welfare_value']['mean']:.4f}")

    print(f"\n  平台收益 R:")
    print(f"    平均值: {summary['platform_revenue_R']['mean']:.4f}")
    print(f"    标准差: {summary['platform_revenue_R']['std']:.4f}")
    print(f"    范围: [{summary['platform_revenue_R']['min']:.4f}, {summary['platform_revenue_R']['max']:.4f}]")
    print(f"    总和: {summary['platform_revenue_R']['sum']:.4f}")

    print(f"\n  总转化数 C:")
    print(f"    平均值: {summary['total_conversion_C']['mean']:.2f}")
    print(f"    标准差: {summary['total_conversion_C']['std']:.2f}")
    print(f"    范围: [{summary['total_conversion_C']['min']:.2f}, {summary['total_conversion_C']['max']:.2f}]")
    print(f"    总和: {summary['total_conversion_C']['sum']:.2f}")

    print(f"\n  P/R 比率:")
    print(f"    平均值: {summary['p_r_ratio']['mean']:.4f}")
    print(f"    标准差: {summary['p_r_ratio']['std']:.4f}")
    print(f"    范围: [{summary['p_r_ratio']['min']:.4f}, {summary['p_r_ratio']['max']:.4f}]")

    print(f"\n⚡ 性能统计:")
    print(f"  总读取时间:    {summary['performance']['total_read_time']:.2f} 秒")
    print(f"  平均单文件:    {summary['performance']['avg_read_time_per_period']:.3f} 秒")
    print(f"  总耗时:        {summary['performance']['total_elapsed_time']:.2f} 秒")

    # 保存结果
    output_dir = Path(data_dir) / ".." / "analysis"
    output_dir.mkdir(exist_ok=True)

    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    json_file = output_dir / f"periods_{period_label}_aggregate_stats_trajectory.json"
    txt_file = output_dir / f"periods_{period_label}_aggregate_report_trajectory.txt"

    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 结果已保存 JSON: {json_file}")

    # 生成文本报告
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append(f"ReasoningBank 聚合指标报告 (Period {period_label}) - Trajectory 高速版")
    report_lines.append("=" * 100)
    report_lines.append("")
    report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"成功 periods: {len(complete_results)} / {len(all_results)}")
    report_lines.append(f"总读取时间: {summary['performance']['total_read_time']:.2f} 秒")
    report_lines.append(f"")
    report_lines.append(f"【社会福利 P (Social Welfare)】")
    report_lines.append(f"  定义: 与 main_test_gave.py 对齐的 CPA penalty 后 reward_continuous 总和")
    report_lines.append(f"  口径: {summary['social_welfare_P']['mode']}")
    report_lines.append(f"  平均值: {summary['social_welfare_P']['mean']:.4f}")
    report_lines.append(f"  标准差: {summary['social_welfare_P']['std']:.4f}")
    report_lines.append(f"  raw realAllValue 平均值: {summary['raw_social_welfare_value']['mean']:.4f}")
    report_lines.append(f"  ")
    report_lines.append(f"【平台收益 R (Platform Revenue)】")
    report_lines.append(f"  定义: 实际向广告主收取的费用总和")
    report_lines.append(f"  平均值: {summary['platform_revenue_R']['mean']:.4f}")
    report_lines.append(f"  标准差: {summary['platform_revenue_R']['std']:.4f}")
    report_lines.append(f"  ")
    report_lines.append(f"【转化数 C (Total Conversion)】")
    report_lines.append(f"  定义: 广告实际获得的转化总数")
    report_lines.append(f"  平均值: {summary['total_conversion_C']['mean']:.2f}")
    report_lines.append(f"  标准差: {summary['total_conversion_C']['std']:.2f}")
    report_lines.append(f"  ")
    report_lines.append(f"【P/R 比率】")
    report_lines.append(f"  定义: 社会福利与平台收益的比值，反映效率")
    report_lines.append(f"  平均值: {summary['p_r_ratio']['mean']:.4f}")
    report_lines.append(f"  标准差: {summary['p_r_ratio']['std']:.4f}")
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("各 Period 详细结果")
    report_lines.append("=" * 100)
    report_lines.append("")
    for r in all_results:
        if r['status'] == 'complete':
            report_lines.append(f"Period {r['period']}:")
            report_lines.append(f"  社会福利 P:    {r['social_welfare_P']:>12.4f}")
            report_lines.append(f"  Raw Value:     {r['raw_social_welfare_value']:>12.4f}")
            report_lines.append(f"  平台收益 R:    {r['platform_revenue_R']:>12.4f}")
            report_lines.append(f"  转化数 C:      {r['total_conversion_C']:>12.2f}")
            report_lines.append(f"  P/R 比率:      {r['p_r_ratio']:>12.4f}")
            report_lines.append(f"  读取时间:      {r['read_time']:>12.3f}s ({r['file_format'].upper()})")
            report_lines.append("")
        else:
            report_lines.append(f"Period {r['period']}: {r['status']} ⚠️")
            report_lines.append("")

    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    print(f"✓ 结果已保存 TXT: {txt_file}")

    print("\n" + "=" * 100)
    print("✅ 计算完成")
    print("=" * 100)

    return summary


if __name__ == '__main__':
    summary = main()
