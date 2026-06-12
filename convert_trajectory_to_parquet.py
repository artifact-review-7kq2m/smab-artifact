#!/usr/bin/env python3
"""
将 trajectory CSV 文件转换为 Parquet 格式

Parquet 的优势：
  - 压缩率：~85%（49.8GB → 7.2GB）
  - 读取速度：25倍快（2-3秒 vs 49秒）

用法:
  python convert_trajectory_to_parquet.py --periods 50-59
  python convert_trajectory_to_parquet.py --periods 50-59 --compress snappy
"""

import os
import sys
import argparse
import pandas as pd
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.convert_csv_to_parquet_cleanup import convert_one

def convert_trajectory_csv_to_parquet(
    csv_file: Path,
    output_dir: Path = None,
    compress: str = 'snappy',
    delete_csv: bool = False,
) -> dict:
    """
    将单个 trajectory CSV 文件转换为 Parquet 格式

    Args:
        csv_file: 输入 CSV 文件路径
        output_dir: 输出目录（默认 = CSV 文件所在目录）
        compress: 压缩算法（'snappy', 'gzip', 'brotli' 或 None）

    Returns:
        {
            'input_file': str,
            'output_file': str,
            'csv_size_mb': float,
            'parquet_size_mb': float,
            'compression_ratio': float,
            'num_rows': int,
            'convert_time': float,
            'status': 'success' / 'error',
            'error_msg': str or None,
        }
    """
    result = {
        'input_file': str(csv_file),
        'output_file': None,
        'csv_size_mb': 0.0,
        'parquet_size_mb': 0.0,
        'compression_ratio': 0.0,
        'num_rows': 0,
        'convert_time': 0.0,
        'status': 'error',
        'error_msg': None,
    }

    if output_dir is None:
        output_dir = csv_file.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 确定输出文件名
    parquet_file = output_dir / (csv_file.stem + '.parquet')

    if not csv_file.exists():
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                parquet_size = parquet_file.stat().st_size / (1024 * 1024)
                print(f"  ✓ 已存在 Parquet，跳过转换: {parquet_file.name} ({len(df):,} 行)")
                result.update({
                    'output_file': str(parquet_file),
                    'parquet_size_mb': parquet_size,
                    'num_rows': len(df),
                    'status': 'success',
                    'error_msg': None,
                })
                return result
            except Exception as e:
                result['error_msg'] = f"CSV不存在且读取现有Parquet失败: {e}"
                return result
        result['error_msg'] = f"文件不存在: {csv_file}"
        return result

    try:
        print(f"\n  📖 流式转换 CSV: {csv_file.name}")
        converted = convert_one(
            csv_path=csv_file,
            compression=compress,
            block_size=64 * 1024 * 1024,
            delete_csv=delete_csv,
        )

        if converted["status"] in {"converted", "converted_deleted", "deleted_existing_parquet"}:
            csv_size = converted["csv_size"] / (1024 * 1024)
            parquet_size = converted["parquet_size"] / (1024 * 1024)
            compression_ratio = (1 - parquet_size / csv_size) * 100 if csv_size > 0 else 0
            print(
                f"     ✓ {converted['rows']:,} 行，"
                f"{csv_size:.2f} MB → {parquet_size:.2f} MB "
                f"({compression_ratio:.1f}% 压缩)，耗时 {converted['elapsed_sec']:.2f}s"
            )
            if converted["status"] in {"converted_deleted", "deleted_existing_parquet"}:
                print(f"  🧹 已删除源CSV: {csv_file.name}")
            result.update({
                'output_file': str(parquet_file),
                'csv_size_mb': csv_size,
                'parquet_size_mb': parquet_size,
                'compression_ratio': compression_ratio,
                'num_rows': converted["rows"],
                'convert_time': converted["elapsed_sec"],
                'status': 'success',
                'error_msg': None,
            })
        else:
            result['error_msg'] = converted.get("error") or converted["status"]
            print(f"  ❌ 转换失败: {result['error_msg']}")

    except Exception as e:
        result['error_msg'] = str(e)
        print(f"  ❌ 转换失败: {e}")

    return result


def parse_period_range(period_str: str):
    """解析 period 范围: '50-59' -> [50, 51, ..., 59]"""
    if '-' in period_str:
        start, end = map(int, period_str.split('-'))
        return list(range(start, end + 1))
    else:
        return [int(period_str)]


def main():
    parser = argparse.ArgumentParser(
        description="将 trajectory CSV 文件批量转换为 Parquet 格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 转换 period 50-59
  python convert_trajectory_to_parquet.py --periods 50-59

  # 转换单个 period
  python convert_trajectory_to_parquet.py --periods 50

  # 指定数据目录
  python convert_trajectory_to_parquet.py --periods 50-59 --data-dir /path/to/data

  # 指定压缩算法
  python convert_trajectory_to_parquet.py --periods 50-59 --compress gzip
        """,
    )

    parser.add_argument(
        '--periods',
        type=str,
        default='50-59',
        help='Period 范围或单个 period（默认: 50-59）',
    )

    parser.add_argument(
        '--data-dir',
        type=str,
        default=str(PROJECT_ROOT / 'data' / 'trajectory'),
        help='数据目录',
    )

    parser.add_argument(
        '--compress',
        type=str,
        default='snappy',
        choices=['snappy', 'gzip', 'brotli', None],
        help='压缩算法（默认: snappy）',
    )
    parser.add_argument(
        '--delete-csv',
        action='store_true',
        help='转换成功后删除源 trajectory CSV。默认不删除。',
    )

    args = parser.parse_args()

    periods = parse_period_range(args.periods)
    data_dir = Path(args.data_dir)

    print("=" * 80)
    print("🔄 Trajectory CSV → Parquet 批量转换")
    print("=" * 80)
    print(f"\nPeriods: {periods}")
    print(f"数据目录: {data_dir}")
    print(f"压缩算法: {args.compress}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    all_results = []
    total_csv_size = 0.0
    total_parquet_size = 0.0
    total_time = 0.0
    success_count = 0

    for period in periods:
        csv_file = data_dir / f"period-{period}-trajectory.csv"
        print(f"Period {period}:")

        result = convert_trajectory_csv_to_parquet(csv_file, data_dir, args.compress, args.delete_csv)
        all_results.append(result)

        if result['status'] == 'success':
            success_count += 1
            total_csv_size += result['csv_size_mb']
            total_parquet_size += result['parquet_size_mb']
            total_time += result['convert_time']
        else:
            print(f"  ⚠️  {result['error_msg']}")

    print("\n" + "=" * 80)
    print("转换完成")
    print("=" * 80)

    print(f"\n✅ 成功: {success_count}/{len(periods)} periods")

    if success_count > 0:
        overall_compression = (1 - total_parquet_size / total_csv_size) * 100 if total_csv_size > 0 else 0
        print(f"\n📊 总体统计:")
        print(f"  CSV 总大小:       {total_csv_size:.2f} MB")
        print(f"  Parquet 总大小:   {total_parquet_size:.2f} MB")
        print(f"  总压缩率:         {overall_compression:.1f}%")
        print(f"  转换耗时:         {total_time:.1f} 秒")

    print(f"\n⏰ 完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return all_results


if __name__ == '__main__':
    results = main()
