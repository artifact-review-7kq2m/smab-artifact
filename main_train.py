"""
主训练脚本
运行完整的多智能体竞价系统训练流程

使用步骤：
1. python main_train.py --generate-traffic  # 生成traffic数据
2. python main_train.py --train             # 运行训练
"""

import os
# 设置HuggingFace离线模式，避免连接huggingface.co
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import sys
import asyncio
import argparse
import logging
from pathlib import Path

# 配置日志 - 确保记录所有LLM交互
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from reasoningbank.multi_agent_bidding.traffic_generator import generate_multiple_periods
from reasoningbank.multi_agent_bidding.training_orchestrator import TrainingOrchestrator, TrainingConfig


def generate_traffic_data(n_periods=2, output_dir=None, output_format="parquet"):
    """生成traffic数据"""
    if output_dir is None:
        output_dir = PROJECT_ROOT / "data" / "traffic"
    
    print("\n" + "="*60)
    print("Generating Traffic Data")
    print("="*60)
    
    files = generate_multiple_periods(
        n_periods=n_periods,
        num_ticks=48,
        num_agents=48,
        pv_num=500000,
        output_dir=str(output_dir),
        output_format=output_format,
    )
    
    print(f"\n✓ Generated {len(files)} traffic files")
    return files


def create_llm(use_real_llm=True, use_gpu=True):
    """
    创建LLM实例
    
    Args:
        use_real_llm: 是否使用真实LLM（否则使用MockLLM）
        use_gpu: GPU 参数（注意：对云端 Spark API 无实际影响，仅为本地 LLM 预留）
    """
    from reasoningbank.integrations.llm_factory import create_llm_from_config

    return create_llm_from_config(PROJECT_ROOT, use_real_llm=use_real_llm, use_gpu=use_gpu)


async def run_training(config: TrainingConfig, use_real_llm=True, use_gpu=True, gpu_ids=None, start_period=0, resume=False, checkpoint_dir="checkpoints"):
    """运行训练"""
    print("\n" + "="*60)
    print("Initializing Training System")
    print("="*60)
    
    # 创建LLM
    llm = create_llm(use_real_llm=use_real_llm, use_gpu=use_gpu)
    
    # 创建训练编排器（传递 use_gpu、gpu_ids 和 checkpoint_dir 参数）
    orchestrator = TrainingOrchestrator(config, llm, use_gpu=use_gpu, gpu_ids=gpu_ids, checkpoint_dir=checkpoint_dir)
    
    # 开始训练
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    
    results = await orchestrator.train(start_period=start_period, resume_from_checkpoint=resume)
    
    # 显示最终结果
    print("\n" + "="*60)
    print("Training Results Summary")
    print("="*60)
    print(f"Cumulative Social Welfare (P): {results['cumulative_P']:.2f}")
    print(f"Cumulative Platform Revenue (R): {results['cumulative_R']:.2f}")
    print(f"Training steps completed: {len(results['history'])}")
    
    # 保存结果
    output_file = Path(config.trajectory_dir) / "training_results.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(output_file, 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        serializable_results = {
            'cumulative_P': float(results['cumulative_P']),
            'cumulative_R': float(results['cumulative_R']),
            'n_steps': len(results['history']),
            'history_summary': [
                {
                    'period': h.get('period', h.get('delivery_period_index', 0)),
                    'timestep': h.get('timestep', h.get('timestep_index', 0)),
                    'social_welfare': float(h.get('P', h.get('social_welfare', 0))),
                    'platform_revenue': float(h.get('R', h.get('platform_revenue', 0))),
                    'cumulative_P': float(h['cumulative_P']),
                    'cumulative_R': float(h['cumulative_R'])
                }
                for h in results['history']
            ]
        }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✓ Results saved to {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Multi-Agent Bidding System Training')
    parser.add_argument(
        '--generate-traffic',
        action='store_true',
        help='Generate traffic data before training'
    )
    parser.add_argument(
        '--train',
        action='store_true',
        help='Run training'
    )
    parser.add_argument(
        '--periods',
        type=int,
        default=2,
        help='Number of delivery periods (default: 2)'
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=48,
        help='Number of timesteps per period (default: 48)'
    )
    parser.add_argument(
        '--groups',
        type=int,
        default=3,
        help='Number of advertiser groups (default: 3)'
    )
    parser.add_argument(
        '--traffic-dir',
        type=str,
        default=None,
        help='Traffic data directory'
    )
    parser.add_argument(
        '--trajectory-dir',
        type=str,
        default=None,
        help='Trajectory data directory'
    )
    parser.add_argument(
        '--use-real-llm',
        action='store_true',
        default=True,
        help='Use real Spark LLM instead of MockLLM (default: True)'
    )
    parser.add_argument(
        '--use-mock-llm',
        action='store_true',
        help='Use MockLLM instead of real LLM (overrides --use-real-llm)'
    )
    parser.add_argument(
        '--use-gpu',
        action='store_true',
        help='Enable GPU 加速训练'
    )
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Disable GPU，仅使用 CPU'
    )
    parser.add_argument(
        '--gpu-ids',
        type=str,
        default=None,
        help='指定使用的GPU编号，用逗号分隔（如：0,1,2）。不指定则自动选择最优GPU'
    )
    parser.add_argument(
        '--start-period',
        type=int,
        default=0,
        help='从指定的period开始训练（默认：0）。用于继续之前的训练'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='从上一个检查点恢复训练。会自动加载智能体记忆和累积指标'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints',
        help='检查点保存目录（默认：checkpoints）'
    )
    parser.add_argument(
        '--budget-ratio',
        type=float,
        default=100.0,
        help='预算百分比；100 表示使用原始 traffic budget/remainingBudget'
    )
    parser.add_argument(
        '--use-parquet',
        dest='use_parquet',
        action='store_true',
        default=True,
        help='使用Parquet格式读取/生成数据（默认开启）'
    )
    parser.add_argument(
        '--use-csv',
        dest='use_parquet',
        action='store_false',
        help='兼容旧数据：优先使用CSV而不是Parquet'
    )
    parser.add_argument(
        '--save-complete',
        action='store_true',
        help='保存完整per-PV complete结果；默认关闭以避免生成大文件'
    )
    parser.add_argument(
        '--output-csv',
        action='store_true',
        help='额外保存CSV输出；默认只保存Parquet'
    )
    parser.add_argument(
        '--no-output-parquet',
        action='store_true',
        help='关闭Parquet输出；必须配合 --output-csv 使用'
    )
    
    args = parser.parse_args()
    
    # 如果没有指定任何操作，默认生成数据并训练
    if not args.generate_traffic and not args.train:
        args.generate_traffic = True
        args.train = True
    
    # 设置目录
    traffic_dir = args.traffic_dir or str(PROJECT_ROOT / "data" / "traffic")
    trajectory_dir = args.trajectory_dir or str(PROJECT_ROOT / "data" / "trajectory")
    
    # 生成traffic数据
    if args.generate_traffic:
        generate_traffic_data(
            n_periods=args.periods,
            output_dir=traffic_dir,
            output_format="parquet" if args.use_parquet else "csv",
        )
    
    # 运行训练
    if args.train:
        if args.no_output_parquet and not args.output_csv:
            raise ValueError("--no-output-parquet requires --output-csv; otherwise no outputs would be written")

        config = TrainingConfig(
            n_delivery_periods=args.periods,
            n_timesteps=args.timesteps,
            n_groups=args.groups,
            traffic_dir=traffic_dir,
            trajectory_dir=trajectory_dir,
            use_parquet=args.use_parquet,
            save_complete_traffic=args.save_complete,
            output_trajectory_parquet=not args.no_output_parquet,
            output_trajectory_csv=args.output_csv,
            output_complete_parquet=not args.no_output_parquet,
            output_complete_csv=args.output_csv,
            budget_ratio=args.budget_ratio,
        )
        
        # 确定是否使用真实 LLM
        use_real_llm = not args.use_mock_llm  # 如果指定 --use-mock-llm，则不使用真实 LLM
        
        # 确定是否使用 GPU（默认 True，除非指定 --no-gpu）
        if args.no_gpu:
            use_gpu = False
        elif args.use_gpu:
            use_gpu = True
        else:
            use_gpu = True  # 默认使用 GPU
        
        # 解析 GPU IDs
        gpu_ids = None
        if args.gpu_ids:
            try:
                gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',')]
                print(f"\n🎯 指定使用 GPU: {gpu_ids}")
            except ValueError:
                print(f"\n⚠️  GPU IDs 格式错误: {args.gpu_ids}，将自动选择GPU")
                gpu_ids = None
        
        print(f"\n🚀 Training Configuration:")
        print(f"   Periods: {args.periods}")
        print(f"   Timesteps: {args.timesteps}")
        print(f"   Groups: {args.groups}")
        print(f"   Data Format: {'Parquet' if args.use_parquet else 'CSV'}")
        print(f"   Trajectory Output: {'Parquet' if config.output_trajectory_parquet else ''}{' + CSV' if config.output_trajectory_csv else ''}")
        print(f"   Save Complete Traffic: {config.save_complete_traffic}")
        print(f"   Budget Ratio: {config.budget_ratio:g}%")
        print(f"   Real LLM: {'Yes' if use_real_llm else 'No (MockLLM)'}")
        print(f"   GPU: {'Yes' if use_gpu and use_real_llm else 'No' if not use_gpu else 'N/A (MockLLM)'}")
        if gpu_ids:
            print(f"   GPU IDs: {gpu_ids}")
        if args.start_period > 0 or args.resume:
            print(f"   Start Period: {args.start_period}")
            print(f"   Resume from checkpoint: {'Yes' if args.resume else 'No'}")
            print(f"   Checkpoint dir: {args.checkpoint_dir}")
        
        # 运行异步训练
        results = asyncio.run(run_training(
            config, 
            use_real_llm=use_real_llm, 
            use_gpu=use_gpu, 
            gpu_ids=gpu_ids,
            start_period=args.start_period,
            resume=args.resume,
            checkpoint_dir=args.checkpoint_dir
        ))
        
        print("\n" + "="*60)
        print("All Done!")
        print("="*60)


if __name__ == '__main__':
    main()
