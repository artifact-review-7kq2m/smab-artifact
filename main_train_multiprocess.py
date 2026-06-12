#!/usr/bin/env python3
"""
多进程并发训练脚本 - 使用multiprocessing实现真正的并发

使用Python multiprocessing.Pool实现30个period真正同时并发训练
绕过GIL和asyncio的同步I/O限制
"""
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
from multiprocessing import Pool, Manager, cpu_count
from typing import Optional, List
import os

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from reasoningbank.multi_agent_bidding.training_orchestrator import TrainingConfig, TrainingOrchestrator


def create_llm(use_real_llm: bool = True, use_gpu: bool = True):
    """创建LLM实例"""
    from reasoningbank.integrations.llm_factory import create_llm_from_config

    return create_llm_from_config(PROJECT_ROOT, use_real_llm=use_real_llm, use_gpu=use_gpu)


def train_single_period_worker(args):
    """
    单个period的训练worker（在独立进程中运行）
    
    注意：每个worker都会创建自己的LLM、模型等
    这是多进程的代价，但可以实现真正的并发
    """
    period_idx, config_dict, use_real_llm, use_gpu, gpu_ids, checkpoint_dir = args
    
    start_time = time.time()
    print(f"\n🚀 [Period {period_idx}] 进程启动 at {datetime.now().strftime('%H:%M:%S')}", flush=True)
    
    try:
        # 重建配置对象
        config = TrainingConfig(
            n_delivery_periods=config_dict['n_delivery_periods'],
            n_timesteps=config_dict['n_timesteps'],
            use_parquet=config_dict['use_parquet'],
            enable_self_evolution=config_dict['enable_self_evolution'],
            budget_ratio=config_dict.get('budget_ratio', 100.0),
        )
        
        # 创建LLM（每个进程独立）
        llm = create_llm(use_real_llm=use_real_llm, use_gpu=use_gpu)
        
        # 创建orchestrator（每个进程独立）
        # 注意：不传shared组件，让每个进程独立初始化
        # 多进程环境下无法共享Python对象（除非用特殊机制）
        orchestrator = TrainingOrchestrator(
            config=config,
            llm=llm,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            checkpoint_dir=checkpoint_dir
        )
        
        # 训练单个period（同步函数）
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(orchestrator.train_delivery_period(period_idx))
        loop.close()
        
        # 保存检查点
        print(f"\n💾 [Period {period_idx}] 保存检查点...", flush=True)
        orchestrator.checkpoint_manager.save_checkpoint(
            period_idx=period_idx,
            balance_agent=orchestrator.balance_agent,
            bar_agents=orchestrator.bar_agents,
            bidding_agents=orchestrator.bidding_agents,
            total_social_welfare=orchestrator.total_social_welfare,
            total_platform_revenue=orchestrator.total_platform_revenue,
            training_history=orchestrator.training_history
        )
        
        elapsed = time.time() - start_time
        print(f"✅ [Period {period_idx}] 完成，耗时 {elapsed/60:.1f} 分钟", flush=True)
        print(f"   Social Welfare: {orchestrator.total_social_welfare:.2f}", flush=True)
        print(f"   Platform Revenue: {orchestrator.total_platform_revenue:.2f}", flush=True)
        
        return {
            'period': period_idx,
            'success': True,
            'elapsed': elapsed,
            'social_welfare': orchestrator.total_social_welfare,
            'platform_revenue': orchestrator.total_platform_revenue
        }
        
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ [Period {period_idx}] 失败，耗时 {elapsed/60:.1f} 分钟: {e}", flush=True)
        import traceback
        traceback.print_exc()
        
        return {
            'period': period_idx,
            'success': False,
            'elapsed': elapsed,
            'error': str(e)
        }


def run_multiprocess_training(
    config: TrainingConfig,
    use_real_llm: bool = True,
    use_gpu: bool = True,
    gpu_ids: Optional[List[int]] = None,
    checkpoint_dir: str = "checkpoints",
    start_period: int = 0,
    max_concurrent: int = 30
):
    """
    多进程并发训练
    
    使用multiprocessing.Pool(max_concurrent)实现真正的并发
    """
    print("\n" + "="*80)
    print("🚀 多进程并发训练 - 真正的30个period同时执行")
    print("="*80)
    print(f"总periods: {config.n_delivery_periods}")
    print(f"最大并发数: {max_concurrent}")
    print(f"起始period: {start_period}")
    print(f"CPU核心数: {cpu_count()}")
    print("="*80 + "\n", flush=True)
    
    # 将配置转为字典（用于跨进程传递）
    config_dict = {
        'n_delivery_periods': config.n_delivery_periods,
        'n_timesteps': config.n_timesteps,
        'use_parquet': config.use_parquet,
        'enable_self_evolution': config.enable_self_evolution,
        'budget_ratio': config.budget_ratio,
    }
    
    # 准备所有period的参数
    period_args = [
        (period_idx, config_dict, use_real_llm, use_gpu, gpu_ids, checkpoint_dir)
        for period_idx in range(start_period, config.n_delivery_periods)
    ]
    
    print(f"📊 启动进程池 (size={max_concurrent})...\n", flush=True)
    print(f"⚡ 前{min(max_concurrent, len(period_args))}个periods将立即并发启动!\n", flush=True)
    
    overall_start = time.time()
    
    # 使用进程池并发执行
    with Pool(processes=max_concurrent) as pool:
        results = pool.map(train_single_period_worker, period_args)
    
    overall_elapsed = time.time() - overall_start
    
    # 统计结果
    print("\n" + "="*80)
    print("📊 训练总结")
    print("="*80)
    print(f"总耗时: {overall_elapsed/60:.1f} 分钟 ({overall_elapsed/3600:.2f} 小时)")
    
    successful = [r for r in results if r.get('success')]
    failed = [r for r in results if not r.get('success')]
    
    print(f"成功periods: {len(successful)}/{len(results)}")
    print(f"失败periods: {len(failed)}")
    
    if failed:
        print(f"\n❌ 失败的periods: {[r['period'] for r in failed]}")
    
    print("="*80)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='多进程并发训练ReasoningBank多智能体投标系统')
    
    # 训练模式
    parser.add_argument('--train', action='store_true', help="运行训练")
    
    # Period设置
    parser.add_argument('--periods', type=int, default=60, help="训练periods数量")
    parser.add_argument('--timesteps', type=int, default=48, help="每个period的timesteps数量")
    parser.add_argument('--start-period', type=int, default=0, help="起始period")
    parser.add_argument('--max-concurrent', type=int, default=30, 
                       help="最大并发进程数 (默认: 30)")
    
    # GPU设置
    parser.add_argument('--use-gpu', action='store_true', help="使用GPU加速")
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=None,
                       help="GPU设备IDs (e.g., --gpu-ids 2)")
    
    # 其他参数
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="检查点保存目录")
    parser.add_argument('--use-parquet', action='store_true', help="使用Parquet格式加速I/O")
    parser.add_argument('--mock-llm', action='store_true', help="使用MockLLM而不是真实LLM")
    parser.add_argument('--budget-ratio', type=float, default=100.0,
                       help="Budget percentage applied to traffic budget/remainingBudget; 100 keeps original budgets")
    
    args = parser.parse_args()
    
    # 运行训练
    if args.train:
        # 创建训练配置
        config = TrainingConfig(
            n_delivery_periods=args.periods,
            n_timesteps=args.timesteps,
            use_parquet=args.use_parquet,
            enable_self_evolution=True,
            budget_ratio=args.budget_ratio,
        )
        
        # 🐛 调试: 确认use_parquet配置
        print(f"\n📊 训练配置:")
        print(f"   Periods: {config.n_delivery_periods}")
        print(f"   Use Parquet: {config.use_parquet}")
        print(f"   Traffic Dir: {config.traffic_dir}")
        print(f"   Budget Ratio: {config.budget_ratio:g}%")
        print()
        
        # 运行多进程训练
        run_multiprocess_training(
            config=config,
            use_real_llm=not args.mock_llm,
            use_gpu=args.use_gpu,
            gpu_ids=args.gpu_ids,
            checkpoint_dir=args.checkpoint_dir,
            start_period=args.start_period,
            max_concurrent=args.max_concurrent
        )
    
    else:
        parser.print_help()


if __name__ == "__main__":
    # 设置multiprocessing启动方法
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    main()
