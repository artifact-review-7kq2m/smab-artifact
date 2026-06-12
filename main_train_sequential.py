"""
串行训练脚本 - 用于性能基准测试
特点：
- 一个period接一个period（完全串行）
- 使用shared ChromaDB（读写都启用）
- 这是最慢的模式，用来测试"最坏情况有多慢"

对比：
- 原方案(25并发，只写): ~300分钟
- 新方案(25并发，分阶段): ~360分钟 (+20%)
- 这个方案(1并发，读写): ???分钟（预期300-500分钟）

用法：
python main_train_sequential.py --train --periods 20 --use-gpu --gpu-ids 2 --checkpoint-dir checkpoints_seq
"""

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import sys
import asyncio
import argparse
import logging
import signal
import random
from pathlib import Path
from typing import List, Optional
import time
from datetime import datetime
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s:%(name)s:%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from semab.multi_agent_bidding.training_orchestrator import TrainingOrchestrator, TrainingConfig


MOSHI_MODE_CONFIGS = {
    "moshi6": {
        "description": "strong no-trained-memory baseline: full prompt plus spendout-clamp beta control",
        "prompt_mode": "full",
        "memory_design": "state-action",
        "tau_mode": "dynamic",
        "fixed_tau": 3.0,
        "credit_mode": "trca",
        "bar_gate_mode": "dynamic",
        "beta_control_mode": "spendout-clamp",
        "enable_advertiser_spendout_boost": False,
        "spendout_boost_use_candidate_multiplier": False,
    },
    "online_full_memory_first": {
        "description": "final memory-enabled protocol: memory-first prompt plus online bidding rules and memory-prior beta control",
        "prompt_mode": "memory-first",
        "memory_design": "online-bidding-rule",
        "tau_mode": "dynamic",
        "fixed_tau": 3.0,
        "credit_mode": "trca",
        "bar_gate_mode": "dynamic",
        "beta_control_mode": "value-memory-prior",
        "enable_advertiser_spendout_boost": False,
        "spendout_boost_use_candidate_multiplier": False,
    },
    "moshi_final": {
        "description": "legacy spend-out clamp plus CPA-reserved advertiser lambda multiplier",
        "prompt_mode": "full",
        "memory_design": "state-action",
        "tau_mode": "dynamic",
        "fixed_tau": 3.0,
        "credit_mode": "trca",
        "bar_gate_mode": "dynamic",
        "beta_control_mode": "spendout-clamp",
        "enable_advertiser_spendout_boost": True,
        "spendout_boost_use_candidate_multiplier": True,
        "spendout_boost_mild_ratio": 1.35,
        "spendout_boost_safe_ratio": 1.60,
        "spendout_boost_min_gap": 0.18,
        "spendout_boost_high_gap": 0.35,
        "spendout_boost_extreme_gap": 0.50,
        "spendout_boost_late_timeleft": 0.20,
        "spendout_boost_late_gap": 0.15,
        "spendout_boost_mild_multiplier": 1.05,
        "spendout_boost_safe_multiplier": 1.10,
        "spendout_boost_high_multiplier": 1.20,
        "spendout_boost_late_multiplier": 1.25,
        "spendout_boost_extreme_multiplier": 1.35,
        "spendout_boost_max_multiplier": 1.35,
        "spendout_boost_min_history_value_for_multiplier": 20.0,
        "spendout_boost_cpa_reserve_ratio": 1.30,
        "spendout_boost_safety_slope": 0.35,
    },
}


def apply_moshi_mode(args):
    """Apply a named SEMAB protocol preset while leaving memory on/off explicit."""
    if args.moshi_mode == "custom":
        return

    mode_config = MOSHI_MODE_CONFIGS[args.moshi_mode]
    args.prompt_mode = mode_config["prompt_mode"]
    args.memory_design = mode_config["memory_design"]
    args.tau_mode = mode_config["tau_mode"]
    args.fixed_tau = mode_config["fixed_tau"]
    args.credit_mode = mode_config["credit_mode"]
    args.bar_gate_mode = mode_config["bar_gate_mode"]
    args.beta_control_mode = mode_config["beta_control_mode"]
    for key, value in mode_config.items():
        if key in {
            "description",
            "prompt_mode",
            "memory_design",
            "tau_mode",
            "fixed_tau",
            "credit_mode",
            "bar_gate_mode",
            "beta_control_mode",
        }:
            continue
        setattr(args, key, value)

    print(f"✓ Moshi mode: {args.moshi_mode} - {mode_config['description']}", flush=True)
    print(
        "  Strategy params: "
        f"prompt_mode={args.prompt_mode}, memory_design={args.memory_design}, "
        f"tau_mode={args.tau_mode}, fixed_tau={args.fixed_tau}, "
        f"credit_mode={args.credit_mode}, bar_gate_mode={args.bar_gate_mode}, "
        f"beta_control_mode={args.beta_control_mode}, "
        f"advertiser_spendout_boost={args.enable_advertiser_spendout_boost}, "
        f"spendout_multiplier={args.spendout_boost_use_candidate_multiplier}",
        flush=True,
    )


def set_random_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception as exc:
        print(f"⚠️ Failed to seed torch RNG: {exc}", flush=True)


def _check_free_space_or_raise(target_path: str, min_free_gb: float, stage: str):
    """运行时磁盘空间保护，避免ENOSPC导致数据库写坏。"""
    usage = os.statvfs(target_path)
    free_bytes = usage.f_bavail * usage.f_frsize
    required_bytes = int(float(min_free_gb) * 1024 * 1024 * 1024)
    if free_bytes < required_bytes:
        free_gb = free_bytes / (1024 ** 3)
        raise RuntimeError(
            f"Insufficient disk space during {stage}: {free_gb:.2f}GB available, "
            f"minimum required {min_free_gb:.2f}GB."
        )


async def _flush_or_shutdown_reasoning_banks(shared_reasoning_banks, shutdown: bool = False):
    """统一处理异步写入器收敛，确保中断时尽量不丢内存写入。"""
    if not shared_reasoning_banks:
        return

    for agent_type, rb in shared_reasoning_banks.items():
        rb.ensure_async_writer_healthy()
        if shutdown:
            await rb.shutdown_async_writer()
            print(f"✓ Async writer shutdown: {agent_type}", flush=True)
        else:
            await rb.flush_async_writer()
            rb.ensure_async_writer_healthy()
            print(f"✓ Async writer flushed: {agent_type}", flush=True)


def create_llm(use_real_llm=True, use_gpu=True):
    """创建LLM实例"""
    from semab.integrations.llm_factory import create_llm_from_config

    return create_llm_from_config(PROJECT_ROOT, use_real_llm=use_real_llm, use_gpu=use_gpu)


async def train_single_period(
    period_idx: int,
    config: TrainingConfig,
    llm,
    use_gpu: bool,
    gpu_ids: Optional[List[int]],
    checkpoint_dir: str,
    shared_gave_predictor,
    shared_embedding_model,
    shared_gpu_accelerator,
    shared_reasoning_banks,
    shared_advertiser_groups,
    shared_advertiser_to_group,
    resume_checkpoint_data: Optional[dict] = None,
    min_free_gb: float = 2.0
):
    """训练单个period"""
    start_time = time.time()
    print(f"\n🚀 [Period {period_idx}] Starting at {datetime.now().strftime('%H:%M:%S')}", flush=True)

    try:
        _check_free_space_or_raise(checkpoint_dir, min_free_gb, f"period {period_idx} start")

        orchestrator = TrainingOrchestrator(
            config=config,
            llm=llm,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            checkpoint_dir=checkpoint_dir,
            shared_gave_predictor=shared_gave_predictor,
            shared_embedding_model=shared_embedding_model,
            shared_gpu_accelerator=shared_gpu_accelerator,
            shared_reasoning_banks=shared_reasoning_banks,  # 使用共享bank
            shared_advertiser_groups=shared_advertiser_groups,
            shared_advertiser_to_group=shared_advertiser_to_group,
            training_mode=False,  # 🎯 读写模式
            period_id=period_idx
        )

        # 可选：从上一个period的checkpoint恢复状态（用于断点续训）
        if resume_checkpoint_data is not None:
            print(f"🔄 [Period {period_idx}] Restoring agent state from checkpoint...", flush=True)
            orchestrator.checkpoint_manager.restore_agent_state(
                resume_checkpoint_data,
                orchestrator.balance_agent,
                orchestrator.bar_agents,
                orchestrator.bidding_agents
            )
            orchestrator.total_social_welfare = resume_checkpoint_data.get('total_social_welfare', 0.0)
            orchestrator.total_platform_revenue = resume_checkpoint_data.get('total_platform_revenue', 0.0)
            orchestrator.training_history = resume_checkpoint_data.get('training_history', [])
            print(
                f"✓ Restored from period {resume_checkpoint_data.get('period_idx', 'N/A')}"
                f" | cumulative_P={orchestrator.total_social_welfare:.2f}"
                f" | cumulative_R={orchestrator.total_platform_revenue:.2f}",
                flush=True
            )

        await orchestrator.train_delivery_period(period_idx)

        _check_free_space_or_raise(checkpoint_dir, min_free_gb, f"period {period_idx} checkpoint save")

        print(f"\n💾 [Period {period_idx}] Saving checkpoint...", flush=True)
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
        print(f"✅ [Period {period_idx}] Completed in {elapsed/60:.2f} minutes", flush=True)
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
        print(f"❌ [Period {period_idx}] Failed after {elapsed/60:.2f} minutes: {e}", flush=True)
        import traceback
        traceback.print_exc()

        return {
            'period': period_idx,
            'success': False,
            'elapsed': elapsed,
            'error': str(e)
        }


async def run_sequential_training(
    config: TrainingConfig,
    use_real_llm: bool = True,
    use_gpu: bool = True,
    gpu_ids: Optional[List[int]] = None,
    checkpoint_dir: str = "checkpoints",
    start_period: int = 0,
    resume_from_checkpoint: bool = False,
    continue_on_error: bool = False,
    min_free_gb: float = 2.0,
    gave_device: str = "cpu",
):
    """
    串行训练（性能基准测试）

    模式：
    - 一个period接一个period（完全串行）
    - 读写都启用（共享ChromaDB）
    - 用来测试最坏情况性能
    """

    total_periods = config.n_delivery_periods

    print("\n" + "="*80)
    print("⚠️  串行训练 - SEQUENTIAL TRAINING (性能基准测试)")
    print("="*80)
    print(f"Total periods: {total_periods}")
    print(f"🚀 模式: 1个period接1个（完全串行，无并发）")
    print(f"📚 读写: 启用（从共享ChromaDB读取）")
    print(f"⚠️  这是最慢的模式，用来测试性能下限")
    print("="*80 + "\n", flush=True)

    # 预加载共享组件（只做一次）
    print("🔧 Pre-loading shared components...", flush=True)
    components_start = time.time()

    llm = create_llm(use_real_llm=use_real_llm, use_gpu=use_gpu)

    from semab.multi_agent_bidding.gave_integration import GAVEPredictor
    if gave_device == "auto":
        resolved_gave_device = f"cuda:{gpu_ids[0]}" if use_gpu and gpu_ids else "cpu"
    else:
        resolved_gave_device = gave_device
    shared_gave_predictor = GAVEPredictor(device=resolved_gave_device)
    print("✓ GAVE predictor loaded", flush=True)
    print(f"  GAVE device: {resolved_gave_device}", flush=True)

    shared_embedding_model = None
    if config.memory_mode == "none":
        print("✓ Memory mode is none; skipping shared Embedding model load", flush=True)
    else:
        try:
            from sentence_transformers import SentenceTransformer

            if use_gpu and gpu_ids:
                device = f'cuda:{gpu_ids[0]}'
            else:
                device = 'cpu'

            shared_embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

            if device != 'cpu':
                shared_embedding_model.half()
                print(f"✓ Embedding model loaded (GPU {device}, FP16)", flush=True)
            else:
                print(f"✓ Embedding model loaded (CPU)", flush=True)

        except Exception as e:
            print(f"⚠️ Embedding model failed: {e}", flush=True)

    shared_gpu_accelerator = None
    if use_gpu:
        try:
            from semab.multi_agent_bidding.gpu_accelerator import GPUAccelerator
            shared_gpu_accelerator = GPUAccelerator(gpu_ids=gpu_ids)
            print("✓ GPU accelerator ready", flush=True)
        except Exception as e:
            print(f"⚠️ GPU accelerator failed: {e}", flush=True)

    # 初始化共享SEMAB（读写模式）
    shared_reasoning_banks = None
    if shared_embedding_model and config.memory_mode != "none":
        try:
            from semab.memory import ChromaMemoryBackend
            from semab import SEMAB

            chroma_persist_dir = str(Path(checkpoint_dir) / "chroma_db")

            memory_backend_balance = ChromaMemoryBackend(
                collection_name="reasoning_bank",
                persist_directory=chroma_persist_dir,
                agent_type="balance"
            )
            reasoning_bank_balance = SEMAB(
                memory_backend=memory_backend_balance,
                embedding_model=shared_embedding_model,
                llm=llm,
                agent_type="balance",
                use_async_writer=(config.memory_mode != "frozen"),
                retrieval_enabled=(config.retrieval_k > 0),
                memory_mode=config.memory_mode,
                memory_design=config.memory_design,
                auto_adapt_k=config.auto_adapt_retrieval_k,
                memory_relevance_threshold=config.memory_relevance_threshold,
            )

            memory_backend_bar = ChromaMemoryBackend(
                collection_name="reasoning_bank",
                persist_directory=chroma_persist_dir,
                agent_type="bar"
            )
            reasoning_bank_bar = SEMAB(
                memory_backend=memory_backend_bar,
                embedding_model=shared_embedding_model,
                llm=llm,
                agent_type="bar",
                use_async_writer=(config.memory_mode != "frozen"),
                retrieval_enabled=(config.retrieval_k > 0),
                memory_mode=config.memory_mode,
                memory_design=config.memory_design,
                auto_adapt_k=config.auto_adapt_retrieval_k,
                memory_relevance_threshold=config.memory_relevance_threshold,
            )

            memory_backend_bidding = ChromaMemoryBackend(
                collection_name="reasoning_bank",
                persist_directory=chroma_persist_dir,
                agent_type="bidding"
            )
            reasoning_bank_bidding = SEMAB(
                memory_backend=memory_backend_bidding,
                embedding_model=shared_embedding_model,
                llm=llm,
                agent_type="bidding",
                use_async_writer=(config.memory_mode != "frozen"),
                retrieval_enabled=(config.retrieval_k > 0),
                memory_mode=config.memory_mode,
                memory_design=config.memory_design,
                auto_adapt_k=config.auto_adapt_retrieval_k,
                memory_relevance_threshold=config.memory_relevance_threshold,
            )

            shared_reasoning_banks = {
                'balance': reasoning_bank_balance,
                'bar': reasoning_bank_bar,
                'bidding': reasoning_bank_bidding
            }

            # 启动前健康检查：确保三个collection都可读，避免带病训练。
            for agent_type, rb in shared_reasoning_banks.items():
                try:
                    cnt = rb.get_memory_count()
                    print(f"  Chroma collection healthy: {agent_type} (count={cnt})", flush=True)
                except Exception as e:
                    raise RuntimeError(
                        f"ChromaDB health check failed for '{agent_type}': {e}. "
                        f"Please repair collection before training."
                    )

            print("✓ SEMAB initialized (3 shared knowledge bases)", flush=True)
            print(f"  ChromaDB: {chroma_persist_dir}", flush=True)

        except Exception as e:
            print(f"⚠️ SEMAB failed: {e}", flush=True)

    # 加载广告主分组
    shared_advertiser_groups = None
    shared_advertiser_to_group = None
    try:
        import json
        with open(config.grouping_file, 'r') as f:
            shared_advertiser_groups = json.load(f)

        shared_advertiser_to_group = {}
        for group_idx, (group_name, advertisers) in enumerate(shared_advertiser_groups.items()):
            for adv_num in advertisers:
                shared_advertiser_to_group[adv_num] = group_idx

        print(f"✓ Advertiser groups loaded", flush=True)

    except Exception as e:
        print(f"⚠️ Advertiser groups failed: {e}", flush=True)

    components_elapsed = time.time() - components_start
    print(f"\n✅ All components loaded in {components_elapsed:.1f}s\n", flush=True)

    # 串行训练每个period
    print("📊 Starting sequential training (one period at a time)...\n", flush=True)

    results = []
    overall_start = time.time()
    resume_checkpoint_data = None

    if resume_from_checkpoint and start_period > 0:
        checkpoint_period = start_period - 1
        print(f"\n🔄 Resume enabled, trying checkpoint_period_{checkpoint_period}.pkl", flush=True)
        from semab.multi_agent_bidding.checkpoint import CheckpointManager
        checkpoint_manager = CheckpointManager(checkpoint_dir)
        resume_checkpoint_data = checkpoint_manager.load_checkpoint(checkpoint_period)

        if resume_checkpoint_data is None:
            print(
                f"⚠️ No checkpoint found for period {checkpoint_period}, fallback to start_period=0",
                flush=True
            )
            start_period = 0
        else:
            print(f"✓ Resume checkpoint loaded (period {checkpoint_period})", flush=True)

    stop_requested = False
    signal_handlers = {}

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        signame = signal.Signals(signum).name
        stop_requested = True
        print(f"\n⚠️ Received {signame}, will stop safely after current period and flush writers.", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except Exception:
            pass

    try:
        for period_idx in range(start_period, total_periods):
            if stop_requested:
                print("🛑 Stop requested. Exiting training loop before starting next period.", flush=True)
                break

            _check_free_space_or_raise(checkpoint_dir, min_free_gb, f"before period {period_idx}")

            result = await train_single_period(
                period_idx=period_idx,
                config=config,
                llm=llm,
                use_gpu=use_gpu,
                gpu_ids=gpu_ids,
                checkpoint_dir=checkpoint_dir,
                shared_gave_predictor=shared_gave_predictor,
                shared_embedding_model=shared_embedding_model,
                shared_gpu_accelerator=shared_gpu_accelerator,
                shared_reasoning_banks=shared_reasoning_banks,
                shared_advertiser_groups=shared_advertiser_groups,
                shared_advertiser_to_group=shared_advertiser_to_group,
                resume_checkpoint_data=resume_checkpoint_data if period_idx == start_period else None,
                min_free_gb=min_free_gb
            )

            results.append(result)

            # 周期结束后立即flush异步写入，降低异常中断导致的未落盘风险。
            await _flush_or_shutdown_reasoning_banks(shared_reasoning_banks, shutdown=False)

            if not result.get('success') and not continue_on_error:
                raise RuntimeError(
                    f"Period {period_idx} failed: {result.get('error', 'unknown error')}. "
                    "Stopping immediately (fail-fast) to avoid hiding persistent errors."
                )

            # 打印中间统计
            if (period_idx + 1) % 5 == 0:
                elapsed = time.time() - overall_start
                completed = len([r for r in results if r.get('success')])
                avg_time = elapsed / (period_idx + 1 - start_period) if (period_idx + 1 - start_period) > 0 else 0
                remaining = total_periods - (period_idx + 1)
                eta = avg_time * remaining

                print(f"\n{'='*80}", flush=True)
                print(f"📊 进度: {period_idx + 1 - start_period}/{total_periods - start_period}", flush=True)
                print(f"   已完成: {completed} (耗时 {elapsed/60:.1f} 分钟)", flush=True)
                print(f"   平均: {avg_time/60:.2f} 分钟/period", flush=True)
                print(f"   预计剩余: {eta/60:.1f} 分钟", flush=True)
                print(f"{'='*80}\n", flush=True)
    finally:
        # 退出前尽量收敛写入器，避免内存队列中的数据丢失。
        try:
            await _flush_or_shutdown_reasoning_banks(shared_reasoning_banks, shutdown=True)
        except Exception as e:
            print(f"⚠️ Async writer shutdown encountered error: {e}", flush=True)

        for sig, handler in signal_handlers.items():
            try:
                signal.signal(sig, handler)
            except Exception:
                pass

    overall_elapsed = time.time() - overall_start

    # 总结
    print("\n" + "="*80)
    print("📊 串行训练完成")
    print("="*80)

    successful = [r for r in results if r.get('success')]
    failed = [r for r in results if not r.get('success')]

    print(f"总耗时: {overall_elapsed/60:.1f} 分钟 ({overall_elapsed/3600:.2f} 小时)")
    print(f"成功: {len(successful)}/{len(results)}")
    print(f"失败: {len(failed)}")

    if successful:
        avg_time = sum(r['elapsed'] for r in successful) / len(successful)
        total_welfare = sum(r['social_welfare'] for r in successful)
        total_revenue = sum(r['platform_revenue'] for r in successful)

        print(f"\n平均时间/period: {avg_time/60:.2f} 分钟")
        print(f"总Social Welfare: {total_welfare:.2f}")
        print(f"总Platform Revenue: {total_revenue:.2f}")

        # 对比信息
        print(f"\n对比参考:")
        print(f"  • 如果用25并发(原方案): 预计 {overall_elapsed/60/25:.1f} 分钟 (~{overall_elapsed/60/25/60:.2f} 小时)")
        print(f"  • 当前串行速度: {overall_elapsed/60:.1f} 分钟 ({overall_elapsed/3600:.2f} 小时)")
        print(f"  • 等等时间开销: {overall_elapsed/60 - (overall_elapsed/60/25):.1f} 分钟")

    print("="*80 + "\n")

    return {
        'results': results,
        'successful': len(successful),
        'failed': len(failed),
        'total_time': overall_elapsed
    }


def main():
    parser = argparse.ArgumentParser(description="Sequential Baseline Training (Benchmark)")

    parser.add_argument('--train', action='store_true', help="Run training")
    parser.add_argument('--periods', type=int, default=10, help="Number of delivery periods")
    parser.add_argument('--timesteps', type=int, default=48, help="Number of timesteps per period")
    parser.add_argument('--start-period', type=int, default=0, help="Start from this period")

    parser.add_argument('--use-gpu', action='store_true', help="Use GPU acceleration")
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=None,
                       help="GPU device IDs to use")

    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="Directory to save checkpoints")
    parser.add_argument('--trajectory-dir', type=str, default=None,
                       help="Directory to save generated trajectory outputs")
    parser.add_argument('--use-parquet', dest='use_parquet', action='store_true', default=True,
                       help="Use Parquet format (default)")
    parser.add_argument('--use-csv', dest='use_parquet', action='store_false',
                       help="Prefer CSV inputs for legacy compatibility")
    parser.add_argument('--mock-llm', action='store_true', help="Use MockLLM for testing")
    parser.add_argument('--resume', action='store_true', help="Resume from period(start_period-1) checkpoint")
    parser.add_argument('--continue-on-error', action='store_true', help="Continue training even if a period fails")
    parser.add_argument('--min-free-gb', type=float, default=2.0, help="Minimum free disk space (GB) required during training")
    parser.add_argument('--gave-device', type=str, default='cpu',
                       help="Device for GAVE inference: cpu, auto, cuda:0, ...; cpu is the safe default. auto uses the first --gpu-id when --use-gpu.")
    parser.add_argument('--seed', type=int, default=20260519, help="Random seed for Python/NumPy/Torch")
    parser.add_argument('--budget-ratio', type=float, default=100.0,
                       help="Budget percentage applied to traffic budget/remainingBudget; 100 keeps original budgets")
    parser.add_argument('--save-complete', action='store_true',
                       help="Save full per-PV complete output. Default is off because files are very large.")
    parser.add_argument('--stream-traffic-by-timestep', action=argparse.BooleanOptionalAction, default=True,
                       help="Read Parquet traffic one timestep at a time when complete traffic output is disabled")
    parser.add_argument('--log-dataframe-memory', action='store_true',
                       help="Print pandas DataFrame memory_usage(deep=True) summaries for debugging")
    parser.add_argument('--max-background-evolution-tasks', type=int, default=8,
                       help="Maximum pending background evolution/distillation tasks before waiting; 0 disables throttling")
    parser.add_argument('--flush-memory-every-n-timesteps', type=int, default=8,
                       help="Force Chroma async writer flush every N timesteps; 0 means only final flush")
    parser.add_argument('--output-csv', action='store_true',
                       help="Also write CSV outputs for compatibility. Default writes Parquet only.")
    parser.add_argument('--no-output-parquet', action='store_true',
                       help="Disable Parquet outputs. Requires --output-csv.")
    parser.add_argument('--agent-mode', type=str, default='full',
                       choices=['full', 'gave-only', 'no-balance', 'no-bidding', 'no-bar',
                                'balance-only', 'bidding-only', 'bar-only'],
                       help="Ablation: which LLM agent roles are active")
    parser.add_argument('--memory-mode', type=str, default='full',
                       choices=['full', 'none', 'no-retrieval', 'frozen',
                                'success-only', 'failure-only', 'raw-trajectory'],
                       help="Ablation: memory retrieval/write mode")
    parser.add_argument('--retrieval-k', type=int, default=1,
                       help="Ablation: number of memories retrieved per agent decision; 0 disables retrieval")
    parser.add_argument('--prompt-mode', type=str, default='full',
                       choices=['full', 'compact', 'compact-no-recent-trajectory',
                                'compact-no-range-analysis', 'no-range-analysis', 'no-recent-trajectory',
                                'no-memory-section', 'one-step', 'memory-first'],
                       help="Ablation: prompt context/reasoning mode")
    parser.add_argument('--memory-design', type=str, default='state-action',
                       choices=['state-action', 'paper-concise', 'contrastive-guardrail',
                                'hybrid-guardrail', 'online-bidding-rule'],
                       help="Memory item design used for distillation/storage.")
    parser.add_argument('--disable-auto-adapt-k', action='store_true',
                       help="Keep retrieval_k exact instead of increasing k for long state queries.")
    parser.add_argument('--memory-relevance-threshold', type=float, default=None,
                       help="Optional minimum similarity for retrieved memories to be injected into prompts.")
    parser.add_argument('--moshi-mode', type=str, default='custom',
                       choices=['custom', *MOSHI_MODE_CONFIGS.keys()],
                       help="Named SEMAB protocol preset. Recommended: moshi6 or online_full_memory_first.")
    parser.add_argument('--tau-mode', type=str, default='dynamic',
                       choices=['dynamic', 'fixed'],
                       help="Ablation: dynamic tau from alpha or fixed tau")
    parser.add_argument('--fixed-tau', type=float, default=3.0,
                       help="Ablation: fixed tau value when --tau-mode fixed")
    parser.add_argument('--credit-mode', type=str, default='trca',
                       choices=['trca', 'uniform', 'group-local'],
                       help="Ablation: BiddingAgent credit assignment")
    parser.add_argument('--bar-gate-mode', type=str, default='dynamic',
                       choices=['dynamic', 'always-on', 'off'],
                       help="Ablation: dynamic beta>gamma gate or always-on gate")
    parser.add_argument('--beta-control-mode', type=str, default='none',
                       choices=['none', 'prompt-strict', 'pacing-floor',
                                'pacing-cpa-bounds', 'deterministic-clamp',
                                'spendout-clamp', 'memory-prior-clamp',
                                'value-protect-spendout', 'value-protect-balanced',
                                'value-memory-prior'],
                       help="BiddingAgent beta control mode. Non-none modes correct beta direction using pacing/CPA state.")
    parser.add_argument('--gamma-control-mode', type=str, default='none',
                       choices=['none', 'spendout-cap', 'spendout-guard'],
                       help="Optional BarAgent gamma control. spendout-cap/guard limit high bars for CPA-safe under-spending groups.")
    parser.add_argument('--enable-advertiser-spendout-boost', action='store_true',
                       help="Raise lambda for individual safe under-spending advertisers before CPA bid guarding.")
    parser.add_argument('--spendout-boost-use-candidate-multiplier', action='store_true',
                       help="Boost under-spending advertisers by multiplying their candidate lambda instead of only flooring beta versus lambda_base.")
    parser.add_argument('--spendout-boost-mild-ratio', type=float, default=1.10,
                       help="Minimum CPA safety ratio for mild advertiser spendout boost.")
    parser.add_argument('--spendout-boost-safe-ratio', type=float, default=1.20,
                       help="CPA safety ratio for full advertiser spendout boost.")
    parser.add_argument('--spendout-boost-min-gap', type=float, default=0.20,
                       help="Minimum advertiser bgtleft-timeleft gap for spendout boost.")
    parser.add_argument('--spendout-boost-high-gap', type=float, default=0.35,
                       help="Advertiser pacing gap for high spendout boost.")
    parser.add_argument('--spendout-boost-extreme-gap', type=float, default=0.45,
                       help="Advertiser pacing gap for maximum spendout boost.")
    parser.add_argument('--spendout-boost-late-timeleft', type=float, default=0.25,
                       help="Late-period timeleft threshold for spendout boost.")
    parser.add_argument('--spendout-boost-late-gap', type=float, default=0.10,
                       help="Late-period advertiser pacing gap for spendout boost.")
    parser.add_argument('--spendout-boost-mild-multiplier', type=float, default=1.20,
                       help="Candidate-lambda multiplier when CPA is mildly safe.")
    parser.add_argument('--spendout-boost-safe-multiplier', type=float, default=1.50,
                       help="Candidate-lambda multiplier for safe under-spending advertisers.")
    parser.add_argument('--spendout-boost-high-multiplier', type=float, default=2.00,
                       help="Candidate-lambda multiplier for high pacing gaps.")
    parser.add_argument('--spendout-boost-late-multiplier', type=float, default=2.50,
                       help="Candidate-lambda multiplier late in the period.")
    parser.add_argument('--spendout-boost-extreme-multiplier', type=float, default=3.00,
                       help="Candidate-lambda multiplier for extreme pacing gaps.")
    parser.add_argument('--spendout-boost-max-multiplier', type=float, default=3.00,
                       help="Maximum direct spendout multiplier applied to candidate lambda.")
    parser.add_argument('--spendout-boost-min-history-value-for-multiplier', type=float, default=0.0,
                       help="Minimum accumulated advertiser value required before direct spendout multiplier is allowed.")
    parser.add_argument('--spendout-boost-cpa-reserve-ratio', type=float, default=1.0,
                       help="Reserve factor for direct multiplier: multiplier is capped by CPA safety ratio divided by this value.")
    parser.add_argument('--spendout-boost-safety-slope', type=float, default=0.0,
                       help="Additional direct multiplier cap slope relative to CPA safety margin over spendout safe ratio.")
    parser.add_argument('--spendout-boost-min-value-advantage', type=float, default=0.0,
                       help="Only apply advertiser spendout boost when advertiser pValue advantage over group mean is at least this value.")
    parser.add_argument('--spendout-boost-max-value-advantage', type=float, default=0.0,
                       help="Optional upper cap for advertiser pValue advantage; 0 disables this cap.")

    args = parser.parse_args()

    if args.seed is not None:
        set_random_seed(args.seed)
        print(f"✓ Random seed: {args.seed}", flush=True)

    apply_moshi_mode(args)

    if args.train:
        if args.no_output_parquet and not args.output_csv:
            raise ValueError("--no-output-parquet requires --output-csv; otherwise no outputs would be written")

        config = TrainingConfig(
            n_delivery_periods=args.periods,
            n_timesteps=args.timesteps,
            use_parquet=args.use_parquet,
            save_complete_traffic=args.save_complete,
            output_trajectory_parquet=not args.no_output_parquet,
            output_trajectory_csv=args.output_csv,
            output_complete_parquet=not args.no_output_parquet,
            output_complete_csv=args.output_csv,
            stream_traffic_by_timestep=args.stream_traffic_by_timestep,
            log_dataframe_memory=args.log_dataframe_memory,
            max_background_evolution_tasks=args.max_background_evolution_tasks,
            flush_memory_every_n_timesteps=args.flush_memory_every_n_timesteps,
            trajectory_dir=args.trajectory_dir or str(PROJECT_ROOT / "data" / "trajectory"),
            budget_ratio=args.budget_ratio,
            enable_self_evolution=True,
            agent_mode=args.agent_mode,
            memory_mode=args.memory_mode,
            retrieval_k=args.retrieval_k,
            prompt_mode=args.prompt_mode,
            memory_design=args.memory_design,
            auto_adapt_retrieval_k=not args.disable_auto_adapt_k,
            memory_relevance_threshold=args.memory_relevance_threshold,
            tau_mode=args.tau_mode,
            fixed_tau=args.fixed_tau,
            credit_mode=args.credit_mode,
            bar_gate_mode=args.bar_gate_mode,
            beta_control_mode=args.beta_control_mode,
            gamma_control_mode=args.gamma_control_mode,
            enable_advertiser_spendout_boost=args.enable_advertiser_spendout_boost,
            spendout_boost_use_candidate_multiplier=args.spendout_boost_use_candidate_multiplier,
            spendout_boost_mild_ratio=args.spendout_boost_mild_ratio,
            spendout_boost_safe_ratio=args.spendout_boost_safe_ratio,
            spendout_boost_min_gap=args.spendout_boost_min_gap,
            spendout_boost_high_gap=args.spendout_boost_high_gap,
            spendout_boost_extreme_gap=args.spendout_boost_extreme_gap,
            spendout_boost_late_timeleft=args.spendout_boost_late_timeleft,
            spendout_boost_late_gap=args.spendout_boost_late_gap,
            spendout_boost_mild_multiplier=args.spendout_boost_mild_multiplier,
            spendout_boost_safe_multiplier=args.spendout_boost_safe_multiplier,
            spendout_boost_high_multiplier=args.spendout_boost_high_multiplier,
            spendout_boost_late_multiplier=args.spendout_boost_late_multiplier,
            spendout_boost_extreme_multiplier=args.spendout_boost_extreme_multiplier,
            spendout_boost_max_multiplier=args.spendout_boost_max_multiplier,
            spendout_boost_min_history_value_for_multiplier=args.spendout_boost_min_history_value_for_multiplier,
            spendout_boost_cpa_reserve_ratio=args.spendout_boost_cpa_reserve_ratio,
            spendout_boost_safety_slope=args.spendout_boost_safety_slope,
            spendout_boost_min_value_advantage=args.spendout_boost_min_value_advantage,
            spendout_boost_max_value_advantage=args.spendout_boost_max_value_advantage,
        )

        print(f"\n📊 串行训练配置 (性能基准):")
        print(f"   总periods: {config.n_delivery_periods}")
        print(f"   模式: 串行（1个接1个）")
        print(f"   读写: 启用（完整共享ChromaDB）")
        print(f"   Trajectory目录: {config.trajectory_dir}")
        print(f"   Trajectory输出: {'Parquet' if config.output_trajectory_parquet else ''}{' + CSV' if config.output_trajectory_csv else ''}")
        print(f"   保存complete: {config.save_complete_traffic}")
        print(f"   Stream traffic by timestep: {config.stream_traffic_by_timestep}")
        print(f"   Log DataFrame memory: {config.log_dataframe_memory}")
        print(f"   Max background evolution tasks: {config.max_background_evolution_tasks}")
        print(f"   Flush memory every N timesteps: {config.flush_memory_every_n_timesteps}")
        print(f"   Budget ratio: {config.budget_ratio:g}%")
        print(f"   Ablation agent_mode: {config.agent_mode}")
        print(f"   Ablation memory_mode: {config.memory_mode}")
        print(f"   Ablation retrieval_k: {config.retrieval_k}")
        print(f"   Ablation prompt_mode: {config.prompt_mode}")
        print(f"   Memory design: {config.memory_design}")
        print(f"   Auto adapt retrieval k: {config.auto_adapt_retrieval_k}")
        print(f"   Memory relevance threshold: {config.memory_relevance_threshold}")
        print(f"   Ablation tau_mode: {config.tau_mode} (fixed_tau={config.fixed_tau})")
        print(f"   Ablation credit_mode: {config.credit_mode}")
        print(f"   Ablation bar_gate_mode: {config.bar_gate_mode}")
        print(f"   Beta control mode: {config.beta_control_mode}")
        print(f"   Gamma control mode: {config.gamma_control_mode}")
        print(f"   Advertiser spendout boost: {config.enable_advertiser_spendout_boost}")
        print(f"   Spendout candidate multiplier: {config.spendout_boost_use_candidate_multiplier}")
        if config.enable_advertiser_spendout_boost:
            print(
                "   Spendout boost params: "
                f"mild_ratio={config.spendout_boost_mild_ratio:.2f}, "
                f"safe_ratio={config.spendout_boost_safe_ratio:.2f}, "
                f"min_gap={config.spendout_boost_min_gap:.2f}, "
                f"high_gap={config.spendout_boost_high_gap:.2f}, "
                f"extreme_gap={config.spendout_boost_extreme_gap:.2f}, "
                f"max_multiplier={config.spendout_boost_max_multiplier:.2f}, "
                f"cpa_reserve={config.spendout_boost_cpa_reserve_ratio:.2f}, "
                f"min_value_advantage={config.spendout_boost_min_value_advantage:.2f}",
                flush=True,
            )
        print(f"   用途: 测试最差情况性能\n")

        asyncio.run(run_sequential_training(
            config=config,
            use_real_llm=not args.mock_llm,
            use_gpu=args.use_gpu,
            gpu_ids=args.gpu_ids,
            checkpoint_dir=args.checkpoint_dir,
            start_period=args.start_period,
            resume_from_checkpoint=args.resume,
            continue_on_error=args.continue_on_error,
            min_free_gb=args.min_free_gb,
            gave_device=args.gave_device,
        ))

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
