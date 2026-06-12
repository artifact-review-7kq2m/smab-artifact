"""
并发训练脚本 - 真正的并发训练多个periods
支持滚动并发：每个period完成后立即启动新的period，无需等待所有period完成

使用步骤：
python main_train_concurrent.py --train --periods 60 --max-concurrent 30 --use-gpu --gpu-ids 2

关键说明：
- 前max_concurrent个periods会几乎同时开始（受模型加载时间影响）
- 每个period完成后立即启动下一个waiting的period
- 训练逻辑与原版main_train.py完全相同，只是并发执行
"""

import os
# 设置HuggingFace离线模式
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

# 配置日志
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

from semab.multi_agent_bidding.traffic_generator import generate_multiple_periods
from semab.multi_agent_bidding.training_orchestrator import TrainingOrchestrator, TrainingConfig
from semab.multi_agent_bidding.checkpoint import CheckpointManager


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
        "description": "conservative spend-out clamp plus CPA-reserved advertiser lambda multiplier",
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


def _read_system_memory_gb():
    """Read total/available system memory from /proc/meminfo."""
    values = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                key, raw_value = line.split(":", 1)
                values[key] = float(raw_value.strip().split()[0]) / (1024 ** 2)
    except Exception:
        return None, None
    return values.get("MemTotal"), values.get("MemAvailable")


def _format_system_memory() -> str:
    total_gb, available_gb = _read_system_memory_gb()
    if total_gb is None or available_gb is None:
        return "system memory: unavailable"
    return f"system memory available: {available_gb:.1f}/{total_gb:.1f} GB"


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

    print(
        f"✓ Moshi mode: {args.moshi_mode} - {mode_config['description']}",
        flush=True,
    )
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


async def _wait_for_system_memory(
    min_system_free_gb: float,
    stage: str,
    stop_flag: Optional[dict] = None,
    poll_seconds: int = 60,
):
    """Wait until enough host RAM is available before loading another period."""
    if min_system_free_gb <= 0:
        return

    while True:
        total_gb, available_gb = _read_system_memory_gb()
        if available_gb is None:
            print(f"⚠️ Cannot read system memory during {stage}; continuing.", flush=True)
            return
        if available_gb >= min_system_free_gb:
            return
        if stop_flag and stop_flag.get("requested", False):
            raise RuntimeError(f"Stop requested while waiting for memory during {stage}.")
        print(
            f"⏳ Waiting for host RAM before {stage}: "
            f"{available_gb:.1f}GB available, need {min_system_free_gb:.1f}GB "
            f"(total {total_gb:.1f}GB).",
            flush=True,
        )
        await asyncio.sleep(poll_seconds)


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
    checkpoint_save_dir: str,
    semaphore: asyncio.Semaphore,
    shared_gave_predictor,  # 🚀 共享的GAVE模型
    shared_embedding_model,  # 🚀 共享的Embedding模型
    shared_gpu_accelerator,  # 🚀 共享的GPU加速器
    shared_reasoning_banks,  # 🚀 共享的SEMAB
    shared_advertiser_groups,  # 🚀 共享的广告主分组配置
    shared_advertiser_to_group,  # 🚀 共享的广告主映射
    progress_tracker,  # 🚀 进度追踪器
    stop_flag: dict,  # 用字典引用传递停止信号
    min_free_gb: float = 2.0,
    min_system_free_gb: float = 0.0,
    training_mode: bool = True  # 🎯 训练模式：只写不读
):
    """训练单个period（在信号量保护下）
    
    关键：使用 async with semaphore 确保最多max_concurrent个periods同时运行
    """
    async with semaphore:  # 这里会阻塞，直到有可用的信号量槽位
        if stop_flag.get('requested', False):
            print(f"🛑 [Period {period_idx}] Cancelled before start due to stop request.", flush=True)
            return {
                'period': period_idx,
                'success': False,
                'elapsed': 0,
                'error': 'Stop requested'
            }

        start_time = time.time()
        print(f"\n🚀 [Period {period_idx}] Starting training at {datetime.now().strftime('%H:%M:%S')}", flush=True)
        progress_tracker['started'].add(period_idx)
        
        try:
            _check_free_space_or_raise(checkpoint_dir, min_free_gb, f"period {period_idx} start")
            await _wait_for_system_memory(
                min_system_free_gb,
                f"period {period_idx} start",
                stop_flag=stop_flag,
            )

            # 为每个period创建独立的orchestrator（避免状态冲突）
            # 🎯 训练模式：每个period使用独立ChromaDB，只写不读
            orchestrator = TrainingOrchestrator(
                config=config,
                llm=llm,
                use_gpu=use_gpu,
                gpu_ids=gpu_ids,
                checkpoint_dir=checkpoint_dir,
                shared_gave_predictor=shared_gave_predictor,  # 🚀 传入共享组件
                shared_embedding_model=shared_embedding_model,  # 🚀 传入共享组件
                shared_gpu_accelerator=shared_gpu_accelerator,  # 🚀 传入共享组件
                shared_reasoning_banks=None,  # 🎯 训练模式不共享SEMAB
                shared_advertiser_groups=shared_advertiser_groups,  # 🚀 传入共享配置
                shared_advertiser_to_group=shared_advertiser_to_group,  # 🚀 传入共享映射
                training_mode=training_mode,  # 🎯 训练模式：只写不读
                period_id=period_idx  # 🎯 Period ID用于独立ChromaDB
            )
            
            # 训练单个period
            await orchestrator.train_delivery_period(period_idx)
            
            _check_free_space_or_raise(checkpoint_save_dir, min_free_gb, f"period {period_idx} checkpoint save")

            # 保存检查点
            print(f"\n💾 [Period {period_idx}] Saving checkpoint to {checkpoint_save_dir}...", flush=True)
            checkpoint_save_manager = CheckpointManager(checkpoint_save_dir)
            checkpoint_save_manager.save_checkpoint(
                period_idx=period_idx,
                balance_agent=orchestrator.balance_agent,
                bar_agents=orchestrator.bar_agents,
                bidding_agents=orchestrator.bidding_agents,
                total_social_welfare=orchestrator.total_social_welfare,
                total_platform_revenue=orchestrator.total_platform_revenue,
                training_history=orchestrator.training_history
            )
            
            elapsed = time.time() - start_time
            print(f"✅ [Period {period_idx}] Completed in {elapsed/60:.1f} minutes", flush=True)
            print(f"   Social Welfare: {orchestrator.total_social_welfare:.2f}", flush=True)
            print(f"   Platform Revenue: {orchestrator.total_platform_revenue:.2f}", flush=True)
            
            progress_tracker['completed'].add(period_idx)
            progress_tracker['last_completion_time'] = time.time()
            
            return {
                'period': period_idx,
                'success': True,
                'elapsed': elapsed,
                'social_welfare': orchestrator.total_social_welfare,
                'platform_revenue': orchestrator.total_platform_revenue
            }
            
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"❌ [Period {period_idx}] Failed after {elapsed/60:.1f} minutes: {e}", flush=True)
            import traceback
            traceback.print_exc()
            
            return {
                'period': period_idx,
                'success': False,
                'elapsed': elapsed,
                'error': str(e)
            }


async def run_concurrent_training(
    config: TrainingConfig,
    use_real_llm: bool = True,
    use_gpu: bool = True,
    gpu_ids: Optional[List[int]] = None,
    checkpoint_dir: str = "checkpoints",
    checkpoint_save_dir: Optional[str] = None,
    start_period: int = 0,
    max_concurrent: int = 30,
    training_mode: bool = True,  # 🎯 训练模式：只写不读，每个period独立ChromaDB
    continue_on_error: bool = False,
    min_free_gb: float = 2.0,
    min_system_free_gb: float = 0.0,
    gave_device: str = "cpu",
):
    """
    并发训练多个periods（真正的并发）
    
    工作原理：
    1. 预先加载GAVE和Embedding模型（只加载一次）
    2. 创建Semaphore(30)限制并发数
    3. 创建60个tasks，每个task共享预加载的模型
    4. asyncio.gather()启动所有tasks
    5. 前30个tasks立即获得semaphore并几乎同时开始训练
    6. 后30个tasks等待semaphore释放
    7. 当任一period完成释放semaphore，等待中的下一个period立即开始
    
    优化：所有periods共享预加载的GAVE和Embedding模型，避免重复加载（节省30×2分钟=60分钟）
    """
    print("\n" + "="*80)
    print("🚀 CONCURRENT TRAINING - True Parallel Period Execution")
    print("="*80)
    print(f"Total periods: {config.n_delivery_periods}")
    print(f"Max concurrent periods: {max_concurrent}")
    if min_system_free_gb > 0:
        print(f"Host RAM guard: wait unless MemAvailable >= {min_system_free_gb:.1f} GB")
        print(f"Current {_format_system_memory()}")
    if training_mode:
        print(f"🎯 训练模式: 只写不读 + 每个period独立ChromaDB (消除SQLite锁竞争)")
    else:
        print(f"📚 测试模式: 使用共享ChromaDB进行经验检索")
    checkpoint_save_dir = checkpoint_save_dir or checkpoint_dir
    Path(checkpoint_save_dir).mkdir(parents=True, exist_ok=True)
    print(f"Starting from period: {start_period}")
    print(f"Checkpoint read dir: {checkpoint_dir}")
    print(f"Checkpoint save dir: {checkpoint_save_dir}")
    print("="*80 + "\n", flush=True)
    
    # 🚀 关键优化：预先加载所有共享组件（只初始化一次）
    if training_mode:
        print("🔧 Pre-loading shared components (LLM, GAVE, Embedding, GPU)...", flush=True)
        print("   🎯 训练模式：不预加载SEMAB（每个period独立创建）\n", flush=True)
    else:
        print("🔧 Pre-loading ALL shared components (LLM, GAVE, Embedding, GPU, SEMAB)...", flush=True)
    
    print("   This will take ~1-2 minutes, but enables TRUE parallel execution!\n", flush=True)
    
    # 1. 创建LLM（所有模式都需要）
    llm = create_llm(use_real_llm=use_real_llm, use_gpu=use_gpu)
    
    # 🚀 关键优化：预先加载所有共享组件（只初始化一次）
    print("🔧 Loading shared models (GAVE, Embedding, GPU)...", flush=True)
    shared_components_start = time.time()
    
    # 2. 加载GAVE模型
    from semab.multi_agent_bidding.gave_integration import GAVEPredictor
    if gave_device == "auto":
        resolved_gave_device = f"cuda:{gpu_ids[0]}" if use_gpu and gpu_ids else "cpu"
    else:
        resolved_gave_device = gave_device
    shared_gave_predictor = GAVEPredictor(device=resolved_gave_device)
    print("✓ GAVE模型加载完成", flush=True)
    print(f"  GAVE device: {resolved_gave_device}", flush=True)
    
    # 2. 加载Embedding模型（🚀 优化：使用GPU加速）
    shared_embedding_model = None
    if config.memory_mode == "none":
        print("✓ Memory mode is none; skipping shared Embedding model load", flush=True)
    else:
        try:
            from sentence_transformers import SentenceTransformer

            if use_gpu and gpu_ids:
                device = f'cuda:{gpu_ids[0]}'
                print(f"🚀 Embedding模型将使用GPU设备: {device}", flush=True)
            else:
                device = 'cpu'
                print(f"⚠️  Embedding模型将使用CPU (建议启用GPU加速)", flush=True)

            # 加载到GPU，启用批量推理
            shared_embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

            # 性能优化配置
            if device != 'cpu':
                # GPU模式：启用FP16加速
                shared_embedding_model.half()  # 使用半精度，加速2倍
                print(f"✓ Embedding模型加载完成 (GPU {device}, FP16加速)", flush=True)
            else:
                print(f"✓ Embedding模型加载完成 (CPU模式)", flush=True)

        except Exception as e:
            print(f"⚠️ Embedding模型加载失败: {e}", flush=True)
    
    # 3. 初始化GPU加速器
    shared_gpu_accelerator = None
    if use_gpu:
        try:
            from semab.multi_agent_bidding.gpu_accelerator import GPUAccelerator
            shared_gpu_accelerator = GPUAccelerator(gpu_ids=gpu_ids)
            print("✓ GPU加速器初始化完成", flush=True)
        except Exception as e:
            print(f"⚠️ GPU加速器初始化失败: {e}", flush=True)
    
    # 4. 初始化SEMAB（3个，所有periods共享）
    # 🎯 训练模式：跳过SEMAB预加载（每个period独立创建）
    shared_reasoning_banks = None
    if shared_embedding_model and not training_mode and config.memory_mode != "none":
        try:
            from semab.memory import ChromaMemoryBackend
            from semab import SEMAB
            
            chroma_persist_dir = str(Path(checkpoint_dir) / "chroma_db")
            
            # Balance Agent知识库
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
                use_async_writer=(config.memory_mode != "frozen"),  # 🚀 启用异步写入优化
                retrieval_enabled=(config.retrieval_k > 0),
                memory_mode=config.memory_mode,
                memory_design=config.memory_design,
                auto_adapt_k=config.auto_adapt_retrieval_k,
                memory_relevance_threshold=config.memory_relevance_threshold,
            )
            
            # Bar Agent知识库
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
                use_async_writer=(config.memory_mode != "frozen"),  # 🚀 启用异步写入优化
                retrieval_enabled=(config.retrieval_k > 0),
                memory_mode=config.memory_mode,
                memory_design=config.memory_design,
                auto_adapt_k=config.auto_adapt_retrieval_k,
                memory_relevance_threshold=config.memory_relevance_threshold,
            )
            
            # Bidding Agent知识库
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
                use_async_writer=(config.memory_mode != "frozen"),  # 🚀 启用异步写入优化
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
            
            print("✓ SEMAB初始化完成 (3个知识库)", flush=True)
            print(f"  ChromaDB路径: {chroma_persist_dir}", flush=True)
        except Exception as e:
            print(f"⚠️ SEMAB初始化失败: {e}", flush=True)
    
    # 5. 预加载广告主分组配置（避免每个orchestrator重复读取JSON）
    shared_advertiser_groups = None
    shared_advertiser_to_group = None
    try:
        import json
        with open(config.grouping_file, 'r') as f:
            shared_advertiser_groups = json.load(f)
        
        # 预计算广告主到组的映射
        shared_advertiser_to_group = {}
        for group_idx, (group_name, advertisers) in enumerate(shared_advertiser_groups.items()):
            for adv_num in advertisers:
                shared_advertiser_to_group[adv_num] = group_idx
        
        print(f"✓ 广告主分组配置加载完成", flush=True)
        print(f"  分组文件: {config.grouping_file}", flush=True)
        for group_name, advertisers in shared_advertiser_groups.items():
            print(f"  {group_name}: {len(advertisers)} advertisers", flush=True)
    except Exception as e:
        print(f"⚠️ 分组配置加载失败: {e}", flush=True)
    
    shared_components_elapsed = time.time() - shared_components_start
    print(f"\n✅ All shared components loaded in {shared_components_elapsed:.1f}s", flush=True)
    print(f"   💡 These will be reused by all {config.n_delivery_periods} periods - NO re-initialization!\n", flush=True)
    
    # 🚀 创建进度追踪器
    progress_tracker = {
        'started': set(),
        'completed': set(),
        'failed': set(),
        'last_completion_time': time.time(),
        'start_time': time.time()
    }
    
    # 🚀 启动实时监控任务
    async def monitor_progress():
        """每5分钟输出一次进度"""
        while True:
            await asyncio.sleep(300)  # 5分钟
            elapsed = (time.time() - progress_tracker['start_time']) / 60
            started_count = len(progress_tracker['started'])
            completed_count = len(progress_tracker['completed'])
            failed_count = len(progress_tracker['failed'])
            running_count = started_count - completed_count - failed_count
            
            print(f"\n{'='*80}", flush=True)
            print(f"📊 训练进度报告 [{datetime.now().strftime('%H:%M:%S')}] (运行 {elapsed:.1f} 分钟)", flush=True)
            print(f"{'='*80}", flush=True)
            print(f"  已启动: {started_count}/{config.n_delivery_periods}", flush=True)
            print(f"  已完成: {completed_count}/{config.n_delivery_periods} ({completed_count*100/config.n_delivery_periods:.1f}%)", flush=True)
            print(f"  运行中: {running_count}", flush=True)
            print(f"  失败: {failed_count}", flush=True)
            print(f"  {_format_system_memory()}", flush=True)
            
            if completed_count > 0:
                avg_time = elapsed / completed_count
                remaining = config.n_delivery_periods - completed_count
                eta = avg_time * remaining
                print(f"  平均耗时: {avg_time:.1f} 分钟/period", flush=True)
                print(f"  预计剩余: {eta:.1f} 分钟 ({eta/60:.1f} 小时)", flush=True)
            
            print(f"{'='*80}\n", flush=True)
    
    # 创建信号量控制并发数量
    semaphore = asyncio.Semaphore(max_concurrent)
    
    stop_flag = {'requested': False}
    signal_handlers = {}

    def _handle_signal(signum, _frame):
        signame = signal.Signals(signum).name
        stop_flag['requested'] = True
        print(f"\n⚠️ Received {signame}, will stop safely after current periods finish...", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
        except Exception:
            pass
    
    # 创建所有period的训练任务
    tasks = []
    for period_idx in range(start_period, config.n_delivery_periods):
        task = train_single_period(
            period_idx=period_idx,
            config=config,
            llm=llm,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            checkpoint_dir=checkpoint_dir,
            checkpoint_save_dir=checkpoint_save_dir,
            semaphore=semaphore,
            shared_gave_predictor=shared_gave_predictor,  # 🚀 传入共享组件
            shared_embedding_model=shared_embedding_model,  # 🚀 传入共享组件
            shared_gpu_accelerator=shared_gpu_accelerator,  # 🚀 传入共享组件
            shared_reasoning_banks=shared_reasoning_banks,  # 🚀 传入共享组件
            shared_advertiser_groups=shared_advertiser_groups,  # 🚀 传入共享配置
            shared_advertiser_to_group=shared_advertiser_to_group,  # 🚀 传入共享映射
            progress_tracker=progress_tracker,  # 🚀 传入进度追踪器
            stop_flag=stop_flag,
            min_free_gb=min_free_gb,
            min_system_free_gb=min_system_free_gb,
            training_mode=training_mode  # 🎯 训练模式
        )
        tasks.append(task)
    
    # 🚀 启动监控任务
    monitor_task = asyncio.create_task(monitor_progress())
    
    # 并发执行所有任务
    # gather()会立即启动所有tasks，但semaphore控制实际并发数
    print(f"📊 Launching {len(tasks)} periods with max {max_concurrent} concurrent...\n", flush=True)
    print(f"⚡ First {min(max_concurrent, len(tasks))} periods will start SIMULTANEOUSLY!\n", flush=True)
    print(f"   (No model/GPU/ChromaDB initialization delay - all pre-loaded!)\n", flush=True)
    
    overall_start = time.time()
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        overall_elapsed = time.time() - overall_start

        # 🚀 停止监控任务
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass

        # 退出前尽量收敛写入器
        try:
            await _flush_or_shutdown_reasoning_banks(shared_reasoning_banks, shutdown=True)
        except Exception as e:
            print(f"⚠️ Async writer shutdown encountered error: {e}", flush=True)

        for sig, handler in signal_handlers.items():
            try:
                signal.signal(sig, handler)
            except Exception:
                pass
    
    # 统计结果
    print("\n" + "="*80)
    print("📊 TRAINING SUMMARY")
    print("="*80)
    
    successful = [r for r in results if isinstance(r, dict) and r.get('success')]
    failed = [r for r in results if isinstance(r, dict) and not r.get('success')]
    exceptions = [r for r in results if isinstance(r, Exception)]
    
    print(f"Total time: {overall_elapsed/60:.1f} minutes ({overall_elapsed/3600:.2f} hours)")
    print(f"Successful periods: {len(successful)}/{len(tasks)}")
    print(f"Failed periods: {len(failed)}")
    print(f"Exceptions: {len(exceptions)}")
    
    if successful:
        avg_time = sum(r['elapsed'] for r in successful) / len(successful)
        total_welfare = sum(r['social_welfare'] for r in successful)
        total_revenue = sum(r['platform_revenue'] for r in successful)
        
        print(f"\nAverage time per period: {avg_time/60:.1f} minutes")
        print(f"Total Social Welfare: {total_welfare:.2f}")
        print(f"Total Platform Revenue: {total_revenue:.2f}")
        
        # 计算加速比
        sequential_time = avg_time * len(successful)
        speedup = sequential_time / overall_elapsed
        print(f"\n⚡ Speedup: {speedup:.2f}x (vs sequential)")
    
    if failed:
        print(f"\n❌ Failed periods: {[r['period'] for r in failed]}")
    
    if exceptions:
        print(f"\n💥 Exception periods: {len(exceptions)}")
        for i, exc in enumerate(exceptions):
            print(f"   {i+1}. {exc}")
    
    print("="*80 + "\n")
    
    return {
        'results': results,
        'successful': len(successful),
        'failed': len(failed),
        'total_time': overall_elapsed,
        'speedup': speedup if successful else 0
    }


def main():
    parser = argparse.ArgumentParser(description="Concurrent Multi-Agent Bidding Training")
    
    # 训练模式
    parser.add_argument('--train', action='store_true', help="Run training")
    parser.add_argument('--generate-traffic', action='store_true', help="Generate traffic data")
    
    # 训练参数
    parser.add_argument('--periods', type=int, default=10, help="Number of delivery periods")
    parser.add_argument('--timesteps', type=int, default=48, help="Number of timesteps per period")
    parser.add_argument(
        '--stop-after-timesteps',
        type=int,
        default=None,
        help=(
            "Short-run smoke mode: execute only the first N timesteps while keeping "
            "--timesteps as the full period length for pacing/timeleft calculations."
        ),
    )
    parser.add_argument('--start-period', type=int, default=0, help="Start from this period")
    parser.add_argument('--max-concurrent', type=int, default=30, 
                       help="Maximum number of concurrent periods (default: 30)")
    
    # GPU设置
    parser.add_argument('--use-gpu', action='store_true', help="Use GPU acceleration")
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=None,
                       help="GPU device IDs to use (e.g., --gpu-ids 0 1 2)")
    
    # 其他参数
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="Directory to read Chroma/checkpoint data from; also used for saving unless --checkpoint-save-dir is set")
    parser.add_argument('--checkpoint-save-dir', type=str, default=None,
                       help="Directory for newly saved period checkpoints. In --test-mode, defaults to test_checkpoints/<checkpoint-dir basename> to keep source checkpoint data read-only.")
    parser.add_argument('--trajectory-dir', type=str, default=None,
                       help="Directory to save generated trajectory outputs")
    parser.add_argument('--use-parquet', dest='use_parquet', action='store_true', default=True,
                       help="Use Parquet format for faster I/O (default)")
    parser.add_argument('--use-csv', dest='use_parquet', action='store_false',
                       help="Prefer CSV inputs/traffic generation for legacy compatibility")
    parser.add_argument('--mock-llm', action='store_true', help="Use MockLLM instead of real LLM")
    parser.add_argument('--test-mode', action='store_true',
                       help="测试模式：使用共享ChromaDB进行经验检索（默认为训练模式：只写不读）")
    parser.add_argument('--resume', action='store_true', help="Resume from period (ignored in concurrent)")
    parser.add_argument('--continue-on-error', action='store_true', help="Continue training even if a period fails")
    parser.add_argument('--min-free-gb', type=float, default=2.0, help="Minimum free disk space (GB) required during training")
    parser.add_argument('--min-system-free-gb', type=float, default=0.0,
                       help="Minimum host MemAvailable (GB) before starting another period; 0 disables the guard")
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
    parser.add_argument('--memory-mode', type=str, default=None,
                       choices=['full', 'none', 'no-retrieval', 'frozen',
                                'success-only', 'failure-only', 'raw-trajectory'],
                       help="Ablation: memory retrieval/write mode. Default is full for training and frozen for --test-mode.")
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
    parser.add_argument('--beta-control-mode', type=str, default='none',
                       choices=['none', 'prompt-strict', 'pacing-floor',
                                'pacing-cpa-bounds', 'deterministic-clamp',
                                'spendout-clamp', 'memory-prior-clamp',
                                'value-protect-spendout', 'value-protect-balanced',
                                'value-memory-prior'],
                       help="BiddingAgent beta control mode. Non-none modes keep concurrent Bar decisions intact and never use current-step gamma.")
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
    parser.add_argument(
        '--disable-self-evolution',
        action='store_true',
        help="Disable LLM memory distillation/writes after decisions. Useful for low-token decision-only smoke tests.",
    )
    
    args = parser.parse_args()

    if args.seed is not None:
        set_random_seed(args.seed)
        print(f"✓ Random seed: {args.seed}", flush=True)

    if args.memory_mode is None:
        args.memory_mode = 'frozen' if args.test_mode else 'full'
    apply_moshi_mode(args)

    checkpoint_save_dir = args.checkpoint_save_dir
    if checkpoint_save_dir is None:
        if args.test_mode:
            source_name = Path(args.checkpoint_dir.rstrip("/")).name or "checkpoint"
            checkpoint_save_dir = str(PROJECT_ROOT / "test_checkpoints" / source_name)
        else:
            checkpoint_save_dir = args.checkpoint_dir
    
    # 生成traffic数据
    if args.generate_traffic:
        output_dir = PROJECT_ROOT / "data" / "traffic"
        print("\n" + "="*60)
        print("Generating Traffic Data")
        print("="*60)
        
        files = generate_multiple_periods(
            n_periods=args.periods,
            num_ticks=args.timesteps,
            num_agents=48,
            pv_num=500000,
            output_dir=str(output_dir),
            output_format="parquet" if args.use_parquet else "csv",
        )
        
        print(f"\n✓ Generated {len(files)} traffic files")
        return
    
    # 运行训练
    if args.train:
        if args.no_output_parquet and not args.output_csv:
            raise ValueError("--no-output-parquet requires --output-csv; otherwise no outputs would be written")

        # 创建训练配置
        config = TrainingConfig(
            n_delivery_periods=args.periods,
            n_timesteps=args.timesteps,
            stop_after_timesteps=args.stop_after_timesteps,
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
            enable_self_evolution=not args.disable_self_evolution,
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
        
        # 🐛 调试: 确认use_parquet配置
        print(f"\n📊 Training Configuration:")
        print(f"   Periods: {config.n_delivery_periods}")
        if config.stop_after_timesteps is not None:
            print(f"   Short-run stop after timesteps: {config.stop_after_timesteps}")
        print(f"   Use Parquet: {config.use_parquet}")
        print(f"   Traffic Dir: {config.traffic_dir}")
        print(f"   Trajectory output: {'Parquet' if config.output_trajectory_parquet else ''}{' + CSV' if config.output_trajectory_csv else ''}")
        print(f"   Save complete traffic: {config.save_complete_traffic}")
        print(f"   Stream traffic by timestep: {config.stream_traffic_by_timestep}")
        print(f"   Log DataFrame memory: {config.log_dataframe_memory}")
        print(f"   Max background evolution tasks: {config.max_background_evolution_tasks}")
        print(f"   Flush memory every N timesteps: {config.flush_memory_every_n_timesteps}")
        print(f"   Self evolution enabled: {config.enable_self_evolution}")
        print(f"   Budget ratio: {config.budget_ratio:g}%")
        print(f"   Ablation agent_mode: {config.agent_mode}")
        print(f"   Ablation memory_mode: {config.memory_mode}")
        print(f"   Ablation retrieval_k: {config.retrieval_k}")
        print(f"   Ablation prompt_mode: {config.prompt_mode}")
        print(f"   Memory design: {config.memory_design}")
        print(f"   Auto adapt retrieval k: {config.auto_adapt_retrieval_k}")
        print(f"   Memory relevance threshold: {config.memory_relevance_threshold}")
        print(f"   Moshi mode: {args.moshi_mode}")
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
                f"min_gap={config.spendout_boost_min_gap:.2f}, "
                f"high_gap={config.spendout_boost_high_gap:.2f}, "
                f"extreme_gap={config.spendout_boost_extreme_gap:.2f}, "
                f"safe_ratio={config.spendout_boost_safe_ratio:.2f}, "
                f"max_multiplier={config.spendout_boost_max_multiplier:.2f}, "
                f"cpa_reserve={config.spendout_boost_cpa_reserve_ratio:.2f}, "
                f"min_value_advantage={config.spendout_boost_min_value_advantage:.2f}"
            )
        print()
        
        # 运行并发训练
        asyncio.run(run_concurrent_training(
            config=config,
            use_real_llm=not args.mock_llm,
            use_gpu=args.use_gpu,
            gpu_ids=args.gpu_ids,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_save_dir=checkpoint_save_dir,
            start_period=args.start_period,
            max_concurrent=args.max_concurrent,
            training_mode=not args.test_mode,  # 🎯 默认训练模式，--test-mode切换到测试模式
            continue_on_error=args.continue_on_error,
            min_free_gb=args.min_free_gb,
            min_system_free_gb=args.min_system_free_gb,
            gave_device=args.gave_device,
        ))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
