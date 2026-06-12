"""
训练编排器
实现完整的多智能体竞价系统训练流程

训练步骤：
1. 读取traffic数据，转换为初始trajectory（只有state）
2. GAVE预测出价参数基准λ_base（针对每组的均值广告主）
3. BalanceAgent输出温度参数调整因子α_t
4. BarAgent输出bar参数调整因子γ_t（3个，每组一个）
5. BiddingAgent输出出价参数调整因子β_t（3个，每组一个）
6. 计算个性化出价（组内每个广告主根据价值优势调整）
7. 执行GSP拍卖
8. 计算奖励并更新trajectory和traffic
9. 智能体自进化
"""

import os
# 设置HuggingFace离线模式，避免连接huggingface.co
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import sys
import gc
import math
import numpy as np
import pandas as pd
import json
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass, field
import asyncio

# 禁用pandas的FutureWarning
import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')
# pd.set_option('future.no_silent_downcasting', True)  # 这个选项在某些pandas版本不存在

# 导入自定义模块
try:
    from .agents import BalanceAgent, BarAgent, BiddingAgent
    from .trajectory_converter import TrajectoryConverter
    from .gave_integration import GAVEPredictor  # 使用真正的GAVE模型
    from .checkpoint import CheckpointManager
    from .data_pool import SharedDataPool, TimeStepData
    from .bid_guard import (
        apply_advertiser_spendout_bid_boost,
        apply_cpa_aware_bid_guard,
        build_cpa_bid_guard_config,
        estimate_market_cpa_proxy_from_state,
    )
    from .reward_calculator import RewardCalculator  # 用于计算Balance Agent的奖励
    try:
        from .gpu_accelerator import GPUAccelerator
        GPU_AVAILABLE = True
    except (ImportError, RuntimeError) as e:
        GPU_AVAILABLE = False
        GPUAccelerator = None
        print(f"⚠️  GPU加速不可用: {e}")
except ImportError:
    from reasoningbank.multi_agent_bidding.agents import BalanceAgent, BarAgent, BiddingAgent
    from trajectory_converter import TrajectoryConverter
    from gave_integration import GAVEPredictor  # 使用真正的GAVE模型
    from checkpoint import CheckpointManager
    from data_pool import SharedDataPool, TimeStepData
    from bid_guard import (
        apply_advertiser_spendout_bid_boost,
        apply_cpa_aware_bid_guard,
        build_cpa_bid_guard_config,
        estimate_market_cpa_proxy_from_state,
    )
    from reward_calculator import RewardCalculator  # 用于计算Balance Agent的奖励
    try:
        from gpu_accelerator import GPUAccelerator
        GPU_AVAILABLE = True
    except (ImportError, RuntimeError) as e:
        GPU_AVAILABLE = False
        GPUAccelerator = None
        print(f"⚠️  GPU加速不可用: {e}")

# 添加记忆系统支持
try:
    from sentence_transformers import SentenceTransformer
    from reasoningbank import ReasoningBank
    from reasoningbank.memory import JSONMemoryBackend
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False
    print("⚠️  sentence-transformers或memory模块未安装，将不使用embedding检索")


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrainingConfig:
    """训练配置"""
    n_delivery_periods: int = 2
    n_timesteps: int = 48
    stop_after_timesteps: Optional[int] = None
    n_advertisers: int = 48
    n_groups: int = 3
    
    tau_base: float = 2.0  # 基准温度参数
    
    # 性能优化
    use_low_memory: bool = True  # 使用低内存模式读取CSV
    use_parquet: bool = True  # 默认使用Parquet格式(更快的I/O,需要pyarrow)
    save_interval: int = 1  # 保存间隔(每N个timesteps保存一次,1表示每次都保存)
    save_complete_traffic: bool = False  # 是否保存完整traffic结果（文件很大）
    output_trajectory_parquet: bool = True  # 默认保存小体积trajectory parquet
    output_trajectory_csv: bool = False  # 兼容旧脚本时才额外保存CSV
    output_complete_parquet: bool = True  # 如果保存complete，默认使用parquet
    output_complete_csv: bool = False  # 兼容旧脚本时才额外保存complete CSV
    parquet_compression: str = "snappy"
    cache_filtered_data: bool = True  # 缓存过滤后的DataFrame
    vectorize_operations: bool = True  # 强制使用向量化操作
    stream_traffic_by_timestep: bool = True  # Parquet输入默认按timestep流式读取，避免整period常驻内存
    log_dataframe_memory: bool = False  # 调试时打印DataFrame内存占用
    
    # 文件路径
    traffic_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "data" / "traffic"))
    trajectory_dir: str = field(default_factory=lambda: str(PROJECT_ROOT / "data" / "trajectory"))
    grouping_file: str = field(default_factory=lambda: str(PROJECT_ROOT / "config" / "advertiser_groups_kk3.json"))
    budget_ratio: float = 100.0  # 100 means use the original traffic budget.
    
    # 拍卖参数
    n_slots: int = 3
    reserve_price: float = 0.01
    value_clip_range: Tuple[float, float] = (0.0, 3.0)
    
    # CPA-aware advertiser-level bid guard. This lets a positive group beta raise
    # safe advertisers while preventing CPA-tight advertisers in the same group
    # from being over-amplified.
    enable_cpa_aware_bid_guard: bool = True
    cpa_guard_hard_ratio: float = 1.0
    cpa_guard_soft_ratio: float = 1.05
    cpa_guard_safe_ratio: float = 1.20
    cpa_guard_mild_beta_cap: float = 0.10
    cpa_guard_min_lambda_scale: float = 0.50
    cpa_guard_min_value: float = 1e-6
    enable_advertiser_spendout_boost: bool = False
    spendout_boost_safe_ratio: float = 1.20
    spendout_boost_mild_ratio: float = 1.10
    spendout_boost_min_gap: float = 0.20
    spendout_boost_high_gap: float = 0.35
    spendout_boost_late_timeleft: float = 0.25
    spendout_boost_late_gap: float = 0.10
    spendout_boost_safe_beta: float = 0.30
    spendout_boost_high_safe_beta: float = 0.40
    spendout_boost_late_safe_beta: float = 0.50
    spendout_boost_mild_beta: float = 0.10
    spendout_boost_max_beta: float = 0.55
    spendout_boost_use_candidate_multiplier: bool = False
    spendout_boost_safe_multiplier: float = 1.50
    spendout_boost_high_multiplier: float = 2.00
    spendout_boost_extreme_gap: float = 0.45
    spendout_boost_extreme_multiplier: float = 3.00
    spendout_boost_late_multiplier: float = 2.50
    spendout_boost_mild_multiplier: float = 1.20
    spendout_boost_max_multiplier: float = 3.00
    spendout_boost_min_history_value_for_multiplier: float = 0.0
    spendout_boost_cpa_reserve_ratio: float = 1.0
    spendout_boost_safety_slope: float = 0.0
    spendout_boost_min_value_advantage: float = 0.0
    spendout_boost_max_value_advantage: float = 0.0
    
    # 自进化
    enable_self_evolution: bool = True
    batch_evolution_interval: int = 1  # 每N步蒸馏一次，1表示每步蒸馏
    max_background_evolution_tasks: int = 8  # 后台蒸馏任务积压上限，超过后等待部分完成，避免prompt/response常驻堆积
    flush_memory_every_n_timesteps: int = 8  # 定期flush Chroma异步写队列；0表示只在period结束flush

    # 消融实验参数
    agent_mode: str = "full"
    memory_mode: str = "full"
    retrieval_k: int = 1
    prompt_mode: str = "full"
    memory_design: str = "state-action"
    auto_adapt_retrieval_k: bool = True
    memory_relevance_threshold: Optional[float] = None
    tau_mode: str = "dynamic"
    fixed_tau: float = 3.0
    credit_mode: str = "trca"
    bar_gate_mode: str = "dynamic"
    beta_control_mode: str = "none"
    gamma_control_mode: str = "none"


class TrainingOrchestrator:
    """
    训练编排器
    
    核心流程：
    1. 加载traffic → 转换state
    2. 智能体决策 → 产生action
    3. 计算出价 → 拍卖
    4. 计算reward → 更新trajectory和traffic
    5. 智能体自进化
    """
    
    def __init__(self, config: TrainingConfig, llm: Any, use_gpu: bool = True, gpu_ids: Optional[List[int]] = None, checkpoint_dir: str = "checkpoints", shared_gave_predictor=None, shared_embedding_model=None, shared_gpu_accelerator=None, shared_reasoning_banks=None, shared_advertiser_groups=None, shared_advertiser_to_group=None, training_mode: bool = True, period_id: Optional[int] = None):
        self.config = config
        self.llm = llm
        self.use_gpu = use_gpu
        self.gpu_ids = gpu_ids  # 保存gpu_ids供后续使用
        self.checkpoint_dir = checkpoint_dir
        self.training_mode = training_mode  # 🎯 训练模式：只写不读
        self.period_id = period_id  # 🎯 Period ID（用于独立ChromaDB）
        self.agent_mode = config.agent_mode
        self.memory_mode = config.memory_mode

        print(
            f"✓ Ablation config: agent_mode={config.agent_mode}, memory_mode={config.memory_mode}, "
            f"retrieval_k={config.retrieval_k}, prompt_mode={config.prompt_mode}, "
            f"memory_design={config.memory_design}, auto_adapt_retrieval_k={config.auto_adapt_retrieval_k}, "
            f"memory_relevance_threshold={config.memory_relevance_threshold}, "
            f"tau_mode={config.tau_mode}, credit_mode={config.credit_mode}, "
            f"bar_gate_mode={config.bar_gate_mode}, beta_control_mode={config.beta_control_mode}, "
            f"gamma_control_mode={config.gamma_control_mode}",
            flush=True,
        )

        # 🎯 初始化奖励计算器（用于Balance Agent的双层奖励结构）
        self.reward_calculator = RewardCalculator()
        
        # 🚀 优化：支持共享预创建的GPU加速器
        if shared_gpu_accelerator is not None:
            self.gpu_accelerator = shared_gpu_accelerator
            # print(f"✓ 使用共享的GPU加速器")
        else:
            # 初始化 GPU 加速器
            self.gpu_accelerator = None
            if use_gpu:
                if not GPU_AVAILABLE or GPUAccelerator is None:
                    print(f"⚠️  GPU加速不可用，torch未安装或导入失败")
                    print(f"⚠️  将使用CPU模式运行")
                    self.use_gpu = False
                else:
                    try:
                        self.gpu_accelerator = GPUAccelerator(gpu_ids=gpu_ids)
                    except Exception as e:
                        print(f"⚠️  GPU 初始化失败: {e}")
                        print("⚠️  回退到 CPU 模式")
                        self.use_gpu = False
        
        # 🚀 优化：支持共享预加载的分组配置（避免每个orchestrator重复读取JSON）
        if shared_advertiser_groups is not None and shared_advertiser_to_group is not None:
            self.advertiser_groups = shared_advertiser_groups
            self.advertiser_to_group = shared_advertiser_to_group
            # print(f"✓ 使用共享的广告主分组配置")
        else:
            # 加载分组配置（单次训练时使用）
            self.advertiser_groups = self._load_grouping()
            self.advertiser_to_group = self._create_advertiser_mapping()
        
        # 将广告主组分配到GPU（如果使用多GPU）
        if self.gpu_accelerator and hasattr(self.gpu_accelerator, 'assign_groups_to_gpus'):
            self.gpu_accelerator.assign_groups_to_gpus(config.n_groups)
        
        # 初始化组件
        self.trajectory_converter = TrajectoryConverter(num_timesteps=config.n_timesteps)
        
        # 🚀 优化：支持共享预加载的GAVE模型
        if shared_gave_predictor is not None:
            self.gave_predictor = shared_gave_predictor
            # print(f"✓ 使用共享的GAVE预测器")
        else:
            self.gave_predictor = GAVEPredictor()
        
        # 初始化检查点管理器
        self.checkpoint_manager = CheckpointManager(checkpoint_dir)
        
        # 🚀 优化：支持共享预加载的Embedding模型
        if self.config.memory_mode == "none":
            self.embedding_model = None
            print("✓ Memory mode is none; ReasoningBank embedding/retrieval disabled", flush=True)
        elif shared_embedding_model is not None:
            self.embedding_model = shared_embedding_model
            # print(f"✓ 使用共享的Embedding模型")
        else:
            # 初始化 Embedding 模型
            self.embedding_model = None
            try:
                from sentence_transformers import SentenceTransformer
                
                # 根据 gpu_ids 确定 embedding 模型使用的设备
                if self.use_gpu and self.gpu_ids:
                    # 使用指定的第一个GPU
                    device = f'cuda:{self.gpu_ids[0]}'
                    print(f"✓ Embedding模型将使用设备: {device}")
                else:
                    device = None  # 让 SentenceTransformer 自动选择
                
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
                print(f"✓ Embedding模型初始化成功")
            except Exception as e:
                print(f"⚠️ Embedding模型初始化失败: {e}")
                print("⚠️ ReasoningBank将被禁用")
        
        # 🚀 优化：支持共享预创建的ReasoningBank（所有periods共享同一个知识库）
        if shared_reasoning_banks is not None:
            self.reasoning_bank_balance = shared_reasoning_banks['balance']
            self.reasoning_bank_bar = shared_reasoning_banks['bar']
            self.reasoning_bank_bidding = shared_reasoning_banks['bidding']
            # print(f"✓ 使用共享的ReasoningBank")
        else:
            # 为三类智能体分别创建独立的知识库
            # 修复: 三类智能体(Balance, Bar, Bidding)使用独立的知识库，避免知识混淆
            self.reasoning_bank_balance = None
            self.reasoning_bank_bar = None
            self.reasoning_bank_bidding = None
            
            if self.embedding_model and self.config.memory_mode != "none":
                try:
                    from reasoningbank.memory import ChromaMemoryBackend
                    
                    # 🎯 训练模式：每个period使用独立ChromaDB（避免SQLite锁竞争）
                    if self.training_mode and self.period_id is not None:
                        chroma_persist_dir = str(Path(checkpoint_dir) / f"chroma_db_period_{self.period_id}") 
                        print(f"🎯 训练模式：使用独立ChromaDB for Period {self.period_id}")
                    else:
                        chroma_persist_dir = str(Path(checkpoint_dir) / "chroma_db")
                    
                    # 为BalanceAgent创建独立的知识库
                    memory_backend_balance = ChromaMemoryBackend(
                        collection_name="reasoning_bank",
                        persist_directory=chroma_persist_dir,
                        agent_type="balance"
                    )
                    self.reasoning_bank_balance = ReasoningBank(
                        memory_backend=memory_backend_balance,
                        embedding_model=self.embedding_model,
                        llm=self.llm,
                        agent_type="balance",
                        use_async_writer=True,  # 🚀 启用异步写入优化
                        training_mode=self.training_mode,  # 🎯 训练模式：只写不读
                        retrieval_enabled=(self.config.retrieval_k > 0),
                        memory_mode=self.config.memory_mode,
                        memory_design=self.config.memory_design,
                        auto_adapt_k=self.config.auto_adapt_retrieval_k,
                        memory_relevance_threshold=self.config.memory_relevance_threshold,
                    )
                    
                    # 为BarAgent创建独立的知识库
                    memory_backend_bar = ChromaMemoryBackend(
                        collection_name="reasoning_bank",
                        persist_directory=chroma_persist_dir,
                        agent_type="bar"
                    )
                    self.reasoning_bank_bar = ReasoningBank(
                        memory_backend=memory_backend_bar,
                        embedding_model=self.embedding_model,
                        llm=self.llm,
                        agent_type="bar",
                        use_async_writer=True,  # 🚀 启用异步写入优化
                        training_mode=self.training_mode,  # 🎯 训练模式：只写不读
                        retrieval_enabled=(self.config.retrieval_k > 0),
                        memory_mode=self.config.memory_mode,
                        memory_design=self.config.memory_design,
                        auto_adapt_k=self.config.auto_adapt_retrieval_k,
                        memory_relevance_threshold=self.config.memory_relevance_threshold,
                    )
                    
                    # 为BiddingAgent创建独立的知识库
                    memory_backend_bidding = ChromaMemoryBackend(
                        collection_name="reasoning_bank",
                        persist_directory=chroma_persist_dir,
                        agent_type="bidding"
                    )
                    self.reasoning_bank_bidding = ReasoningBank(
                        memory_backend=memory_backend_bidding,
                        embedding_model=self.embedding_model,
                        llm=self.llm,
                        agent_type="bidding",
                        use_async_writer=True,  # 🚀 启用异步写入优化
                        training_mode=self.training_mode,  # 🎯 训练模式：只写不读
                        retrieval_enabled=(self.config.retrieval_k > 0),
                        memory_mode=self.config.memory_mode,
                        memory_design=self.config.memory_design,
                        auto_adapt_k=self.config.auto_adapt_retrieval_k,
                        memory_relevance_threshold=self.config.memory_relevance_threshold,
                    )
                    
                    print(f"✓ 三个独立的ReasoningBank初始化成功")
                    print(f"  ChromaDB持久化路径: {chroma_persist_dir}")
                except Exception as e:
                    print(f"⚠️ ReasoningBank初始化失败: {e}")
                    print("⚠️ 智能体将在没有记忆的情况下运行")
        
        # 初始化SharedDataPool
        self.data_pool = SharedDataPool(
            n_groups=self.config.n_groups,
            tau_base=self.config.tau_base
        )
        
        # 初始化智能体
        self.balance_agent = None
        self.bar_agents = {}  # {group_id: BarAgent}
        self.bidding_agents = {}  # {group_id: BiddingAgent}
        self._init_agents()
        
        # 累积指标
        self.total_social_welfare = 0.0  # P
        self.total_platform_revenue = 0.0  # R
        
        # 后台任务追踪（用于经验提取不阻塞训练）
        self.background_evolution_tasks = []
        
        # 🚀 批量蒸馏：由config控制蒸馏间隔
        self.pending_evolution_data = []  # [(timestep, group_rewards), ...]
        
        # 训练历史
        self.training_history = []
        
        # 存储完整的trajectory数据
        self.all_trajectories = []

    def _iter_reasoning_banks(self):
        """Yield unique non-null ReasoningBank instances owned by this orchestrator."""
        seen = set()
        for bank in (
            self.reasoning_bank_balance,
            self.reasoning_bank_bar,
            self.reasoning_bank_bidding,
        ):
            if bank is None:
                continue
            bank_id = id(bank)
            if bank_id in seen:
                continue
            seen.add(bank_id)
            yield bank

    def _memory_writes_enabled(self) -> bool:
        """Whether the current memory mode should write new ReasoningBank experiences."""
        return self.config.memory_mode not in {"none", "frozen", "no-write"}

    async def _flush_reasoning_banks(self, label: str):
        """Force pending async memory writes to disk so queues do not grow unbounded."""
        for bank in self._iter_reasoning_banks():
            bank.ensure_async_writer_healthy()
            await bank.flush_async_writer()
            bank.ensure_async_writer_healthy()
        print(f"  ✓ Memory writers flushed ({label})", flush=True)

    async def _settle_background_evolution_tasks(self, force: bool = False):
        """Keep background evolution task backlog bounded and surface task failures promptly."""
        if not self.background_evolution_tasks:
            return

        tasks = set(self.background_evolution_tasks)
        done = {task for task in tasks if task.done()}
        pending = tasks - done

        limit = int(self.config.max_background_evolution_tasks or 0)
        if force:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED)
        elif limit > 0 and len(tasks) >= limit:
            print(
                f"  ⏳ Evolution backlog {len(tasks)} reached limit {limit}; waiting for one task...",
                flush=True,
            )
            newly_done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            done |= newly_done

        for task in done:
            # Propagate exceptions instead of hiding failed distillation/write tasks until much later.
            await task

        self.background_evolution_tasks = list(pending)
    
    def _load_grouping(self) -> Dict[str, List[int]]:
        """加载广告主分组配置"""
        with open(self.config.grouping_file, 'r') as f:
            groups = json.load(f)
        
        print(f"Loaded grouping from {self.config.grouping_file}")
        for group_name, advertisers in groups.items():
            print(f"  {group_name}: {len(advertisers)} advertisers")
        
        return groups
    
    def _create_advertiser_mapping(self) -> Dict[int, int]:
        """创建广告主到组的映射"""
        mapping = {}
        for group_idx, (group_name, advertisers) in enumerate(self.advertiser_groups.items()):
            for adv_num in advertisers:
                mapping[adv_num] = group_idx
        return mapping
    
    def _init_agents(self):
        """初始化三类智能体，每类智能体使用独立的知识库"""
        # 1个BalanceAgent - 使用balance专属知识库
        self.balance_agent = BalanceAgent(
            llm=self.llm,
            reasoning_bank=self.reasoning_bank_balance,
            retrieval_k=self.config.retrieval_k,
            prompt_mode=self.config.prompt_mode,
        )
        
        # 每组1个BarAgent和1个BiddingAgent - 使用各自专属的知识库
        for group_id in range(self.config.n_groups):
            # BarAgent使用bar专属知识库
            self.bar_agents[group_id] = BarAgent(
                group_id=group_id,
                llm=self.llm,
                reasoning_bank=self.reasoning_bank_bar,
                retrieval_k=self.config.retrieval_k,
                prompt_mode=self.config.prompt_mode,
            )
            
            # BiddingAgent使用bidding专属知识库
            self.bidding_agents[group_id] = BiddingAgent(
                group_id=group_id,
                llm=self.llm,
                reasoning_bank=self.reasoning_bank_bidding,
                retrieval_k=self.config.retrieval_k,
                prompt_mode=self.config.prompt_mode,
                beta_control_mode=self.config.beta_control_mode,
            )
        
        print(f"\n✓ Initialized agents with isolated knowledge banks:")
        print(f"  - 1 BalanceAgent → reasoning_bank_balance")
        print(f"  - {self.config.n_groups} BarAgents → reasoning_bank_bar (共享)")
        print(f"  - {self.config.n_groups} BiddingAgents → reasoning_bank_bidding (共享)")

    def _role_enabled(self, role: str) -> bool:
        """Return whether an agent role is active under the current ablation mode."""
        mode = self.config.agent_mode
        enabled = {
            "full": {"balance", "bar", "bidding"},
            "gave-only": set(),
            "no-balance": {"bar", "bidding"},
            "no-bidding": {"balance", "bar"},
            "no-bar": {"balance", "bidding"},
            "balance-only": {"balance"},
            "bidding-only": {"bidding"},
            "bar-only": {"bar"},
        }
        if mode not in enabled:
            raise ValueError(f"Unsupported agent_mode: {mode}")
        return role in enabled[mode]

    def _get_group_value_advantage_snapshot(self, group_id: int) -> Dict[str, Optional[float]]:
        """Current group pValue relative to active groups; used to keep spend-out welfare-aware."""
        current_data = self.data_pool.current_data
        if current_data is None:
            return {
                "group_value": None,
                "mean_group_value": None,
                "group_value_advantage": None,
            }

        group_value = None
        if hasattr(current_data, "group_values") and group_id in current_data.group_values:
            try:
                group_value = float(current_data.group_values[group_id])
            except (TypeError, ValueError):
                group_value = None
        if group_value is None and hasattr(current_data, "group_states") and group_id in current_data.group_states:
            state = current_data.group_states[group_id]
            if state is not None and len(state) > 12:
                try:
                    group_value = float(state[12])
                except (TypeError, ValueError):
                    group_value = None

        peer_values = []
        if hasattr(current_data, "group_values"):
            for value in current_data.group_values.values():
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    peer_values.append(value)
        if not peer_values and hasattr(current_data, "group_states"):
            for state in current_data.group_states.values():
                if state is None or len(state) <= 12:
                    continue
                try:
                    value = float(state[12])
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    peer_values.append(value)

        mean_group_value = sum(peer_values) / len(peer_values) if peer_values else None
        ratio = None
        if group_value is not None and mean_group_value is not None and mean_group_value > 1e-12:
            ratio = group_value / mean_group_value
        return {
            "group_value": group_value,
            "mean_group_value": mean_group_value,
            "group_value_advantage": ratio,
        }

    def _get_beta_control_snapshot(
        self,
        group_id: int,
        group_states: Dict[int, Dict],
    ) -> Dict[str, Optional[float]]:
        """Build the public pacing/CPA snapshot available without current-step gamma."""
        state_info = group_states.get(group_id, {})
        state = state_info.get("state")

        timeleft = None
        bgtleft = None
        if state is not None and len(state) > 1:
            timeleft = float(state[0])
            bgtleft = float(state[1])

        state_bgtleft = bgtleft
        current_data = self.data_pool.current_data
        weighted_bgtleft = None
        if current_data is not None:
            weighted_bgtleft = current_data.budget_left_ratio.get(group_id)
        if weighted_bgtleft is not None:
            # Prefer budget-weighted pacing. The averaged state[1] can hide
            # under-spending by large-budget advertisers in the same group.
            bgtleft = float(weighted_bgtleft)

        cost = float(state_info.get("realAllCost", 0.0) or 0.0)
        value = float(state_info.get("realAllValue", 0.0) or 0.0)
        cpa_constraint = float(state_info.get("CPAConstraint", 0.0) or 0.0)

        if current_data is not None:
            cost = float(current_data.realAllCost.get(group_id, cost) or 0.0)
            value = float(current_data.realAllValue.get(group_id, value) or 0.0)
            cpa_constraint = float(current_data.cpa_constraint.get(group_id, cpa_constraint) or 0.0)

        actual_cpa = None
        safety_ratio = None
        if value > 1e-10 and cpa_constraint > 0:
            actual_cpa = cost / (value + 1e-10)
            if actual_cpa > 1e-10:
                safety_ratio = cpa_constraint / actual_cpa

        pacing_gap = None
        if timeleft is not None and bgtleft is not None:
            pacing_gap = bgtleft - timeleft
        value_snapshot = self._get_group_value_advantage_snapshot(group_id)

        return {
            "timeleft": timeleft,
            "bgtleft": bgtleft,
            "state_bgtleft": state_bgtleft,
            "budget_weighted_bgtleft": weighted_bgtleft,
            "pacing_gap": pacing_gap,
            "actual_cpa": actual_cpa,
            "cpa_constraint": cpa_constraint,
            "cpa_safety_ratio": safety_ratio,
            "group_value": value_snapshot["group_value"],
            "mean_group_value": value_snapshot["mean_group_value"],
            "group_value_advantage": value_snapshot["group_value_advantage"],
        }

    def _beta_bounds_for_control_mode(
        self,
        mode: str,
        snapshot: Dict[str, Optional[float]],
    ) -> Tuple[float, float]:
        """Return beta bounds for modes that correct BiddingAgent direction errors."""
        lower, upper = -0.5, 0.5
        gap = snapshot.get("pacing_gap")
        ratio = snapshot.get("cpa_safety_ratio")

        known_unsafe = ratio is not None and ratio < 1.0
        cpa_tight = ratio is not None and ratio < 1.05
        cpa_mild = ratio is not None and ratio < 1.20
        cpa_safe = ratio is not None and ratio >= 1.20

        if mode == "pacing-floor":
            if gap is not None and gap > 0.15 and not known_unsafe:
                lower = max(lower, 0.0)
            if gap is not None and gap > 0.25 and cpa_safe:
                lower = max(lower, 0.05)

        elif mode == "pacing-cpa-bounds":
            if known_unsafe or cpa_tight:
                upper = min(upper, 0.0)
            elif cpa_mild:
                upper = min(upper, 0.10)
            elif cpa_safe:
                upper = min(upper, 0.35)
            else:
                upper = min(upper, 0.20)

            if gap is not None and gap < -0.25:
                upper = min(upper, -0.05)
            elif gap is not None and gap < -0.15:
                upper = min(upper, 0.0)

            if gap is not None and gap > 0.15 and not known_unsafe:
                lower = max(lower, 0.0)
            if gap is not None and gap > 0.25 and cpa_safe:
                lower = max(lower, 0.05)

        elif mode == "deterministic-clamp":
            if ratio is None:
                lower, upper = -0.10, 0.15
            elif known_unsafe:
                lower, upper = -0.30, 0.0
            elif cpa_tight:
                lower, upper = -0.20, 0.0
            elif cpa_mild:
                lower, upper = -0.10, 0.10
            else:
                lower, upper = -0.10, 0.30

            if gap is not None and gap > 0.30 and not known_unsafe:
                lower = max(lower, 0.10 if cpa_safe else 0.0)
                upper = max(upper, 0.20)
            elif gap is not None and gap > 0.15 and not known_unsafe:
                lower = max(lower, 0.05 if cpa_safe else 0.0)
                upper = max(upper, 0.15)
            elif gap is not None and gap < -0.30:
                lower = min(lower, -0.30)
                upper = min(upper, -0.05)
            elif gap is not None and gap < -0.15:
                lower = min(lower, -0.20)
                upper = min(upper, 0.0)

        elif mode == "spendout-clamp":
            timeleft = snapshot.get("timeleft")
            bgtleft = snapshot.get("bgtleft")

            if ratio is None:
                lower, upper = -0.05, 0.20
            elif known_unsafe:
                lower, upper = -0.30, 0.0
            elif cpa_tight:
                lower, upper = -0.10, 0.05
            elif cpa_mild:
                lower, upper = -0.05, 0.20
            else:
                lower, upper = 0.0, 0.45

            can_spend_out = not known_unsafe and not cpa_tight
            if gap is not None and gap >= 0.35 and can_spend_out:
                lower = max(lower, 0.30 if cpa_safe else 0.10)
                upper = max(upper, 0.45 if cpa_safe else 0.20)
            elif gap is not None and gap >= 0.25 and can_spend_out:
                lower = max(lower, 0.22 if cpa_safe else 0.05)
                upper = max(upper, 0.40 if cpa_safe else 0.20)
            elif gap is not None and gap >= 0.15 and can_spend_out:
                lower = max(lower, 0.12 if cpa_safe else 0.0)
                upper = max(upper, 0.35 if cpa_safe else 0.20)
            elif gap is not None and gap >= 0.05 and cpa_safe:
                lower = max(lower, 0.05)
                upper = max(upper, 0.30)
            elif gap is not None and gap <= -0.30:
                lower = min(lower, -0.30)
                upper = min(upper, -0.05)
            elif gap is not None and gap <= -0.15:
                lower = min(lower, -0.20)
                upper = min(upper, 0.0)

            if (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.10
                and bgtleft > timeleft + 0.05
                and can_spend_out
            ):
                lower = max(lower, 0.40 if cpa_safe else 0.15)
                upper = max(upper, 0.50 if cpa_safe else 0.25)
            elif (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.25
                and bgtleft > timeleft + 0.10
                and can_spend_out
            ):
                lower = max(lower, 0.30 if cpa_safe else 0.10)
                upper = max(upper, 0.45 if cpa_safe else 0.25)

        elif mode == "memory-prior-clamp":
            return self._beta_bounds_for_control_mode("spendout-clamp", snapshot)

        elif mode == "value-memory-prior":
            lower, upper = self._beta_bounds_for_control_mode("value-protect-balanced", snapshot)
            group_value_advantage = snapshot.get("group_value_advantage")
            # Memory tells us when to spend out, but broad group beta should
            # still be welfare-aware. Low current group value means the safer
            # route is advertiser-level selective boost, not a high beta for
            # every advertiser in the group.
            if group_value_advantage is None:
                upper = min(upper, 0.30)
                lower = min(lower, 0.08)
            elif group_value_advantage < 0.85:
                upper = min(upper, 0.18)
                lower = min(lower, 0.03)
            elif group_value_advantage < 1.05:
                upper = min(upper, 0.26)
                lower = min(lower, 0.08)
            if lower > upper:
                lower = upper
            return lower, upper

        elif mode == "value-protect-spendout":
            timeleft = snapshot.get("timeleft")
            bgtleft = snapshot.get("bgtleft")

            if ratio is None:
                lower, upper = -0.05, 0.15
            elif known_unsafe:
                lower, upper = -0.30, 0.0
            elif cpa_tight:
                lower, upper = -0.10, 0.03
            elif cpa_mild:
                lower, upper = -0.05, 0.12
            else:
                lower, upper = -0.03, 0.22

            can_spend_out = not known_unsafe and not cpa_tight
            if gap is not None and can_spend_out:
                if gap >= 0.35:
                    lower = max(lower, 0.06 if cpa_safe else 0.0)
                    upper = min(max(upper, 0.26 if cpa_safe else 0.16), 0.28)
                elif gap >= 0.25:
                    lower = max(lower, 0.03 if cpa_safe else -0.02)
                    upper = min(max(upper, 0.22 if cpa_safe else 0.14), 0.24)
                elif gap >= 0.15:
                    lower = max(lower, 0.0 if cpa_safe else -0.03)
                    upper = min(max(upper, 0.18 if cpa_safe else 0.12), 0.20)
                elif gap >= 0.05 and cpa_safe:
                    upper = min(max(upper, 0.12), 0.14)
                elif gap <= -0.30:
                    lower = min(lower, -0.30)
                    upper = min(upper, -0.05)
                elif gap <= -0.15:
                    lower = min(lower, -0.20)
                    upper = min(upper, 0.0)

            # Late-period spend-out should remain advertiser-selective. Keep
            # group beta moderate so strong advertisers are not displaced by a
            # broad group-level bid increase.
            if (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.10
                and bgtleft > timeleft + 0.10
                and can_spend_out
            ):
                lower = max(lower, 0.10 if cpa_safe else 0.03)
                upper = min(max(upper, 0.28 if cpa_safe else 0.16), 0.30)
            elif (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.25
                and bgtleft > timeleft + 0.10
                and can_spend_out
            ):
                lower = max(lower, 0.05 if cpa_safe else 0.0)
                upper = min(max(upper, 0.24 if cpa_safe else 0.14), 0.26)

        elif mode == "value-protect-balanced":
            timeleft = snapshot.get("timeleft")
            bgtleft = snapshot.get("bgtleft")

            if ratio is None:
                lower, upper = -0.05, 0.18
            elif known_unsafe:
                lower, upper = -0.30, 0.0
            elif cpa_tight:
                lower, upper = -0.10, 0.05
            elif cpa_mild:
                lower, upper = -0.05, 0.14
            else:
                lower, upper = -0.03, 0.26

            can_spend_out = not known_unsafe and not cpa_tight
            if gap is not None and can_spend_out:
                if gap >= 0.35:
                    lower = max(lower, 0.08 if cpa_safe else 0.02)
                    upper = min(max(upper, 0.34 if cpa_safe else 0.20), 0.36)
                elif gap >= 0.25:
                    lower = max(lower, 0.05 if cpa_safe else 0.0)
                    upper = min(max(upper, 0.30 if cpa_safe else 0.18), 0.32)
                elif gap >= 0.15:
                    lower = max(lower, 0.02 if cpa_safe else -0.02)
                    upper = min(max(upper, 0.24 if cpa_safe else 0.14), 0.26)
                elif gap >= 0.05 and cpa_safe:
                    upper = min(max(upper, 0.16), 0.18)
                elif gap <= -0.30:
                    lower = min(lower, -0.30)
                    upper = min(upper, -0.05)
                elif gap <= -0.15:
                    lower = min(lower, -0.20)
                    upper = min(upper, 0.0)

            if (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.10
                and bgtleft > timeleft + 0.10
                and can_spend_out
            ):
                lower = max(lower, 0.12 if cpa_safe else 0.05)
                upper = min(max(upper, 0.36 if cpa_safe else 0.20), 0.38)
            elif (
                timeleft is not None
                and bgtleft is not None
                and timeleft <= 0.25
                and bgtleft > timeleft + 0.10
                and can_spend_out
            ):
                lower = max(lower, 0.07 if cpa_safe else 0.0)
                upper = min(max(upper, 0.32 if cpa_safe else 0.18), 0.34)

        else:
            raise ValueError(f"Unsupported beta_control_mode: {mode}")

        if lower > upper:
            lower = upper
        return lower, upper

    def _apply_beta_control_mode(
        self,
        beta_t: Dict[int, float],
        group_states: Dict[int, Dict],
    ) -> Dict[int, float]:
        """Correct beta direction errors without using current-step gamma."""
        mode = self.config.beta_control_mode
        if mode in {"none", "prompt-strict"}:
            return beta_t

        adjusted = dict(beta_t)
        changes = []
        for group_id, raw_beta in beta_t.items():
            snapshot = self._get_beta_control_snapshot(group_id, group_states)
            lower, upper = self._beta_bounds_for_control_mode(mode, snapshot)
            controlled_beta = max(lower, min(upper, float(raw_beta)))
            adjusted[group_id] = controlled_beta

            if abs(controlled_beta - float(raw_beta)) > 1e-9:
                ratio = snapshot.get("cpa_safety_ratio")
                ratio_text = f"{ratio:.2f}x" if ratio is not None else "NA"
                gap = snapshot.get("pacing_gap")
                gap_text = f"{gap:.4f}" if gap is not None else "NA"
                changes.append(
                    f"g{group_id}: {float(raw_beta):+.4f}->{controlled_beta:+.4f} "
                    f"(bounds [{lower:+.2f},{upper:+.2f}], gap={gap_text}, "
                    f"cpa_ratio={ratio_text}, value_adv={snapshot.get('group_value_advantage')})"
                )

        if changes:
            print(f"  🧭 Beta control ({mode}): " + "; ".join(changes), flush=True)

        return adjusted

    def _gamma_bounds_for_control_mode(
        self,
        mode: str,
        snapshot: Dict[str, Optional[float]],
    ) -> Tuple[float, float]:
        lower, upper = -0.5, 0.5
        if mode == "none":
            return lower, upper
        if mode not in {"spendout-cap", "spendout-guard"}:
            raise ValueError(f"Unsupported gamma_control_mode: {mode}")

        gap = snapshot.get("pacing_gap")
        ratio = snapshot.get("cpa_safety_ratio")
        timeleft = snapshot.get("timeleft")

        cpa_safe = ratio is not None and ratio >= 1.20
        cpa_not_tight = ratio is None or ratio >= 1.05
        if gap is None or not cpa_not_tight:
            return lower, upper

        # Positive gamma raises the platform bar. That can improve price per
        # eligible win, but when CPA is safe and pacing is behind, too high a
        # bar blocks wins and leaves budget unused.
        if mode == "spendout-cap":
            if gap >= 0.25 and cpa_safe:
                upper = min(upper, 0.05)
            elif gap >= 0.15 and cpa_safe:
                upper = min(upper, 0.10)
            elif gap >= 0.05 and cpa_safe:
                upper = min(upper, 0.15)

            if timeleft is not None and timeleft <= 0.10 and gap >= 0.05 and cpa_safe:
                upper = min(upper, 0.0)
            elif timeleft is not None and timeleft <= 0.25 and gap >= 0.10 and cpa_safe:
                upper = min(upper, 0.05)
        else:
            # Stronger guard for the spend-out search: with safe CPA, an
            # under-spending group should not face a raised eligibility bar.
            if gap >= 0.15 and cpa_safe:
                upper = min(upper, 0.0)
            elif gap >= 0.05 and cpa_safe:
                upper = min(upper, 0.05)
            elif gap >= 0.25 and cpa_not_tight:
                upper = min(upper, 0.05)

            if timeleft is not None and timeleft <= 0.25 and gap >= 0.05 and cpa_not_tight:
                upper = min(upper, 0.0)

        return lower, upper

    def _apply_gamma_control_mode(
        self,
        gamma_t: Dict[int, float],
        group_states: Dict[int, Dict],
    ) -> Dict[int, float]:
        mode = self.config.gamma_control_mode
        if mode == "none":
            return gamma_t

        adjusted = dict(gamma_t)
        changes = []
        for group_id, raw_gamma in gamma_t.items():
            snapshot = self._get_beta_control_snapshot(group_id, group_states)
            lower, upper = self._gamma_bounds_for_control_mode(mode, snapshot)
            controlled_gamma = max(lower, min(upper, float(raw_gamma)))
            adjusted[group_id] = controlled_gamma

            if abs(controlled_gamma - float(raw_gamma)) > 1e-9:
                ratio = snapshot.get("cpa_safety_ratio")
                ratio_text = f"{ratio:.2f}x" if ratio is not None else "NA"
                gap = snapshot.get("pacing_gap")
                gap_text = f"{gap:.4f}" if gap is not None else "NA"
                changes.append(
                    f"g{group_id}: {float(raw_gamma):+.4f}->{controlled_gamma:+.4f} "
                    f"(bounds [{lower:+.2f},{upper:+.2f}], gap={gap_text}, cpa_ratio={ratio_text})"
                )

        if changes:
            print(f"  🧭 Gamma control ({mode}): " + "; ".join(changes), flush=True)

        return adjusted

    async def train(self, start_period: int = 0, resume_from_checkpoint: bool = False):
        """主训练循环
        
        Args:
            start_period: 开始训练的period索引(默认0)
            resume_from_checkpoint: 是否从检查点恢复
        """
        print("\n" + "="*60, flush=True)
        print("Starting Multi-Agent Bidding System Training", flush=True)
        print("="*60, flush=True)
        
        # 如果需要恢复，加载检查点
        if resume_from_checkpoint and start_period > 0:
            checkpoint_period = start_period - 1  # 从前一个period的检查点恢复
            print(f"\n🔄 Resuming from checkpoint: period-{checkpoint_period}", flush=True)
            
            checkpoint_data = self.checkpoint_manager.load_checkpoint(checkpoint_period)
            if checkpoint_data:
                # 恢复智能体状态
                self.checkpoint_manager.restore_agent_state(
                    checkpoint_data,
                    self.balance_agent,
                    self.bar_agents,
                    self.bidding_agents
                )
                
                # 恢复累积指标
                self.total_social_welfare = checkpoint_data.get('total_social_welfare', 0.0)
                self.total_platform_revenue = checkpoint_data.get('total_platform_revenue', 0.0)
                self.training_history = checkpoint_data.get('training_history', [])
                
                print(f"✓ Restored checkpoint from period-{checkpoint_period}", flush=True)
                print(f"  Cumulative P: {self.total_social_welfare:.2f}", flush=True)
                print(f"  Cumulative R: {self.total_platform_revenue:.2f}", flush=True)
            else:
                print(f"⚠️  No checkpoint found for period-{checkpoint_period}, starting from scratch", flush=True)
                start_period = 0
        
        for period_idx in range(start_period, self.config.n_delivery_periods):
            print(f"\n{'='*60}", flush=True)
            print(f"Delivery Period {period_idx}", flush=True)
            print(f"{'='*60}", flush=True)
            
            await self.train_delivery_period(period_idx)
            
            # 保存检查点
            print(f"\n💾 Saving checkpoint for period-{period_idx}...", flush=True)
            self.checkpoint_manager.save_checkpoint(
                period_idx=period_idx,
                balance_agent=self.balance_agent,
                bar_agents=self.bar_agents,
                bidding_agents=self.bidding_agents,
                total_social_welfare=self.total_social_welfare,
                total_platform_revenue=self.total_platform_revenue,
                training_history=self.training_history
            )
            print(f"✓ Checkpoint saved", flush=True)
        
        # 训练结束
        self._print_final_summary()
        
        # 返回训练结果
        return {
            'cumulative_P': self.total_social_welfare,
            'cumulative_R': self.total_platform_revenue,
            'history': self.training_history
        }
    
    async def train_delivery_period(self, period_idx: int):
        """训练一个deliveryPeriod"""
        # 重置trajectory转换器
        self.trajectory_converter.reset_for_period(period_idx)

        # 🔧 Fix: 重置累积统计追踪器（每个period独立）
        self.cumulative_stats = {}
        
        # 检查文件存在 - 默认 Parquet 优先，CSV 作为旧数据 fallback
        parquet_file = Path(self.config.traffic_dir) / f"period-{period_idx}.parquet"
        csv_file = Path(self.config.traffic_dir) / f"period-{period_idx}.csv"
        candidates = (parquet_file, csv_file) if self.config.use_parquet else (csv_file, parquet_file)
        traffic_file = next((path for path in candidates if path.exists()), None)

        if traffic_file is None:
            raise FileNotFoundError(f"Traffic file not found: {parquet_file} or {csv_file}")
        
        # 一次性加载整个period的数据
        print(f"Loading period {period_idx} traffic data...", flush=True)
        print(f"  File: {traffic_file}", flush=True)
        
        # 检查文件大小
        file_size = traffic_file.stat().st_size / (1024 * 1024)  # MB
        print(f"  Size: {file_size:.1f} MB", flush=True)
        if file_size > 100:
            print(f"  ⚠️  Large file detected! This may take a few minutes to load...", flush=True)
        
        import time
        start_time = time.time()
        budget_ratio = float(self.config.budget_ratio)
        if budget_ratio <= 0:
            raise ValueError(f"budget_ratio must be > 0, got {budget_ratio}")
        budget_scale = budget_ratio / 100.0
        print(f"  Budget ratio: {budget_ratio:g}% (scale={budget_scale:g})", flush=True)
        
        # 优化: 只加载必需列，减少内存和I/O
        required_cols = [
            'deliveryPeriodIndex', 'timeStepIndex', 'advertiserNumber',
            'advertiserCategoryIndex', 'budget', 'CPAConstraint', 'remainingBudget',
            'pvIndex', 'pValue', 'pValueSigma', 'isEnd'
        ]

        def prepare_traffic_frame(df: pd.DataFrame) -> pd.DataFrame:
            # 优化: 转换为更高效的数据类型，减少内存；float列保持float64精度
            df['deliveryPeriodIndex'] = df['deliveryPeriodIndex'].astype('int16')
            df['timeStepIndex'] = df['timeStepIndex'].astype('int8')
            df['advertiserNumber'] = df['advertiserNumber'].astype('int8')
            df['pvIndex'] = df['pvIndex'].astype('int32')
            if budget_scale != 1.0:
                df['budget'] = df['budget'].astype('float64') * budget_scale
                df['remainingBudget'] = df['remainingBudget'].astype('float64') * budget_scale
            return df

        def log_dataframe_memory(df: pd.DataFrame, label: str):
            if not self.config.log_dataframe_memory:
                return
            usage = df.memory_usage(index=True, deep=True).sort_values(ascending=False)
            total_mib = usage.sum() / (1024 ** 2)
            print(f"  [MEM] {label}: {total_mib:.1f} MiB, rows={len(df):,}", flush=True)
            top_cols = ", ".join(
                f"{name}={value / (1024 ** 2):.1f}MiB"
                for name, value in usage.head(8).items()
            )
            print(f"  [MEM] {label} top columns: {top_cols}", flush=True)

        stream_by_timestep = (
            traffic_file.suffix == ".parquet"
            and self.config.stream_traffic_by_timestep
            and not self.config.save_complete_traffic
        )

        traffic_df = None

        if stream_by_timestep:
            print("  ✓ Streaming Parquet by timestep (no full-period DataFrame resident)", flush=True)
            print("  Complete traffic save is disabled; only compact trajectory output will be written.", flush=True)
        else:
            # 🚀 使用Parquet格式加载（比CSV快5-10倍）
            if traffic_file.suffix == ".parquet":
                traffic_df = pd.read_parquet(
                    traffic_file,
                    columns=required_cols  # 只加载必需列
                )
            elif self.config.use_low_memory:
                traffic_df = pd.read_csv(
                    traffic_file,
                    usecols=required_cols,  # 只加载必需列
                    low_memory=True,
                    engine='c'  # 使用C引擎，速度更快
                )
            else:
                traffic_df = pd.read_csv(
                    traffic_file,
                    usecols=required_cols  # 只加载必需列
                )

            traffic_df = prepare_traffic_frame(traffic_df)
            load_time = time.time() - start_time

            print(f"  ✓ Loaded {len(traffic_df):,} records in {load_time:.1f} seconds", flush=True)
            print(f"  Unique PVs: {traffic_df['pvIndex'].nunique():,}", flush=True)
            print(f"  Advertisers: {traffic_df['advertiserNumber'].nunique()}", flush=True)
            print(f"  Timesteps: {traffic_df['timeStepIndex'].nunique()}", flush=True)
            log_dataframe_memory(traffic_df, f"period {period_idx} full traffic")
        
        # 训练每个timestep。stop_after_timesteps 只用于短测省 API 额度；
        # n_timesteps 仍保持完整 period 长度，使 timeleft/phase 与正式实验一致。
        run_timesteps = self.config.n_timesteps
        if self.config.stop_after_timesteps is not None:
            run_timesteps = max(0, min(self.config.n_timesteps, int(self.config.stop_after_timesteps)))
            print(
                f"  ⚠️  Short-run mode: executing first {run_timesteps}/{self.config.n_timesteps} timesteps",
                flush=True,
            )

        for timestep_idx in range(run_timesteps):
            print(f"\n--- Timestep {timestep_idx}/{self.config.n_timesteps-1} ---", flush=True)

            if stream_by_timestep:
                timestep_traffic = pd.read_parquet(
                    traffic_file,
                    columns=required_cols,
                    filters=[('timeStepIndex', '==', timestep_idx)]
                )
                timestep_traffic = prepare_traffic_frame(timestep_traffic)
            else:
                timestep_traffic = traffic_df[traffic_df['timeStepIndex'] == timestep_idx].copy()

            if len(timestep_traffic) == 0:
                print(f"  ⚠️  No data for timestep {timestep_idx}, skipping...", flush=True)
                continue

            print(f"  Processing {len(timestep_traffic):,} records", flush=True)
            log_dataframe_memory(timestep_traffic, f"period {period_idx} timestep {timestep_idx} input")
            
            # ✨ 关键优化：动态更新剩余预算（基于累积花费）
            # 这比在40M行DataFrame上更新快得多！
            for adv_num in timestep_traffic['advertiserNumber'].unique():
                if adv_num in self.cumulative_stats:
                    cumulative_cost = self.cumulative_stats[adv_num]['cost']
                    # 从初始预算中扣除累积花费
                    adv_mask = timestep_traffic['advertiserNumber'] == adv_num
                    initial_budget = timestep_traffic.loc[adv_mask, 'budget'].iloc[0]
                    new_remaining = max(0, initial_budget - cumulative_cost)
                    timestep_traffic.loc[adv_mask, 'remainingBudget'] = new_remaining
                    # 调试：first timestep不更新就跳过这个
                    if timestep_idx == 0 and adv_num in [0, 1]:
                        print(f"  [DEBUG] T{timestep_idx} Adv{adv_num}: budget={initial_budget:.2f}, cumulative_cost={cumulative_cost:.2f}, remaining={new_remaining:.2f}", flush=True)
            
            # 🚀 优化: 只传递当前 timestep 的小数据集 (~1M 行) 而非完整 DataFrame (40M 行)
            # 这避免了在大 DataFrame 上执行慢速的 .loc 操作
            updated_timestep_traffic = await self.train_single_timestep(
                timestep_traffic,  # 只传入当前 timestep 的数据
                period_idx,
                timestep_idx
            )
            
            if self.config.save_complete_traffic:
                # 将更新后的数据写回完整 DataFrame (mask 操作在整个 DataFrame 上很快)
                mask = (traffic_df['deliveryPeriodIndex'] == period_idx) & (traffic_df['timeStepIndex'] == timestep_idx)
                # 只更新被修改的列（bid, cost, isExposed 等）
                update_cols = ['bid', 'xi', 'bid_base', 'lambda_base', 'lambda_lk', 
                              'adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost', 'remainingBudget']
                for col in update_cols:
                    if col in updated_timestep_traffic.columns:
                        traffic_df.loc[mask, col] = updated_timestep_traffic[col].values
            
            # ✨ 预算已在循环开始时动态更新，无需在这里操作完整DataFrame！
            if stream_by_timestep:
                del timestep_traffic, updated_timestep_traffic
                gc.collect()

            await self._settle_background_evolution_tasks(force=False)
            if (
                self.config.flush_memory_every_n_timesteps
                and self.config.flush_memory_every_n_timesteps > 0
                and (timestep_idx + 1) % self.config.flush_memory_every_n_timesteps == 0
            ):
                await self._flush_reasoning_banks(f"period {period_idx} timestep {timestep_idx}")
        
        # Period结束，等待所有后台经验提取任务完成
        if self.background_evolution_tasks:
            print(f"\n  Waiting for {len(self.background_evolution_tasks)} background evolution tasks...", flush=True)
            await self._settle_background_evolution_tasks(force=True)
            print(f"✓ All background evolution tasks completed", flush=True)
        await self._flush_reasoning_banks(f"period {period_idx} final")
        
        # Period结束，完成trajectory并保存
        self._finalize_period_trajectory(traffic_df, period_idx)
        
        if self.config.save_complete_traffic:
            print(f"\n  Saving complete traffic data...", flush=True)
            self._write_output_frame(
                traffic_df,
                Path(self.config.trajectory_dir) / f"period-{period_idx}-complete",
                write_parquet=self.config.output_complete_parquet,
                write_csv=self.config.output_complete_csv,
                label="complete traffic",
            )
        else:
            print("\n  Skipping complete traffic save (save_complete_traffic=False)", flush=True)

    def _prepare_parquet_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert object columns to strings so parquet matches CSV-compatible semantics."""
        parquet_df = df.copy()
        if "state" in parquet_df.columns and parquet_df["state"].dtype == "object":
            parquet_df["state"] = parquet_df["state"].map(lambda value: "" if value is None else str(value))
        return parquet_df

    def _write_output_frame(
        self,
        df: pd.DataFrame,
        path_without_suffix: Path,
        write_parquet: bool,
        write_csv: bool,
        label: str,
    ):
        path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
        written_files = []

        if write_parquet:
            parquet_file = path_without_suffix.with_suffix(".parquet")
            self._prepare_parquet_frame(df).to_parquet(
                parquet_file,
                compression=self.config.parquet_compression,
                index=False,
            )
            written_files.append(str(parquet_file))

        if write_csv:
            csv_file = path_without_suffix.with_suffix(".csv")
            df.to_csv(csv_file, index=False)
            written_files.append(str(csv_file))

        if not written_files:
            raise RuntimeError(f"No output format enabled for {label}.")

        print(f"✓ Saved {label} to {', '.join(written_files)}", flush=True)
    
    def _finalize_period_trajectory(
        self,
        traffic_df: pd.DataFrame,
        period_idx: int
    ):
        """
        完成period的trajectory：保存所有广告主的完整trajectory数据
        """
        print(f"\n  Finalizing trajectories for period {period_idx}...", flush=True)
        
        # 从已保存的all_trajectories中获取本period的数据
        # trajectory_converter已经在每个timestep中更新了trajectory
        # 这里只需要收集并保存
        if self.all_trajectories:
            # 合并所有timestep的trajectory
            period_trajectories = []
            for traj_df in self.all_trajectories:
                period_traj = traj_df[traj_df['deliveryPeriodIndex'] == period_idx]
                if len(period_traj) > 0:
                    period_trajectories.append(period_traj)
            
            if period_trajectories:
                trajectory_df = pd.concat(period_trajectories, ignore_index=True)
                
                self._write_output_frame(
                    trajectory_df,
                    Path(self.config.trajectory_dir) / f"period-{period_idx}-trajectory",
                    write_parquet=self.config.output_trajectory_parquet,
                    write_csv=self.config.output_trajectory_csv,
                    label=f"{len(trajectory_df)} trajectory records",
                )
            else:
                print(f"⚠️  No trajectory records found for period {period_idx}", flush=True)
        else:
            print(f"⚠️  No trajectories to finalize for period {period_idx}", flush=True)
    
    def _compute_recent_stats(
        self,
        traffic_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int
    ) -> Dict[int, Dict]:
        """
        计算最近时间步的统计信息（Win Rate, CPM等）
        
        ⚠️  注意：这个函数当前返回空统计（全0），因为：
        1. 优化方案中没有完整的历史DataFrame
        2. 这些统计信息（last_win_rate等）在后续流程中未被使用
        3. Agents通过SharedDataPool获取历史数据，不依赖这些统计
        
        保留此函数以兼容可能的未来扩展，如果需要真实统计可以从data_pool.history获取
        """
        stats = {}
        
        # 返回空统计（全0），因为后续流程不使用这些字段
        # 如果未来需要，可以从self.data_pool.history获取历史数据计算
        for group_id in range(self.config.n_groups):
            stats[group_id] = {
                'last_win_rate': 0.0,
                'last_avg_cost': 0.0,
                'last_avg_bid': 0.0
            }
            
        return stats

    async def train_single_timestep(
        self,
        timestep_traffic: pd.DataFrame,  # 🚀 只接收当前 timestep 的数据 (~1M 行)
        period_idx: int,
        timestep_idx: int
    ) -> pd.DataFrame:
        """
        训练单个timestep（优化版：只操作当前 timestep 的小数据集）
        
        完整流程：
        1. 转换state
        2. GAVE预测λ_base
        3. 智能体决策（α_t, β_t, γ_t）
        4. 个性化出价
        5. 拍卖
        6. 计算reward
        7. 更新数据
        
        Args:
            timestep_traffic: 仅当前 timestep 的数据（约 1M 行）
            period_idx: 周期索引
            timestep_idx: 时间步索引
            
        Returns:
            更新后的 timestep_traffic DataFrame
        """
        # 初始化SharedDataPool新timestep
        self.data_pool.new_timestep(timestep=timestep_idx, episode=period_idx)
        
        # 步骤1: 转换为初始trajectory（只有state）
        trajectory_df = self.trajectory_converter.convert_traffic_to_state(
            timestep_traffic,  # 只传入当前 timestep 的数据
            period_idx,
            timestep_idx
        )
        
        # 步骤2: 计算每组的均值广告主状态，GAVE预测λ_base
        # print("  [DEBUG] Computing group average states...")
        group_states = self._compute_group_average_states(trajectory_df)
        
        # 计算最近的市场统计信息（向maab学习）
        recent_stats = self._compute_recent_stats(timestep_traffic, period_idx, timestep_idx)
        # 将统计信息合并到group_states
        for gid in group_states:
            group_states[gid].update(recent_stats.get(gid, {}))
            
        # 更新group_states到data_pool (转换为np.ndarray格式)
        for group_id in range(self.config.n_groups):
            if group_id in group_states:
                # 从Dict中提取state tuple并转换为np.ndarray
                state_tuple = group_states[group_id]['state']
                mean_state = np.array(state_tuple, dtype=np.float32)
                
                # 获取该组所有广告主的states (从trajectory_df) - 向量化版本
                group_advertisers = self.advertiser_groups[f'group_{group_id}']
                group_traj = trajectory_df[trajectory_df['advertiserNumber'].isin(group_advertisers)]
                
                # 向量化构建 advertiser_states 字典
                advertiser_states = {
                    int(adv_id): np.array(state, dtype=np.float32)
                    for adv_id, state in zip(group_traj['advertiserNumber'], group_traj['state'])
                }
                
                self.data_pool.update_group_states(group_id, mean_state, advertiser_states)
                
                # 更新group_values (使用pValue_agg作为value) - 向量化版本
                mean_value = group_states[group_id]['pValue_agg']
                advertiser_values = {
                    int(adv_id): float(state[12])
                    for adv_id, state in zip(group_traj['advertiserNumber'], group_traj['state'])
                }
                self.data_pool.update_group_values(group_id, mean_value, advertiser_values)
                
                # 更新累积指标（realAllCost, realAllConversion, realAllValue）和约束条件
                self.data_pool.update_cumulative_metrics(
                    group_id,
                    realAllCost=group_states[group_id]['realAllCost'],
                    realAllConversion=group_states[group_id]['realAllConversion'],
                    budget=group_states[group_id]['budget'],
                    cpa_constraint=group_states[group_id]['CPAConstraint'],
                    realAllValue=group_states[group_id].get('realAllValue', 0.0)
                )
        
        # print("  [DEBUG] Predicting lambda_base with GAVE...")
        lambda_base = await self._gave_predict_lambda_base(group_states)
        
        print(f"  Lambda_base: {lambda_base}", flush=True)
        
        # 更新lambda_base到data_pool
        for group_id in range(self.config.n_groups):
            self.data_pool.update_lambda_base(group_id, lambda_base[group_id])
        
        # 步骤3: 智能体决策（并行执行）
        alpha_t, beta_t, gamma_t = await self._agents_decide(
            group_states,
            lambda_base,
            timestep_idx
        )
        
        # 优化：简化输出，不打印详细参数
        # print(f"  Alpha_t (temp): {alpha_t:.4f}", flush=True)
        # print(f"  Beta_t (bid): {beta_t}", flush=True)
        # print(f"  Gamma_t (bar): {gamma_t}", flush=True)
        
        # 步骤4: 计算温度参数和调整后的λ
        if self.config.tau_mode == "dynamic":
            tau_t = self.config.tau_base * (1 + alpha_t)
        elif self.config.tau_mode == "fixed":
            tau_t = float(self.config.fixed_tau)
        else:
            raise ValueError(f"Unsupported tau_mode: {self.config.tau_mode}")

        lambda_t = {group_id: lambda_base[group_id] * (1 + beta_t[group_id]) 
                    for group_id in range(self.config.n_groups)}
        lambda_bar_t = {group_id: lambda_base[group_id] * (1 + gamma_t[group_id])
                       for group_id in range(self.config.n_groups)}
        
        # 更新调整因子到data_pool (tau_t和lambda_t会自动计算)
        self.data_pool.update_adjustment_factors(
            alpha_t=alpha_t,
            beta_t=beta_t,
            gamma_t=gamma_t
        )
        if self.config.tau_mode == "fixed" and self.data_pool.current_data is not None:
            self.data_pool.current_data.tau_t = tau_t
        
        # 步骤5: 个性化出价（计算每个广告主的lambda和bid）
        advertiser_lambdas, bid_update = self._compute_personalized_bids(
            timestep_traffic,  # 传入当前 timestep 数据
            trajectory_df,
            period_idx,
            timestep_idx,
            lambda_t,
            lambda_base  # 传递 GAVE 基准参数
        )
        
        # 填充action到trajectory（lambda参数）- 向量化
        trajectory_df['action'] = trajectory_df['advertiserNumber'].map(advertiser_lambdas).fillna(0.0)
        
        # 更新traffic：优先使用列式DataFrame结果，避免行级dict中间对象占用大量内存。
        if isinstance(bid_update, pd.DataFrame):
            timestep_traffic = bid_update
        else:
            timestep_traffic = self.trajectory_converter.update_traffic_with_bids(
                timestep_traffic,
                period_idx,
                timestep_idx,
                bid_update
            )
        
        # 步骤6: 执行GSP拍卖
        auction_update = self._run_gsp_auction(
            timestep_traffic,
            period_idx,
            timestep_idx
        )
        
        # 更新traffic：优先使用列式DataFrame结果，避免将每行拍卖结果转成Python dict。
        if isinstance(auction_update, pd.DataFrame):
            timestep_traffic = auction_update
        else:
            timestep_traffic = self.trajectory_converter.update_traffic_with_auction_results(
                timestep_traffic,
                period_idx,
                timestep_idx,
                auction_update
            )
        
        # 🔧 修复1: 动态更新remainingBudget（预算追踪）
        # 注意：由于优化方案只传入当前timestep数据，预算追踪已移至SharedDataPool
        # 这里的代码暂时禁用，预算在data_pool中正确追踪
        
        # 计算每个广告主在本timestep的实际花费（仅用于日志）
        current_traffic = timestep_traffic  # 现在 timestep_traffic 已经只包含当前 timestep
        advertiser_costs = current_traffic[current_traffic['isExposed'] == 1].groupby('advertiserNumber')['cost'].sum().to_dict()
        
        if timestep_idx % 10 == 0 and advertiser_costs:  # 每10步输出一次
            print(f"  ✓ Budget Tracking: {len(advertiser_costs)} advertisers spent (avg cost: {sum(advertiser_costs.values())/len(advertiser_costs):.2f})", flush=True)
        
        # 更新拍卖结果到data_pool
        current_traffic = timestep_traffic  # 使用当前timestep的数据
        
        # 提取winners (获胜的广告主ID列表)
        winners = current_traffic[current_traffic['isExposed'] == 1]['advertiserNumber'].unique().tolist()
        
        # 提取payments (每个广告主的总支付)
        payments = current_traffic[current_traffic['isExposed'] == 1].groupby('advertiserNumber')['cost'].sum().to_dict()
        
        # 计算每组的总支付
        group_total_payments = {}
        for group_id in range(self.config.n_groups):
            group_advertisers = self.advertiser_groups[f'group_{group_id}']
            group_payment = current_traffic[
                (current_traffic['advertiserNumber'].isin(group_advertisers)) & 
                (current_traffic['isExposed'] == 1)
            ]['cost'].sum()
            group_total_payments[group_id] = group_payment
        
        self.data_pool.update_auction_results(winners, payments, group_total_payments)
        
        # 步骤7: 计算reward并填充到trajectory
        trajectory_df = self.trajectory_converter.fill_rewards_from_traffic(
            trajectory_df,
            timestep_traffic,  # 使用当前timestep数据
            period_idx,
            timestep_idx
        )
        
        # 🔧 Fix: 更新累积统计（realAllCost和realAllConversion）
        # 从拍卖结果计算本timestep的成本和转换
        current_traffic = timestep_traffic  # 使用当前timestep数据
        
        # 先更新在current_traffic中出现的广告主
        for adv_num in current_traffic['advertiserNumber'].unique():
            adv_traffic = current_traffic[current_traffic['advertiserNumber'] == adv_num]
            
            # 计算本timestep的成本和转换（只统计获得曝光的PV）
            timestep_cost = (adv_traffic['isExposed'] * adv_traffic['cost']).sum()
            timestep_conversion = (adv_traffic['isExposed'] * adv_traffic['conversionAction']).sum()
            timestep_value = (adv_traffic['isExposed'] * adv_traffic['pValue']).sum()
            
            # 初始化或累加
            if adv_num not in self.cumulative_stats:
                self.cumulative_stats[adv_num] = {'cost': 0.0, 'conversion': 0.0, 'value': 0.0}
            
            self.cumulative_stats[adv_num]['cost'] += timestep_cost
            self.cumulative_stats[adv_num]['conversion'] += timestep_conversion
            self.cumulative_stats[adv_num]['value'] += timestep_value
        
        # 填充trajectory中所有广告主的累积值（包括本timestep没有PV的广告主）
        for adv_num in trajectory_df['advertiserNumber'].unique():
            # 如果该广告主还没有记录，初始化为0
            if adv_num not in self.cumulative_stats:
                self.cumulative_stats[adv_num] = {'cost': 0.0, 'conversion': 0.0, 'value': 0.0}
            
            # 填充到trajectory（当前timestep的累积值）
            mask = (trajectory_df['advertiserNumber'] == adv_num) & \
                   (trajectory_df['timeStepIndex'] == timestep_idx)
            trajectory_df.loc[mask, 'realAllCost'] = self.cumulative_stats[adv_num]['cost']
            trajectory_df.loc[mask, 'realAllConversion'] = self.cumulative_stats[adv_num]['conversion']
            trajectory_df.loc[mask, 'realAllValue'] = self.cumulative_stats[adv_num]['value']
        
        # 步骤8: 计算社会福利和平台收入
        P, R, group_rewards = self._compute_welfare_and_revenue(
            trajectory_df,
            timestep_traffic,  # 使用当前timestep数据
            period_idx,
            timestep_idx
        )
        
        self.total_social_welfare += P
        self.total_platform_revenue += R

        # TRCA权重计算（与 MAAB 的动作语义对齐）：
        # 先将无量纲的beta_t映射为组级基础均值出价 b_i^t = beta_t * v_i^t，
        # 再作为TRCA动作输入做 credit assignment。
        tau_safe = max(float(tau_t), 1e-6)

        trca_action_inputs = {
            group_id: float(beta_t.get(group_id, 0.0)) * float(group_states.get(group_id, {}).get('pValue_agg', 0.0))
            for group_id in range(self.config.n_groups)
        }

        # MAAB对齐：先汇总全局 r_tot，再按动作softmax权重进行分配。
        # 消融实验可以切换为uniform或group-local，分别用于验证TRCA本身的贡献。
        global_r_tot = float(sum(group_rewards[g]['r_tot'] for g in range(self.config.n_groups)))

        if self.config.credit_mode == "trca":
            bid_logits = np.array(
                [trca_action_inputs[group_id] / tau_safe for group_id in range(self.config.n_groups)],
                dtype=np.float64
            )
            bid_logits = bid_logits - np.max(bid_logits)
            bid_exp = np.exp(bid_logits)
            bid_exp_sum = float(np.sum(bid_exp)) + 1e-12
            trca_weights = {
                group_id: float(bid_exp[group_id] / bid_exp_sum)
                for group_id in range(self.config.n_groups)
            }
        elif self.config.credit_mode == "uniform":
            trca_weights = {
                group_id: 1.0 / max(self.config.n_groups, 1)
                for group_id in range(self.config.n_groups)
            }
        elif self.config.credit_mode == "group-local":
            trca_weights = {
                group_id: 0.0
                for group_id in range(self.config.n_groups)
            }
        else:
            raise ValueError(f"Unsupported credit_mode: {self.config.credit_mode}")
        
        # 更新奖励到data_pool
        bar_rewards = {}
        bidding_rewards = {}
        reward_continuous = {}
        for group_id in range(self.config.n_groups):
            # 获取该组的社会福利和平台收入
            social_welfare = group_rewards[group_id]['social_welfare']
            
            platform_revenue = group_rewards[group_id]['platform_revenue']
            raw_r_tot = group_rewards[group_id]['r_tot']

            # MAAB对齐：r_trca_i = softmax(a_i/tau) * sum_j(r_tot_j)
            if self.config.credit_mode == "group-local":
                r_trca = raw_r_tot
            else:
                r_trca = global_r_tot * trca_weights[group_id]

            # 记录中间量，便于后续分析和自进化阶段复用
            group_rewards[group_id]['r_tot_normalized'] = global_r_tot
            group_rewards[group_id]['r_trca'] = r_trca
            group_rewards[group_id]['trca_weight'] = trca_weights[group_id]
            group_rewards[group_id]['trca_action_input'] = trca_action_inputs[group_id]
            group_rewards[group_id]['r_tot_raw_group'] = raw_r_tot
            
            # z = 1 if beta_t > gamma_t else 0（栏门机制）
            if self.config.bar_gate_mode == "dynamic":
                z = 1 if beta_t[group_id] > gamma_t[group_id] else 0
            elif self.config.bar_gate_mode in {"always-on", "off"}:
                z = 1
            else:
                raise ValueError(f"Unsupported bar_gate_mode: {self.config.bar_gate_mode}")
            
            # BarAgent的训练奖励：z * 平台收入（论文4.3节）
            bar_rewards[group_id] = z * platform_revenue
            
            # BiddingAgent的训练奖励：z * r_TRCA（论文4.1节）
            # raw_r_tot来自含CPA惩罚的social_welfare，确保约束一致反映在训练奖励中
            bidding_rewards[group_id] = z * r_trca
            
            # reward_continuous存储社会福利（用于判断成功）
            reward_continuous[group_id] = social_welfare
        
        self.data_pool.update_rewards(bar_rewards, bidding_rewards, reward_continuous)
        
        print(f"  Social Welfare (P): {P:.2f}", flush=True)
        print(f"  Platform Revenue (R): {R:.2f}", flush=True)
        print(f"  Cumulative P: {self.total_social_welfare:.2f}", flush=True)
        print(f"  Cumulative R: {self.total_platform_revenue:.2f}", flush=True)
        
        # 保存历史
        self.training_history.append({
            'period': period_idx,
            'timestep': timestep_idx,
            'P': P,
            'R': R,
            'cumulative_P': self.total_social_welfare,
            'cumulative_R': self.total_platform_revenue,
            'alpha_t': alpha_t,
            'beta_t': beta_t,
            'gamma_t': gamma_t,
            'tau_t': tau_t
        })
        
        # 保存当前trajectory
        self.all_trajectories.append(trajectory_df)
        
        # 步骤9: 智能体自进化（如果启用）
        if self.config.enable_self_evolution and self._memory_writes_enabled():
            # 🎯 根据 batch_evolution_interval 选择单步或批量模式
            if self.config.batch_evolution_interval == 1:
                # ========== 单步模式 ==========
                # 每个timestep立即蒸馏，不等待累积
                evolution_task = asyncio.create_task(
                    self._agents_evolve(
                        group_states=group_states,
                        group_rewards=group_rewards,
                        beta_t=beta_t,
                        gamma_t=gamma_t,
                        tau_t=tau_t,
                        timestep_idx=timestep_idx,
                        total_P=P,
                        total_R=R,
                        bar_rewards=bar_rewards.copy(),
                        bidding_rewards=bidding_rewards.copy(),
                    )
                )
                self.background_evolution_tasks.append(evolution_task)
                print(f"  ⚡ Single-step evolution task created: timestep {timestep_idx}", flush=True)
            else:
                # ========== 批量模式 ==========
                # 累积多个timestep后一起蒸馏
                self.pending_evolution_data.append({
                    'timestep': timestep_idx,
                    'group_rewards': group_rewards.copy(),
                    'bar_rewards': bar_rewards.copy(),
                    'bidding_rewards': bidding_rewards.copy(),
                    'total_P': P,
                    'total_R': R
                })
                
                # 判断是否应该触发批量蒸馏
                should_evolve = (len(self.pending_evolution_data) >= self.config.batch_evolution_interval) or \
                               (timestep_idx == self.config.n_timesteps - 1)
                
                if should_evolve and len(self.pending_evolution_data) > 0:
                    # 创建批量evolution任务
                    evolution_task = asyncio.create_task(
                        self._agents_evolve_batch(self.pending_evolution_data)
                    )
                    self.background_evolution_tasks.append(evolution_task)
                    
                    num_steps = len(self.pending_evolution_data)
                    timesteps = [d['timestep'] for d in self.pending_evolution_data]
                    print(f"  ⚡ Batch evolution task created: {num_steps} steps (timesteps {timesteps[0]}-{timesteps[-1]})", flush=True)
                    
                    # 清空pending data
                    self.pending_evolution_data = []
                else:
                    print(f"  📦 Evolution data collected ({len(self.pending_evolution_data)}/{self.config.batch_evolution_interval} steps)", flush=True)
        
        # 返回更新后的 timestep 数据（小数据集）
        # 提交SharedDataPool的timestep数据
        self.data_pool.commit_timestep()
        
        return timestep_traffic  # 返回更新后的当前 timestep 数据
    
    def _compute_group_average_states(
        self,
        trajectory_df: pd.DataFrame
    ) -> Dict[int, Dict]:
        """
        计算每组的均值广告主状态
        
        Returns:
            {group_id: {
                'budget': 平均预算,
                'CPAConstraint': 平均CPA,
                'realAllCost': 平均累积成本,
                'realAllConversion': 平均累积转化,
                'realAllValue': 平均累积价值,
                'state': 平均state,
                'pValue_agg': 平均pValue (state[12])
            }}
        """
        group_states = {}
        
        for group_id, advertisers in enumerate([
            self.advertiser_groups[f'group_{i}'] 
            for i in range(self.config.n_groups)
        ]):
            group_data = trajectory_df[
                trajectory_df['advertiserNumber'].isin(advertisers)
            ]
            
            if len(group_data) == 0:
                continue
            
            # 计算均值
            avg_budget = group_data['budget'].mean()
            avg_cpa = group_data['CPAConstraint'].mean()
            
            # 🔧 Fix: 从cumulative_stats读取实时累积值，而不是从trajectory读取
            # （因为trajectory每个timestep都是新创建的，realAllCost/realAllConversion初始为NaN）
            total_cost = 0.0
            total_conversion = 0.0
            total_value = 0.0
            count = 0
            for adv_num in advertisers:
                if adv_num in self.cumulative_stats:
                    total_cost += self.cumulative_stats[adv_num]['cost']
                    total_conversion += self.cumulative_stats[adv_num]['conversion']
                    total_value += self.cumulative_stats[adv_num]['value']
                    count += 1
            
            avg_cost = total_cost / count if count > 0 else 0.0
            avg_conversion = total_conversion / count if count > 0 else 0.0
            avg_value = total_value / count if count > 0 else 0.0
            
            # 平均state（16维tuple的每个维度取平均）
            states = group_data['state'].tolist()
            avg_state = tuple(np.mean([s[i] for s in states]) for i in range(16))
            
            group_states[group_id] = {
                'budget': avg_budget,
                'CPAConstraint': avg_cpa,
                'realAllCost': avg_cost,
                'realAllConversion': avg_conversion,
                'realAllValue': avg_value,
                'state': avg_state,
                'pValue_agg': avg_state[12],  # state中的pValue_agg
                'num_advertisers': len(advertisers)
            }
        
        return group_states
    
    async def _gave_predict_lambda_base(
        self,
        group_states: Dict[int, Dict]
    ) -> Dict[int, float]:
        """
        GAVE预测每组的出价参数基准λ_base - 批量预测优化版本
        
        将所有groups的预测合并为单次批量调用，减少GPU调用开销
        
        Returns:
            {group_id: lambda_base}
        """
        if not group_states:
            return {}
        
        # 准备批量预测数据
        group_ids = sorted(group_states.keys())
        batch_budgets = []
        batch_cpa_constraints = []
        batch_states = []
        
        for group_id in group_ids:
            state = group_states[group_id]
            batch_budgets.append(state['budget'])
            batch_cpa_constraints.append(state['CPAConstraint'])
            batch_states.append(state['state'])
        
        # 检查GAVE预测器是否支持批量预测
        if hasattr(self.gave_predictor, 'predict_batch'):
            # 使用批量预测接口（如果存在）
            lambda_values = self.gave_predictor.predict_batch(
                budgets=batch_budgets,
                cpa_constraints=batch_cpa_constraints,
                states=batch_states
            )
            return {group_id: lambda_val for group_id, lambda_val in zip(group_ids, lambda_values)}
        else:
            # 降级为逐个预测（保持向后兼容）
            lambda_base = {}
            for group_id in group_ids:
                state = group_states[group_id]
                lambda_val = self.gave_predictor.predict(
                    budget=state['budget'],
                    cpa_constraint=state['CPAConstraint'],
                    state=state['state']
                )
                lambda_base[group_id] = lambda_val
            
            return lambda_base
    
    async def _agents_decide(
        self,
        group_states: Dict[int, Dict],
        lambda_base: Dict[int, float],
        timestep_idx: int
    ) -> Tuple[float, Dict[int, float], Dict[int, float]]:
        """
        三类智能体并行决策 - 使用SharedDataPool和新架构
        
        **真正的并发优化**: 所有7个agent(1个BalanceAgent + 3个BarAgent + 3个BiddingAgent)
        同时向大模型提问,而不是分批顺序执行
        
        Returns:
            (alpha_t, beta_t, gamma_t)
        """
        # print("  [DEBUG] Starting agent decisions with FULL CONCURRENCY...")
        
        # 准备上下文字符串(SharedDataPool已经在train_single_timestep中更新)
        context = f"Period timestep {timestep_idx}/{self.config.n_timesteps}"
        
        # 🚀 关键优化: 将所有7个agent的决策调用放在一个asyncio.gather中
        # 这样它们会真正并发地向LLM发送请求,而不是分批等待
        # print("  [CONCURRENT] Launching all 7 agents concurrently...")
        
        try:
            # 创建启用角色的决策任务；未启用角色固定输出0。
            alpha_t = 0.0
            if not self._role_enabled("bar"):
                # Disabling BarAgent means no threshold, not "threshold equals GAVE".
                # gamma=-1 makes lambda_bar=lambda_base*(1+gamma)=0.
                gamma_t = {i: -1.0 for i in range(self.config.n_groups)}
            else:
                gamma_t = {i: 0.0 for i in range(self.config.n_groups)}
            beta_t = {i: 0.0 for i in range(self.config.n_groups)}

            all_agent_tasks = []
            task_meta = []

            if self._role_enabled("balance"):
                all_agent_tasks.append(self.balance_agent.decide(self.data_pool, context))
                task_meta.append(("balance", None))

            if self._role_enabled("bar"):
                for gid in range(self.config.n_groups):
                    all_agent_tasks.append(self.bar_agents[gid].decide(self.data_pool, context))
                    task_meta.append(("bar", gid))

            if self._role_enabled("bidding"):
                for gid in range(self.config.n_groups):
                    all_agent_tasks.append(self.bidding_agents[gid].decide(self.data_pool, context))
                    task_meta.append(("bidding", gid))

            if not all_agent_tasks:
                return alpha_t, beta_t, gamma_t

            all_results = await asyncio.gather(*all_agent_tasks, return_exceptions=True)

            for (role, gid), result in zip(task_meta, all_results):
                if isinstance(result, Exception):
                    import traceback
                    name = "BalanceAgent" if role == "balance" else f"{role.title()}Agent[{gid}]"
                    print(f"  [ERROR] {name} failed: {result}")
                    print(f"  [TRACEBACK] {''.join(traceback.format_exception(type(result), result, result.__traceback__))}", flush=True)
                    continue

                if role == "balance":
                    alpha_t = result[0]
                elif role == "bar":
                    gamma_t[gid] = result[0]
                elif role == "bidding":
                    beta_t[gid] = result[0]

            gamma_t = self._apply_gamma_control_mode(gamma_t, group_states)
            beta_t = self._apply_beta_control_mode(beta_t, group_states)
            
            # print("  [CONCURRENT] ✓ All 7 agents completed concurrently")
            return alpha_t, beta_t, gamma_t
            
        except Exception as e:
            print(f"  [ERROR] Unexpected error during agent decisions: {e}")
            import traceback
            traceback.print_exc()
            # 返回默认值
            return 0.0, {i: 0.0 for i in range(self.config.n_groups)}, {i: 0.0 for i in range(self.config.n_groups)}
    
    def _compute_personalized_bids(
        self,
        traffic_df: pd.DataFrame,
        trajectory_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int,
        lambda_t: Dict[int, float],
        lambda_base: Dict[int, float]  # 添加 GAVE 基准参数
    ) -> Tuple[Dict[int, float], pd.DataFrame]:
        """
        计算个性化出价 - GPU 加速版本（如果可用）
        
        个性化逻辑：
        - 价值优势 A_{l,k} = v_{l,k} / v_l
        - 出价 b_{l,k} = b_t * clip(A_{l,k}, [0, 3])
        - 出价参数 lambda_{l,k} = b_{l,k} / v_{l,k}
        - 对每个PV的出价 b^e_{l,k} = lambda_{l,k} * v^e_{l,k}
        
        Args:
            lambda_t: RL 调整后的参数 (包含 beta_t)
            lambda_base: GAVE 基准参数 (不含 RL 调整)
        
        Returns:
            (advertiser_lambdas, updated_traffic_df)
            - advertiser_lambdas: {adv_num: lambda_{l,k}}
            - updated_traffic_df: current timestep traffic with bid columns populated
        """
        # print("  [BIDS] Computing personalized bids...", flush=True)
        bid_guard_config = build_cpa_bid_guard_config(self.config)
        
        # 如果启用 GPU 且可用，使用 GPU 加速
        if self.use_gpu and self.gpu_accelerator is not None:
            return self.gpu_accelerator.compute_personalized_bids_gpu(
                traffic_df=traffic_df,
                trajectory_df=trajectory_df,
                advertiser_groups=self.advertiser_groups,
                lambda_t=lambda_t,
                lambda_base=lambda_base,
                period_idx=period_idx,
                timestep_idx=timestep_idx,
                n_groups=self.config.n_groups,
                value_clip_range=self.config.value_clip_range,
                cumulative_stats=self.cumulative_stats,
                cpa_bid_guard_config=bid_guard_config
            )
        
        # CPU 版本（优化：减少拷贝，使用视图）
        advertiser_lambdas = {}
        
        # 优化：使用boolean indexing创建视图，避免不必要的copy()
        mask = (traffic_df['deliveryPeriodIndex'] == period_idx) & (traffic_df['timeStepIndex'] == timestep_idx)
        current_traffic = traffic_df[mask]
        
        # 对每个组进行处理
        for group_id in range(self.config.n_groups):
            group_advertisers = self.advertiser_groups[f'group_{group_id}']
            group_traj = trajectory_df[
                trajectory_df['advertiserNumber'].isin(group_advertisers)
            ]
            
            if len(group_traj) == 0:
                continue
            
            # 优化：提前提取state列避免重复apply
            group_states = group_traj['state'].values
            v_l = np.mean([s[12] for s in group_states])  # pValue_agg
            
            # 均值广告主的出价 b_t
            b_t = lambda_t[group_id] * v_l
            
            # 优化：使用isin创建boolean mask，避免copy
            group_mask = current_traffic['advertiserNumber'].isin(group_advertisers)
            group_traffic = current_traffic[group_mask]
            
            if len(group_traffic) == 0:
                continue
            
            # 优化：预先构建advertiser到state的映射，避免重复过滤
            adv_to_v_lk = {int(row['advertiserNumber']): row['state'][12] 
                          for _, row in group_traj.iterrows()}
            
            # 🔧 修复2&3: 获取每个广告主的预算、CPA约束和历史成本
            adv_to_budget = {}  # 剩余预算
            adv_to_cpa = {}  # CPA约束
            adv_to_cost = {}  # 已花费成本（从累积追踪器获取，而非trajectory）
            adv_to_conversions = {}  # 已获得转换（从累积追踪器获取，而非trajectory）
            adv_to_value = {}  # 累积价值（预估转化率之和，用于无波动CPA计算）
            adv_to_timeleft = {}
            adv_to_bgtleft_ratio = {}
            adv_to_state = {}
            
            for _, row in group_traj.iterrows():
                adv_num = int(row['advertiserNumber'])
                adv_to_state[adv_num] = row['state']
                # 从state获取剩余预算比例，计算实际剩余预算
                bgtleft_ratio = row['state'][1]  # state[1]: bgtleft
                adv_to_timeleft[adv_num] = row['state'][0]
                adv_to_bgtleft_ratio[adv_num] = bgtleft_ratio
                budget = row['budget']
                adv_to_budget[adv_num] = budget * bgtleft_ratio
                
                # CPA约束
                adv_to_cpa[adv_num] = row['CPAConstraint']
                
                # 🔧 Fix: 从cumulative_stats获取实时累积值
                if adv_num in self.cumulative_stats:
                    adv_to_cost[adv_num] = self.cumulative_stats[adv_num]['cost']
                    adv_to_conversions[adv_num] = self.cumulative_stats[adv_num]['conversion']
                    adv_to_value[adv_num] = self.cumulative_stats[adv_num]['value']
                else:
                    adv_to_cost[adv_num] = 0.0
                    adv_to_conversions[adv_num] = 0.0
                    adv_to_value[adv_num] = 0.0
            
            # 向量化计算每个广告主的 lambda_lk 和 lambda_base
            advertiser_lambda_base = {}  # 保存 GAVE 基础参数
            
            for adv_num, v_lk in adv_to_v_lk.items():
                # 价值优势
                # v_l_safe = max(v_l, 1e-8)
                A_lk = v_lk / v_l if v_l > 0 else 1.0
                A_lk_clipped = np.clip(A_lk, self.config.value_clip_range[0], 
                                      self.config.value_clip_range[1])
                
                # 广告主的候选出价
                b_lk = b_t * A_lk_clipped

                # 广告主的出价参数（包含价值个性化调整）
                candidate_lambda_lk = b_lk / v_lk if v_lk > 0 else 0.0
                boosted_lambda_lk, _ = apply_advertiser_spendout_bid_boost(
                    candidate_lambda=candidate_lambda_lk,
                    base_lambda=lambda_base[group_id],
                    timeleft=adv_to_timeleft.get(adv_num),
                    budget_left_ratio=adv_to_bgtleft_ratio.get(adv_num),
                    historical_cost=adv_to_cost.get(adv_num, 0.0),
                    historical_value=adv_to_value.get(adv_num, 0.0),
                    cpa_constraint=adv_to_cpa.get(adv_num, 0.0),
                    guard_config=bid_guard_config,
                    market_cpa_proxy=estimate_market_cpa_proxy_from_state(adv_to_state.get(adv_num)),
                    value_advantage=A_lk,
                )
                lambda_lk, _ = apply_cpa_aware_bid_guard(
                    candidate_lambda=boosted_lambda_lk,
                    base_lambda=lambda_base[group_id],
                    historical_cost=adv_to_cost.get(adv_num, 0.0),
                    historical_value=adv_to_value.get(adv_num, 0.0),
                    cpa_constraint=adv_to_cpa.get(adv_num, 0.0),
                    guard_config=bid_guard_config,
                )
                advertiser_lambdas[adv_num] = lambda_lk
                
                # GAVE 基础参数（不含个性化调整，用于 baseline 对比）
                advertiser_lambda_base[adv_num] = lambda_base[group_id]  # 修复：使用 lambda_base 而不是 lambda_t
            
            # 优化：直接在traffic_df上更新，避免额外拷贝
            # 使用.loc避免SettingWithCopyWarning
            traffic_df.loc[mask & group_mask, 'lambda_lk'] = traffic_df.loc[mask & group_mask, 'advertiserNumber'].map(advertiser_lambdas)
            traffic_df.loc[mask & group_mask, 'lambda_base'] = traffic_df.loc[mask & group_mask, 'advertiserNumber'].map(advertiser_lambda_base)
            traffic_df.loc[mask & group_mask, 'bid_base'] = traffic_df.loc[mask & group_mask, 'lambda_base'] * traffic_df.loc[mask & group_mask, 'pValue']
            traffic_df.loc[mask & group_mask, 'bid'] = traffic_df.loc[mask & group_mask, 'lambda_lk'] * traffic_df.loc[mask & group_mask, 'pValue']
            traffic_df.loc[mask & group_mask, 'xi'] = traffic_df.loc[mask & group_mask, 'bid']
            
        # 优化：减少不必要的日志输出
        # print(f"  [BIDS] ✓ Computed bids for {len(advertiser_lambdas)} advertisers", flush=True)
        return advertiser_lambdas, traffic_df
    
    def _run_gsp_auction(
        self,
        traffic_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int
    ) -> pd.DataFrame:
        """
        执行GSP拍卖（每个PV单独拍卖）- GPU 加速版本（如果可用）
        
        Returns:
            Current timestep traffic DataFrame with auction result columns populated.
        """
        # 优化：减少日志
        # print("  [AUCTION] Starting GSP auction...", flush=True)
        
        # 如果启用 GPU 且可用，使用 GPU 加速
        if self.use_gpu and self.gpu_accelerator is not None:
            mask = (traffic_df['deliveryPeriodIndex'] == period_idx) & (traffic_df['timeStepIndex'] == timestep_idx)
            current_traffic = traffic_df[mask]
            total_pvs = current_traffic['pvIndex'].nunique()
            # print(f"  [AUCTION] Processing {total_pvs:,} unique PVs...", flush=True)
            
            result = self.gpu_accelerator.run_gsp_auction_gpu(
                traffic_df=traffic_df,
                period_idx=period_idx,
                timestep_idx=timestep_idx,
                n_advertisers=self.config.n_advertisers,
                n_slots=self.config.n_slots,
                reserve_price=self.config.reserve_price,
                advertiser_groups=self.advertiser_groups  # 传递分组信息，支持多GPU并行
            )
            
            # print(f"  [AUCTION] ✓ Completed auction for {total_pvs:,} PVs", flush=True)
            return result
        
        # CPU 版本（优化：避免不必要的copy）
        mask = (traffic_df['deliveryPeriodIndex'] == period_idx) & (traffic_df['timeStepIndex'] == timestep_idx)
        current_traffic = traffic_df[mask].copy()  # 这里需要copy因为后续会修改
        
        # 确保必要列存在
        if 'bid' not in current_traffic.columns:
            current_traffic['bid'] = 0.0
        if 'xi' not in current_traffic.columns:
            current_traffic['xi'] = 0.0
        
        total_pvs = current_traffic['pvIndex'].nunique()
        # print(f"  [AUCTION] Processing {total_pvs:,} unique PVs...", flush=True)

        # 与AuctionNet保持一致：min_remaining_budget = 0.1，低于此值的广告主本步全部不出价
        # 对应 run_test.py：bids = [agent.bidding(...) if remaining >= min_remaining_budget else zeros]
        MIN_REMAINING_BUDGET = 0.1

        # 🔧 Fix: 使用 cumulative_stats 计算真实的 remaining budget，而不是从流量文件中获取（流量文件中的值是过时的）
        remaining_budget_map = {}
        for adv_num in current_traffic['advertiserNumber'].unique():
            adv_mask = current_traffic['advertiserNumber'] == adv_num
            initial_budget = current_traffic.loc[adv_mask, 'budget'].iloc[0]

            # 从 cumulative_stats 获取本期已花费
            cumulative_cost = 0.0
            if adv_num in self.cumulative_stats:
                cumulative_cost = self.cumulative_stats[adv_num]['cost']

            # 计算真实的剩余预算
            real_remaining = max(0.0, initial_budget - cumulative_cost)
            remaining_budget_map[int(adv_num)] = real_remaining

        for adv_num, rb in remaining_budget_map.items():
            if rb < MIN_REMAINING_BUDGET:
                current_traffic.loc[current_traffic['advertiserNumber'] == adv_num, 'bid'] = 0.0

        # AuctionNet风格的超支重试循环
        # 对应 run_test.py 中的：while ratio_max is None or ratio_max > 0
        #   → 先跑拍卖，若有广告主超支则随机丢弃其部分胜出PV（bid置0），重跑拍卖，直到无超支
        rng = np.random.default_rng(seed=1)

        while True:
            current_traffic = current_traffic.sort_values(['pvIndex', 'bid'], ascending=[True, False])
            current_traffic['rank'] = current_traffic.groupby('pvIndex', sort=False).cumcount()
            current_traffic['next_bid'] = current_traffic.groupby('pvIndex', sort=False)['bid'].shift(-1).fillna(self.config.reserve_price)

            pv_groups = current_traffic.groupby('pvIndex', sort=False)['bid']
            nth_bids = pv_groups.nth(self.config.n_slots - 1).fillna(self.config.reserve_price)
            current_traffic['leastWinningCost'] = current_traffic['pvIndex'].map(nth_bids)

            # 确定胜出（不含预算预检；与AuctionNet一致：拍卖结果独立于预算，超支后再纠正）
            won_auction = (current_traffic['rank'] < self.config.n_slots) & \
                          (current_traffic['bid'] >= self.config.reserve_price)

            current_traffic['adSlot'] = np.where(won_auction, current_traffic['rank'], -1)
            current_traffic['cost'] = np.where(
                won_auction,
                np.maximum(current_traffic['next_bid'], self.config.reserve_price),
                0.0
            )
            current_traffic['isExposed'] = np.where(won_auction, 1.0, 0.0)

            # 处理未售出位（与AuctionNet的_handle_unsold_slots一致）
            is_unsold = (current_traffic['cost'] == self.config.reserve_price) & won_auction
            current_traffic.loc[is_unsold, 'adSlot'] = -1
            current_traffic.loc[is_unsold, 'cost'] = 0.0
            current_traffic.loc[is_unsold, 'isExposed'] = 0.0
            won_auction = won_auction & ~is_unsold

            conversion_probs = current_traffic['pValue'].values
            random_samples = np.random.random(len(current_traffic))
            current_traffic['conversionAction'] = np.where(
                won_auction,
                (random_samples < conversion_probs).astype(float),
                0.0
            )

            # 计算每广告主超支比例（与AuctionNet的over_cost_ratio = max(0, (cost-budget)/(cost+1e-4))一致）
            adv_costs = (
                current_traffic[current_traffic['isExposed'] == 1.0]
                .groupby('advertiserNumber')['cost'].sum()
            )
            over_cost_ratios = {}
            has_overcost = False
            for adv_num, remaining in remaining_budget_map.items():
                total_cost = float(adv_costs.get(adv_num, 0.0))
                ratio = max(0.0, (total_cost - remaining) / (total_cost + 1e-4))
                # 调试信息
                if timestep_idx < 2:
                    print(f"    Adv{int(adv_num)}: cost={total_cost:.2f}, remaining={remaining:.2f}, ratio={ratio:.4f}", flush=True)
                if ratio > 0:
                    over_cost_ratios[int(adv_num)] = ratio
                    has_overcost = True

            if not has_overcost:
                break

            # 随机丢弃胜出PV（与AuctionNet的adjust_over_cost一致）
            print(f"⚠️  [OVERCOST] 检测到超支！Advertisers: {list(over_cost_ratios.keys())}", flush=True)
            for adv_num, ratio in over_cost_ratios.items():
                winning_pvs = current_traffic[
                    (current_traffic['advertiserNumber'] == adv_num) &
                    (current_traffic['isExposed'] == 1.0)
                ]['pvIndex'].values
                num_to_drop = math.ceil(len(winning_pvs) * ratio)
                if num_to_drop > 0:
                    dropped_pvs = set(rng.choice(winning_pvs, min(num_to_drop, len(winning_pvs)), replace=False))
                    drop_mask = (
                        (current_traffic['advertiserNumber'] == adv_num) &
                        (current_traffic['pvIndex'].isin(dropped_pvs))
                    )
                    current_traffic.loc[drop_mask, 'bid'] = 0.0

        # print(f"  [AUCTION] ✓ Completed auction for {total_pvs:,} PVs", flush=True)
        return current_traffic
    
    def _compute_welfare_and_revenue(
        self,
        trajectory_df: pd.DataFrame,
        traffic_df: pd.DataFrame,
        period_idx: int,
        timestep_idx: int
    ) -> Tuple[float, float, Dict[int, Dict]]:
        """
        计算社会福利P、平台收入R和各组的奖励
        
        - P = ∑_{所有组} social_welfare
        - R = ∑_{所有广告主} cost
        
        Returns:
            (P, R, group_rewards)
            group_rewards: {group_id: {'social_welfare': ..., 'platform_revenue': ..., 'r_tot': ...}}
        """
        current_traffic = traffic_df[
            (traffic_df['deliveryPeriodIndex'] == period_idx) &
            (traffic_df['timeStepIndex'] == timestep_idx)
        ]

        # 纯计算全局平台收益R和全局社会福利P
        R = float((current_traffic['isExposed'] * current_traffic['cost']).sum())
        
        # 计算每组的社会福利、平台收入
        group_rewards = {}
        P = 0.0  # 总社会福利
        
        for group_id in range(self.config.n_groups):
            group_advertisers = self.advertiser_groups[f'group_{group_id}']
            
            # 从trajectory_df获取组内广告主的reward_continuous（每个广告主的成功曝光pValue之和）
            group_traj = trajectory_df[
                (trajectory_df['advertiserNumber'].isin(group_advertisers)) &
                (trajectory_df['timeStepIndex'] == timestep_idx)
            ]
            
            # CPA惩罚（与AuctionNet的_get_score_neurips一致）
            # penalty = (cpa_constraint / actual_cpa)^2，若actual_cpa > cpa_constraint
            # social_welfare = sum_per_advertiser(penalty_k * reward_k)
            cpa_penalized_welfare = 0.0
            beta_cpa = 2  # AuctionNet固定值
            for adv_num in group_advertisers:
                adv_traj = group_traj[group_traj['advertiserNumber'] == adv_num]
                if len(adv_traj) == 0:
                    continue
                adv_reward = adv_traj['reward_continuous'].fillna(0).sum()
                cpa_constraint_val = float(adv_traj['CPAConstraint'].iloc[0])
                real_cost = float(adv_traj['realAllCost'].fillna(0).iloc[0])
                real_value = float(adv_traj['realAllValue'].fillna(0).iloc[0])
                
                penalty = 1.0
                if real_value > 0:
                    # 切换为平滑的连续价值计算 (与 AuctionNet 对齐)
                    actual_cpa = real_cost / (real_value + 1e-10)
                    if actual_cpa > cpa_constraint_val:
                        penalty = (cpa_constraint_val / (actual_cpa + 1e-10)) ** beta_cpa
                cpa_penalized_welfare += penalty * adv_reward

            social_welfare = cpa_penalized_welfare
            P += social_welfare

            group_traffic = current_traffic[current_traffic['advertiserNumber'].isin(group_advertisers)]
            n_advertisers_in_group = len(group_advertisers)
            group_platform_revenue = (group_traffic['isExposed'] * group_traffic['cost']).sum() / n_advertisers_in_group if n_advertisers_in_group > 0 else 0.0

            # MAAB对齐：r_tot = 群组总收益 / 广告主数量
            # 不除以广告位数量（episode_limit），只除以广告主数量
            r_tot = social_welfare / n_advertisers_in_group if n_advertisers_in_group > 0 else 0.0

            group_rewards[group_id] = {
                'social_welfare': social_welfare,       # 含CPA惩罚的社会福利，在群组内取和（用于BiddingAgent）
                'platform_revenue': group_platform_revenue,  # 组内平台收入均值（用于BarAgent训练奖励）
                'r_tot': r_tot,                         # MAAB对齐：组内社会福利均值=群组总收益/广告主数量（用于TRCA）
                'advertisers': group_advertisers
            }
        
        return P, R, group_rewards
    
    async def _agents_evolve(
        self,
        group_states: Dict[int, Dict],
        group_rewards: Dict[int, Dict],
        beta_t: Dict[int, float],
        gamma_t: Dict[int, float],
        tau_t: float,
        timestep_idx: int,
        total_P: float = 0.0,
        total_R: float = 0.0,
        bar_rewards: Optional[Dict[int, float]] = None,
        bidding_rewards: Optional[Dict[int, float]] = None,
    ):
        """
        智能体自进化：根据奖励更新推理库和记忆（并发优化版本）
        
        Args:
            group_states: 各组的状态
            group_rewards: 各组的奖励
            beta_t: 各组的出价参数调整因子
            gamma_t: 各组的bar参数调整因子
            tau_t: 温度参数
            timestep_idx: 当前时间步
            total_P: 全局社会福利（纯计算）
            total_R: 全局平台收入（纯计算）
        """
        
        # 🚀 并发优化：所有7个agent的evolve同时执行
        # print("  [CONCURRENT] Launching all 7 agents evolve() concurrently...", flush=True)
        
        evolve_tasks = []
        
        # BalanceAgent自进化（传入social_welfare和platform_revenue）
        if self._role_enabled("balance") and hasattr(self.balance_agent, 'evolve'):
            # 🔧 改进奖励设计：双目标加权（去掉硬性比例约束）

            # 设计理念：
            # - Balance Agent 的成功标准是 "P高 AND R高"，没有比例要求
            # - 我们不知道最优比例应该是多少（数据分布可能变化）
            # - 因此采用帕累托优化：同时优化两个目标

            # 1️⃣ 归一化处理（消除量纲差异）
            # 使用数据集中位数作为基准进行归一化
            from ..distill import SUCCESS_THRESHOLD_REWARD, DATASET_PLATFORM_REVENUE_MEDIAN

            # 计算per-advertiser平均值
            total_advertisers = sum(len(r.get('advertisers', [])) for r in group_rewards.values())
            avg_P_per_advertiser = total_P / max(total_advertisers, 1)
            avg_R_per_advertiser = total_R / max(total_advertisers, 1)

            # 归一化到 [0, ∞)，中位数处为 1.0
            normalized_P = avg_P_per_advertiser / (SUCCESS_THRESHOLD_REWARD + 1e-10)
            normalized_R = avg_R_per_advertiser / (DATASET_PLATFORM_REVENUE_MEDIAN + 1e-10)

            # 2️⃣ 双目标加权奖励（等权重：两者同等重要）
            # 使用几何平均（鼓励均衡提升，避免单目标极端优化）
            import math
            balance_reward = math.sqrt(normalized_P * normalized_R) * total_P

            # 备注：
            # - 几何平均 √(P×R) 确保两者都要好（任一为0则奖励为0）
            # - 乘以 total_P 恢复数值尺度，保持奖励可比性
            # - 这种设计自然地实现了"平衡"：优化比例的同时优化总量

            evolve_tasks.append(
                self.balance_agent.evolve(
                    reward=balance_reward,
                    timestep=timestep_idx,
                    social_welfare=total_P,  # 社会福利（所有advertisers的总和）
                    platform_revenue=total_R,  # 平台收入（所有advertisers的总和）
                    data_pool=self.data_pool,
                    num_advertisers=total_advertisers  # 总广告主数量（用于粒度对齐）
                )
            )
        
        # BarAgents和BiddingAgents自进化
        for group_id in range(self.config.n_groups):
            group_reward = group_rewards[group_id]
            # 获取当前组的广告主数量
            num_advertisers = len(group_reward.get('advertisers', []))
            
            # BarAgent自进化
            if self._role_enabled("bar") and group_id in self.bar_agents and hasattr(self.bar_agents[group_id], 'evolve'):
                # BarAgent使用z * 平台收入判断成功
                bar_reward = (bar_rewards or {}).get(group_id, 0)
                evolve_tasks.append(
                    self.bar_agents[group_id].evolve(
                        reward=bar_reward,  # 训练奖励（z * 平台收入）
                        timestep=timestep_idx,
                        social_welfare=bar_reward,  # 直接使用训练奖励作为判断成功的指标
                        data_pool=self.data_pool,
                        num_advertisers=num_advertisers
                    )
                )
            
            # BiddingAgent自进化
            if self._role_enabled("bidding") and group_id in self.bidding_agents and hasattr(self.bidding_agents[group_id], 'evolve'):
                # BiddingAgent的reward应该是bidding_rewards (z * 带cpa惩罚的社会福利)
                bidding_reward = (bidding_rewards or {}).get(group_id, 0)
                evolve_tasks.append(
                    self.bidding_agents[group_id].evolve(
                        reward=bidding_reward,  # 训练奖励（z * 带cpa惩罚的社会福利）
                        timestep=timestep_idx,
                        social_welfare=bidding_reward,  # 直接使用训练奖励作为判断成功的指标
                        data_pool=self.data_pool,
                        num_advertisers=num_advertisers  # 广告主数量用于粒度对齐
                    )
                )
        
        # 并发执行所有evolve任务（包含14次LLM调用：7×judge + 7×distill）
        if evolve_tasks:
            # print(f"  [CONCURRENT] Waiting for {len(evolve_tasks)} agents to evolve...", flush=True)
            await asyncio.gather(*evolve_tasks)
            # print(f"  [CONCURRENT] ✓ All {len(evolve_tasks)} agents evolved concurrently", flush=True)
    
    async def _agents_evolve_batch(self, batch_data: list):
        """
        批量智能体自进化：一次性处理多个timestep的决策数据
        
        Args:
            batch_data: 批量数据列表，每项包含 {'timestep': int, 'group_rewards': dict}
        """
        if not batch_data:
            return
        
        num_steps = len(batch_data)
        timesteps = [d['timestep'] for d in batch_data]
        
        print(f"  [BATCH-EVOLVE] Processing {num_steps} timesteps: {timesteps}", flush=True)
        
        # 准备批量数据
        batch_timesteps = timesteps
        
        # 为BalanceAgent准备批量reward、social_welfare、platform_revenue
        balance_batch_rewards = []
        balance_social_welfare_list = []
        balance_platform_revenue_list = []

        # 导入归一化基准
        from ..distill import SUCCESS_THRESHOLD_REWARD, DATASET_PLATFORM_REVENUE_MEDIAN
        import math

        for data in batch_data:
            total_P = data.get('total_P', 0.0)
            total_R = data.get('total_R', 0.0)

            # 🔧 改进：使用几何平均双目标优化（无硬性比例约束）
            total_advertisers = sum(len(r.get('advertisers', [])) for r in data['group_rewards'].values())
            avg_P = total_P / max(total_advertisers, 1)
            avg_R = total_R / max(total_advertisers, 1)

            normalized_P = avg_P / (SUCCESS_THRESHOLD_REWARD + 1e-10)
            normalized_R = avg_R / (DATASET_PLATFORM_REVENUE_MEDIAN + 1e-10)

            timestep_reward = math.sqrt(normalized_P * normalized_R) * total_P

            balance_batch_rewards.append(timestep_reward)  # 使用改进的奖励
            balance_social_welfare_list.append(total_P)
            balance_platform_revenue_list.append(total_R)
        
        # 为每个group准备批量reward（训练奖励，不是真实收益）
        group_batch_bar_rewards = {gid: [] for gid in range(self.config.n_groups)}
        group_batch_bidding_rewards = {gid: [] for gid in range(self.config.n_groups)}
        for data in batch_data:
            for gid in range(self.config.n_groups):
                if gid in data.get('bar_rewards', {}):
                    group_batch_bar_rewards[gid].append(data['bar_rewards'][gid])
                if gid in data.get('bidding_rewards', {}):
                    group_batch_bidding_rewards[gid].append(data['bidding_rewards'][gid])
        
        # 🚀 并发执行所有agent的批量evolve
        evolve_tasks = []
        
        # BalanceAgent批量进化（传入累计的social_welfare和platform_revenue）
        if self._role_enabled("balance") and hasattr(self.balance_agent, 'evolve'):
            # 计算总广告主数量（从第一个batch_data获取）
            total_advertisers = sum(len(r.get('advertisers', [])) for r in batch_data[0]['group_rewards'].values()) if batch_data else 48
            evolve_tasks.append(
                self.balance_agent.evolve(
                    reward=balance_batch_rewards[-1],  # 最后一个reward（兼容参数）
                    timestep=timesteps[-1],  # 最后一个timestep（兼容参数）
                    batch_rewards=balance_batch_rewards,  # 批量奖励列表
                    batch_timesteps=batch_timesteps,
                    social_welfare=sum(balance_social_welfare_list),  # 累计社会福利
                    platform_revenue=sum(balance_platform_revenue_list),  # 累计平台收入
                    data_pool=self.data_pool,
                    num_advertisers=total_advertisers  # 总广告主数量
                )
            )
        
        # BarAgents和BiddingAgents批量进化
        for group_id in range(self.config.n_groups):
            # BarAgent批量进化
            if self._role_enabled("bar") and group_id in self.bar_agents and hasattr(self.bar_agents[group_id], 'evolve'):
                if len(group_batch_bar_rewards.get(group_id, [])) > 0:
                    # 计算批量期间的累计奖励作为判断成功指标
                    group_bar_reward_sum = sum(group_batch_bar_rewards[group_id])
                    # 获取广告主数量
                    num_advertisers = len(batch_data[0]['group_rewards'][group_id].get('advertisers', [])) if batch_data else 1
                    evolve_tasks.append(
                        self.bar_agents[group_id].evolve(
                            reward=group_batch_bar_rewards[group_id][-1],  # 训练奖励（z * 平台收入）
                            timestep=timesteps[-1],
                            batch_rewards=group_batch_bar_rewards[group_id],  # 训练奖励列表
                            batch_timesteps=batch_timesteps,
                            social_welfare=group_bar_reward_sum,  # 直接使用训练奖励累加值判断成功
                            data_pool=self.data_pool,
                            num_advertisers=num_advertisers
                        )
                    )
            
            # BiddingAgent批量进化
            if self._role_enabled("bidding") and group_id in self.bidding_agents and hasattr(self.bidding_agents[group_id], 'evolve'):
                if len(group_batch_bidding_rewards.get(group_id, [])) > 0:
                    # 计算批量期间的累计奖励作为判断成功指标
                    group_bidding_reward_sum = sum(group_batch_bidding_rewards[group_id])
                    # 获取广告主数量
                    num_advertisers = len(batch_data[0]['group_rewards'][group_id].get('advertisers', [])) if batch_data else 1
                    evolve_tasks.append(
                        self.bidding_agents[group_id].evolve(
                            reward=group_batch_bidding_rewards[group_id][-1],  # 训练奖励（z * 带cpa惩罚的社会福利）
                            timestep=timesteps[-1],
                            batch_rewards=group_batch_bidding_rewards[group_id],  # 训练奖励列表
                            batch_timesteps=batch_timesteps,
                            social_welfare=group_bidding_reward_sum,  # 直接使用训练奖励累加值判断成功
                            data_pool=self.data_pool,
                            num_advertisers=num_advertisers  # 添加广告主数量
                        )
                    )
        
        # 并发执行所有批量evolve任务
        if evolve_tasks:
            print(f"  [BATCH-EVOLVE] Launching {len(evolve_tasks)} agents' batch evolution...", flush=True)
            await asyncio.gather(*evolve_tasks)
            print(f"  [BATCH-EVOLVE] ✓ All agents completed batch evolution", flush=True)
    
    def _print_final_summary(self):
        """打印最终训练摘要"""
        print("\n" + "="*60)
        print("Training Complete!")
        print("="*60)
        print(f"Total Social Welfare: {self.total_social_welfare:.2f}")
        print(f"Total Platform Revenue: {self.total_platform_revenue:.2f}")
        print(f"Total timesteps trained: {len(self.training_history)}")
        print("="*60)
