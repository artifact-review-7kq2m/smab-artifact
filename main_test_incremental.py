"""
渐进式测试脚本 - Incremental Testing with Growing Dataset
用途：观察训练收敛情况

测试逻辑：
- 不使用period 50-59作为测试集（因为没有其他测试数据）
- 渐进式测试：
  * 第1轮：用period 0的checkpoint测试 → 记录社会福利&平台收入
  * 第2轮：用period 0-1的checkpoint测试 → 记录社会福利&平台收入
  * 第3轮：用period 0-2的checkpoint测试 → 记录社会福利&平台收入
  * ...
  * 第50轮：用period 0-49的checkpoint测试 → 记录社会福利&平台收入

预期结果：
随着训练数据增加，社会福利和平台收入应该逐步提升并收敛

使用方法：
python main_test_incremental.py \
  --checkpoint-dir checkpoints \
  --max-test-period 49 \
  --use-gpu \
  --gpu-ids 2

输出：
- 每轮测试的社会福利和平台收入
- 收敛曲线数据（CSV格式）
"""

import os
# 设置HuggingFace离线模式
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import sys
import asyncio
import argparse
import logging
from pathlib import Path
from typing import List, Optional
import time
from datetime import datetime
import pandas as pd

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

from reasoningbank.multi_agent_bidding.training_orchestrator import TrainingOrchestrator, TrainingConfig


def create_llm(use_real_llm=True, use_gpu=True):
    """创建LLM实例"""
    from reasoningbank.integrations.llm_factory import create_llm_from_config

    return create_llm_from_config(PROJECT_ROOT, use_real_llm=use_real_llm, use_gpu=use_gpu)


async def test_single_checkpoint(
    test_round: int,
    last_period: int,  # 使用0到last_period的checkpoint
    test_start_period: int,  # 测试集起始period
    test_end_period: int,  # 测试集结束period
    config: TrainingConfig,
    llm,
    use_gpu: bool,
    gpu_ids: Optional[List[int]],
    checkpoint_dir: str,
    shared_gave_predictor,
    shared_embedding_model,
    shared_gpu_accelerator,
    shared_advertiser_groups,
    shared_advertiser_to_group: dict,
    use_cumulative_chromadb: bool = True
):
    """
    测试单个累积checkpoint（使用period 0 到 last_period的累积训练结果）
    在Period test_start_period 到 test_end_period上测试，计算均值
    
    关键：使用累积的checkpoint和累积的ChromaDB来评估训练效果
    
    Args:
        test_round: 测试轮数（1-50）
        last_period: 最后一个训练period的索引（0-49）
        test_start_period: 测试集起始period（如50）
        test_end_period: 测试集结束period（如59）
    """
    start_time = time.time()
    print(f"\n{'='*80}")
    print(f"🧪 测试轮次 {test_round}/50")
    print(f"   训练Checkpoint: Period 0 - {last_period}")
    print(f"   测试集: Period {test_start_period} - {test_end_period}")
    print(f"   开始时间: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*80}\n", flush=True)
    
    try:
        # 🎯 使用累积ChromaDB（如果启用）
        cumulative_chroma_dir = None
        if use_cumulative_chromadb:
            cumulative_chroma_dir = str(Path(checkpoint_dir) / f"chroma_db_cumulative_{last_period}")
            if not Path(cumulative_chroma_dir).exists():
                print(f"⚠️  累积ChromaDB不存在: {cumulative_chroma_dir}，使用默认")
                cumulative_chroma_dir = None
            else:
                print(f"✓ 将使用累积ChromaDB: {cumulative_chroma_dir}")
        
        # 创建测试orchestrator
        # 🎯 测试模式：使用累积ChromaDB进行经验检索
        orchestrator = TrainingOrchestrator(
            config=config,
            llm=llm,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            checkpoint_dir=cumulative_chroma_dir if cumulative_chroma_dir else checkpoint_dir,
            shared_gave_predictor=shared_gave_predictor,
            shared_embedding_model=shared_embedding_model,
            shared_gpu_accelerator=shared_gpu_accelerator,
            shared_reasoning_banks=None,  # 让orchestrator自己初始化
            shared_advertiser_groups=shared_advertiser_groups,
            shared_advertiser_to_group=shared_advertiser_to_group,
            training_mode=False,  # 🎯 测试模式：使用共享ChromaDB
            period_id=None  # 测试模式不需要period_id
        )
        
        # 🔍 加载累积checkpoint（使用period 0到last_period的累积checkpoint）
        print(f"📂 Loading cumulative checkpoint (Period 0-{last_period})...", flush=True)
        
        # 使用累积checkpoint
        cumulative_checkpoint_path = Path(checkpoint_dir) / f"checkpoint_cumulative_{last_period}.pkl"
        if not cumulative_checkpoint_path.exists():
            print(f"❌ 累积checkpoint不存在: {cumulative_checkpoint_path}")
            return {
                'test_round': test_round,
                'last_period': last_period,
                'success': False,
                'error': 'Cumulative checkpoint not found'
            }
        
        # 加载累积checkpoint
        import pickle
        with open(cumulative_checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)
        
        print(f"✓ Cumulative checkpoint loaded: {cumulative_checkpoint_path}")
        print(f"  Periods: 0-{last_period} ({last_period + 1} periods)")
        print(f"  Training history: {len(checkpoint_data['training_history'])} timesteps")
        print(f"  Social Welfare: {checkpoint_data['total_social_welfare']:.2f}")
        print(f"  Platform Revenue: {checkpoint_data['total_platform_revenue']:.2f}")
        
        # 恢复agent状态
        orchestrator.checkpoint_manager.restore_agent_state(
            checkpoint_data=checkpoint_data,
            balance_agent=orchestrator.balance_agent,
            bar_agents=orchestrator.bar_agents,
            bidding_agents=orchestrator.bidding_agents
        )
        
        # 恢复累积指标
        orchestrator.total_social_welfare = checkpoint_data['total_social_welfare']
        orchestrator.total_platform_revenue = checkpoint_data['total_platform_revenue']
        orchestrator.training_history = checkpoint_data['training_history']
        
        print(f"✓ Checkpoint loaded successfully", flush=True)
        
        # 🎯 运行测试（在Period test_start_period 到 test_end_period上测试）
        # 关键：用固定的测试集（Period 50-59），观察不同训练阶段的性能提升
        print(f"\n🚀 Running test on periods {test_start_period}-{test_end_period}...", flush=True)
        
        total_social_welfare = 0.0
        total_platform_revenue = 0.0
        num_test_periods = test_end_period - test_start_period + 1
        
        # 在每个测试period上运行并累加结果
        for test_period in range(test_start_period, test_end_period + 1):
            print(f"  Testing on period {test_period}...", flush=True)
            
            # 重置orchestrator的累积指标（每个测试period独立计算）
            orchestrator.total_social_welfare = 0.0
            orchestrator.total_platform_revenue = 0.0
            
            await orchestrator.train_delivery_period(test_period)
            
            # 累加本period的结果
            total_social_welfare += orchestrator.total_social_welfare
            total_platform_revenue += orchestrator.total_platform_revenue
            
            print(f"  ✓ Period {test_period} - SW: {orchestrator.total_social_welfare:.2f}, PR: {orchestrator.total_platform_revenue:.2f}", flush=True)
        
        # 计算均值
        avg_social_welfare = total_social_welfare / num_test_periods
        avg_platform_revenue = total_platform_revenue / num_test_periods
        
        social_welfare = avg_social_welfare
        platform_revenue = avg_platform_revenue
        
        elapsed = time.time() - start_time
        
        print(f"\n{'='*80}")
        print(f"✅ 测试轮次 {test_round} 完成")
        print(f"   训练Periods: 0-{last_period}")
        print(f"   测试Periods: {test_start_period}-{test_end_period}")
        print(f"   耗时: {elapsed/60:.1f} 分钟")
        print(f"   📊 平均社会福利: {social_welfare:.2f}")
        print(f"   📊 平均平台收入: {platform_revenue:.2f}")
        print(f"{'='*80}\n", flush=True)
        
        return {
            'test_round': test_round,
            'last_period': last_period,
            'num_training_periods': last_period + 1,
            'test_start_period': test_start_period,
            'test_end_period': test_end_period,
            'num_test_periods': num_test_periods,
            'success': True,
            'elapsed': elapsed,
            'avg_social_welfare': social_welfare,
            'avg_platform_revenue': platform_revenue,
            'total_social_welfare': total_social_welfare,
            'total_platform_revenue': total_platform_revenue
        }
        
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ 测试轮次 {test_round} 失败: {e}", flush=True)
        import traceback
        traceback.print_exc()
        
        return {
            'test_round': test_round,
            'last_period': last_period,
            'success': False,
            'elapsed': elapsed,
            'error': str(e)
        }


async def run_incremental_testing(
    config: TrainingConfig,
    use_real_llm: bool = True,
    use_gpu: bool = True,
    gpu_ids: Optional[List[int]] = None,
    checkpoint_dir: str = "checkpoints",
    max_test_period: int = 49,  # 最多测试到period 49的checkpoint
    test_start_period: int = 50,  # 测试集起始period
    test_end_period: int = 59,  # 测试集结束period
    output_file: str = "incremental_test_results.csv"
):
    """
    渐进式测试：观察随着训练数据增加，模型在测试集上的性能变化
    
    测试流程：
    1. 加载period 0的checkpoint → 在period 50-59上测试 → 记录均值
    2. 加载period 1的checkpoint → 在period 50-59上测试 → 记录均值
    3. 加载period 2的checkpoint → 在period 50-59上测试 → 记录均值
    ...
    50. 加载period 49的checkpoint → 在period 50-59上测试 → 记录均值
    
    期望：随着训练数据增加，测试集性能应该提升并收敛
    """
    print("\n" + "="*80)
    print("🧪 渐进式测试 - Incremental Testing")
    print("="*80)
    print(f"训练Checkpoint范围: Period 0 - {max_test_period}")
    print(f"测试轮数: {max_test_period + 1}")
    print(f"固定测试集: Period {test_start_period} - {test_end_period} ({test_end_period - test_start_period + 1} periods)")
    print(f"输出文件: {output_file}")
    print("="*80 + "\n", flush=True)
    
    # 🚀 预加载共享组件（避免重复初始化）
    print("🔧 Pre-loading shared components...\n", flush=True)
    
    # 1. 创建LLM
    llm = create_llm(use_real_llm=use_real_llm, use_gpu=use_gpu)
    
    # 2. 加载GAVE模型
    from reasoningbank.multi_agent_bidding.gave_integration import GAVEPredictor
    shared_gave_predictor = GAVEPredictor()
    print("✓ GAVE模型加载完成", flush=True)
    
    # 3. 加载Embedding模型
    shared_embedding_model = None
    try:
        from sentence_transformers import SentenceTransformer
        
        if use_gpu and gpu_ids:
            device = f'cuda:{gpu_ids[0]}'
            print(f"🚀 Embedding模型将使用GPU设备: {device}", flush=True)
        else:
            device = 'cpu'
        
        shared_embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        
        if device != 'cpu':
            shared_embedding_model.half()
            print(f"✓ Embedding模型加载完成 (GPU {device}, FP16加速)", flush=True)
        else:
            print(f"✓ Embedding模型加载完成 (CPU模式)", flush=True)
            
    except Exception as e:
        print(f"⚠️ Embedding模型加载失败: {e}", flush=True)
    
    # 4. 初始化GPU加速器
    shared_gpu_accelerator = None
    if use_gpu:
        try:
            from reasoningbank.multi_agent_bidding.gpu_accelerator import GPUAccelerator
            shared_gpu_accelerator = GPUAccelerator(gpu_ids=gpu_ids)
            print("✓ GPU加速器初始化完成", flush=True)
        except Exception as e:
            print(f"⚠️ GPU加速器初始化失败: {e}", flush=True)
    
    # 5. 预加载广告主分组配置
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
        
        print(f"✓ 广告主分组配置加载完成\n", flush=True)
    except Exception as e:
        print(f"⚠️ 分组配置加载失败: {e}\n", flush=True)
    
    # 🧪 开始渐进式测试
    all_results = []
    overall_start = time.time()
    
    for test_round in range(1, max_test_period + 2):  # 1到50
        last_period = test_round - 1  # 0到49
        
        result = await test_single_checkpoint(
            test_round=test_round,
            last_period=last_period,
            test_start_period=test_start_period,
            test_end_period=test_end_period,
            config=config,
            llm=llm,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            checkpoint_dir=checkpoint_dir,
            shared_gave_predictor=shared_gave_predictor,
            shared_embedding_model=shared_embedding_model,
            shared_gpu_accelerator=shared_gpu_accelerator,
            shared_advertiser_groups=shared_advertiser_groups,
            shared_advertiser_to_group=shared_advertiser_to_group,
            use_cumulative_chromadb=True  # 使用累积ChromaDB
        )
        
        all_results.append(result)
        
        # 实时保存结果到CSV
        df = pd.DataFrame(all_results)
        df.to_csv(output_file, index=False)
        print(f"💾 结果已保存到 {output_file}\n", flush=True)
    
    overall_elapsed = time.time() - overall_start
    
    # 📊 输出最终统计
    print("\n" + "="*80)
    print("📊 渐进式测试完成")
    print("="*80)
    print(f"总耗时: {overall_elapsed/60:.1f} 分钟 ({overall_elapsed/3600:.2f} 小时)")
    
    successful = [r for r in all_results if r.get('success')]
    failed = [r for r in all_results if not r.get('success')]
    
    print(f"成功: {len(successful)}/{len(all_results)}")
    print(f"失败: {len(failed)}")
    
    if successful:
        # 分析收敛趋势
        df = pd.DataFrame(successful)
        
        print(f"\n📈 性能趋势分析:")
        print(f"   初始测试性能 (Checkpoint Period 0):")
        print(f"     平均社会福利: {df.iloc[0]['avg_social_welfare']:.2f}")
        print(f"     平均平台收入: {df.iloc[0]['avg_platform_revenue']:.2f}")
        
        print(f"\n   最终测试性能 (Checkpoint Period {max_test_period}):")
        print(f"     平均社会福利: {df.iloc[-1]['avg_social_welfare']:.2f}")
        print(f"     平均平台收入: {df.iloc[-1]['avg_platform_revenue']:.2f}")
        
        print(f"\n   性能提升:")
        print(f"     社会福利提升: {(df.iloc[-1]['avg_social_welfare'] - df.iloc[0]['avg_social_welfare']):.2f} ({(df.iloc[-1]['avg_social_welfare'] / df.iloc[0]['avg_social_welfare'] - 1) * 100:.1f}%)")
        print(f"     平台收入提升: {(df.iloc[-1]['avg_platform_revenue'] - df.iloc[0]['avg_platform_revenue']):.2f} ({(df.iloc[-1]['avg_platform_revenue'] / df.iloc[0]['avg_platform_revenue'] - 1) * 100:.1f}%)")
        
        print(f"\n💾 详细结果已保存到: {output_file}")
        print(f"   可以用Excel或Python绘制收敛曲线")
    
    print("="*80 + "\n")
    
    return {
        'results': all_results,
        'successful': len(successful),
        'failed': len(failed),
        'total_time': overall_elapsed
    }


def main():
    parser = argparse.ArgumentParser(description="Incremental Testing - Observe Training Convergence")
    
    # 测试参数
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="Directory with training checkpoints")
    parser.add_argument('--max-test-period', type=int, default=49,
                       help="Maximum checkpoint period to test (0-based, default: 49)")
    parser.add_argument('--test-start-period', type=int, default=50,
                       help="Start period of test set (default: 50)")
    parser.add_argument('--test-end-period', type=int, default=59,
                       help="End period of test set (default: 59)")
    parser.add_argument('--output-file', type=str, default='incremental_test_results.csv',
                       help="Output CSV file for results")
    
    # GPU设置
    parser.add_argument('--use-gpu', action='store_true', help="Use GPU acceleration")
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=None,
                       help="GPU device IDs to use (e.g., --gpu-ids 0 1 2)")
    
    # 其他参数
    parser.add_argument('--timesteps', type=int, default=48, help="Number of timesteps per period")
    parser.add_argument('--use-parquet', action='store_true', help="Use Parquet format for faster I/O")
    parser.add_argument('--mock-llm', action='store_true', help="Use MockLLM instead of real LLM")
    
    args = parser.parse_args()
    
    # 创建配置（需要包含测试集的periods）
    config = TrainingConfig(
        n_delivery_periods=args.test_end_period + 1,  # 0-59，包含所有训练和测试periods
        n_timesteps=args.timesteps,
        use_parquet=args.use_parquet,
        enable_self_evolution=True
    )
    
    print(f"\n📊 测试配置:")
    print(f"   训练Checkpoints: Period 0 - {args.max_test_period}")
    print(f"   测试集: Period {args.test_start_period} - {args.test_end_period}")
    print(f"   Timesteps: {args.timesteps}")
    print(f"   Use Parquet: {args.use_parquet}")
    print(f"   Checkpoint Dir: {args.checkpoint_dir}")
    print(f"   Output File: {args.output_file}")
    print()
    
    # 运行渐进式测试
    asyncio.run(run_incremental_testing(
        config=config,
        use_real_llm=not args.mock_llm,
        use_gpu=args.use_gpu,
        gpu_ids=args.gpu_ids,
        checkpoint_dir=args.checkpoint_dir,
        max_test_period=args.max_test_period,
        test_start_period=args.test_start_period,
        test_end_period=args.test_end_period,
        output_file=args.output_file
    ))


if __name__ == "__main__":
    main()
