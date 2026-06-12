#!/usr/bin/env python3
"""
增量合并Checkpoint并测试 - 观察训练收敛过程

逐步累积方式：
1. cumulative_0 = period_0 → 测试
2. cumulative_1 = cumulative_0 + period_1 → 测试
3. cumulative_2 = cumulative_1 + period_2 → 测试
...
"""

import pickle
import json
import asyncio
from pathlib import Path
from tqdm import tqdm
import numpy as np
from datetime import datetime

# 导入测试函数
from main_test_incremental import test_single_checkpoint
from reasoningbank.multi_agent_bidding.training_orchestrator import TrainingOrchestrator, TrainingConfig


async def merge_one_checkpoint(
    previous_cumulative_file: Path,
    new_period_file: Path,
    output_cumulative_file: Path,
    output_json_file: Path,
    target_period: int
):
    """
    增量合并：cumulative_N = cumulative_(N-1) + period_N
    
    Args:
        previous_cumulative_file: 上一个累积checkpoint (cumulative_N-1.pkl)
        new_period_file: 新的period checkpoint (checkpoint_period_N.pkl)
        output_cumulative_file: 输出的累积checkpoint (cumulative_N.pkl)
        output_json_file: 输出的JSON元数据 (cumulative_N.json)
        target_period: 目标period索引
    """
    # 加载上一个累积checkpoint（如果是period 0则创建新的）
    if previous_cumulative_file.exists():
        with open(previous_cumulative_file, 'rb') as f:
            cumulative_data = pickle.load(f)
    else:
        # Period 0 - 初始化空累积数据
        cumulative_data = {
            'period_idx': -1,  # 将被更新为0
            'total_social_welfare': 0.0,
            'total_platform_revenue': 0.0,
            'training_history': [],
            'balance_agent': {
                'decision_history': [],
                'best_experiences': []
            },
            'bar_agents': {
                '0': {'memory': [], 'decision_history': [], 'best_experiences': []},
                '1': {'memory': [], 'decision_history': [], 'best_experiences': []},
                '2': {'memory': [], 'decision_history': [], 'best_experiences': []}
            },
            'bidding_agents': {
                '0': {'memory': [], 'decision_history': [], 'best_experiences': []},
                '1': {'memory': [], 'decision_history': [], 'best_experiences': []},
                '2': {'memory': [], 'decision_history': [], 'best_experiences': []}
            }
        }
    
    # 加载新的period checkpoint
    if not new_period_file.exists():
        raise FileNotFoundError(f"Period {target_period} checkpoint不存在: {new_period_file}")
    
    with open(new_period_file, 'rb') as f:
        period_data = pickle.load(f)
    
    # 增量合并
    cumulative_data['period_idx'] = target_period
    cumulative_data['total_social_welfare'] += period_data['total_social_welfare']
    cumulative_data['total_platform_revenue'] += period_data['total_platform_revenue']
    cumulative_data['training_history'].extend(period_data['training_history'])
    
    # 合并BalanceAgent
    balance_data = period_data['balance_agent']
    cumulative_data['balance_agent']['decision_history'].extend(
        balance_data.get('decision_history', [])
    )
    cumulative_data['balance_agent']['best_experiences'].extend(
        balance_data.get('best_experiences', [])
    )
    
    # 合并BarAgents
    for group_id in ['0', '1', '2']:
        if group_id in period_data['bar_agents']:
            bar_data = period_data['bar_agents'][group_id]
            cumulative_data['bar_agents'][group_id]['memory'].extend(
                bar_data.get('memory', [])
            )
            cumulative_data['bar_agents'][group_id]['decision_history'].extend(
                bar_data.get('decision_history', [])
            )
            cumulative_data['bar_agents'][group_id]['best_experiences'].extend(
                bar_data.get('best_experiences', [])
            )
    
    # 合并BiddingAgents
    for group_id in ['0', '1', '2']:
        if group_id in period_data['bidding_agents']:
            bidding_data = period_data['bidding_agents'][group_id]
            cumulative_data['bidding_agents'][group_id]['memory'].extend(
                bidding_data.get('memory', [])
            )
            cumulative_data['bidding_agents'][group_id]['decision_history'].extend(
                bidding_data.get('decision_history', [])
            )
            cumulative_data['bidding_agents'][group_id]['best_experiences'].extend(
                bidding_data.get('best_experiences', [])
            )
    
    # 保存累积checkpoint
    with open(output_cumulative_file, 'wb') as f:
        pickle.dump(cumulative_data, f)
    
    # 计算统计信息并保存JSON
    all_alpha = []
    all_beta = []
    all_gamma = []
    all_tau = []
    
    for h in cumulative_data['training_history']:
        if 'alpha_t' in h:
            all_alpha.append(h['alpha_t'])
        if 'tau_t' in h:
            all_tau.append(h['tau_t'])
        
        beta = h.get('beta_t', {})
        gamma = h.get('gamma_t', {})
        if isinstance(beta, dict):
            all_beta.extend(beta.values())
        if isinstance(gamma, dict):
            all_gamma.extend(gamma.values())
    
    json_data = {
        'period_idx': target_period,
        'num_periods': target_period + 1,
        'total_social_welfare': cumulative_data['total_social_welfare'],
        'total_platform_revenue': cumulative_data['total_platform_revenue'],
        'num_training_history': len(cumulative_data['training_history']),
        'balance_agent_decision_count': len(cumulative_data['balance_agent']['decision_history']),
        'bar_agents_decision_count': {
            k: len(v['decision_history']) 
            for k, v in cumulative_data['bar_agents'].items()
        },
        'bidding_agents_decision_count': {
            k: len(v['decision_history']) 
            for k, v in cumulative_data['bidding_agents'].items()
        },
        'avg_alpha': float(np.mean(all_alpha)) if all_alpha else 0.0,
        'avg_beta': float(np.mean(all_beta)) if all_beta else 0.0,
        'avg_gamma': float(np.mean(all_gamma)) if all_gamma else 0.0,
        'avg_tau': float(np.mean(all_tau)) if all_tau else 0.0
    }
    
    with open(output_json_file, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    return json_data


async def run_merge_and_test(
    checkpoint_dir: str = "checkpoints",
    max_period: int = 49,
    test_start_period: int = 50,
    test_end_period: int = 59,
    n_timesteps: int = 48,
    use_parquet: bool = True,
    skip_existing: bool = True,
    test_every_n: int = 1  # 每N个period测试一次
):
    """
    增量合并Checkpoint并测试
    
    流程：
    1. cumulative_0 = period_0 → 测试
    2. cumulative_1 = cumulative_0 + period_1 → 测试
    3. cumulative_2 = cumulative_1 + period_2 → 测试
    ...
    """
    checkpoint_path = Path(checkpoint_dir)
    
    print("\n" + "="*80)
    print("🔗 增量合并Checkpoint并测试 - 观察训练收敛")
    print("="*80)
    print(f"训练Period范围: 0 - {max_period} (共{max_period + 1}个periods)")
    print(f"测试Period范围: {test_start_period} - {test_end_period}")
    print(f"测试频率: 每{test_every_n}个period测试一次")
    print(f"跳过已存在: {skip_existing}")
    print("="*80 + "\n")
    
    # 创建配置
    config = TrainingConfig(
        n_delivery_periods=test_end_period + 1,  # 包含所有训练和测试periods
        n_timesteps=n_timesteps,
        use_parquet=use_parquet,
        enable_self_evolution=True
    )
    
    # 初始化共享组件（只需要一次）
    print("🔧 初始化共享组件...")
    
    # GPU配置
    use_gpu = True
    gpu_ids = [0, 1, 2, 3]
    
    # 1. GAVE预测器
    from reasoningbank.multi_agent_bidding.gave_integration import GAVEPredictor
    shared_gave_predictor = GAVEPredictor()
    print("✓ GAVE模型加载完成")
    
    # 2. Embedding模型
    shared_embedding_model = None
    try:
        from sentence_transformers import SentenceTransformer
        device = f'cuda:{gpu_ids[0]}' if use_gpu and gpu_ids else 'cpu'
        shared_embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        if device != 'cpu':
            shared_embedding_model.half()
        print(f"✓ Embedding模型加载完成 ({device})")
    except Exception as e:
        print(f"⚠️ Embedding模型加载失败: {e}")
    
    # 3. GPU加速器
    shared_gpu_accelerator = None
    if use_gpu:
        try:
            from reasoningbank.multi_agent_bidding.gpu_accelerator import GPUAccelerator
            shared_gpu_accelerator = GPUAccelerator(gpu_ids=gpu_ids)
            print("✓ GPU加速器初始化完成")
        except Exception as e:
            print(f"⚠️ GPU加速器初始化失败: {e}")
    
    # 4. 广告主分组
    shared_advertiser_groups = None
    shared_advertiser_to_group = None
    try:
        import json
        with open(config.grouping_file, 'r') as f:
            shared_advertiser_groups = json.load(f)
        
        shared_advertiser_to_group = {}
        for group_idx, (group_name, advertisers) in enumerate(shared_advertiser_groups.items()):
            for adv_id in advertisers:
                shared_advertiser_to_group[adv_id] = str(group_idx)
        print("✓ 广告主分组加载完成")
    except Exception as e:
        print(f"⚠️ 广告主分组加载失败: {e}")
        # 使用默认分组
        shared_advertiser_groups = {'0': [], '1': [], '2': []}
        shared_advertiser_to_group = {}
    
    print("✓ 共享组件初始化完成\n")
    
    # LLM（测试模式不需要）
    llm = None
    
    # 结果记录
    results = []
    
    # 逐步合并并测试
    for target_period in range(max_period + 1):
        print(f"\n{'='*80}")
        print(f"📦 Period {target_period} / {max_period}")
        print(f"{'='*80}")
        
        # 文件路径
        if target_period == 0:
            previous_cumulative_file = checkpoint_path / "dummy.pkl"  # 不存在，会创建新的
        else:
            previous_cumulative_file = checkpoint_path / f"checkpoint_cumulative_{target_period - 1}.pkl"
        
        new_period_file = checkpoint_path / f"checkpoint_period_{target_period}.pkl"
        output_cumulative_file = checkpoint_path / f"checkpoint_cumulative_{target_period}.pkl"
        output_json_file = checkpoint_path / f"checkpoint_cumulative_{target_period}.json"
        
        # 检查是否跳过
        if skip_existing and output_cumulative_file.exists() and output_json_file.exists():
            print(f"  ⏭  累积checkpoint已存在，跳过合并")
            with open(output_json_file, 'r') as f:
                json_data = json.load(f)
        else:
            # 增量合并
            print(f"  🔗 合并: cumulative_{target_period - 1 if target_period > 0 else 'new'} + period_{target_period}")
            try:
                json_data = await merge_one_checkpoint(
                    previous_cumulative_file=previous_cumulative_file,
                    new_period_file=new_period_file,
                    output_cumulative_file=output_cumulative_file,
                    output_json_file=output_json_file,
                    target_period=target_period
                )
                print(f"  ✓ 合并完成: SW={json_data['total_social_welfare']:.2f}, "
                      f"PR={json_data['total_platform_revenue']:.2f}, "
                      f"History={json_data['num_training_history']}")
            except Exception as e:
                print(f"  ❌ 合并失败: {e}")
                continue
        
        # 测试（根据频率）
        if target_period % test_every_n == 0 or target_period == max_period:
            print(f"\n  🧪 开始测试 (Period {test_start_period}-{test_end_period})...")
            try:
                test_result = await test_single_checkpoint(
                    test_round=target_period,
                    last_period=target_period,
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
                    use_cumulative_chromadb=False  # ChromaDB暂时不用累积的
                )
                
                # 记录结果
                result_entry = {
                    'period': target_period,
                    'num_periods': target_period + 1,
                    'training_sw': json_data['total_social_welfare'],
                    'training_pr': json_data['total_platform_revenue'],
                    'test_result': test_result
                }
                results.append(result_entry)
                
                if test_result['success']:
                    print(f"  ✓ 测试完成: "
                          f"Avg SW={test_result['avg_social_welfare']:.2f}, "
                          f"Avg PR={test_result['avg_platform_revenue']:.2f}")
                else:
                    print(f"  ❌ 测试失败: {test_result.get('error', 'Unknown')}")
            
            except Exception as e:
                print(f"  ❌ 测试异常: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"  ⏭  跳过测试 (测试频率={test_every_n})")
    
    # 保存所有结果
    results_file = checkpoint_path / f"incremental_test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*80)
    print("✅ 增量合并和测试完成！")
    print("="*80)
    print(f"结果文件: {results_file}")
    print("="*80 + "\n")
    
    # 打印收敛趋势
    print("\n📊 训练收敛趋势:")
    print("-" * 80)
    print(f"{'Period':<10} {'训练SW':<15} {'训练PR':<15} {'测试SW':<15} {'测试PR':<15}")
    print("-" * 80)
    for r in results:
        if r['test_result']['success']:
            print(f"{r['period']:<10} "
                  f"{r['training_sw']:<15.2f} "
                  f"{r['training_pr']:<15.2f} "
                  f"{r['test_result']['avg_social_welfare']:<15.2f} "
                  f"{r['test_result']['avg_platform_revenue']:<15.2f}")
    print("-" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="增量合并Checkpoint并测试")
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="checkpoints目录 (默认: checkpoints)")
    parser.add_argument('--max-period', type=int, default=49,
                       help="最大训练period索引 (默认: 49)")
    parser.add_argument('--test-start', type=int, default=50,
                       help="测试起始period (默认: 50)")
    parser.add_argument('--test-end', type=int, default=59,
                       help="测试结束period (默认: 59)")
    parser.add_argument('--timesteps', type=int, default=48,
                       help="每个period的timesteps (默认: 48)")
    parser.add_argument('--use-parquet', action='store_true',
                       help="使用Parquet格式数据")
    parser.add_argument('--test-every-n', type=int, default=1,
                       help="每N个period测试一次 (默认: 1)")
    parser.add_argument('--no-skip-existing', action='store_true',
                       help="不跳过已存在的累积checkpoint")
    
    args = parser.parse_args()
    
    asyncio.run(run_merge_and_test(
        checkpoint_dir=args.checkpoint_dir,
        max_period=args.max_period,
        test_start_period=args.test_start,
        test_end_period=args.test_end,
        n_timesteps=args.timesteps,
        use_parquet=args.use_parquet,
        skip_existing=not args.no_skip_existing,
        test_every_n=args.test_every_n
    ))
