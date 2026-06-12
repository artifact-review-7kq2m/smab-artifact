#!/usr/bin/env python3
"""
创建累积Checkpoint - 为渐进式测试准备

为每个period创建累积的checkpoint：
- checkpoint_cumulative_0: 只有Period 0的训练结果
- checkpoint_cumulative_1: Period 0-1的累积训练结果
- checkpoint_cumulative_2: Period 0-2的累积训练结果
- ...
- checkpoint_cumulative_49: Period 0-49的累积训练结果
"""

import pickle
import json
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict


def merge_checkpoint_cumulative(
    checkpoint_dir: str = "checkpoints",
    max_period: int = 49
):
    """
    创建累积Checkpoint
    
    Args:
        checkpoint_dir: checkpoints目录
        max_period: 最大period索引（默认49，即0-49共50个periods）
    """
    checkpoint_path = Path(checkpoint_dir)
    
    print("\n" + "="*80)
    print("🔗 创建累积Checkpoint - 为渐进式测试准备")
    print("="*80)
    print(f"输入目录: {checkpoint_dir}")
    print(f"Period范围: 0 - {max_period}")
    print(f"将创建: {max_period + 1} 个累积Checkpoint")
    print("="*80 + "\n")
    
    # 为每个period创建累积checkpoint
    for target_period in tqdm(range(max_period + 1), desc="创建累积Checkpoint"):
        output_pkl = checkpoint_path / f"checkpoint_cumulative_{target_period}.pkl"
        output_json = checkpoint_path / f"checkpoint_cumulative_{target_period}.json"
        
        # 如果已存在，跳过
        if output_pkl.exists() and output_json.exists():
            print(f"  ⏭  Period {target_period}: 已存在，跳过")
            continue
        
        # 累积数据
        cumulative_data = {
            'period_idx': target_period,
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
        
        # 统计信息
        stats = {
            'social_welfare': [],
            'platform_revenue': [],
            'training_history_count': 0
        }
        
        # 合并period 0 到 target_period的所有checkpoint
        for period_idx in range(target_period + 1):
            checkpoint_file = checkpoint_path / f"checkpoint_period_{period_idx}.pkl"
            
            if not checkpoint_file.exists():
                print(f"    ⚠️  Period {period_idx} 的checkpoint不存在")
                continue
            
            try:
                # 加载该period的checkpoint
                with open(checkpoint_file, 'rb') as f:
                    period_data = pickle.load(f)
                
                # 累加指标
                cumulative_data['total_social_welfare'] += period_data['total_social_welfare']
                cumulative_data['total_platform_revenue'] += period_data['total_platform_revenue']
                stats['social_welfare'].append(period_data['total_social_welfare'])
                stats['platform_revenue'].append(period_data['total_platform_revenue'])
                
                # 合并training_history
                cumulative_data['training_history'].extend(period_data['training_history'])
                stats['training_history_count'] += len(period_data['training_history'])
                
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
            
            except Exception as e:
                print(f"    ⚠️  无法加载Period {period_idx}的checkpoint: {e}")
                continue
        
        # 保存累积checkpoint
        with open(output_pkl, 'wb') as f:
            pickle.dump(cumulative_data, f)
        
        # 计算统计信息并保存JSON
        import numpy as np
        
        # 计算决策参数统计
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
        
        with open(output_json, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        # 输出统计
        total_history = len(cumulative_data['training_history'])
        total_welfare = cumulative_data['total_social_welfare']
        total_revenue = cumulative_data['total_platform_revenue']
        
        print(f"  ✓ Period {target_period}: SW={total_welfare:.2f}, PR={total_revenue:.2f}, History={total_history}")
    
    print("\n" + "="*80)
    print("✅ 累积Checkpoint创建完成！")
    print("="*80)
    print(f"输出位置: {checkpoint_dir}/checkpoint_cumulative_N.pkl")
    print(f"测试时自动使用对应的累积Checkpoint")
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="创建累积Checkpoint用于渐进式测试")
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="checkpoints目录 (默认: checkpoints)")
    parser.add_argument('--max-period', type=int, default=49,
                       help="最大period索引 (默认: 49)")
    
    args = parser.parse_args()
    
    merge_checkpoint_cumulative(
        checkpoint_dir=args.checkpoint_dir,
        max_period=args.max_period
    )
