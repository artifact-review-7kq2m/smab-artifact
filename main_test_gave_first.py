#!/usr/bin/env python3
"""
GAVE Baseline 测试脚本
让48个广告主独立使用 GAVE 方法进行出价（不经过RL与大语言模型）
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import sys
import argparse
import asyncio
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 导入 ReasoningBank 相关的组件
from reasoningbank.multi_agent_bidding.training_orchestrator11 import TrainingOrchestrator, TrainingConfig
from reasoningbank.multi_agent_bidding.gave_integration import GAVEPredictor

class DummyObject:
    pass

class GAVETestingOrchestrator(TrainingOrchestrator):
    def __init__(self, config: TrainingConfig, **kwargs):
        dummy = DummyObject()
        super().__init__(
            config=config, 
            llm=None, 
            use_gpu=kwargs.get('use_gpu', False),
            gpu_ids=kwargs.get('gpu_ids', None),
            shared_gave_predictor=kwargs.get('shared_gave_predictor', None),
            shared_embedding_model=dummy,
            shared_gpu_accelerator=kwargs.get('shared_gpu_accelerator', None),
            shared_reasoning_banks={'balance': dummy, 'bar': dummy, 'bidding': dummy},
            shared_advertiser_groups=kwargs.get('shared_advertiser_groups', None),
            shared_advertiser_to_group=kwargs.get('shared_advertiser_to_group', None),
            training_mode=False
        )
        
    def _init_agents(self):
        # 清空所有的智能体
        self.balance_agent = None
        self.bar_agents = {}
        self.bidding_agents = {}

    async def _agents_decide(
        self,
        group_states: dict,
        lambda_base: dict,
        timestep_idx: int
    ):
        # 禁用 RL 层的修正，完全回归原版 GAVE 的 lambda 出价结果
        # alpha_t, beta_t, gamma_t 全部置零，使得调整系数为 1.0 (即不调整)
        alpha_t = 0.0
        beta_t = {g: 0.0 for g in range(self.config.n_groups)}
        gamma_t = {g: 0.0 for g in range(self.config.n_groups)}
        return alpha_t, beta_t, gamma_t

    async def _agents_evolve(self, *args, **kwargs):
        pass
        
    async def _agents_evolve_batch(self, *args, **kwargs):
        pass


async def main():
    parser = argparse.ArgumentParser(description="GAVE Baseline Testing")
    parser.add_argument('--test-mode', action='store_true', help="Ignored, but provided for compatibility")
    parser.add_argument('--periods', type=int, default=60, help="Number of delivery periods")
    parser.add_argument('--start-period', type=int, default=50, help="Start from this period")
    parser.add_argument('--gpu-ids', type=int, nargs='+', default=None)
    parser.add_argument('--use-gpu', action='store_true')
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"🚀 Started GAVE Baseline Evaluation (ReasoningBank Env)")
    print(f"   Test Set: Period {args.start_period} to {args.periods - 1}")
    print(f"{'='*60}\n")
    
    # 强制让每个广告主自成一组
    n_advertisers = 48
    n_groups = 48
    
    shared_advertiser_groups = {f"group_{i}": [i] for i in range(n_advertisers)}
    shared_advertiser_to_group = {i: i for i in range(n_advertisers)}

    config = TrainingConfig(
        n_delivery_periods=args.periods,
        n_timesteps=48,
        n_advertisers=n_advertisers,
        n_groups=n_groups,
        trajectory_dir='data/trajectory_gave_baseline'
    )
    
    print("⏳ Loading GAVE model...")
    gave_predictor = GAVEPredictor()
    
    accelerator = None
    if args.use_gpu:
        try:
            from reasoningbank.multi_agent_bidding.gpu_accelerator import GPUAccelerator
            accelerator = GPUAccelerator(gpu_ids=args.gpu_ids)
        except Exception as e:
            print(f"⚠️ Failed to init GPU Accelerator: {e}")

    orchestrator = GAVETestingOrchestrator(
        config=config,
        use_gpu=args.use_gpu,
        gpu_ids=args.gpu_ids,
        shared_gave_predictor=gave_predictor,
        shared_gpu_accelerator=accelerator,
        shared_advertiser_groups=shared_advertiser_groups,
        shared_advertiser_to_group=shared_advertiser_to_group
    )

    test_end_period = args.periods - 1
    
    results = []
    
    for test_period in range(args.start_period, test_end_period + 1):
        print(f"Testing on Period {test_period}...")
        
        # 执行测试
        await orchestrator.train_delivery_period(period_idx=test_period)
        
        sw = orchestrator.total_social_welfare
        pr = orchestrator.total_platform_revenue
        
        print(f"  [Period {test_period}] Social Welfare: {sw:.2f}, Platform Revenue: {pr:.2f}")
        results.append({"period": test_period, "SW": sw, "PR": pr})
        
        # Reset orchestrator memory for the next period 
        orchestrator.total_social_welfare = 0.0
        orchestrator.total_platform_revenue = 0.0

    # Summary
    print(f"\n{'='*60}")
    print(f"✅ GAVE Baseline Evaluation Completed")
    if results:
        avg_sw = sum(r["SW"] for r in results) / len(results)
        avg_pr = sum(r["PR"] for r in results) / len(results)
        print(f"  Average Social Welfare: {avg_sw:.2f}")
        print(f"  Average Platform Revenue: {avg_pr:.2f}")
    print(f"{'='*60}\n")
    
    # Save output summary
    os.makedirs('results', exist_ok=True)
    with open('results/gave_baseline_results.json', 'w') as f:
        json.dump({
            "test_range": f"{args.start_period}-{test_end_period}",
            "average_social_welfare": avg_sw if results else 0,
            "average_platform_revenue": avg_pr if results else 0,
            "period_results": results
        }, f, indent=2)

if __name__ == "__main__":
    asyncio.run(main())
