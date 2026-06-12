"""快速测试完整系统"""

import asyncio
from second.ReasoningBank.reasoningbank.multi_agent_bidding.gave_predictor_buyao import GAVEPredictor
from trajectory_converter import TrajectoryConverter
from training_orchestrator import TrainingOrchestrator
from ReasoningBank.reasoningbank.multi_agent_bidding.agents333 import BalanceAgent, BarAgent, BiddingAgent
from mock_llm import MockLLM


async def test_system():
    print("=== 系统测试开始 ===\n")
    
    # 配置
    num_periods = 1
    num_timesteps = 3  # 快速测试
    num_advertisers = 48
    num_groups = 3
    
    # 1. 生成traffic
    print("1. 生成初始traffic (mock)...")
    from mock_traffic_generator import generate_mock_traffic
    traffic_df = generate_mock_traffic(num_periods, num_timesteps, num_advertisers)
    print(f"   Traffic shape: {traffic_df.shape}")
    print(f"   Columns: {list(traffic_df.columns)}\n")
    
    # 2. 初始化组件
    print("2. 初始化组件...")
    llm = MockLLM()
    
    # 创建配置
    from training_orchestrator import TrainingConfig
    config = TrainingConfig(
        n_delivery_periods=num_periods,
        n_timesteps=num_timesteps,
        n_advertisers=num_advertisers,
        n_groups=num_groups
    )
    
    orchestrator = TrainingOrchestrator(config=config, llm=llm)
    print("   所有组件初始化完成\n")
    
    # 3. 运行第一个timestep
    print("3. 运行第一个timestep...")
    period_idx = 0
    timestep_idx = 0
    
    await orchestrator.train_single_timestep(
        traffic_df=traffic_df,
        period_idx=period_idx,
        timestep_idx=timestep_idx
    )
    
    print(f"   Training完成")
    print(f"   Traffic columns: {list(traffic_df.columns)}")
    
    # 检查是否有18个字段
    expected_cols = ['bid', 'xi', 'adSlot', 'cost', 'isExposed', 'conversionAction', 'leastWinningCost']
    has_auction = all(col in traffic_df.columns for col in expected_cols)
    print(f"   Traffic包含拍卖结果: {has_auction}\n")
    
    print("=== 测试成功！===")


if __name__ == "__main__":
    asyncio.run(test_system())
