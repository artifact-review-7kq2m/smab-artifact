#!/usr/bin/env python3
"""
创建累积ChromaDB - 为渐进式测试准备

为每个checkpoint period创建累积的ChromaDB：
- chroma_db_cumulative_0: 只有Period 0的经验
- chroma_db_cumulative_1: Period 0-1的经验
- chroma_db_cumulative_2: Period 0-2的经验
- ...
- chroma_db_cumulative_49: Period 0-49的经验
"""

import os
import sys
import shutil
from pathlib import Path
import chromadb
from tqdm import tqdm


def merge_chromadb_cumulative(
    checkpoint_dir: str = "checkpoints",
    max_period: int = 49
):
    """
    创建累积ChromaDB
    
    Args:
        checkpoint_dir: checkpoints目录
        max_period: 最大period索引（默认49，即0-49共50个periods）
    """
    checkpoint_path = Path(checkpoint_dir)
    
    print("\n" + "="*80)
    print("🔗 创建累积ChromaDB - 为渐进式测试准备")
    print("="*80)
    print(f"输入目录: {checkpoint_dir}")
    print(f"Period范围: 0 - {max_period}")
    print(f"将创建: {max_period + 1} 个累积ChromaDB")
    print("="*80 + "\n")
    
    # Agent types
    agent_types = ["balance", "bar", "bidding"]
    
    # 为每个period创建累积ChromaDB
    for target_period in tqdm(range(max_period + 1), desc="创建累积ChromaDB"):
        output_dir = str(checkpoint_path / f"chroma_db_cumulative_{target_period}")
        
        # 如果已存在，跳过
        if Path(output_dir).exists():
            print(f"  ⏭  Period {target_period}: 已存在，跳过")
            continue
        
        # 创建输出目录
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 创建输出ChromaDB客户端
        output_client = chromadb.PersistentClient(path=output_dir)
        
        # 为每个agent type创建collection
        merged_collections = {}
        for agent_type in agent_types:
            collection_name = f"reasoning_bank_{agent_type}"
            merged_collections[agent_type] = output_client.get_or_create_collection(
                name=collection_name
            )
        
        # 统计信息
        total_items = {agent_type: 0 for agent_type in agent_types}
        
        # 合并period 0 到 target_period的所有ChromaDB
        for period_idx in range(target_period + 1):
            period_dir = checkpoint_path / f"chroma_db_period_{period_idx}"
            
            if not period_dir.exists():
                print(f"    ⚠️  Period {period_idx} 的ChromaDB不存在")
                continue
            
            try:
                period_client = chromadb.PersistentClient(path=str(period_dir))
                
                # 合并每个agent type的collection
                for agent_type in agent_types:
                    collection_name = f"reasoning_bank_{agent_type}"
                    
                    try:
                        period_collection = period_client.get_collection(name=collection_name)
                        count = period_collection.count()
                        
                        if count == 0:
                            continue
                        
                        # 批量获取数据
                        batch_size = 1000
                        for offset in range(0, count, batch_size):
                            limit = min(batch_size, count - offset)
                            
                            results = period_collection.get(
                                limit=limit,
                                offset=offset,
                                include=['embeddings', 'metadatas', 'documents']
                            )
                            
                            if not results['ids']:
                                continue
                            
                            # 生成全局唯一IDs
                            new_ids = [
                                f"period{period_idx}_{id_}" 
                                for id_ in results['ids']
                            ]
                            
                            # 添加到合并collection
                            merged_collections[agent_type].add(
                                ids=new_ids,
                                embeddings=results['embeddings'],
                                metadatas=results['metadatas'],
                                documents=results['documents']
                            )
                            
                            total_items[agent_type] += len(new_ids)
                    
                    except Exception as e:
                        pass  # 忽略单个collection的错误
            
            except Exception as e:
                pass  # 忽略单个period的错误
        
        # 输出该period的统计
        total = sum(total_items.values())
        if total > 0:
            print(f"  ✓ Period {target_period}: {total:,} items (balance:{total_items['balance']}, bar:{total_items['bar']}, bidding:{total_items['bidding']})")
    
    print("\n" + "="*80)
    print("✅ 累积ChromaDB创建完成！")
    print("="*80)
    print(f"输出位置: {checkpoint_dir}/chroma_db_cumulative_N/")
    print(f"测试时自动使用对应的累积ChromaDB")
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="创建累积ChromaDB用于渐进式测试")
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="checkpoints目录 (默认: checkpoints)")
    parser.add_argument('--max-period', type=int, default=49,
                       help="最大period索引 (默认: 49)")
    
    args = parser.parse_args()
    
    merge_chromadb_cumulative(
        checkpoint_dir=args.checkpoint_dir,
        max_period=args.max_period
    )
