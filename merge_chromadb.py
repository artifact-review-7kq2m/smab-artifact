#!/usr/bin/env python3
"""
合并ChromaDB脚本 - 将训练时的独立ChromaDB合并为一个供测试使用

训练时：每个period使用独立ChromaDB（避免SQLite锁竞争）
   - checkpoints/chroma_db_period_0/
   - checkpoints/chroma_db_period_1/
   - ...
   - checkpoints/chroma_db_period_59/

测试时：需要合并为一个ChromaDB
   - checkpoints/chroma_db_merged/
"""

import os
import sys
import shutil
from pathlib import Path
import chromadb
from tqdm import tqdm


def merge_chromadb_periods(
    checkpoint_dir: str = "checkpoints",
    n_periods: int = 60,
    output_dir: str = None,
    force: bool = False,
):
    """
    合并所有period的ChromaDB
    
    Args:
        checkpoint_dir: checkpoints目录
        n_periods: period数量
        output_dir: 输出目录（默认为checkpoint_dir/chroma_db_merged）
    """
    checkpoint_path = Path(checkpoint_dir)
    
    if output_dir is None:
        output_dir = str(checkpoint_path / "chroma_db_merged")
    
    print("\n" + "="*80)
    print("🔗 ChromaDB合并工具")
    print("="*80)
    print(f"输入目录: {checkpoint_dir}")
    print(f"Period数量: {n_periods}")
    print(f"输出目录: {output_dir}")
    print("="*80 + "\n")
    
    # 创建输出目录
    output_path = Path(output_dir)
    if output_path.exists():
        if force:
            shutil.rmtree(output_dir)
            print(f"✓ 已删除旧目录")
        else:
            response = input(f"⚠️  输出目录已存在: {output_dir}\n是否删除并重新创建? (y/N): ")
            if response.lower() == 'y':
                shutil.rmtree(output_dir)
                print(f"✓ 已删除旧目录")
            else:
                print("❌ 取消合并")
                return
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建输出ChromaDB客户端
    output_client = chromadb.PersistentClient(path=output_dir)
    
    # 三类agent的collection
    agent_types = ["balance", "bar", "bidding"]
    
    # 为每个agent type创建合并后的collection
    merged_collections = {}
    for agent_type in agent_types:
        collection_name = f"reasoning_bank_{agent_type}"
        merged_collections[agent_type] = output_client.get_or_create_collection(
            name=collection_name
        )
        print(f"✓ 创建合并collection: {collection_name}")
    
    print()
    
    # 统计信息
    total_items = {agent_type: 0 for agent_type in agent_types}
    
    # 遍历所有period
    for period_idx in tqdm(range(n_periods), desc="合并ChromaDB"):
        period_dir = checkpoint_path / f"chroma_db_period_{period_idx}"
        
        if not period_dir.exists():
            print(f"⚠️  Period {period_idx} 的ChromaDB不存在: {period_dir}")
            continue
        
        # 打开该period的ChromaDB
        try:
            period_client = chromadb.PersistentClient(path=str(period_dir))
            
            # 合并每个agent type的collection
            for agent_type in agent_types:
                collection_name = f"reasoning_bank_{agent_type}"
                
                try:
                    period_collection = period_client.get_collection(name=collection_name)
                    
                    # 获取该collection的所有数据
                    count = period_collection.count()
                    if count == 0:
                        continue
                    
                    # 批量获取数据（ChromaDB限制每次最多获取一定数量）
                    batch_size = 1000
                    for offset in range(0, count, batch_size):
                        limit = min(batch_size, count - offset)
                        
                        # 获取数据
                        results = period_collection.get(
                            limit=limit,
                            offset=offset,
                            include=['embeddings', 'metadatas', 'documents']
                        )
                        
                        if not results['ids']:
                            continue
                        
                        # 生成新的全局唯一IDs（避免冲突）
                        new_ids = [
                            f"period{period_idx}_{id_}" 
                            for id_ in results['ids']
                        ]
                        
                        # 添加到合并后的collection
                        merged_collections[agent_type].add(
                            ids=new_ids,
                            embeddings=results['embeddings'],
                            metadatas=results['metadatas'],
                            documents=results['documents']
                        )
                        
                        total_items[agent_type] += len(new_ids)
                
                except Exception as e:
                    print(f"  ⚠️  Period {period_idx} - {agent_type}: {e}")
                    continue
        
        except Exception as e:
            print(f"  ⚠️  无法打开Period {period_idx}的ChromaDB: {e}")
            continue
    
    # 输出统计信息
    print("\n" + "="*80)
    print("📊 合并统计")
    print("="*80)
    for agent_type in agent_types:
        print(f"  {agent_type.capitalize()}Agent: {total_items[agent_type]:,} items")
    print(f"  总计: {sum(total_items.values()):,} items")
    print("="*80)
    print(f"\n✅ ChromaDB合并完成！")
    print(f"   输出路径: {output_dir}")
    print(f"   使用方法: 在测试时指定 --checkpoint-dir 为此路径")
    print("="*80 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="合并训练时的独立ChromaDB")
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help="checkpoints目录 (默认: checkpoints)")
    parser.add_argument('--periods', type=int, default=60,
                       help="period数量 (默认: 60)")
    parser.add_argument('--output', type=str, default=None,
                       help="输出目录 (默认: checkpoints/chroma_db_merged)")
    parser.add_argument('--force', action='store_true',
                       help="非交互模式：如果输出目录已存在则直接删除并重建")
    
    args = parser.parse_args()
    
    merge_chromadb_periods(
        checkpoint_dir=args.checkpoint_dir,
        n_periods=args.periods,
        output_dir=args.output,
        force=args.force,
    )
