import os
# 设置HuggingFace离线模式，避免连接huggingface.co
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import abc
import chromadb
from typing import List, Dict, Optional
from pathlib import Path
import uuid
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class MemoryBackend(abc.ABC):
    """Abstract base class for memory backends."""

    @abc.abstractmethod
    def add(self, items: List[Dict]):
        """Adds a list of memory items to the backend."""
        raise NotImplementedError

    @abc.abstractmethod
    def query(self, query_embedding: List[float], k: int) -> List[Dict]:
        """Queries the backend for the k most similar items."""
        raise NotImplementedError

class ChromaMemoryBackend(MemoryBackend):
    """A memory backend that uses ChromaDB for storage.
    
    支持为不同智能体类型创建独立的collection，实现知识隔离。
    """

    def __init__(self, collection_name: str = "reasoning_bank", persist_directory: str = "./chroma_db", agent_type: Optional[str] = None):
        """
        初始化ChromaMemoryBackend
        
        Args:
            collection_name: collection基础名称
            persist_directory: 持久化目录
            agent_type: 智能体类型 (如 'balance', 'bar', 'bidding')，
                       如果指定，将创建独立的collection: {collection_name}_{agent_type}
        """
        # 使用持久化客户端,将记忆保存到磁盘
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.agent_type = agent_type
        
        # 如果指定了agent_type，创建专属的collection
        if agent_type:
            full_collection_name = f"{collection_name}_{agent_type}"
        else:
            full_collection_name = collection_name
            
        self.collection = self.client.get_or_create_collection(name=full_collection_name)
        self.collection_name = full_collection_name

    def add(self, items: List[Dict]):
        """
        Adds a list of memory items to the ChromaDB collection.

        Each item is a dictionary that should contain:
        - embedding: The embedding of the memory item.
        - metadata: A dictionary with title, description, and content.
        - document: The content of the memory item.
        """
        self.collection.add(
            ids=[str(uuid.uuid4()) for _ in items],
            embeddings=[item["embedding"] for item in items],
            metadatas=[item["metadata"] for item in items],
            documents=[item["document"] for item in items],
        )

    def query(self, query_embedding: List[float], k: int) -> List[Dict]:
        """
        Queries the ChromaDB collection for the k most similar items.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["metadatas", "documents", "distances"],
        )
        # The query returns a list of lists for metadatas, one for each query embedding.
        # Since we only pass one embedding, we take the first list of results.
        metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
        documents = results.get("documents", [[]])[0] if results.get("documents") else []
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        enriched = []
        for idx, metadata in enumerate(metadatas):
            item = dict(metadata or {})
            if idx < len(documents):
                item["document"] = documents[idx]
            if idx < len(distances):
                item["distance"] = distances[idx]
                try:
                    item["similarity"] = 1.0 - float(distances[idx])
                except (TypeError, ValueError):
                    pass
            enriched.append(item)
        return enriched
    
    def count(self) -> int:
        """返回ChromaDB中的记忆总数"""
        return self.collection.count()

class JSONMemoryBackend(MemoryBackend):
    """A simple memory backend that stores memories in a JSON file.
    
    支持为不同智能体类型创建独立的JSON文件，实现知识隔离。
    """

    def __init__(self, filepath: str, agent_type: Optional[str] = None):
        """
        初始化JSONMemoryBackend
        
        Args:
            filepath: JSON文件基础路径
            agent_type: 智能体类型 (如 'balance', 'bar', 'bidding')，
                       如果指定，将创建独立的文件: {filepath}_{agent_type}.json
        """
        self.agent_type = agent_type
        
        # 如果指定了agent_type，创建专属的文件
        if agent_type:
            # 插入agent_type在文件扩展名之前
            path_obj = Path(filepath)
            self.filepath = str(path_obj.parent / f"{path_obj.stem}_{agent_type}{path_obj.suffix}")
        else:
            self.filepath = filepath
            
        self.data = self._load()

    def _load(self) -> List[Dict]:
        try:
            with open(self.filepath, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return []

    def _save(self):
        # 转换 numpy 数组为列表以便 JSON 序列化
        serializable_data = []
        for item in self.data:
            serializable_item = {}
            for key, value in item.items():
                if isinstance(value, np.ndarray):
                    serializable_item[key] = value.tolist()
                else:
                    serializable_item[key] = value
            serializable_data.append(serializable_item)
        
        with open(self.filepath, 'w') as f:
            json.dump(serializable_data, f)

    def add(self, items: List[Dict]):
        self.data.extend(items)
        self._save()

    def query(self, query_embedding: List[float], k: int) -> List[Dict]:
        """
        Queries the JSON file for the k most similar items using cosine similarity.
        """
        if not self.data:
            return []

        embeddings = np.array([item['embedding'] for item in self.data])
        query_embedding = np.array(query_embedding).reshape(1, -1)

        similarities = cosine_similarity(query_embedding, embeddings)[0]

        # Get the indices of the top k most similar items
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        return [self.data[i]['metadata'] for i in top_k_indices]
