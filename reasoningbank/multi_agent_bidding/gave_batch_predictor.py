"""
GAVE批量预测器包装器
为训练加速提供批量预测接口
"""

import numpy as np
from typing import List, Optional, Union


class GAVEBatchPredictor:
    """
    GAVE批量预测器包装器
    
    将单次预测接口扩展为批量预测，减少GPU调用开销
    适配现有的GAVEPredictor类
    """
    
    def __init__(self, base_predictor):
        """
        Args:
            base_predictor: 原始的GAVEPredictor实例
        """
        self.base_predictor = base_predictor
        
        # 检查基础预测器是否原生支持批量预测
        self.has_native_batch = hasattr(base_predictor, 'predict_batch')
    
    def predict(self, budget: float, cpa_constraint: float, state: np.ndarray) -> float:
        """
        单次预测（兼容接口）
        
        Args:
            budget: 预算
            cpa_constraint: CPA约束
            state: 状态向量
            
        Returns:
            预测的lambda值
        """
        return self.base_predictor.predict(budget, cpa_constraint, state)
    
    def predict_batch(
        self,
        budgets: List[float],
        cpa_constraints: List[float],
        states: List[np.ndarray]
    ) -> List[float]:
        """
        批量预测接口
        
        如果基础预测器支持批量预测，直接调用；否则使用优化的批处理逻辑
        
        Args:
            budgets: 预算列表
            cpa_constraints: CPA约束列表
            states: 状态向量列表
            
        Returns:
            预测的lambda值列表
        """
        if len(budgets) == 0:
            return []
        
        # 如果原生支持批量预测，直接调用
        if self.has_native_batch:
            return self.base_predictor.predict_batch(budgets, cpa_constraints, states)
        
        # 否则，使用优化的批处理逻辑
        # 策略1: 如果基础预测器支持numpy批量操作，转换输入
        if hasattr(self.base_predictor, 'model') and hasattr(self.base_predictor.model, 'predict'):
            try:
                # 尝试构建批量输入
                batch_size = len(budgets)
                
                # 准备输入特征（假设GAVE模型接受[budget, cpa, state]作为输入）
                # 注意：这里的实现需要根据实际的GAVEPredictor接口调整
                batch_inputs = []
                for i in range(batch_size):
                    # 根据实际模型输入格式构建
                    input_features = np.concatenate([
                        [budgets[i], cpa_constraints[i]],
                        states[i]
                    ])
                    batch_inputs.append(input_features)
                
                batch_inputs = np.array(batch_inputs)
                
                # 批量预测
                predictions = self.base_predictor.model.predict(batch_inputs, verbose=0)
                
                # 转换为列表
                if isinstance(predictions, np.ndarray):
                    return predictions.flatten().tolist()
                else:
                    return [float(p) for p in predictions]
                    
            except Exception as e:
                print(f"  [WARNING] Batch prediction failed: {e}, falling back to loop")
                pass
        
        # 策略2: 降级为循环预测（但在一次函数调用中完成，减少Python层开销）
        results = []
        for budget, cpa, state in zip(budgets, cpa_constraints, states):
            try:
                lambda_val = self.base_predictor.predict(budget, cpa, state)
                results.append(lambda_val)
            except Exception as e:
                print(f"  [WARNING] Single prediction failed: {e}, using default value 0.0")
                results.append(0.0)
        
        return results
    
    def __getattr__(self, name):
        """
        代理其他方法到基础预测器
        """
        return getattr(self.base_predictor, name)


def create_batch_predictor(base_predictor) -> GAVEBatchPredictor:
    """
    创建批量预测器的工厂函数
    
    Args:
        base_predictor: 原始的GAVEPredictor实例
        
    Returns:
        包装后的批量预测器
    """
    return GAVEBatchPredictor(base_predictor)
