"""
GAVE模型集成
用于预测基准出价参数 λ_base

GAVE (Generative Auto-Bidding with Value-Guided Explorations) 是一个基于决策变换器的出价模型。
本模块负责加载 GAVE 模型并调用其出价策略，为 ReasoningBank 提供基准出价参数。
"""

import sys
import os
import numpy as np
from typing import Dict, List, Optional, Tuple
import pandas as pd
import pickle
import logging
from threading import Lock
from pathlib import Path

# Add the GAVE code path. Reviewers can override this when reproducing the
# artifact from a clean checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAVE_CODE_PATH = os.environ.get(
    "GAVE_CODE_PATH",
    str(PROJECT_ROOT.parent / "GAVE" / "code"),
)
if GAVE_CODE_PATH not in sys.path:
    sys.path.insert(0, GAVE_CODE_PATH)

# 获取logger
logger = logging.getLogger(__name__)


class GAVEPredictor:
    """
    GAVE模型预测器
    
    使用训练好的 GAVE 模型（Decision Transformer）来预测出价基准参数 lambda_base。
    lambda_base 定义为：bid = lambda_base * pValue
    """
    
    def __init__(
        self,
        model_time: str = "20250714180352",
        model_name: str = "1600.pt",
        gave_code_path: str = GAVE_CODE_PATH,
        device: Optional[str] = None,
    ):
        """
        初始化 GAVE 预测器，加载训练好的模型
        
        Args:
            model_time: GAVE模型训练时间标识（如 "20250714235125"）
            model_name: GAVE模型文件名（如 "1000.pt"）
            gave_code_path: GAVE代码路径
            
        Raises:
            RuntimeError: 如果模型加载失败
        """
        self.model_time = model_time
        self.model_name = model_name
        self.gave_code_path = gave_code_path
        self.device = device or os.environ.get("REASONINGBANK_GAVE_DEVICE", "cpu")
        self._agent_cache = {}
        self._cache_lock = Lock()
        
        # 切换工作目录到 GAVE 代码目录（GAVE 模型依赖相对路径）
        original_cwd = os.getcwd()
        try:
            os.chdir(self.gave_code_path)
            
            # 动态导入GAVE模块
            from bidding_train_env.strategy.dt_bidding_strategy import DtBiddingStrategy
            from main.test_saved_model import load_model_params, get_default_params
            
            # 加载模型参数（路径相对于GAVE/code目录）
            param_path = os.path.join("./log/", f"data_{model_time}_param.txt")
            model_path = os.path.join(f"./saved_model/DTtest_{model_time}", model_name)
            
            # 检查模型文件是否存在
            if not os.path.exists(model_path):
                raise RuntimeError(f"❌ GAVE模型文件不存在: {model_path}")
            
            # 加载参数（如果不存在则使用默认参数）
            if os.path.exists(param_path):
                self.model_param = load_model_params(param_path)
                print(f"✓ 从文件加载GAVE参数: {param_path}")
            else:
                self.model_param = get_default_params()
                print(f"⚠ 参数文件不存在，使用默认参数: {param_path}")
            
            self.model_param["save_dir"] = os.path.dirname(model_path)
            self.model_param["device"] = self.device
            
            # 初始化策略（会加载 GAVE 模型）
            self.strategy_class = DtBiddingStrategy
            print(f"✓ GAVE模型加载成功")
            print(f"  模型路径: {model_path}")
            print(f"  参数: budget_rate={self.model_param.get('budget_rate', 1.0)}, "
                  f"expectile={self.model_param.get('expectile', 0.7)}")
            print(f"  设备: {self.device}")
            
        except ImportError as e:
            raise RuntimeError(
                f"❌ 无法导入GAVE模型模块: {e}\n"
                f"请确保已安装依赖: gin-config, torch, psutil, numpy\n"
                f"安装命令: conda run -n MAB pip install gin-config psutil"
            ) from e
        except Exception as e:
            raise RuntimeError(f"❌ GAVE模型加载失败: {e}") from e
        finally:
            os.chdir(original_cwd)

    def _create_agent(self, budget: float, cpa_constraint: float):
        original_cwd = os.getcwd()
        os.chdir(self.gave_code_path)
        try:
            return self.strategy_class(
                budget=budget,
                cpa=cpa_constraint,
                category=1,
                model_name=self.model_name,
                model_param=self.model_param,
            )
        finally:
            os.chdir(original_cwd)

    @staticmethod
    def _configure_agent(agent, budget: float, cpa_constraint: float) -> None:
        agent.budget = budget
        agent.remaining_budget = budget
        agent.cpa = cpa_constraint

    def _get_cached_agent(self, cache_key, budget: float, cpa_constraint: float):
        with self._cache_lock:
            agent = self._agent_cache.get(cache_key)
            if agent is None:
                try:
                    agent = self._create_agent(budget, cpa_constraint)
                except RuntimeError as exc:
                    message = str(exc)
                    if self.device != "cpu" and ("CUDA" in message or "cuda" in message):
                        logger.warning(
                            "GAVE CUDA initialization failed on %s; falling back to CPU: %s",
                            self.device,
                            exc,
                        )
                        self.device = "cpu"
                        self.model_param["device"] = "cpu"
                        self._agent_cache.clear()
                        agent = self._create_agent(budget, cpa_constraint)
                    else:
                        raise
                self._agent_cache[cache_key] = agent
            else:
                self._configure_agent(agent, budget, cpa_constraint)
            return agent

    def _predict_with_agent(
        self,
        cache_key,
        budget: float,
        cpa_constraint: float,
        state: tuple,
    ) -> float:
        test_state = np.array(state[:16])

        logger.info(f"[GAVE-INPUT] budget={budget:.2f}, cpa={cpa_constraint:.2f}")
        logger.info(f"[GAVE-INPUT] state (first 5 dims): {test_state[:5]}")
        for i in range(2, 16):
            if test_state[i] < 0:
                logger.warning(f"[GAVE-INPUT-WARNING] state[{i}] is NEGATIVE: {test_state[i]:.6f}")

        agent = self._get_cached_agent(cache_key, budget, cpa_constraint)
        agent.model.init_eval()
        lambda_base = agent.model.take_actions(
            test_state,
            budget=budget,
            cpa=cpa_constraint,
            pre_reward=None,
        )

        if isinstance(lambda_base, np.ndarray):
            lambda_base = float(lambda_base.item())
        else:
            lambda_base = float(lambda_base)

        if lambda_base < 0:
            logger.error(f"[GAVE-BUG] lambda_base is NEGATIVE: {lambda_base:.6f} - this should not happen with ReLU!")
            logger.error(f"[GAVE-BUG] Input state: {test_state}")
            lambda_base = 0.0

        logger.info(f"[GAVE-OUTPUT] lambda_base = {lambda_base:.6f}")
        return lambda_base
    
    def predict(
        self,
        budget: float = None,
        cpa_constraint: float = None,
        state: tuple = None
    ) -> float:
        """
        使用 GAVE 模型预测单个广告主/组的 lambda_base (出价基准参数)
        
        lambda_base 定义：bid = lambda_base * pValue
        GAVE 模型通过 Decision Transformer 预测 alpha（出价系数），即为 lambda_base
        
        Args:
            budget: 总预算
            cpa_constraint: CPA约束
            state: 状态tuple，格式为 (timeleft, bgtleft, historical_bid_mean, ...)
                   至少需要16维特征，按 DtBiddingStrategy 的格式
            
        Returns:
            lambda_base: 出价参数基准（无范围限制，直接使用GAVE模型输出）
                        基于GAVE训练数据，实际lambda平均值约65，95分位数约103
            
        Raises:
            RuntimeError: 如果 GAVE 模型推理失败
        """
        if state is None or budget is None or cpa_constraint is None:
            raise RuntimeError(
                f"❌ GAVE预测需要完整的输入参数:\n"
                f"  budget={budget}, cpa_constraint={cpa_constraint}, state={state}\n"
                f"  如果数据不足，请检查状态构造逻辑"
            )
        
        try:
            # 将 state tuple 转换为16维特征向量（GAVE 模型需要）
            if len(state) < 16:
                raise RuntimeError(
                    f"❌ GAVE模型需要16维状态特征，当前只有{len(state)}维\n"
                    f"  状态格式：(time_left, budget_left, historical_bid_mean, "
                    f"last_three_bid_mean, historical_LeastWinningCost_mean, "
                    f"historical_pValues_mean, historical_conversion_mean, "
                    f"historical_xi_mean, last_three_LeastWinningCost_mean, "
                    f"last_three_pValues_mean, last_three_conversion_mean, "
                    f"last_three_xi_mean, current_pValues_mean, current_pv_num, "
                    f"last_three_pv_num_total, historical_pv_num_total)"
                )
            
            return self._predict_with_agent(
                cache_key="single",
                budget=budget,
                cpa_constraint=cpa_constraint,
                state=state,
            )
            
        except Exception as e:
            raise RuntimeError(
                f"❌ GAVE模型预测失败: {e}\n"
                f"  输入: budget={budget}, cpa={cpa_constraint}, state_dim={len(state) if state else 0}\n"
                f"  模型: {self.model_name}"
            ) from e
    
    def predict_batch(
        self,
        budgets: List[float],
        cpa_constraints: List[float],
        states: List[tuple]
    ) -> List[float]:
        """
        批量预测多个广告主/组的lambda_base
        
        Args:
            budgets: 预算列表
            cpa_constraints: CPA约束列表
            states: 状态tuple列表
            
        Returns:
            lambda_base列表
            
        Raises:
            RuntimeError: 如果任何一个预测失败
        """
        results = []
        for i, (budget, cpa, state) in enumerate(zip(budgets, cpa_constraints, states)):
            try:
                lambda_val = self._predict_with_agent(
                    cache_key=f"batch_{i}",
                    budget=budget,
                    cpa_constraint=cpa,
                    state=state,
                )
                results.append(lambda_val)
            except Exception as e:
                raise RuntimeError(
                    f"❌ GAVE批量预测第{i}个样本失败: {e}\n"
                    f"  budget={budget}, cpa={cpa}, state_dim={len(state) if state else 0}"
                ) from e
        return results
