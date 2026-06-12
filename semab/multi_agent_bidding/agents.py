"""
三类智能体的实现
1. BalanceAgent - 平衡智能体：控制竞争与合作的温度参数
2. BarAgent - Bar智能体：输出竞争基准bar的调整因子  
3. BiddingAgent - 出价智能体：输出出价参数的调整因子

所有智能体都使用大模型进行推理，并通过SEMAB的自进化机制学习
"""

import json
import re
import asyncio
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING
from abc import ABC, abstractmethod

if TYPE_CHECKING:
    try:
        from ..bank import SEMAB
        from ..memory import MemoryBackend
    except ImportError:
        SEMAB = None
        MemoryBackend = None
else:
    try:
        from ..bank import SEMAB
        from ..memory import MemoryBackend
    except ImportError:
        SEMAB = None
        MemoryBackend = None

from .data_pool import SharedDataPool
from .repair_utils import (
    safe_parse_json,
    validate_json_structure,
)


class BaseAgent(ABC):
    """智能体基类"""
    
    def __init__(
        self,
        agent_id: str,
        llm: Any,
        reasoning_bank: Optional[Any] = None,
        adjustment_range: Tuple[float, float] = [-0.5, 0.5],
        retrieval_k: int = 1,
        prompt_mode: str = "full",
    ):
        """
        Args:
            agent_id: 智能体ID
            llm: 大语言模型实例
            reasoning_bank: SEMAB实例，用于记忆和自进化
            adjustment_range: 调整因子的范围
        """
        self.agent_id = agent_id
        self.llm = llm
        self.reasoning_bank = reasoning_bank
        self.adjustment_range = adjustment_range
        self.retrieval_k = retrieval_k
        self.prompt_mode = prompt_mode
        
        # 历史决策记录
        self.decision_history: List[Dict] = []
        
    @abstractmethod
    def get_role_description(self) -> str:
        """返回智能体的角色描述"""
        pass
    
    @abstractmethod
    def get_insight_and_analysis_prompt(self, context: str, data_pool: SharedDataPool) -> str:
        """生成第一步的prompt：同时生成insight(用作检索query) + 详细分析(如range analysis)"""
        pass
    
    @abstractmethod
    def get_decision_prompt(self, context: str, data_pool: SharedDataPool, insight: str, analysis: str, memories: List[Dict] = None) -> str:
        """生成决策阶段的prompt(基于insight和analysis以及检索到的记忆)"""
        pass

    def _is_compact_prompt(self) -> bool:
        return self.prompt_mode in {
            "compact",
            "compact-no-recent-trajectory",
            "compact-no-range-analysis",
            "memory-first",
        }

    def _omit_recent_trajectory(self) -> bool:
        return self.prompt_mode in {"no-recent-trajectory", "compact-no-recent-trajectory", "memory-first"}

    def _omit_range_analysis(self) -> bool:
        return self.prompt_mode in {"no-range-analysis", "compact-no-range-analysis", "memory-first"}

    def _omit_memory_section(self) -> bool:
        return self.prompt_mode == "no-memory-section"

    def _use_one_step_prompt(self) -> bool:
        return self.prompt_mode in {"one-step", "memory-first"}

    def _is_memory_first_prompt(self) -> bool:
        return self.prompt_mode == "memory-first"

    def _postprocess_adjustment(
        self,
        adjustment: float,
        reason: str,
        data_pool: SharedDataPool,
        memories: List[Dict],
    ) -> Tuple[float, str]:
        """Hook for subclasses that need deterministic safety or memory priors."""
        return adjustment, reason

    def _compact_text(self, text: str, max_chars: int = 1600, max_lines: int = 20) -> str:
        if not text:
            return ""
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        compact = "\n".join(lines[:max_lines])
        if len(compact) > max_chars:
            compact = compact[:max_chars].rstrip() + "..."
        return compact

    def _memory_field(self, memory: Dict[str, Any], key: str) -> str:
        value = memory.get(key)
        if value not in (None, ""):
            return str(value)
        text = "\n".join(
            str(memory.get(field, "") or "")
            for field in ("title", "description", "content", "lesson", "query")
        )
        patterns = (
            rf"\b{re.escape(key)}=([^;\s,\n]+)",
            rf"\b{re.escape(key)}:\s*([^;\n]+)",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip().rstrip(".")
        return ""

    def _format_curated_memory_rule(self, memory: Dict[str, Any]) -> Optional[str]:
        quality = self._memory_field(memory, "memory_quality")
        beta_bucket = self._memory_field(memory, "beta_bucket")
        gamma_bucket = self._memory_field(memory, "gamma_bucket")
        if quality not in {"curated_bidding_rule", "curated_bar_rule"} and not (beta_bucket or gamma_bucket):
            return None

        phase = self._memory_field(memory, "phase_bucket") or self._memory_field(memory, "phase") or "unknown"
        pacing = self._memory_field(memory, "pacing_bucket") or self._memory_field(memory, "pacing") or "unknown"
        cpa = self._memory_field(memory, "cpa_bucket") or "unknown"
        value_bucket = self._memory_field(memory, "value_advantage_bucket") or "unknown"
        outcome = self._memory_field(memory, "outcome").lower()
        content = str(memory.get("content", "") or "")
        policy = ""
        for line in content.splitlines():
            if line.startswith("Policy:"):
                policy = line.split(":", 1)[1].strip()
                break
        if not policy:
            policy = self._memory_field(memory, "lesson") or self._memory_field(memory, "description")
        policy = self._compact_text(policy, max_chars=220, max_lines=2)

        if beta_bucket:
            label = "BIDDING CORRECTION" if outcome == "failure" else "BIDDING RULE"
            return (
                f"{label}: trigger phase={phase}, pacing={pacing}, cpa={cpa}, "
                f"value={value_bucket} -> beta_bucket={beta_bucket}. {policy}"
            )
        if gamma_bucket:
            label = "BAR CORRECTION" if outcome == "failure" else "BAR RULE"
            return (
                f"{label}: trigger phase={phase}, pacing={pacing}, cpa={cpa}, "
                f"value={value_bucket} -> gamma_bucket={gamma_bucket}. {policy}"
            )
        return None

    def _value_advantage_bucket(self, ratio: Optional[float]) -> str:
        if ratio is None:
            return "unknown"
        if ratio < 0.85:
            return "low"
        if ratio < 1.10:
            return "neutral"
        if ratio < 1.35:
            return "high"
        return "very_high"

    def _get_group_value_advantage(self, current_data: Any, group_id: int) -> Dict[str, Optional[float]]:
        """Compare current group value against other active groups at the same timestep."""
        if current_data is None:
            return {
                "group_value": None,
                "mean_group_value": None,
                "group_value_advantage": None,
                "value_advantage_bucket": "unknown",
            }

        group_value = None
        if hasattr(current_data, "group_values") and group_id in current_data.group_values:
            try:
                group_value = float(current_data.group_values[group_id])
            except (TypeError, ValueError):
                group_value = None
        if group_value is None and hasattr(current_data, "group_states") and group_id in current_data.group_states:
            state = current_data.group_states[group_id]
            if state is not None and len(state) > 12:
                try:
                    group_value = float(state[12])
                except (TypeError, ValueError):
                    group_value = None

        peer_values = []
        if hasattr(current_data, "group_values"):
            for value in current_data.group_values.values():
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    peer_values.append(value)
        if not peer_values and hasattr(current_data, "group_states"):
            for state in current_data.group_states.values():
                if state is None or len(state) <= 12:
                    continue
                try:
                    value = float(state[12])
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    peer_values.append(value)

        mean_group_value = sum(peer_values) / len(peer_values) if peer_values else None
        ratio = None
        if group_value is not None and mean_group_value is not None and mean_group_value > 1e-12:
            ratio = group_value / mean_group_value

        return {
            "group_value": group_value,
            "mean_group_value": mean_group_value,
            "group_value_advantage": ratio,
            "value_advantage_bucket": self._value_advantage_bucket(ratio),
        }

    def _format_group_state_compact(self, data_pool: SharedDataPool, group_id: Optional[int] = None) -> str:
        if not data_pool.current_data:
            return "state=NA"

        current_data = data_pool.current_data
        gid = self.agent_id if group_id is None else group_id
        timestep = int(getattr(current_data, "timestep", len(data_pool.history)))
        state = None
        if hasattr(current_data, "group_states"):
            state = current_data.group_states.get(gid)

        display_last_timestep = 47
        if state is not None and len(state) > 0:
            try:
                timeleft_for_horizon = float(state[0])
                if timestep > 0 and timeleft_for_horizon < 0.999:
                    inferred_total = int(round(timestep / max(1e-6, 1.0 - timeleft_for_horizon)))
                    display_last_timestep = max(timestep, inferred_total - 1)
            except (TypeError, ValueError):
                pass

        parts = [f"t={timestep}/{display_last_timestep}"]
        if state is not None and len(state) >= 16:
            timeleft = float(state[0])
            bgtleft = float(state[1])
            parts.extend([
                f"timeleft={timeleft:.4f}",
                f"bgtleft={bgtleft:.4f}",
                f"gap={bgtleft - timeleft:.4f}",
                f"avg_bid_all={state[2]:.6f}",
                f"avg_lwc_all={state[4]:.6f}",
                f"avg_pvalue_all={state[5]:.6f}",
                f"winrate_all={state[7]:.6f}",
                f"pvalue_now={state[12]:.6f}",
                f"pv_now={int(state[13])}",
            ])

        if hasattr(current_data, "lambda_base") and gid in current_data.lambda_base:
            parts.append(f"lambda_base={current_data.lambda_base[gid]:.6f}")
        if hasattr(current_data, "budget") and gid in current_data.budget:
            parts.append(f"budget={current_data.budget[gid]:.2f}")
        if hasattr(current_data, "cpa_constraint") and gid in current_data.cpa_constraint:
            parts.append(f"cpa_constraint={current_data.cpa_constraint[gid]:.2f}")
        value_snapshot = self._get_group_value_advantage(current_data, gid)
        if value_snapshot["group_value_advantage"] is not None:
            parts.append(
                "group_value_advantage="
                f"{value_snapshot['group_value_advantage']:.3f}"
                f"({value_snapshot['value_advantage_bucket']})"
            )
        cpa_line = self._format_value_based_cpa_line(current_data, gid)
        if cpa_line:
            parts.append(cpa_line.replace("  ", " "))
        return "; ".join(parts)

    def _format_system_state_compact(self, data_pool: SharedDataPool) -> str:
        if not data_pool.current_data or not hasattr(data_pool.current_data, "group_states"):
            return "system_state=NA"
        lines = []
        for group_id in sorted(data_pool.current_data.group_states):
            lines.append(f"g{group_id}: {self._format_group_state_compact(data_pool, group_id)}")
        return "\n".join(lines)
    
    async def decide(
        self,
        data_pool: SharedDataPool,
        context: Optional[str] = None,
        max_retries: int = 5  # ✅ 添加重试参数（参考RTBAgent的max_try_num）
    ) -> Tuple[float, str, str]:
        """
        做出决策(两步决策流程，带自动重试)
        
        第一步: 生成insight + analysis (一次或多次LLM调用)
          - insight: 用作检索query
          - analysis: 详细分析(如10个adjustment范围的优缺点)
          - 如果解析失败，自动重试最多 max_retries 次
        
        第二步: 基于insight+检索记忆+analysis生成决策 (第二次LLM调用)
          - 同样有重试机制
        
        Returns:
            (adjustment_factor, insight, reason)
        """
        import logging
        logger = logging.getLogger(__name__)
        
        # === 第一步: 生成 insight 和 analysis，带重试 ===
        insight = None
        analysis = None
        insight_and_analysis_response = ""
        insight_and_analysis_prompt_record = ""

        if self._use_one_step_prompt():
            # One-step ablation: skip the separate insight/range-analysis LLM call.
            insight = context or f"Decision context for {self.agent_id}"
            analysis = "Range analysis disabled by one-step prompt ablation."
            logger.info(f"[{self.agent_id}] One-step prompt mode: skip step-1 insight/range-analysis call")
        else:
            for attempt in range(max_retries):  # ✅ 重试循环
                try:
                    insight_and_analysis_prompt = self.get_insight_and_analysis_prompt(context or "", data_pool)
                    insight_and_analysis_prompt_record = insight_and_analysis_prompt
                    # Keep step-1 output compact to avoid truncation on 2k-context models.
                    if self._is_compact_prompt():
                        step1_max_tokens = max(384, 640 - 64 * attempt)
                    else:
                        step1_max_tokens = max(640, 1280 - 128 * attempt)
                    insight_and_analysis_response = await self._async_llm_call(
                        insight_and_analysis_prompt,
                        max_tokens=step1_max_tokens
                    )
                    
                    # ✅ 尝试解析
                    insight, analysis = self._parse_insight_and_analysis(insight_and_analysis_response)
                    
                    # ✅ 验证解析结果的质量
                    if not insight or insight.startswith("Failed to parse"):
                        logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries}: "
                                     f"Insight parsing failed (response: {len(insight_and_analysis_response)} chars), retrying...")
                        continue
                    
                    if not analysis or analysis.startswith("Analysis unavailable"):
                        logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries}: "
                                     f"Analysis is invalid, retrying...")
                        continue
                    
                    # ✅ 解析成功，跳出重试循环
                    logger.info(f"[{self.agent_id}] Successfully parsed insight and analysis at attempt {attempt+1}")
                    break
                    
                except Exception as e:
                    logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries} failed: {e}")
                    if attempt == max_retries - 1:
                        # 最后一次失败才返回默认值
                        logger.error(f"[{self.agent_id}] All {max_retries} retries failed, using fallback values")
                        insight = "Failed to generate insight due to repeated LLM parsing errors"
                        analysis = "Fallback analysis due to LLM output format inconsistencies"
                        insight_and_analysis_response = ""

        if self._omit_range_analysis():
            analysis = "Range analysis disabled by ablation."
        
        # === 第二步: 使用带状态签名的query检索相关记忆 ===
        memories = []
        if (
            self.reasoning_bank is not None
            and self.retrieval_k > 0
            and not self._omit_memory_section()
        ):
            try:
                # 不能只使用LLM自由生成的insight。加入确定性的状态签名，
                # 让向量检索能匹配phase/pacing/CPA/lambda等关键条件。
                retrieval_query = self._build_retrieval_query(data_pool, insight)
                memories = await self.reasoning_bank.retrieve_memories(retrieval_query, k=self.retrieval_k)
            except Exception as e:
                logger.error(f"[{self.agent_id}] Failed to retrieve memories: {e}")
                memories = []
        
        # === 第三步: 基于insight、analysis和记忆生成最终决策，带重试 ===
        adjustment = 0.0
        reason = "Using default value due to repeated errors"
        decision_response = ""
        decision_prompt_record = ""
        
        for attempt in range(max_retries):  # ✅ 决策阶段也添加重试
            try:
                decision_prompt = self.get_decision_prompt(context or "", data_pool, insight, analysis, memories)
                decision_prompt_record = decision_prompt
                if self._is_compact_prompt():
                    step2_max_tokens = max(192, 384 - 64 * attempt)
                else:
                    step2_max_tokens = max(256, 640 - 96 * attempt)
                decision_response = await self._async_llm_call(
                    decision_prompt,
                    max_tokens=step2_max_tokens
                )
                
                # ✅ 尝试解析决策
                adjustment, reason = self._parse_decision(decision_response)
                
                # ✅ 验证解析结果
                if reason and reason.startswith("Using default value"):
                    logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries}: "
                                 f"Decision parsing resulted in default value, retrying...")
                    continue
                
                # ✅ 验证 adjustment 的有效性  
                if not isinstance(adjustment, (int, float)) or adjustment < self.adjustment_range[0] or adjustment > self.adjustment_range[1]:
                    logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries}: "
                                 f"Adjustment {adjustment} out of range, retrying...")
                    continue
                
                logger.info(f"[{self.agent_id}] Successfully parsed decision at attempt {attempt+1}: "
                           f"adjustment={adjustment}")
                break
                
            except Exception as e:
                logger.warning(f"[{self.agent_id}] Attempt {attempt+1}/{max_retries} decision parsing failed: {e}")
                if attempt == max_retries - 1:
                    logger.error(f"[{self.agent_id}] Decision parsing failed after {max_retries} retries, using default")
                    adjustment = 0.0
                    reason = "Using default value due to repeated LLM parsing errors"
        
        # 裁剪到允许范围
        adjustment = max(self.adjustment_range[0], min(self.adjustment_range[1], adjustment))

        adjustment, reason = self._postprocess_adjustment(
            adjustment=adjustment,
            reason=reason,
            data_pool=data_pool,
            memories=memories,
        )
        adjustment = max(self.adjustment_range[0], min(self.adjustment_range[1], adjustment))
        
        # 记录决策历史(包含完整的prompt和response信息)
        self.decision_history.append({
            'adjustment': adjustment,
            'insight': insight,
            'analysis': analysis,
            'reason': reason,
            'context': context,
            # 保存完整的prompt和response用于调试和学习
            'step1_prompt': insight_and_analysis_prompt_record,
            'step1_response': insight_and_analysis_response,
            'step2_prompt': decision_prompt_record,
            'step2_response': decision_response
        })
        
        return adjustment, insight, reason
    
    async def _async_llm_call(self, prompt: str, max_tokens: int = 2048) -> str:
        """
        异步调用LLM，使用合理的 token 限制
        
        Args:
            prompt: 输入提示词
            max_tokens: 最大输出 token 数（默认 4096，对应 ~3000 字）
        """
        import logging
        from datetime import datetime
        logger = logging.getLogger(__name__)
        
        # ✅ 确保 max_tokens 总是有值（不再允许 None）
        if max_tokens is None:
            max_tokens = 2048
        
        logger.info(f"[LLM-AGENT-{self.agent_id}] Calling LLM with max_tokens={max_tokens}")
        
        # === 记录发送的prompt ===
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logger.info(f"[LLM-PROMPT-{self.agent_id}] ===== PROMPT START ({timestamp}) =====")
        logger.info(f"[LLM-PROMPT-{self.agent_id}] Max Tokens: {max_tokens}")
        logger.info(f"[LLM-PROMPT-{self.agent_id}] Prompt Length: {len(prompt)} chars")
        logger.info(f"[LLM-PROMPT-{self.agent_id}]\n{prompt}")
        logger.info(f"[LLM-PROMPT-{self.agent_id}] ===== PROMPT END =====")
        
        logger.debug(f"[LLM-AGENT-{self.agent_id}] Prompt: {prompt[:300]}...")
        
        # 兼容不同类型的LLM
        if hasattr(self.llm, 'aask'):
            # SparkLLM风格（现在支持max_tokens参数）
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Using aask method")
            response = await self.llm.aask(prompt, max_tokens=max_tokens)
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Used aask with max_tokens={max_tokens}")
        elif hasattr(self.llm, 'ainvoke'):
            # LangChain风格
            if max_tokens is not None:
                try:
                    response = await self.llm.ainvoke(prompt, max_tokens=max_tokens)
                    logger.debug(f"[LLM-AGENT-{self.agent_id}] Used ainvoke with max_tokens={max_tokens}")
                except TypeError:
                    # LLM不支持max_tokens参数
                    logger.warning(f"[LLM-AGENT-{self.agent_id}] max_tokens not supported in ainvoke")
                    response = await self.llm.ainvoke(prompt)
            else:
                response = await self.llm.ainvoke(prompt)
                logger.debug(f"[LLM-AGENT-{self.agent_id}] Used ainvoke without max_tokens")
        elif hasattr(self.llm, 'acompletion'):
            # MetaGPT SparkLLM风格
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Using acompletion method")
            messages = [{"role": "user", "content": prompt}]
            response = await self.llm.acompletion(messages)
        elif hasattr(self.llm, 'invoke'):
            # 同步调用包装为异步
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Using sync invoke wrapped in executor")
            loop = asyncio.get_event_loop()
            if max_tokens is not None:
                try:
                    response = await loop.run_in_executor(None, lambda: self.llm.invoke(prompt, max_tokens=max_tokens))
                    logger.debug(f"[LLM-AGENT-{self.agent_id}] Used invoke with max_tokens={max_tokens}")
                except TypeError:
                    logger.warning(f"[LLM-AGENT-{self.agent_id}] max_tokens not supported in invoke")
                    response = await loop.run_in_executor(None, self.llm.invoke, prompt)
            else:
                response = await loop.run_in_executor(None, self.llm.invoke, prompt)
                logger.debug(f"[LLM-AGENT-{self.agent_id}] Used invoke without max_tokens")
        else:
            raise ValueError(f"LLM object does not have aask, ainvoke, acompletion, or invoke method")
        
        # 处理不同类型的响应
        if hasattr(response, 'content'):
            response_text = response.content
        elif isinstance(response, str):
            response_text = response
        else:
            response_text = str(response)
        
        # === 记录大模型的回复 ===
        timestamp_response = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logger.info(f"[LLM-RESPONSE-{self.agent_id}] ===== RESPONSE START ({timestamp_response}) =====")
        logger.info(f"[LLM-RESPONSE-{self.agent_id}] Response Length: {len(response_text)} chars")
        logger.info(f"[LLM-RESPONSE-{self.agent_id}]\n{response_text}")
        logger.info(f"[LLM-RESPONSE-{self.agent_id}] ===== RESPONSE END =====")
        
        logger.info(f"[LLM-AGENT-{self.agent_id}] Response length: {len(response_text)} chars")
        logger.debug(f"[LLM-AGENT-{self.agent_id}] Response preview: {response_text[:300]}...")
        
        return response_text

    def _fallback_parse_insight_analysis_text(self, response: str) -> Tuple[str, str]:
        """
        当LLM未按JSON格式输出时，尝试从自然语言结构中提取insight和analysis。

        典型场景：
        1) 返回 "### PART 1 ..." / "### PART 2 ..." 的Markdown文本
        2) 返回纯说明文，不含可解析JSON
        3) JSON被截断，仅保留部分可读文本
        """
        text = (response or "").strip()
        if not text:
            return "Failed to parse insight from incomplete JSON", "Analysis unavailable due to malformed response."

        # 去掉代码块围栏，保留正文结构。
        text = re.sub(r'^```json\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^```\s*', '', text)
        text = re.sub(r'\s*```\s*$', '', text)

        # 优先进行一次轻量二次JSON恢复：很多场景只是轻微格式问题（如尾逗号）。
        try:
            success, parsed = safe_parse_json(text, max_retries=2)
            if success and isinstance(parsed, dict):
                parsed_insight = str(parsed.get('insight', '')).strip()
                parsed_analysis = ''
                if 'range_analysis' in parsed:
                    range_analysis = parsed['range_analysis']
                    if isinstance(range_analysis, dict):
                        parsed_analysis = "\n".join(
                            f"- {k}: {v}" for k, v in range_analysis.items()
                        ).strip()
                    else:
                        parsed_analysis = str(range_analysis).strip()
                elif 'analysis' in parsed:
                    parsed_analysis = str(parsed.get('analysis', '')).strip()
                elif 'reason' in parsed:
                    parsed_analysis = str(parsed.get('reason', '')).strip()

                if parsed_insight and parsed_analysis:
                    return parsed_insight, parsed_analysis
        except Exception:
            pass

        part1_header = re.search(r'(?im)^\s*#{1,6}\s*(?:part\s*1|your\s*task\s*-\s*part\s*1).*$', text)
        part2_header = re.search(r'(?im)^\s*#{1,6}\s*(?:part\s*2|your\s*task\s*-\s*part\s*2).*$', text)

        insight = ""
        analysis = ""

        if part1_header and part2_header and part2_header.start() > part1_header.end():
            # 提取 PART 1 与 PART 2 之间内容作为 insight。
            insight = text[part1_header.end():part2_header.start()].strip()
            # 提取 PART 2 之后内容作为 analysis。
            analysis = text[part2_header.end():].strip()
        elif part2_header:
            # 只有PART 2时，默认把前文当insight，后文当analysis。
            insight = text[:part2_header.start()].strip()
            analysis = text[part2_header.end():].strip()
        else:
            # 无显式分段时，优先尝试从“insight”字段提取。
            insight_match = re.search(r'"insight"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)', text, re.DOTALL)
            if insight_match:
                insight = insight_match.group(1).replace('\\n', '\n').replace('\\"', '"').strip()

            # JSON接近正确但整体不可解析时，尽量提取range_analysis的键值对。
            range_pairs = re.findall(
                r'"(\[[^"\n]+?[\)\]])"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"',
                text,
                re.DOTALL,
            )
            if range_pairs:
                analysis_lines = []
                for key, value in range_pairs:
                    cleaned_value = value.replace('\\n', ' ').replace('\\"', '"').strip()
                    analysis_lines.append(f"- {key}: {cleaned_value}")
                analysis = "\n".join(analysis_lines).strip()

            # 如果仍没有insight，取前一段可读文本作为兜底。
            if not insight:
                paras = [p.strip() for p in re.split(r'\n\s*\n+', text) if p.strip()]
                insight = paras[0] if paras else "Failed to parse insight from incomplete JSON"

            # analysis默认取除第一段外的内容。
            paras = [p.strip() for p in re.split(r'\n\s*\n+', text) if p.strip()]
            if len(paras) > 1:
                analysis = "\n\n".join(paras[1:]).strip()

        # 限制空值，避免后续prompt污染。
        if not insight:
            insight = "Failed to parse insight from incomplete JSON"
        if not analysis:
            analysis = "Analysis unavailable due to truncated/malformed JSON response."

        return insight, analysis

    def _fallback_parse_decision(self, response: str) -> Tuple[float, str]:
        """
        当LLM未按JSON格式输出决策时，尝试从自然语言结构中提取adjustment和reason。

        典型场景：
        1) 返回 "The adjustment should be 0.15 because ..." 的自然语言
        2) 返回 "adjustment: 0.25, reason: ..." 的键值对形式
        3) JSON被截断，仅保留部分可读文本
        """
        text = (response or "").strip()
        if not text:
            return 0.0, "Using default value due to malformed response"

        import logging
        logger = logging.getLogger(__name__)
        
        adjustment = 0.0
        reason = ""
        
        # 🔧 模式1：寻找 "adjustment: X.XX" 的键值对形式
        adj_pattern = r'adjustment[\s:]*([+-]?\d*\.?\d+)'
        adj_match = re.search(adj_pattern, text, re.IGNORECASE)
        if adj_match:
            try:
                adjustment = float(adj_match.group(1))
                logger.debug(f"Extracted adjustment from natural language: {adjustment}")
            except ValueError:
                pass
        
        # 🔧 模式2：寻找 "reason:" 或 "because" 后的内容
        reason_patterns = [
            r'reason[\s:]*["\']?([^\n"\']*)["\'\n]?',
            r'because\s+(.+?)(?:\.|$)',
            r'due to\s+(.+?)(?:\.|$)',
            r'(should|will|can|recommend)[^\n]{10,200}'
        ]
        
        for pattern in reason_patterns:
            reason_match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if reason_match:
                extracted = reason_match.group(1).strip()
                if len(extracted) > 10:  # 至少有一定长度
                    reason = extracted
                    break
        
        # 🔧 如果都没有提取到reason，取第一个有意义的句子
        if not reason:
            sentences = [s.strip() for s in re.split(r'[。.!?\n]', text) if s.strip() and len(s.strip()) > 20]
            if sentences:
                reason = sentences[0]
        
        # 限制adjustment范围
        adjustment = max(self.adjustment_range[0], min(self.adjustment_range[1], adjustment))
        
        if not reason:
            reason = "Using default value due to missing reason in natural language"
        
        logger.info(f"Successfully extracted from natural language: adjustment={adjustment}, reason_len={len(reason)}")
        return adjustment, reason

    def _parse_insight_and_analysis(self, response: str) -> Tuple[str, str]:
        """
        解析第一步的LLM响应,提取insight和analysis
        
        期望格式:
        {
            "insight": "用作检索query的详细分析 (200字左右)",
            "range_analysis": {10个范围的分析} 或 "analysis": "其他分析"
        }
        """
        import logging
        logger = logging.getLogger(__name__)

        try:
            success, parsed = safe_parse_json(response, max_retries=5)
            if not success or not isinstance(parsed, dict):
                raise ValueError(f"safe_parse_json failed after 5 retries: parsed={type(parsed).__name__}")

            data = parsed

            # 至少要有 insight，analysis 或 range_analysis 至少有一个
            has_insight = 'insight' in data and str(data.get('insight', '')).strip() != ''
            has_analysis = 'analysis' in data or 'range_analysis' in data
            if not has_insight or not has_analysis:
                missing = []
                if not has_insight:
                    missing.append('insight')
                if not has_analysis:
                    missing.append('analysis|range_analysis')
                raise ValueError(
                    f"insight/analysis payload missing required fields: {', '.join(missing)}"
                )
            
            # 提取insight
            insight = str(data.get('insight', ''))
            
            # 提取analysis (可能是range_analysis对象或analysis字符串)
            if 'range_analysis' in data:
                # 如果是字典,转换为文本
                range_analysis = data['range_analysis']
                if isinstance(range_analysis, dict):
                    analysis_lines = []
                    for key, value in range_analysis.items():
                        analysis_lines.append(f"- {key}: {value}")
                    analysis = "\n".join(analysis_lines)
                else:
                    analysis = str(range_analysis)
            elif 'analysis' in data:
                analysis = str(data.get('analysis', ''))
            else:
                analysis = "Analysis unavailable due to missing analysis|range_analysis fields."
            
            logger.info(f"✅ Successfully parsed insight and analysis")
            return insight, analysis
            
        except Exception as e:
            logger.warning(
                f"Parse insight/analysis failed, trying fallback (recovered=false pending): {e}"
            )
            logger.warning(f"Raw response length: {len(response)} chars")
            logger.debug(f"Raw response: {response}")

            # 兜底：从自然语言结构（如PART 1/PART 2）提取。
            try:
                insight, analysis = self._fallback_parse_insight_analysis_text(response)
                logger.warning(
                    "Parse insight/analysis recovered via fallback (recovered=true, parser=fallback_text)"
                )
                return insight, analysis
            except Exception as parse_err:
                logger.warning(
                    f"Parse insight/analysis fallback failed (recovered=false): {parse_err}"
                )
                return (
                    "Failed to parse insight from incomplete JSON",
                    "Analysis unavailable due to truncated/malformed JSON response."
                )
    
    def _parse_insight(self, response: str) -> str:
        """
        解析洞察阶段的LLM响应
        
        期望格式:简短的局势分析文本(用作检索query)
        """
        import json
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            # 尝试提取JSON中的insight字段
            response = response.strip()
            if '```json' in response:
                json_match = re.search(r'```json\s*({.*?})\s*```', response, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group(1))
                    if 'insight' in data:
                        return str(data['insight'])
            
            # 尝试直接解析JSON
            if response.startswith('{'):
                data = json.loads(response)
                if 'insight' in data:
                    return str(data['insight'])
            
            # 如果都失败了,返回原始文本(去掉代码块标记)
            cleaned = re.sub(r'```json|```', '', response).strip()
            return cleaned if cleaned else response
            
        except Exception as e:
            logger.warning(f"Failed to parse insight JSON: {e}, using raw text")
            return response.strip()
    
    def _parse_decision(self, response: str) -> Tuple[float, str]:
        """
        解析决策阶段的LLM响应,提取调整因子和原因
        
        期望的JSON格式:
        {
            "adjustment": 0.15,
            "reason": "..."
        }
        
        如果JSON解析失败，会自动fallback到自然语言解析（类似第一步逻辑）
        """
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            success, parsed = safe_parse_json(response, max_retries=5, required_keys=['adjustment'])
            if not success or not isinstance(parsed, dict):
                raise ValueError("safe_parse_json failed for decision payload")

            data = parsed
            if 'adjustment' not in data:
                raise ValueError("decision payload missing adjustment")
            
            # 提取字段
            adjustment = float(data.get('adjustment', 0.0))
            reason = str(data.get('reason', 'No reason provided'))

            if not reason.strip():
                reason = "No reason provided"
            
            return adjustment, reason
            
        except Exception as e:
            logger.warning(
                f"Parse decision failed, trying fallback (recovered=false pending): {e}"
            )
            logger.debug(f"Raw response: {response}")
            
            # ✅ 兜底：从自然语言结构提取（与第一步逻辑对称）
            try:
                adjustment, reason = self._fallback_parse_decision(response)
                logger.warning(
                    f"Parse decision recovered via fallback (recovered=true, parser=fallback_text, adjustment={adjustment})"
                )
                return adjustment, reason
            except Exception as fallback_error:
                logger.warning(
                    f"Parse decision fallback failed (recovered=false): {fallback_error}"
                )
                return 0.0, "Using default value due to repeated LLM parsing errors"
    
    def _parse_response(self, response: str) -> Tuple[float, str, str]:
        """
        解析LLM响应，提取调整因子、洞察和原因
        
        期望的JSON格式：
        {
            "insight": "...",
            "adjustment": 0.15,
            "reason": "..."
        }
        """
        import logging
        logger = logging.getLogger(__name__)
        
        try:
            # 🔧 改进：提取第一个完整的JSON对象
            response = response.strip()
            if '```json' in response:
                json_match = re.search(r'```json\s*(\{(?:[^{}]|(?:\{[^{}]*\}))*\})', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(1)
                    logger.debug(f"[LLM-AGENT-{self.agent_id}] Found JSON in markdown code block")
                else:
                    json_str = response.replace('```json', '').replace('```', '').strip()
            else:
                # 提取第一个完整JSON对象
                json_obj_match = re.search(r'(\{(?:[^{}]|(?:\{[^{}]*\}))*\})', response, re.DOTALL)
                if json_obj_match:
                    json_str = json_obj_match.group(1)
                else:
                    json_str = response
                logger.debug(f"[LLM-AGENT-{self.agent_id}] Parsing response directly as JSON")
            
            # 清理JSON字符串
            json_str = re.sub(r",\s*(?=[}\]])", "", json_str)
            json_str = re.sub(r'\n', ' ', json_str)
            
            # 🔧 修复LLM常见格式错误
            json_str = re.sub(r'(\[.*?\))\]:', r'\1":', json_str)  # "[-0.5,-0.4)]: -> "[-0.5,-0.4)":
            json_str = re.sub(r'(\[.*?\))\]"', r'\1"', json_str)  # "[-0.5,-0.4)]" -> "[-0.5,-0.4)"
            json_str = re.sub(r'"\s*:\s*:', '": ', json_str)  # 修复双冒号
            
            data = json.loads(json_str)
            logger.debug(f"[LLM-AGENT-{self.agent_id}] ✓ Successfully parsed JSON")
            
            adjustment = float(data.get("adjustment", 0.0))
            # 兼容旧格式:如果有insight字段,合并到reason中
            insight = data.get("insight", "")
            reason = data.get("reason", "")
            if insight and not reason:
                reason = insight
                insight = ""
            
            # 限制调整因子范围
            original_adjustment = adjustment
            adjustment = max(self.adjustment_range[0], min(self.adjustment_range[1], adjustment))
            
            if original_adjustment != adjustment:
                logger.warning(f"[LLM-AGENT-{self.agent_id}] Adjustment clamped: {original_adjustment} -> {adjustment}")
            
            # 记录 LLM 推理过程
            logger.info(f"[LLM-AGENT-{self.agent_id}] ✓ Decision: adjustment={adjustment}, insight_len={len(insight)}, reason_len={len(reason)}")
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Insight: {insight[:100]}...")
            logger.debug(f"[LLM-AGENT-{self.agent_id}] Reason: {reason[:100]}...")
            
            # 优化：简化输出，只打印最关键信息
            # print(f"[{self.__class__.__name__}] 决策")
            # print(f"  调整: {adjustment}")
            # print(f"  洞察: {insight}")
            # print(f"  推理: {reason}")
            
            return adjustment, insight, reason
            
        except Exception as e:
            logger.error(f"[LLM-AGENT-{self.agent_id}] ✗ Error parsing response: {e}")
            logger.error(f"[LLM-AGENT-{self.agent_id}] Response was: {response[:200]}...")
            # 优化：减少控制台输出
            # print(f"Error parsing response: {e}")
            # print(f"Response was: {response[:200]}...")
            return 0.0, "", "Failed to parse response"
    
    def _format_memories(self, memories: List[Dict]) -> str:
        """
        格式化记忆为提示文本，使其更结构化、对LLM更友好
        
        优化点：
        1. 添加相关性指示（如果有similarity score）
        2. 突出关键信息
        3. 使用更清晰的结构
        4. 限制输出长度，避免过长的prompt
        """
        if not memories:
            return "No relevant historical experiences found."
        
        if self._is_compact_prompt():
            parts = ["Relevant experiences (apply only if phase/pacing/CPA match):"]
        else:
            parts = ["Relevant Historical Experiences (use only when the condition matches):\n"]
        
        for i, mem in enumerate(memories, 1):
            # 提取记忆信息
            title = mem.get('title', 'N/A')
            description = mem.get('description', 'N/A')
            content = mem.get('content', 'N/A')
            
            # 如果有相似度分数，显示它
            similarity = mem.get('similarity', None)
            relevance_indicator = f" (relevance={similarity:.2%})" if isinstance(similarity, (int, float)) else ""
            outcome = "success" if mem.get("is_success") is True else ("failure" if mem.get("is_success") is False else "unknown")
            
            # 限制每个字段的长度，避免prompt过长
            max_content_length = 360 if self._is_compact_prompt() else 700
            if len(content) > max_content_length:
                content = content[:max_content_length] + "..."

            if self._is_compact_prompt():
                curated_rule = self._format_curated_memory_rule(mem)
                if curated_rule:
                    parts.append(f"E{i}{relevance_indicator}: {curated_rule}")
                else:
                    parts.append(
                        f"E{i}{relevance_indicator}: outcome={outcome}; title={title}; "
                        f"summary={description}; lesson={content}"
                    )
            else:
                parts.append(f"\nExperience {i}{relevance_indicator}:")
                parts.append(f"  Outcome: {outcome}")
                parts.append(f"  Key point: {title}")
                parts.append(f"  Summary: {description}")
                parts.append(f"  Details: {content}")
        
        if not self._is_compact_prompt():
            parts.append("\nInstruction: apply an experience only if its pacing/CPA/phase conditions match the current state.")
        
        return "\n".join(parts)

    def _phase_bucket(self, timeleft: Optional[float]) -> str:
        if timeleft is None:
            return "unknown"
        if timeleft <= 0.05:
            return "final"
        if timeleft <= 0.20:
            return "late"
        if timeleft <= 0.60:
            return "middle"
        return "early"

    def _pacing_bucket(self, gap: Optional[float]) -> str:
        if gap is None:
            return "unknown"
        if gap >= 0.25:
            return "severe_underspend"
        if gap >= 0.10:
            return "underspend"
        if gap <= -0.25:
            return "severe_overspend"
        if gap <= -0.10:
            return "overspend"
        return "on_pace"

    def _cpa_bucket(self, ratio: Optional[float]) -> str:
        if ratio is None:
            return "unknown"
        if ratio < 1.0:
            return "unsafe"
        if ratio < 1.05:
            return "tight"
        if ratio < 1.20:
            return "mild_safe"
        if ratio < 1.60:
            return "safe"
        return "very_safe"

    def _build_retrieval_query(self, data_pool: SharedDataPool, insight: str) -> str:
        """Build a deterministic retrieval query with the state variables that matter."""
        current_data = data_pool.current_data if data_pool is not None else None
        lines = [
            f"agent_id: {self.agent_id}",
            f"agent_class: {self.__class__.__name__}",
        ]

        group_id = getattr(self, "group_id", None)
        if group_id is not None:
            lines.append(f"group_id: {group_id}")

        if current_data is not None and group_id is not None:
            state = None
            if hasattr(current_data, "group_states") and group_id in current_data.group_states:
                state = current_data.group_states[group_id]

            timeleft = float(state[0]) if state is not None and len(state) > 0 else None
            state_bgtleft = float(state[1]) if state is not None and len(state) > 1 else None
            weighted_bgtleft = None
            if hasattr(current_data, "budget_left_ratio"):
                weighted_bgtleft = self._get_group_metric(
                    current_data,
                    "budget_left_ratio",
                    group_id,
                    default=None,
                )
            bgtleft = weighted_bgtleft if weighted_bgtleft is not None else state_bgtleft
            gap = (bgtleft - timeleft) if bgtleft is not None and timeleft is not None else None
            snapshot = self._get_group_cpa_snapshot(current_data, group_id)
            lambda_base = None
            if hasattr(current_data, "lambda_base") and group_id in current_data.lambda_base:
                lambda_base = current_data.lambda_base[group_id]

            lines.extend([
                f"phase_bucket: {self._phase_bucket(timeleft)}",
                f"pacing_bucket: {self._pacing_bucket(gap)}",
                f"cpa_bucket: {self._cpa_bucket(snapshot.get('cpa_safety_ratio'))}",
            ])
            if timeleft is not None:
                lines.append(f"timeleft: {timeleft:.4f}")
            if bgtleft is not None:
                lines.append(f"budget_left_ratio: {bgtleft:.4f}")
            if gap is not None:
                lines.append(f"pacing_gap_bgtleft_minus_timeleft: {gap:.4f}")
            if snapshot.get("value_based_cpa") is not None:
                lines.append(f"value_based_cpa: {snapshot['value_based_cpa']:.4f}")
            if snapshot.get("cpa_constraint") is not None:
                lines.append(f"cpa_constraint: {snapshot['cpa_constraint']:.4f}")
            if snapshot.get("cpa_safety_ratio") is not None:
                lines.append(f"cpa_safety_ratio: {snapshot['cpa_safety_ratio']:.4f}")
            if lambda_base is not None:
                lines.append(f"lambda_base: {float(lambda_base):.4f}")
            value_snapshot = self._get_group_value_advantage(current_data, group_id)
            if value_snapshot["group_value_advantage"] is not None:
                lines.append(f"group_value_advantage: {value_snapshot['group_value_advantage']:.4f}")
                lines.append(f"value_advantage_bucket: {value_snapshot['value_advantage_bucket']}")
        elif current_data is not None:
            # BalanceAgent: summarize system-level pacing and CPA conditions.
            timeleft_values = []
            bgtleft_values = []
            cpa_ratios = []
            if hasattr(current_data, "group_states"):
                for gid, state in current_data.group_states.items():
                    if len(state) > 0:
                        timeleft_values.append(float(state[0]))
                    if hasattr(current_data, "budget_left_ratio") and gid in current_data.budget_left_ratio:
                        bgtleft_values.append(float(current_data.budget_left_ratio[gid]))
                    elif len(state) > 1:
                        bgtleft_values.append(float(state[1]))
                    cpa = self._get_group_cpa_snapshot(current_data, gid).get("cpa_safety_ratio")
                    if cpa is not None:
                        cpa_ratios.append(float(cpa))
            avg_timeleft = float(np.mean(timeleft_values)) if timeleft_values else None
            avg_bgtleft = float(np.mean(bgtleft_values)) if bgtleft_values else None
            avg_gap = (avg_bgtleft - avg_timeleft) if avg_timeleft is not None and avg_bgtleft is not None else None
            min_cpa_ratio = min(cpa_ratios) if cpa_ratios else None
            lines.extend([
                f"phase_bucket: {self._phase_bucket(avg_timeleft)}",
                f"system_pacing_bucket: {self._pacing_bucket(avg_gap)}",
                f"min_cpa_bucket: {self._cpa_bucket(min_cpa_ratio)}",
            ])
            if avg_timeleft is not None:
                lines.append(f"avg_timeleft: {avg_timeleft:.4f}")
            if avg_bgtleft is not None:
                lines.append(f"avg_budget_left_ratio: {avg_bgtleft:.4f}")
            if avg_gap is not None:
                lines.append(f"avg_pacing_gap_bgtleft_minus_timeleft: {avg_gap:.4f}")
            if min_cpa_ratio is not None:
                lines.append(f"min_cpa_safety_ratio: {min_cpa_ratio:.4f}")

        if insight:
            lines.extend(["llm_insight:", str(insight)[:1600]])
        return "\n".join(lines)

    def _get_group_metric(self, timestep_data: Any, attr_name: str, group_id: int, default: float = 0.0) -> float:
        """Safely read a numeric group metric from TimeStepData, including older checkpoints."""
        metrics = getattr(timestep_data, attr_name, None)
        if not metrics or group_id not in metrics:
            return default
        try:
            return float(metrics[group_id] or 0.0)
        except (TypeError, ValueError):
            return default

    def _get_group_cpa_snapshot(self, timestep_data: Any, group_id: int) -> Dict[str, Any]:
        """Return CPA fields using the value-based CPA used by training/evaluation."""
        cost = self._get_group_metric(timestep_data, "realAllCost", group_id)
        value = self._get_group_metric(timestep_data, "realAllValue", group_id)
        conversion = self._get_group_metric(timestep_data, "realAllConversion", group_id)
        cpa_constraint = self._get_group_metric(timestep_data, "cpa_constraint", group_id)

        value_based_cpa = cost / value if value > 0 else None
        cpa_safety_ratio = (
            cpa_constraint / value_based_cpa
            if value_based_cpa is not None and value_based_cpa > 0 and cpa_constraint > 0
            else None
        )
        return {
            "cost": cost,
            "value": value,
            "conversion": conversion,
            "cpa_constraint": cpa_constraint,
            "value_based_cpa": value_based_cpa,
            "cpa_safety_ratio": cpa_safety_ratio,
        }

    def _get_group_state_snapshot(self, timestep_data: Any, group_id: int) -> Dict[str, Any]:
        """Return deterministic pacing/CPA state used for memory labels and retrieval."""
        state = None
        if timestep_data is not None and hasattr(timestep_data, "group_states"):
            state = timestep_data.group_states.get(group_id)

        timeleft = float(state[0]) if state is not None and len(state) > 0 else None
        state_bgtleft = float(state[1]) if state is not None and len(state) > 1 else None
        budget_left_ratio = self._get_group_metric(
            timestep_data,
            "budget_left_ratio",
            group_id,
            default=state_bgtleft,
        )
        if budget_left_ratio is None:
            budget_left_ratio = state_bgtleft
        pacing_gap = (
            float(budget_left_ratio) - float(timeleft)
            if budget_left_ratio is not None and timeleft is not None
            else None
        )
        cpa_snapshot = self._get_group_cpa_snapshot(timestep_data, group_id)
        cpa_ratio = cpa_snapshot.get("cpa_safety_ratio")
        value_snapshot = self._get_group_value_advantage(timestep_data, group_id)
        return {
            "timeleft": timeleft,
            "budget_left_ratio": budget_left_ratio,
            "pacing_gap": pacing_gap,
            "pacing_gap_bgtleft_minus_timeleft": pacing_gap,
            "phase_bucket": self._phase_bucket(timeleft),
            "pacing_bucket": self._pacing_bucket(pacing_gap),
            "cpa_bucket": self._cpa_bucket(cpa_ratio),
            "group_value_advantage": value_snapshot.get("group_value_advantage"),
            "value_advantage_bucket": value_snapshot.get("value_advantage_bucket"),
            **cpa_snapshot,
        }

    def _format_value_based_cpa_line(
        self,
        timestep_data: Any,
        group_id: int,
        label: str = "**currentCPA(value-based)**",
        critical: bool = False,
    ) -> str:
        """Format CPA consistently with training/evaluation: realAllCost / realAllValue."""
        if not hasattr(timestep_data, "realAllCost") or group_id not in getattr(timestep_data, "realAllCost", {}):
            return ""

        snapshot = self._get_group_cpa_snapshot(timestep_data, group_id)
        critical_text = " (CRITICAL; matches training/evaluation CPA)" if critical else ""
        base = f"{label} - Actual value-based CPA so far{critical_text}"
        constraint_text = (
            f", Constraint: {snapshot['cpa_constraint']:.2f}"
            if snapshot["cpa_constraint"] > 0
            else ""
        )
        safety_text = (
            f", CPA safety ratio: {snapshot['cpa_safety_ratio']:.2f}x"
            if snapshot["cpa_safety_ratio"] is not None
            else ""
        )

        if snapshot["value_based_cpa"] is None:
            return (
                f"{base}: N/A (Cost: {snapshot['cost']:.2f}, "
                f"Cumulative value: {snapshot['value']:.4f}, "
                f"Discrete conv auxiliary: {snapshot['conversion']:.2f}{constraint_text})"
            )

        return (
            f"{base}: {snapshot['value_based_cpa']:.4f} "
            f"(Cost: {snapshot['cost']:.2f}, Cumulative value: {snapshot['value']:.4f}, "
            f"Discrete conv auxiliary: {snapshot['conversion']:.2f}{constraint_text}{safety_text})"
        )

    def _judge_success(self, reward: float, social_welfare: float = None, platform_revenue: float = None, num_advertisers: int = 1) -> bool:
        """
        判断单次决策是否成功（子类可重写）
        
        默认实现（用于BiddingAgent和BarAgent）：
        - 优先使用social_welfare（实际传入的是训练奖励）判断
        - **注意**：对于Bar/Bidding，传入的训练奖励已经是per-advertiser级别，不需要再除以人数
        - 兜底使用reward > 0
        
        Args:
            reward: 当前reward（通常是平台收入p_l）
            social_welfare: 社会福利/训练奖励（推荐传入）
            platform_revenue: 平台收入（可选）
            num_advertisers: 该group的广告主数量（如果未归一化则用于对齐）
            
        Returns:
            bool: 是否成功
        """
        from ..distill import (
            SUCCESS_THRESHOLD_REWARD,
            DATASET_BAR_REWARD_MEDIAN,
            DATASET_BIDDING_REWARD_MEDIAN
        )
        
        # 如果有social_welfare（实际传入的是reward_continuous/bar_reward/bidding_reward），用它判断（推荐）
        if social_welfare is not None:
            # 根据Agent类型使用对应的中位数阈值，注意传入的已经是per-advertiser平均值
            if self.agent_id.startswith("bar_agent_group_"):
                return social_welfare > DATASET_BAR_REWARD_MEDIAN
            elif self.agent_id.startswith("bidding_agent_group_"):
                return social_welfare > DATASET_BIDDING_REWARD_MEDIAN
            else:
                # 兼容旧逻辑
                avg_social_welfare_per_advertiser = social_welfare / max(num_advertisers, 1)
                return avg_social_welfare_per_advertiser > SUCCESS_THRESHOLD_REWARD
        # 兜底：使用reward判断（向后兼容）
        else:
            return reward > 0

    def _judge_success_batch(self, batch_rewards: list, social_welfare: float = None, platform_revenue: float = None, num_advertisers: int = 1) -> bool:
        """
        判断批量决策是否成功（子类可重写）
        
        默认实现：
        - 如果有social_welfare，用它判断（粒度对齐）
        - 否则判断多数reward为正
        
        Args:
            batch_rewards: reward列表
            social_welfare: 社会福利（累计值，per-group，可选）
            platform_revenue: 平台收入（可选）
            num_advertisers: 该group的广告主数量（默认1）
            
        Returns:
            bool: 是否成功
            
        Note:
            批量模式下，social_welfare是多个timestep的累计值
            需要先除以timestep数量，再除以num_advertisers
            简化：直接除以(timestep数 × num_advertisers)，与threshold比较
        """
        from ..distill import (
            SUCCESS_THRESHOLD_REWARD,
            DATASET_BAR_REWARD_MEDIAN,
            DATASET_BIDDING_REWARD_MEDIAN
        )
        
        # 如果有social_welfare，用它判断（粒度对齐）
        if social_welfare is not None:
            num_timesteps = len(batch_rewards) if batch_rewards else 1
            
            # 根据Agent类型使用对应的中位数阈值，传入的已经是per-advertiser和per-timestep的累加值
            # 所以只需要计算跨timesteps的均值
            if self.agent_id.startswith("bar_agent_group_"):
                return (social_welfare / num_timesteps) > DATASET_BAR_REWARD_MEDIAN
            elif self.agent_id.startswith("bidding_agent_group_"):
                return (social_welfare / num_timesteps) > DATASET_BIDDING_REWARD_MEDIAN
            else:
                avg_per_advertiser_per_timestep = social_welfare / (max(num_advertisers, 1) * num_timesteps)
                return avg_per_advertiser_per_timestep > SUCCESS_THRESHOLD_REWARD
        # 兜底：多数reward为正则成功
        else:
            positive_count = sum(1 for r in batch_rewards if r > 0)
            return positive_count > len(batch_rewards) / 2

    # 基于 kk3 的固定分组情况
    ADVERTISER_GROUPS = {0: 18, 1: 20, 2: 10}
    TOTAL_ADVERTISERS = sum({0: 18, 1: 20, 2: 10}.values())  # 48

    def _resolve_num_advertisers(self, group_id: Optional[int], fallback: int = 1) -> int:
        """直接使用常量获取分组广告主数量。"""
        if self.agent_id == "balance_agent":
            return self.TOTAL_ADVERTISERS
        if group_id is not None and group_id in self.ADVERTISER_GROUPS:
            return self.ADVERTISER_GROUPS[group_id]
        return max(int(fallback or 1), 1)

    def extract_trajectory_metrics(
        self,
        data_pool: Optional[SharedDataPool] = None,
        timestep_data: Optional[Any] = None,
        num_advertisers: int = 16,
    ) -> Dict[str, Any]:
        """
        提取当前（或指定）timestep的关键拍卖结果指标。

        说明：
        - 旧逻辑从trajectory文本反向解析指标，容易缺字段。
        - 新逻辑直接从TimeStepData（拍卖结果）抽取，保证字段完整性。
        """
        data = timestep_data
        if data is None and data_pool is not None:
            data = data_pool.current_data

        if data is None:
            return {
                "available": False,
                "agent_type": "unknown",
                "agent_id": self.agent_id,
                "message": "No timestep auction data available",
            }

        if self.agent_id == "balance_agent":
            total_social_welfare = sum(getattr(data, "reward_continuous", {}).values()) if hasattr(data, "reward_continuous") else 0.0
            total_platform_revenue = sum(getattr(data, "group_total_payments", {}).values()) if hasattr(data, "group_total_payments") else 0.0
            resolved_num_advertisers = self._resolve_num_advertisers(None, num_advertisers)

            if hasattr(data, "beta_t") and hasattr(data, "gamma_t") and data.beta_t:
                bidder_ids = sorted(data.beta_t.keys())
                exceeded_count = sum(
                    1 for bid in bidder_ids if data.beta_t.get(bid, 0) > data.gamma_t.get(bid, 0)
                )
                exceeded_ratio = exceeded_count / len(bidder_ids) if bidder_ids else 0.0
                avg_beta = sum(data.beta_t.values()) / len(data.beta_t) if data.beta_t else 0.0
                avg_gamma = sum(data.gamma_t.values()) / len(data.gamma_t) if data.gamma_t else 0.0
            else:
                exceeded_ratio = 0.0
                avg_beta = 0.0
                avg_gamma = 0.0

            return {
                "available": True,
                "agent_type": "balance",
                "agent_id": self.agent_id,
                "social_welfare": float(total_social_welfare),
                "platform_revenue": float(total_platform_revenue),
                "social_welfare_per_advertiser": float(total_social_welfare / max(resolved_num_advertisers, 1)),
                "platform_revenue_per_advertiser": float(total_platform_revenue / max(resolved_num_advertisers, 1)),
                "num_advertisers": int(resolved_num_advertisers),
                "revenue_welfare_ratio": float(total_platform_revenue / max(total_social_welfare, 0.01)),
                "exceeded_ratio": float(exceeded_ratio),
                "avg_beta": float(avg_beta),
                "avg_gamma": float(avg_gamma),
            }

        if self.agent_id.startswith("bar_agent_group_"):
            from ..distill import DATASET_BAR_REWARD_MEDIAN

            group_id = getattr(self, "group_id", None)
            if group_id is None:
                return {
                    "available": False,
                    "agent_type": "bar",
                    "agent_id": self.agent_id,
                    "message": "group_id missing for BarAgent",
                }

            gamma = (data.gamma_t.get(group_id, 0) or 0) if hasattr(data, "gamma_t") else 0
            beta = (data.beta_t.get(group_id, 0) or 0) if hasattr(data, "beta_t") else 0
            exceeded = beta > gamma

            resolved_num_advertisers = self._resolve_num_advertisers(group_id, num_advertisers)

            bar_reward = (data.bar_rewards.get(group_id, 0) or 0) if hasattr(data, "bar_rewards") else 0
            # orchestrator 中传入的 bar_reward 已经是单人平均。不要再除以 resolved_num_advertisers ！
            avg_reward_per_advertiser = bar_reward 
            threshold_met = avg_reward_per_advertiser > DATASET_BAR_REWARD_MEDIAN

            payment = (data.group_total_payments.get(group_id, 0) or 0) if hasattr(data, "group_total_payments") else 0
            state_snapshot = self._get_group_state_snapshot(data, group_id)

            return {
                "available": True,
                "agent_type": "bar",
                "agent_id": self.agent_id,
                "group_id": int(group_id),
                "gamma": float(gamma),
                "beta": float(beta),
                "beta_exceeds_gamma": bool(exceeded),
                "bar_reward": float(bar_reward),
                "avg_reward_per_advertiser": float(avg_reward_per_advertiser),
                "num_advertisers": int(resolved_num_advertisers),
                "threshold": float(DATASET_BAR_REWARD_MEDIAN),
                "threshold_met": bool(threshold_met),
                "payment": float(payment),
                **state_snapshot,
            }

        if self.agent_id.startswith("bidding_agent_group_"):
            group_id = getattr(self, "group_id", None)
            if group_id is None:
                return {
                    "available": False,
                    "agent_type": "bidding",
                    "agent_id": self.agent_id,
                    "message": "group_id missing for BiddingAgent",
                }

            if hasattr(data, "lambda_base"):
                if group_id not in data.lambda_base:
                    raise KeyError(
                        f"lambda_base missing for group_id {group_id}. Available groups: {list(data.lambda_base.keys())}"
                    )
                lambda_base = data.lambda_base[group_id]
            else:
                lambda_base = 1.0

            beta_t = (data.beta_t.get(group_id, 0) or 0) if hasattr(data, "beta_t") else 0
            gamma_t = (data.gamma_t.get(group_id, 0) or 0) if hasattr(data, "gamma_t") else 0
            alpha_t = (data.alpha_t or 0) if hasattr(data, "alpha_t") else 0
            lambda_t = lambda_base * (1 + beta_t)
            reward = (data.bidding_rewards.get(group_id, 0) or 0) if hasattr(data, "bidding_rewards") else 0
            reward_continuous = (data.reward_continuous.get(group_id, 0) or 0) if hasattr(data, "reward_continuous") else 0

            resolved_num_advertisers = self._resolve_num_advertisers(group_id, num_advertisers)
            state_snapshot = self._get_group_state_snapshot(data, group_id)

            return {
                "available": True,
                "agent_type": "bidding",
                "agent_id": self.agent_id,
                "group_id": int(group_id),
                "lambda_base": float(lambda_base),
                "beta": float(beta_t),
                "gamma": float(gamma_t),
                "alpha": float(alpha_t),
                "lambda": float(lambda_t),
                "reward": float(reward),
                "reward_continuous": float(reward_continuous),
                "reward_continuous_per_advertiser": float(reward_continuous / max(resolved_num_advertisers, 1)),
                "num_advertisers": int(resolved_num_advertisers),
                "beta_exceeds_gamma": bool(beta_t > gamma_t),
                **state_snapshot,
            }

        return {
            "available": False,
            "agent_type": "unknown",
            "agent_id": self.agent_id,
            "message": "Unsupported agent type for metric extraction",
        }

    def _format_auction_results(self, metrics: Dict[str, Any]) -> str:
        """将extract_trajectory_metrics输出格式化为可直接注入prompt/trajectory的文本。"""
        if not metrics.get("available", False):
            return f"Auction results unavailable: {metrics.get('message', 'unknown reason')}"

        agent_type = metrics.get("agent_type")
        lines: List[str] = []

        if agent_type == "balance":
            lines.append("**System Outcomes (Reflects Your Temperature Impact):**")
            lines.append(f"  - Social Welfare (total pValue from exposed ads): {metrics['social_welfare']:.2f}")
            lines.append(f"  - Social Welfare per advertiser: {metrics['social_welfare_per_advertiser']:.6f} (n={metrics['num_advertisers']})")
            lines.append(f"  - Platform Revenue (total payments): {metrics['platform_revenue']:.2f}")
            lines.append(f"  - Platform Revenue per advertiser: {metrics['platform_revenue_per_advertiser']:.6f}")
            lines.append(f"  - Revenue/Welfare Ratio: {metrics['revenue_welfare_ratio']:.4f}")
            lines.append(f"  - Bidders exceeding bar: {metrics['exceeded_ratio']*100:.1f}% (competition intensity)")
            lines.append(f"  - Average beta (bidding aggressiveness, range [-0.5, 0.5]): {metrics['avg_beta']:.4f}")
            lines.append(f"  - Average gamma (bar threshold, range [-0.5, 0.5]): {metrics['avg_gamma']:.4f}")
            return "\n".join(lines)

        if agent_type == "bar":
            exceeded = "✓ Yes" if metrics["beta_exceeds_gamma"] else "✗ No"
            threshold_status = "✓ Success" if metrics["threshold_met"] else "✗ Below threshold"
            gap = metrics.get("pacing_gap")
            gap_text = "unknown" if gap is None else f"{float(gap):.4f}"
            cpa_ratio = metrics.get("cpa_safety_ratio")
            cpa_text = "unknown" if cpa_ratio is None else f"{float(cpa_ratio):.4f}"
            lines.append(
                f"**State:** phase={metrics.get('phase_bucket', 'unknown')}, "
                f"pacing={metrics.get('pacing_bucket', 'unknown')}, "
                f"gap={gap_text}, CPA safety={cpa_text}"
            )
            lines.append(f"**Your Decision:** gamma={metrics['gamma']:.4f}")
            lines.append(f"**Bidding Agent Decision:** beta={metrics['beta']:.4f} (exceeded bar: {exceeded})")
            lines.append(f"**Outcome:** {threshold_status}")
            lines.append(
                f"  bar_reward={metrics['bar_reward']:.4f} "
                f"(avg/adv={metrics['avg_reward_per_advertiser']:.4f}, threshold={metrics['threshold']:.4f})"
            )
            lines.append(f"  advertisers_in_group={metrics['num_advertisers']}")
            lines.append(f"  payment={metrics['payment']:.4f}")
            return "\n".join(lines)

        if agent_type == "bidding":
            exceeded = "✓ Yes" if metrics["beta_exceeds_gamma"] else "✗ No"
            gap = metrics.get("pacing_gap")
            gap_text = "unknown" if gap is None else f"{float(gap):.4f}"
            cpa_ratio = metrics.get("cpa_safety_ratio")
            cpa_text = "unknown" if cpa_ratio is None else f"{float(cpa_ratio):.4f}"
            lines.append(
                f"**State:** phase={metrics.get('phase_bucket', 'unknown')}, "
                f"pacing={metrics.get('pacing_bucket', 'unknown')}, "
                f"gap={gap_text}, CPA safety={cpa_text}"
            )
            lines.append("**Decision & Outcome:**")
            lines.append(f"  - lambda_base (baseline bidding factor): {metrics['lambda_base']:.6f}")
            lines.append(f"  - beta (your adjustment factor): {metrics['beta']:.6f}")
            lines.append(
                f"  - gamma (bar threshold from Bar Agent): {metrics['gamma']:.6f} "
                "- Your beta must exceed this for reward"
            )
            lines.append(f"  - alpha (temperature adjustment from Balance Agent, range [-0.5, 0.5]): {metrics['alpha']:.6f}")
            lines.append(
                "    Higher alpha -> more exploration/cooperation (more diverse bidding), "
                "Lower -> more competition (more aggressive bidding)"
            )
            lines.append(f"  - lambda (final bidding factor): {metrics['lambda']:.6f}")
            lines.append(f"  - reward (discrete conversions): {metrics['reward']:.2f}")
            lines.append(f"  - reward_continuous (sum of pValues, PRIMARY): {metrics['reward_continuous']:.4f}")
            lines.append(
                f"  - reward_continuous per advertiser: {metrics['reward_continuous_per_advertiser']:.6f} "
                f"(n={metrics['num_advertisers']})"
            )
            lines.append(f"  - beta > gamma: {exceeded} (Required for reward eligibility)")
            return "\n".join(lines)

        return "Auction results unavailable: unsupported agent type"

    def _judge_success_from_auction_metrics(self, metrics: Dict[str, Any], reward: float) -> Optional[bool]:
        """基于训练奖励定义与结构化拍卖结果判断成功，避免从trajectory文本反推。"""
        if not metrics.get("available", False):
            return None

        from ..distill import (
            SUCCESS_THRESHOLD_REWARD,
            DATASET_PLATFORM_REVENUE_MEDIAN,
            DATASET_BAR_REWARD_MEDIAN,
            DATASET_BIDDING_REWARD_MEDIAN,
        )

        agent_type = metrics.get("agent_type", "unknown")
        if agent_type == "balance":
            # Balance 的训练目标是系统级双目标平衡（P 与 R），不直接使用单一 group reward。
            welfare_ok = metrics.get("social_welfare_per_advertiser", 0.0) > SUCCESS_THRESHOLD_REWARD
            revenue_ok = metrics.get("platform_revenue_per_advertiser", 0.0) > DATASET_PLATFORM_REVENUE_MEDIAN
            return bool(welfare_ok and revenue_ok)
        if agent_type == "bar":
            # Bar 的训练奖励定义：bar_rewards 已经是经过人数归一化的单人平均平台收入 * z（在 orchestrator 中完成）。
            # 判定口径：无需再次除以人数
            reward_ok = float(reward or 0.0) > DATASET_BAR_REWARD_MEDIAN
            gamma = float(metrics.get("gamma", 0.0) or 0.0)
            pacing = str(metrics.get("pacing_bucket") or "unknown")
            cpa_ratio = metrics.get("cpa_safety_ratio")
            cpa_tight = cpa_ratio is not None and float(cpa_ratio) < 1.05
            if cpa_tight or pacing in {"overspend", "severe_overspend"}:
                return bool(reward_ok and gamma >= -0.05)
            if pacing in {"underspend", "severe_underspend"} and not cpa_tight:
                return bool(reward_ok and gamma <= 0.05)
            return bool(reward_ok)
        if agent_type == "bidding":
            # Bidding 的训练奖励定义：bidding_rewards 是由 r_tot 算出的 r_trca，r_tot 本身已归一化。
            # 判定口径：无需再次除以人数
            reward_ok = float(reward or 0.0) > DATASET_BIDDING_REWARD_MEDIAN
            beta = float(metrics.get("beta", 0.0) or 0.0)
            gamma = float(metrics.get("gamma", 0.0) or 0.0)
            pacing = str(metrics.get("pacing_bucket") or "unknown")
            cpa_ratio = metrics.get("cpa_safety_ratio")
            if cpa_ratio is not None:
                cpa_ratio = float(cpa_ratio)
                if cpa_ratio < 1.0:
                    return bool(beta <= 0.02)
                if cpa_ratio < 1.05:
                    return bool(beta <= 0.08)
            if pacing == "severe_underspend" and cpa_ratio is not None and cpa_ratio >= 1.25:
                return bool(reward_ok and beta >= 0.15 and beta > gamma)
            if pacing == "underspend" and cpa_ratio is not None and cpa_ratio >= 1.08:
                return bool(reward_ok and beta >= 0.05 and beta > gamma)
            if pacing in {"overspend", "severe_overspend"}:
                return bool(beta <= 0.08)
            return bool(reward_ok)
        return None

    async def add_experience_to_bank(
        self,
        query: str,
        is_success: bool,
        agents_info: Optional[Dict[str, Any]] = None,
    ):
        """
        将经验添加到SEMAB（异步版本）
        
        Args:
            query: 查询/任务描述
            is_success: 是否成功
            agents_info: 可选，当前agent决策与拍卖结果信息
        """
        if self.reasoning_bank is None:
            return
        
        # 使用SEMAB的方法添加经验（异步调用，支持真正的并发蒸馏）
        await self.reasoning_bank.add_experience(
            query=query,
            is_success=is_success,
            agents_info=agents_info,
        )
    
    async def evolve(self, reward: float, timestep: int, batch_rewards: list = None, batch_timesteps: list = None, social_welfare: float = None, platform_revenue: float = None, **kwargs):
        """
        自进化：根据奖励和决策历史更新经验库
        支持批量蒸馏（一次处理多个timestep的决策）
        
        Args:
            reward: 当前timestep获得的奖励
            timestep: 当前时间步
            batch_rewards: 批量模式下的多个奖励列表（可选）
            batch_timesteps: 批量模式下的多个timestep列表（可选）
            social_welfare: 社会福利（reward_continuous，仅BalanceAgent使用）
            platform_revenue: 平台收入（仅BalanceAgent使用）
            **kwargs: 其他可选参数
        """
        if self.reasoning_bank is None or len(self.decision_history) == 0:
            return

        data_pool = kwargs.get('data_pool', None)
        default_num = self._resolve_num_advertisers(getattr(self, 'group_id', None), 16)
        num_advertisers = kwargs.get('num_advertisers', default_num)
        
        # 批量模式下，旧的trajectory蒸馏链路已移除。
        # 当前仅支持“单次问答 + 当前拍卖结果”的蒸馏（distill_agent_decision）。
        if batch_rewards is not None and batch_timesteps is not None:
            import logging
            logger = logging.getLogger(__name__)
            logger.info(
                "[%s] Skip batch trajectory distillation: single-step agent QA distillation is active.",
                self.agent_id,
            )
            return
            
        else:
            # 单步蒸馏模式：仅传递问答与当前拍卖结果，不再构造trajectory文本。
            last_decision = self.decision_history[-1]
            auction_metrics = self.extract_trajectory_metrics(
                data_pool=data_pool,
                timestep_data=(data_pool.current_data if data_pool is not None else None),
                num_advertisers=num_advertisers,
            )
            auction_results = self._format_auction_results(auction_metrics)
            
            query = self._build_retrieval_query(
                data_pool=data_pool,
                insight=last_decision.get('insight', f"Make adjustment decision at timestep {timestep} for {self.agent_id}"),
            )
            # 优先使用结构化拍卖结果进行成功判定（粒度在agents端统一对齐）。
            is_success = self._judge_success_from_auction_metrics(auction_metrics, reward)
            if is_success is None:
                # 兜底兼容：缺拍卖结果时回退旧逻辑。
                is_success = self._judge_success(reward, social_welfare, platform_revenue, num_advertisers)

            if self.agent_id == "balance_agent":
                distill_agent_type = "balance"
            elif self.agent_id.startswith("bar_agent_group_"):
                distill_agent_type = "bar"
            elif self.agent_id.startswith("bidding_agent_group_"):
                distill_agent_type = "bidding"
            else:
                distill_agent_type = "unknown"

            agents_info = {
                'agent_type': distill_agent_type,
                'agent_step2_prompt': last_decision.get('step2_prompt', ''),
                'agent_step2_response': last_decision.get('step2_response', ''),
                'auction_results': auction_results,
                'auction_metrics': auction_metrics,
            }
            
            await self.add_experience_to_bank(
                query=query,
                is_success=is_success,
                agents_info=agents_info,
            )


class BalanceAgent(BaseAgent):
    """
    平衡智能体
    控制竞争与合作的温度参数tau
    
    输出：温度参数调整因子 alpha
    温度参数：tau = tau_base * (1 + alpha)
    
    无明确奖励信号，通过整体系统表现进行自进化
    """
    
    def __init__(
        self,
        llm: Any,
        reasoning_bank: Optional[Any] = None,
        retrieval_k: int = 1,
        prompt_mode: str = "full",
    ):
        super().__init__(
            agent_id="balance_agent",
            llm=llm,
            reasoning_bank=reasoning_bank,
            adjustment_range=[-0.5, 0.5],
            retrieval_k=retrieval_k,
            prompt_mode=prompt_mode,
        )
    
    def get_role_description(self) -> str:
        return """You are a Balance Agent responsible for controlling the competition-cooperation dynamics 
        in a multi-advertiser bidding system. Your task is to adjust the temperature parameter that governs 
        how aggressively advertisers compete versus cooperate. 
        
        A higher temperature (positive adjustment) encourages more exploration and diverse bidding strategies.
        A lower temperature (negative adjustment) promotes more focused, competitive bidding.
        
        Your goal is to find the optimal balance that maximizes overall system efficiency."""
    
    def _judge_success(self, reward: float, social_welfare: float = None, platform_revenue: float = None, num_advertisers: int = 1) -> bool:
        """
        重写成功判断：BalanceAgent关注社会福利和平台收入是否高于基准
        
        **粒度对齐关键**：
        - social_welfare和platform_revenue是所有advertisers的总和
        - 需要除以num_advertisers得到per-advertiser平均值
        - 然后与per-advertiser阈值比较
        
        判断标准（简化版，基于实际数据）：
        1. 社会福利（平均每个advertiser） > DATASET_REWARD_MEDIAN（系统有正向价值）
        2. 平台收入（平均每个advertiser） > DATASET_PLATFORM_REVENUE_MEDIAN（平台有收益）
        
        Args:
            reward: 当前reward（对BalanceAgent是platform_revenue总和）
            social_welfare: 社会福利（所有advertisers的reward_continuous总和）
            platform_revenue: 平台收入（所有advertisers的总和）
            num_advertisers: 总广告主数量（默认1，实际应传入48）
            
        Returns:
            bool: 是否成功
        """
        # 导入常量
        from ..distill import SUCCESS_THRESHOLD_REWARD, DATASET_PLATFORM_REVENUE_MEDIAN
        
        # 如果缺少必要参数，使用默认判断（基于reward）
        if social_welfare is None or platform_revenue is None:
            return reward > DATASET_PLATFORM_REVENUE_MEDIAN
        
        # 粒度对齐：除以总广告主数量，得到per-advertiser平均值
        avg_social_welfare_per_advertiser = social_welfare / max(num_advertisers, 1)
        avg_platform_revenue_per_advertiser = platform_revenue / max(num_advertisers, 1)
        
        # 条件1：社会福利（per-advertiser）要高于中位数水平
        welfare_good = avg_social_welfare_per_advertiser > SUCCESS_THRESHOLD_REWARD
        
        # 条件2：平台收入（per-advertiser）要高于中位数水平
        revenue_good = avg_platform_revenue_per_advertiser > DATASET_PLATFORM_REVENUE_MEDIAN
        
        # 两个条件都满足才算成功
        return welfare_good and revenue_good
    
    def _judge_success_batch(self, batch_rewards: list, social_welfare: float = None, platform_revenue: float = None, num_advertisers: int = 1) -> bool:
        """
        重写批量成功判断：使用累计的social_welfare和platform_revenue
        
        **粒度对齐**：
        - social_welfare和platform_revenue是累计值（所有timesteps × 所有advertisers）
        - 需要除以(num_timesteps × num_advertisers)得到per-advertiser per-timestep平均值
        
        Args:
            batch_rewards: reward列表
            social_welfare: 批量期间的累计社会福利（所有timesteps × 所有advertisers）
            platform_revenue: 批量期间的累计平台收入（所有timesteps × 所有advertisers）
            num_advertisers: 总广告主数量
            
        Returns:
            bool: 是否成功
        """
        from ..distill import SUCCESS_THRESHOLD_REWARD, DATASET_PLATFORM_REVENUE_MEDIAN
        
        if social_welfare is None or platform_revenue is None:
            # 使用batch_rewards的多数判断
            positive_count = sum(1 for r in batch_rewards if r > 0)
            return positive_count > len(batch_rewards) / 2
        
        # 粒度对齐：除以(timesteps × advertisers)得到per-advertiser per-timestep平均值
        num_timesteps = len(batch_rewards) if batch_rewards else 1
        total_samples = max(num_advertisers, 1) * num_timesteps
        
        avg_social_welfare = social_welfare / total_samples
        avg_platform_revenue = platform_revenue / total_samples
        
        # 与阈值比较
        return (avg_social_welfare > SUCCESS_THRESHOLD_REWARD) and \
               (avg_platform_revenue > DATASET_PLATFORM_REVENUE_MEDIAN)
    
    def get_insight_and_analysis_prompt(self, context: str, data_pool: SharedDataPool) -> str:
        """第一步prompt：生成insight(用作检索) + 10个alpha范围的详细分析(700字)"""
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            analysis_schema = (
                '"analysis": "range analysis omitted; decide from current state, memory, and constraints"'
                if self._omit_range_analysis()
                else '''"range_analysis": {
    "negative": "when alpha<0 is best",
    "near_zero": "when alpha around 0 is best",
    "positive": "when alpha>0 is best"
  }'''
            )
            return f"""Role: Balance Agent. Choose alpha in [{self.adjustment_range[0]}, {self.adjustment_range[1]}] to tune tau=tau_base*(1+alpha).
Higher alpha means more cooperation/exploration; lower alpha means more competition/aggression.

Current system state:
{self._format_system_state_compact(data_pool)}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory_system(data_pool), max_chars=900, max_lines=12)}

Stats: avg_alpha={stats.get('avg_alpha_t', 'N/A')}; avg_beta={stats.get('avg_beta', 'N/A')}; avg_gamma={stats.get('avg_gamma', 'N/A')}.

Return JSON only:
{{
  "insight": "state diagnosis for retrieval, <=80 words",
  {analysis_schema}
}}
"""
        current_values = self._format_current_values_system_level(data_pool)
        bidding_reference = self._format_system_reference(data_pool)
        history_summary = self._format_recent_trajectory_system(data_pool)
        stats = data_pool.get_statistics()
        
        return f"""# YOUR ROLE
{self.get_role_description()}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM (SYSTEM-LEVEL)
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average alpha (your historical temperature adjustment factor, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  This shows your typical temperature setting tendency - use it as a reference for consistency or change
- Average beta (historical bidding adjustment from Bidding Agents, range [-0.5, 0.5]): {stats.get('avg_beta', 'N/A')}
  You set the temperature independently and simultaneously with the bidding agents. You don't know their current beta, only historical patterns.
- Average gamma (historical bar threshold from Bar Agents, range [-0.5, 0.5]): {stats.get('avg_gamma', 'N/A')}
  Bar agents set thresholds independently. You don't know their current gamma, only historical patterns.
- These show typical patterns: alpha is your temperature control, beta is bidding adjustment, gamma is bar adjustment

**Important: Your alpha will determine the competition-cooperation balance:**
- Final temperature: tau = tau_base * (1 + alpha)
- Higher alpha → higher tau → more exploration/cooperation (more diverse bidding)
- Lower alpha → lower tau → more competition (more aggressive bidding)
- Your alpha directly impacts how bidders compete and cooperate

Now based on all the information above:
1. **Current environment variables** - Complete system-level state information
2. **System reference** - Overall bidding landscape from all groups
3. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
4. **Historical adjustment statistics** - Your typical adjustment patterns
5. **Important** - Important things to keep in mind

Complete the following two tasks.

# YOUR TASK - PART 1: Generate Comprehensive Insight

Provide a detailed insight analyzing the current system-level dynamics. This insight will be used as a query to retrieve similar historical experiences from the knowledge base.

Consider:
1. **Competition vs Cooperation Balance**: Current temperature effect on group interactions
2. **Exploration vs Exploitation**: System-level strategy diversity needs
3. **Group Performance Variance**: Are groups converging or diverging?
4. **Temperature Effectiveness**: Historical alpha impact on overall system performance

# YOUR TASK - PART 2: Compact Temperature Adjustment Range Analysis

Analyze the advantages and disadvantages of alpha's each range compactly.

The 10 adjustment ranges: [-0.5,-0.4), [-0.4,-0.3), [-0.3,-0.2), [-0.2,-0.1), [-0.1,0.0), [0.0,0.1), [0.1,0.2), [0.2,0.3), [0.3,0.4), [0.4,0.5]

While making your analysis, consider the following:
1. **Historical Performance**: Adjustments that have previously improved overall system efficiency, reduced wasteful competition, and enhanced group coordination are valuable.
2. **Exploration of New Adjustments**: Exploring new adjustment ranges can potentially uncover better balance between competition and cooperation. Both positive adjustments (encouraging exploration) and negative adjustments (promoting focused competition) should be considered based on current system state.
3. **System Dynamics**: Different ranges suit different convergence states and group performance patterns.
4. **Balancing Stability and Innovation**: Strive to balance between maintaining temperature settings that have shown consistent performance and exploring new adjustments. A mix of historical strategy and new exploration could provide a balanced approach to optimize system-wide efficiency.

You must output a JSON in the following format, strictly adhering to a maximum word count of 700 words:
```json
{{
    "insight": "Your comprehensive system analysis here",
    "range_analysis": {{
        "[-0.5,-0.4)": "Analysis of this alpha range",
        "[-0.4,-0.3)": "Analysis of this alpha range",
        "[-0.3,-0.2)": "Analysis of this alpha range",
        "[-0.2,-0.1)": "Analysis of this alpha range",
        "[-0.1,0.0)": "Analysis of this alpha range",
        "[0.0,0.1)": "Analysis of this alpha range",
        "[0.1,0.2)": "Analysis of this alpha range",
        "[0.2,0.3)": "Analysis of this alpha range",
        "[0.3,0.4)": "Analysis of this alpha range",
        "[0.4,0.5]": "Analysis of this alpha range"
    }}
}}
```
"""
    
    def get_decision_prompt(self, context: str, data_pool: SharedDataPool, insight: str, analysis: str, memories: List[Dict] = None) -> str:
        """第二步prompt：基于insight和analysis生成决策"""
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            memory_section = self._format_memories(memories) if memories else "No relevant historical experiences found."
            if self._is_memory_first_prompt():
                return f"""Role: Balance Agent. Output alpha in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Use matching memory as the policy prior. Ignore memory if phase/pacing/CPA conditions do not match.
Objective: maximize CPA-penalized welfare and conversions while preserving revenue.
Rule: alpha>0 increases tau/cooperation; alpha<0 increases competition.

Memory:
{memory_section}

Current system state:
{self._format_system_state_compact(data_pool)}

Stats: avg_alpha={stats.get('avg_alpha_t', 'N/A')}; avg_beta={stats.get('avg_beta', 'N/A')}; avg_gamma={stats.get('avg_gamma', 'N/A')}; tau_base={data_pool.tau_base}.

Return JSON only, <=45 words:
{{"adjustment": 0.XXXX, "reason": "condition -> alpha"}}
"""
            return f"""Role: Balance Agent. Output alpha in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Objective: maximize CPA-penalized welfare and conversions while preserving revenue.
Rule: alpha>0 increases tau/cooperation; alpha<0 increases competition.

Insight: {self._compact_text(insight, max_chars=500, max_lines=6)}
Range analysis: {self._compact_text(analysis, max_chars=700, max_lines=8)}
Memory:
{memory_section}

Current system state:
{self._format_system_state_compact(data_pool)}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory_system(data_pool), max_chars=700, max_lines=10)}

Stats: avg_alpha={stats.get('avg_alpha_t', 'N/A')}; avg_beta={stats.get('avg_beta', 'N/A')}; avg_gamma={stats.get('avg_gamma', 'N/A')}; tau_base={data_pool.tau_base}.

Return JSON only, <=60 words:
{{"adjustment": 0.XXXX, "reason": "why this alpha"}}
"""
        current_values = self._format_current_values_system_level(data_pool)
        bidding_reference = self._format_system_reference(data_pool)
        history_summary = self._format_recent_trajectory_system(data_pool)
        stats = data_pool.get_statistics()
        
        # 格式化memories section
        memory_section = self._format_memories(memories) if memories else "📌 **No relevant historical experiences found.**"
        
        prompt = f"""# YOUR ROLE
{self.get_role_description()}

# YOUR ENVIRONMENT ANALYSIS
This is your comprehensive analysis of the current system-level dynamics. Use it to understand the overall state:
{insight}

# YOUR RANGE ANALYSIS
This is your detailed evaluation of all 10 adjustment ranges, analyzing advantages and disadvantages of each:
{analysis}

# RELEVANT HISTORICAL EXPERIENCES
These are similar past situations and their outcomes. Learn from these experiences:
{memory_section}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM (SYSTEM-LEVEL)
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average alpha (your historical temperature adjustment factor, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  {'This shows your typical temperature setting tendency - use it as a reference for consistency or change' if 'avg_alpha_t' in stats and stats.get('avg_alpha_t') is not None else 'No historical pattern available yet - this is your first decision'}
- Average beta (historical bidding adjustment from Bidding Agents, range [-0.5, 0.5]): {stats.get('avg_beta', 'N/A')}
  You set the temperature independently and simultaneously with the bidding agents. You don't know their current beta, only historical patterns. The bid for each PV in this timestep = pValue * lambda_base * (1 + beta).
- Average gamma (historical bar threshold from Bar Agents, range [-0.5, 0.5]): {stats.get('avg_gamma', 'N/A')}
  Bar agents set thresholds independently. You don't know their current gamma, only historical patterns. The minimum bid bar for each PV in this timestep = pValue * lambda_base * (1 + gamma).
- These show typical patterns when available: alpha is your temperature control, beta is bidding adjustment, gamma is bar setting

**Important: Your alpha will determine the competition-cooperation balance:**
- Final temperature: tau = {data_pool.tau_base} * (1 + alpha)
- Higher alpha → higher tau → more exploration/cooperation (more diverse bidding)
- Lower alpha → lower tau → more competition (more aggressive bidding)
- Your alpha directly impacts how bidders compete and cooperate

# YOUR TASK: Make Temperature Adjustment Decision

Now based on all the information above:
1. **Your environment analysis** - Understanding of current system dynamics
2. **Your range analysis** - Detailed evaluation of each adjustment range's pros/cons
3. **Historical experiences** - Similar past situations and their outcomes
4. **Current environment variables** - Complete system-level state information
5. **System reference** - Overall bidding landscape from all groups
6. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
7. **Historical adjustment statistics** - Your typical adjustment patterns
8. **Important** - Important things to keep in mind
    
Select the temperature adjustment factor: alpha.

**Adjustment Range**: [{self.adjustment_range[0]}, {self.adjustment_range[1]}]

You must output a JSON in the following format, strictly adhering to a maximum word count of 120 words:
```json
{{
    "adjustment": 0.XX,
    "reason": "Why this alpha"
}}
```
"""
        return prompt
    
    def _format_current_values_system_level(self, data_pool: SharedDataPool) -> str:
        """格式化系统级别的环境变量（Balance Agent需要看到所有bidder的详细状态）"""
        lines = []
        
        if not data_pool.current_data:
            return "No current data available"
        
        current_data = data_pool.current_data
        timestep = len(data_pool.history)
        total_timesteps = getattr(data_pool, 'total_timesteps', 48)
        tau_base = getattr(data_pool, 'tau_base', 1.0)
        
        # 系统级基本信息
        lines.append(f"timeStepIndex - Current time step in this episode: {timestep}")
        lines.append(f"tau_base - Base temperature parameter: {tau_base}")
        lines.append(f"  Your alpha will determine: tau = {tau_base} * (1 + alpha)")
        lines.append("")
        
        # 获取所有bidder（组）的信息
        if hasattr(current_data, 'group_states'):
            bidder_ids = sorted(current_data.group_states.keys())
            lines.append(f"## ALL BIDDERS IN THE SYSTEM (Total: {len(bidder_ids)} bidders)")
            lines.append("")
            
            for bidder_id in bidder_ids:
                lines.append(f"### BIDDER {bidder_id}")
                lines.append("")
                
                # Budget和CPA约束
                if hasattr(current_data, 'budget') and bidder_id in current_data.budget:
                    budget = current_data.budget[bidder_id]
                    lines.append(f"budget - Total budget for entire episode: {budget:.2f}")
                
                if hasattr(current_data, 'cpa_constraint') and bidder_id in current_data.cpa_constraint:
                    cpa = current_data.cpa_constraint[bidder_id]
                    lines.append(f"CPAConstraint - Maximum cost per conversion: {cpa:.2f}")
                
                # 当前实际CPA：使用训练/评价一致的 value-based CPA
                cpa_line = self._format_value_based_cpa_line(current_data, bidder_id)
                if cpa_line:
                    lines.append(cpa_line)
                
                # State向量（16维）
                state = current_data.group_states[bidder_id]
                if len(state) >= 16:
                    lines.append("")
                    lines.append("**State Vector (16 dimensions):**")
                    lines.append(f"  timeleft: {state[0]:.4f} ({state[0]*100:.1f}% time left)")
                    lines.append(f"  bgtleft: {state[1]:.4f} ({state[1]*100:.1f}% budget left)")
                    # 历史数据：如果是0则说明没有历史
                    lines.append(f"  avg_bid_all: {state[2]:.6f}" if state[2] > 0 else "  avg_bid_all: N/A")
                    lines.append(f"  avg_bid_last_3: {state[3]:.6f}" if state[3] > 0 else "  avg_bid_last_3: N/A")
                    lines.append(f"  avg_leastWinningCost_all: {state[4]:.6f}" if state[4] > 0 else "  avg_leastWinningCost_all: N/A")
                    lines.append(f"  avg_pValue_all: {state[5]:.6f}" if state[5] > 0 else "  avg_pValue_all: N/A")
                    lines.append(f"  avg_conversionAction_all: {state[6]:.6f}" if state[6] > 0 else "  avg_conversionAction_all: N/A")
                    lines.append(f"  avg_xi_all (win rate): {state[7]:.6f}" if state[7] > 0 else "  avg_xi_all (win rate): N/A")
                    lines.append(f"  avg_leastWinningCost_last_3: {state[8]:.6f}" if state[8] > 0 else "  avg_leastWinningCost_last_3: N/A")
                    lines.append(f"  avg_pValue_last_3: {state[9]:.6f}" if state[9] > 0 else "  avg_pValue_last_3: N/A")
                    lines.append(f"  avg_conversionAction_last_3: {state[10]:.6f}" if state[10] > 0 else "  avg_conversionAction_last_3: N/A")
                    lines.append(f"  avg_xi_last_3 (win rate): {state[11]:.6f}" if state[11] > 0 else "  avg_xi_last_3 (win rate): N/A")
                    # pValue_agg和volume是当前步骤的实时数据，不是历史数据，应该正常显示
                    lines.append(f"  pValue_agg (current step real-time data): {state[12]:.6f}")
                    lines.append(f"  timeStepIndex_volume_agg (current step real-time PV count): {int(state[13])}")
                    lines.append(f"  last_3_timeStepIndexs_volume: {int(state[14])}" if state[14] > 0 else "  last_3_timeStepIndexs_volume: N/A")
                    lines.append(f"  historical_volume: {int(state[15])}" if state[15] > 0 else "  historical_volume: N/A")
                
                # Lambda_base（如果有）
                if hasattr(current_data, 'lambda_base') and bidder_id in current_data.lambda_base:
                    lambda_base = current_data.lambda_base[bidder_id]
                    # 检查lambda_base是否为负值（不应该发生）
                    if lambda_base < 0:
                        logger.warning(f"[NEGATIVE-VALUE-WARNING] Bidder {bidder_id} lambda_base is NEGATIVE: {lambda_base:.6f}. This should not happen!")
                        lines.append(f"  lambda_base (from GAVE model): {lambda_base:.6f} *** WARNING: NEGATIVE VALUE ***")
                    else:
                        lines.append(f"  lambda_base (from GAVE model): {lambda_base:.6f}")
                    
                    # 检查state中是否有负值（除了timeleft和bgtleft）
                    for i in range(2, 16):  # 从索引2开始检查（跳过timeleft和bgtleft）
                        if state[i] < 0:
                            logger.warning(f"[NEGATIVE-VALUE-WARNING] Bidder {bidder_id} state[{i}] is NEGATIVE: {state[i]:.6f}")
                
                lines.append("")
        else:
            lines.append("No bidder state information available")
        
        return "\n".join(lines)
    
    def _format_system_reference(self, data_pool: SharedDataPool) -> str:
        """格式化系统级别的bidding算法参考信息（每个bidder的lambda_base）"""
        if not data_pool.current_data:
            return "System reference: Not available"
        
        lines = []
        lines.append("GAVE provides baseline bidding factors (lambda_base) for each bidder based on their state.")
        lines.append("")
        
        # 每个bidder的lambda_base
        if hasattr(data_pool.current_data, 'lambda_base'):
            lambda_bases = data_pool.current_data.lambda_base
            if lambda_bases:
                for bidder_id in sorted(lambda_bases.keys()):
                    lambda_base = lambda_bases[bidder_id]
                    lines.append(f"Bidder {bidder_id}: lambda_base = {lambda_base:.6f}")
                
                lines.append("")
                avg_lambda = sum(lambda_bases.values()) / len(lambda_bases)
                lines.append(f"Average lambda_base across all bidders: {avg_lambda:.6f}")
                lines.append("")
                lines.append("Note: Higher lambda_base → more aggressive baseline bidding")
                lines.append("      Lower lambda_base → more conservative baseline bidding")

        else:
            lines.append("Baseline bidding factors: Not yet available from GAVE model")
        
        return "\n".join(lines)
    
    def _format_recent_trajectory_system(self, data_pool: SharedDataPool) -> str:
        """
        格式化系统级别的最近trajectory数据（精简版，仅关键宏观指标）
        
        重点：展示能反映合作与竞争平衡的系统级指标
        - 社会福利（Social Welfare）：系统总体价值创造
        - 平台收入（Platform Revenue）：系统总体收入
        - 超bar比例：反映竞争激烈程度
        - beta/gamma均值：反映整体竞争策略
        """
        if self._omit_recent_trajectory():
            return "Recent trajectory context disabled by ablation."

        if len(data_pool.history) < 1:
            return "No trajectory data available yet"
        
        lines = ["## RECENT 5 STEPS TRAJECTORY DATA (System-Level Key Metrics)\n"]
        lines.append("**Your Goal**: Balance social welfare (total value created) and platform revenue (total income)")
        lines.append("**How**: Adjust temperature (tau) to control competition-cooperation dynamics\n")
        
        recent_data = data_pool.history[-5:]
        
        for i, data in enumerate(recent_data, 1):
            step_idx = len(data_pool.history) - len(recent_data) + i
            lines.append(f"### Step {step_idx}:")
            lines.append("")
            
            # 你的决策
            alpha_t = (data.alpha_t or 0) if hasattr(data, 'alpha_t') else 0
            tau_base = getattr(data_pool, 'tau_base', 1.0)
            tau_t = tau_base * (1 + alpha_t)
            
            lines.append(f"  **Your Decision:**")
            lines.append(f"    - alpha (temperature adjustment): {alpha_t:.6f}")
            lines.append(f"    - tau (final temperature): {tau_t:.6f}")
            lines.append("")
            
            # 系统结果：核心宏观指标
            if hasattr(data, 'bidding_rewards') and hasattr(data, 'reward_continuous'):
                # 社会福利 = 所有组的reward_continuous之和（成功曝光的pValue总和）
                total_social_welfare = sum(data.reward_continuous.values()) if data.reward_continuous else 0
                
                # 平台收入 = 所有组的总支付
                total_platform_revenue = sum(data.group_total_payments.values()) if hasattr(data, 'group_total_payments') else 0
                
                # 超bar比例（反映竞争激烈程度）
                if hasattr(data, 'beta_t') and hasattr(data, 'gamma_t'):
                    bidder_ids = sorted(data.beta_t.keys())
                    exceeded_count = sum(1 for bid in bidder_ids 
                                       if data.beta_t.get(bid, 0) > data.gamma_t.get(bid, 0))
                    exceeded_ratio = exceeded_count / len(bidder_ids) if bidder_ids else 0
                    
                    # beta和gamma的平均值（反映整体竞争策略）
                    avg_beta = sum(data.beta_t.values()) / len(data.beta_t) if data.beta_t else 0
                    avg_gamma = sum(data.gamma_t.values()) / len(data.gamma_t) if data.gamma_t else 0
                else:
                    exceeded_ratio = 0
                    avg_beta = 0
                    avg_gamma = 0
                
                lines.append(f"  **System Outcomes (Reflects Your Temperature Impact):**")
                lines.append(f"    - Social Welfare (total pValue from exposed ads): {total_social_welfare:.2f}")
                lines.append(f"    - Platform Revenue (total payments): {total_platform_revenue:.2f}")
                lines.append(f"    - Revenue/Welfare Ratio: {total_platform_revenue / max(total_social_welfare, 0.01):.4f}")
                lines.append(f"    - Bidders exceeding bar: {exceeded_ratio*100:.1f}% (competition intensity)")
                lines.append(f"    - Average beta (bidding aggressiveness, range [-0.5, 0.5]): {avg_beta:.4f}")
                lines.append(f"    - Average gamma (bar threshold, range [-0.5, 0.5]): {avg_gamma:.4f}")
            
            lines.append("")
        
        lines.append("**Interpretation Guide:**")
        lines.append("- Higher tau (via alpha) → more diverse bidding (cooperation) → potentially higher social welfare")
        lines.append("- Lower tau (via alpha) → more aggressive bidding (competition) → potentially higher platform revenue")
        lines.append("- Your task: Find the optimal tau that balances both social welfare and platform revenue")
        
        return "\n".join(lines)



class BarAgent(BaseAgent):
    """
    Bar智能体（每组一个）
    设定竞争基准bar
    
    输出：bar调整因子 gamma
    Bar参数：bar_lambda = lambda_base * (1 + gamma)
    
    奖励：r_bar = z * p_l
    其中 z = 1 if beta > gamma else 0
    p_l 是该组的总支付
    
    目标：设定合理的bar，使得出价智能体适度超过bar但不过度
    """
    
    def __init__(
        self,
        group_id: int,
        llm: Any,
        reasoning_bank: Optional[Any] = None,
        retrieval_k: int = 1,
        prompt_mode: str = "full",
    ):
        super().__init__(
            agent_id=f"bar_agent_group_{group_id}",
            llm=llm,
            reasoning_bank=reasoning_bank,
            adjustment_range=[-0.5, 0.5],
            retrieval_k=retrieval_k,
            prompt_mode=prompt_mode,
        )
        self.group_id = group_id
        
        # 奖励历史
        self.reward_history: List[float] = []
    
    def get_role_description(self) -> str:
        return f"""- You are a senior data analyst specializing in in-depth research and strategy development in the field of real-time bidding (RTB) advertising placement.
- You use advanced data analysis tools and algorithms to set a minimum bid bar that guides the advertiser's bidding strategy, positioning yourself to be rewarded when the bidding exceeds this threshold and successfully wins auctions.
- Your goal is to set an optimal bar that encourages competitive yet achievable bidding and adapts to budget and CPA constraints, specifically balancing the challenge level with reward maximization for whenever the bid beyond your bid bar.      
- You need to adjust the bid bar based on historical decision-making, current environmental conditions, and algorithmic bidding recommendations."""

    def _gamma_policy_text(self, lambda_base: float) -> str:
        return f"""Gamma sign policy:
- Bid bar = pValue * {lambda_base:.4f} * (1 + gamma).
- gamma > 0 raises the minimum bar. It does NOT raise advertiser bids or win probability; it can reduce eligible wins, spend, and welfare if beta does not exceed gamma.
- gamma < 0 lowers the minimum bar. It makes the bar easier to exceed and can help CPA-safe under-spending groups spend budget.
- If budget_left_ratio is materially above timeleft and CPA is safe, prefer gamma <= 0.05, often near 0 or negative. Do not justify positive gamma as increasing wins.
- Use high positive gamma mainly when spending is too fast or CPA is tight/unsafe and the bar should restrain eligibility."""
    
    def get_insight_and_analysis_prompt(self, context: str, data_pool: SharedDataPool) -> str:
        """第一步prompt：生成insight(用作检索) + 10个gamma范围的详细分析(700字)"""
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
                raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
            if self.group_id not in data_pool.current_data.lambda_base:
                raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
            lambda_base = data_pool.current_data.lambda_base[self.group_id]
            analysis_schema = (
                '"analysis": "range analysis omitted; decide from current state, memory, and constraints"'
                if self._omit_range_analysis()
                else '''"range_analysis": {
    "lower_bar": "when gamma<0 is best",
    "neutral_bar": "when gamma around 0 is best",
    "higher_bar": "when gamma>0 is best"
  }'''
            )
            return f"""Role: Bar Agent for group {self.group_id}. Choose gamma in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Bid bar = pValue * {lambda_base:.4f} * (1+gamma). Higher gamma raises revenue threshold but can block welfare/conversions.

{self._gamma_policy_text(lambda_base)}

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory(data_pool), max_chars=900, max_lines=12)}

Stats: avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only:
{{
  "insight": "bar-market diagnosis for retrieval, <=80 words",
  {analysis_schema}
}}
"""
        current_values = self._format_current_values_with_explanation(data_pool)
        bidding_reference = self._format_bidding_reference(data_pool)
        history_summary = self._format_recent_trajectory(data_pool)
        stats = data_pool.get_statistics()
        
        # 获取lambda_base用于prompt中的公式说明 - 必需数据，不存在则抛出异常
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        
        return f"""# YOUR ROLE
{self.get_role_description()}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM FOR ADVERTISER
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average gamma (your historical bar adjustment factor, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}
  This shows your typical bar setting tendency. Use it as a reference for consistency or change.
- Average beta (historical bidding adjustment from Bidding Agent in your group, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}
  You set the bar independently and simultaneously with the bidding agent in your group. You don't know their current beta, only historical patterns. The bid for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + beta).
- Average alpha (historical temperature adjustment from Balance Agent, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  Higher alpha → more exploration/cooperation (more diverse bidding), Lower → more competition (more aggressive bidding)
- These show typical patterns: gamma is your bar setting, beta is the bidding adjustment (from your group), alpha controls competition dynamics

**Important: how your gamma works:**
- The minimum bid bar for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + your_gamma).
- Higher gamma raises the minimum bar; it does not raise advertiser bids or win probability. It can reduce eligible wins, spend, and welfare if beta does not exceed gamma.
- Lower gamma lowers the minimum bar; it is more accessible and can help CPA-safe under-spending groups spend budget.
- When budget is behind pacing and CPA is safe, avoid high positive gamma; use near-zero or negative gamma unless there is clear evidence of over-spending or CPA risk.
- You get reward r_bar = z * p(where z=1 if bidding agent exceeds your bid_bar , else 0, and p is the total payment)

Now based on all the information above:
1. **Current environment variables** - Complete state information
2. **Bidding algorithm reference** - Lambda_base provided by GAVE model
3. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
4. **Historical adjustment statistics** - Typical adjustment patterns
5. **Important** - Important things to keep in mind

Complete the following two tasks.

# YOUR TASK - PART 1: Generate Comprehensive Insight

Provide a detailed insight analyzing the current bar strategy environment. This insight will be used as a query to retrieve similar historical experiences from the knowledge base.

# YOUR TASK - PART 2: Compact Bar Adjustment Range Analysis

Analyze the advantages and disadvantages of gamma's each range compactly.

The 10 ranges: [-0.5,-0.4), [-0.4,-0.3), [-0.3,-0.2), [-0.2,-0.1), [-0.1,0.0), [0.0,0.1), [0.1,0.2), [0.2,0.3), [0.3,0.4), [0.4,0.5]

You must output a JSON in the following format, strictly adhering to a maximum word count of 700 words:
```json
{{
    "insight": "Your detailed market and bar strategy analysis here",
    "range_analysis": {{
        "[-0.5,-0.4)": "Analysis of this gamma range",
        "[-0.4,-0.3)": "Analysis of this gamma range",
        "[-0.3,-0.2)": "Analysis of this gamma range",
        "[-0.2,-0.1)": "Analysis of this gamma range",
        "[-0.1,0.0)": "Analysis of this gamma range",
        "[0.0,0.1)": "Analysis of this gamma range",
        "[0.1,0.2)": "Analysis of this gamma range",
        "[0.2,0.3)": "Analysis of this gamma range",
        "[0.3,0.4)": "Analysis of this gamma range",
        "[0.4,0.5]": "Analysis of this gamma range"
    }}
}}
```
"""
    
    def get_decision_prompt(self, context: str, data_pool: SharedDataPool, insight: str, analysis: str, memories: List[Dict] = None) -> str:
        """第二步prompt：基于insight和analysis生成bar决策"""
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
                raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
            if self.group_id not in data_pool.current_data.lambda_base:
                raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
            lambda_base = data_pool.current_data.lambda_base[self.group_id]
            memory_section = self._format_memories(memories) if memories else "No relevant historical experiences found."
            if self._is_memory_first_prompt():
                return f"""Role: Bar Agent group {self.group_id}. Output gamma in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Use matching memory as the policy prior; ignore it if phase/pacing/CPA conditions mismatch.
Bid bar = pValue * {lambda_base:.4f} * (1+gamma). Balance platform revenue with achievable wins and CPA-safe welfare.

{self._gamma_policy_text(lambda_base)}

Memory:
{memory_section}

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Stats: avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only, <=45 words:
{{"adjustment": 0.XXXX, "reason": "condition -> gamma"}}
"""
            return f"""Role: Bar Agent group {self.group_id}. Output gamma in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Bid bar = pValue * {lambda_base:.4f} * (1+gamma). Balance platform revenue with achievable wins and CPA-safe welfare.

{self._gamma_policy_text(lambda_base)}

Insight: {self._compact_text(insight, max_chars=500, max_lines=6)}
Range analysis: {self._compact_text(analysis, max_chars=700, max_lines=8)}
Memory:
{memory_section}

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory(data_pool), max_chars=700, max_lines=10)}

Stats: avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only, <=60 words:
{{"adjustment": 0.XXXX, "reason": "why this gamma"}}
"""
        current_values = self._format_current_values_with_explanation(data_pool)
        bidding_reference = self._format_bidding_reference(data_pool)
        history_summary = self._format_recent_trajectory(data_pool)
        stats = data_pool.get_statistics()
        
        # 获取lambda_base用于prompt中的公式说明 - 必需数据，不存在则抛出异常
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        
        # 格式化memories section
        memory_section = self._format_memories(memories) if memories else "📌 **No relevant historical experiences found.**"
        
        prompt = f"""# YOUR ROLE
{self.get_role_description()}

# YOUR ENVIRONMENT ANALYSIS
This is your comprehensive analysis of the current bar strategy environment. Use it to understand the market situation:
{insight}

# YOUR RANGE ANALYSIS
This is your detailed evaluation of all 10 adjustment ranges, analyzing advantages and disadvantages of each:
{analysis}

# RELEVANT HISTORICAL EXPERIENCES
These are similar past situations and their outcomes. Learn from these experiences:
{memory_section}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM FOR ADVERTISER
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average gamma (your historical bar adjustment factor, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}
  This shows your typical bar setting tendency. Use it as a reference for consistency or change
- Average beta (historical bidding adjustment from Bidding Agent in your group, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}
  You set the bar independently and simultaneously with the bidding agent in your group. You don't know their current beta, only historical patterns. The bid for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + beta).
- Average alpha (historical temperature adjustment from Balance Agent, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  Higher alpha → more exploration/cooperation (more diverse bidding), Lower → more competition (more aggressive bidding)
- These show typical patterns: gamma is your bar setting, beta is the bidding adjustment (from your group), alpha controls competition dynamics

**Important: how your gamma works:**
- The minimum bid bar for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + your_gamma).
- Higher gamma raises the minimum bar; it does not raise advertiser bids or win probability. It can reduce eligible wins, spend, and welfare if beta does not exceed gamma.
- Lower gamma lowers the minimum bar; it is more accessible and can help CPA-safe under-spending groups spend budget.
- When budget is behind pacing and CPA is safe, avoid high positive gamma; use near-zero or negative gamma unless there is clear evidence of over-spending or CPA risk.
- You get r_bar = z * p(where z=1 if bidding agent exceeds your bid_bar , else 0, and p is the total payment)

# YOUR TASK: Set Bar Adjustment

Now based on all the information above:
1. **Your environment analysis** - Understanding of current market and bar strategy
2. **Your range analysis** - Detailed evaluation of each adjustment range's pros/cons
3. **Historical experiences** - Similar past situations and their outcomes
4. **Current environment variables** - Complete state information
5. **Bidding algorithm reference** - Lambda_base provided by GAVE model
6. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
7. **Historical adjustment statistics** - Typical adjustment patterns
8. **Important** - Important things to keep in mind

Select the bar adjustment factor: gamma.

**Adjustment Range**: [{self.adjustment_range[0]}, {self.adjustment_range[1]}]

You must output a JSON in the following format, strictly adhering to a maximum word count of 120 words:
```json
{{
    "adjustment": 0.XXXX,
    "reason": "Why this gamma"
}}
```
"""
        return prompt
    
    def _format_bar_history(self, data_pool: SharedDataPool) -> str:
        """格式化bar agent自己的历史决策和结果"""
        if len(data_pool.history) < 1:
            return "No historical data available yet."
        
        recent_history = data_pool.get_group_history(self.group_id, n_steps=5)
        if not recent_history:
            return "No historical data for this group yet."
        
        from ..distill import DATASET_BAR_REWARD_MEDIAN
        
        lines = ["Recent bar settings and outcomes:"]
        for i, data in enumerate(recent_history[-5:], 1):
            gamma = data.gamma_t.get(self.group_id, 0) if hasattr(data, 'gamma_t') else 0
            # BarAgent的奖励是bar_rewards (z * p_l)，不是reward
            bar_reward = data.bar_rewards.get(self.group_id, 0) if hasattr(data, 'bar_rewards') else 0
            # payment是group_total_payments
            payment = data.group_total_payments.get(self.group_id, 0) if hasattr(data, 'group_total_payments') else 0
            
            # 判断是否成功：基于per-advertiser阈值（广告主数来自固定分组配置）
            num_advertisers = self._resolve_num_advertisers(self.group_id, 16)
            
            avg_reward_per_advertiser = bar_reward / max(num_advertisers, 1)
            threshold_met = avg_reward_per_advertiser > DATASET_BAR_REWARD_MEDIAN
            
            # 显示信息（只显示阈值判断，因为bar_reward=0隐含bar未超过）
            success_str = "✓ Success" if threshold_met else "✗ Below threshold"
            
            lines.append(
                f"  Step {i}: gamma_t={gamma:.4f}, {success_str}, "
                f"Payment={payment:.4f}, BarReward={bar_reward:.4f} (avg/adv={avg_reward_per_advertiser:.4f})"
            )
        
        return "\n".join(lines)
    
    def _format_current_values_with_explanation(self, data_pool: SharedDataPool) -> str:
        """格式化当前所有环境变量（BarAgent版本，针对特定group）"""
        lines = []
        
        # 获取当前数据
        if not data_pool.current_data:
            return "No current data available"
        
        current_data = data_pool.current_data
        timestep = len(data_pool.history)
        total_timesteps = getattr(data_pool, 'total_timesteps', 48)
        
        # 基本环境变量
        # timeStepIndex
        lines.append(f"timeStepIndex - Current time step in this episode: {timestep}")
        
        # budget
        if hasattr(current_data, 'budget') and self.group_id in current_data.budget:
            budget = current_data.budget[self.group_id]
            lines.append(f"budget - Total budget for entire episode: {budget:.2f}")
        
        # CPAConstraint
        if hasattr(current_data, 'cpa_constraint') and self.group_id in current_data.cpa_constraint:
            cpa = current_data.cpa_constraint[self.group_id]
            lines.append(f"CPAConstraint - Maximum cost per conversion: {cpa:.2f}")
        
        # 当前实际CPA（关键决策指标）：使用训练/评价一致的 value-based CPA
        cpa_line = self._format_value_based_cpa_line(current_data, self.group_id, critical=True)
        if cpa_line:
            lines.append(cpa_line)
        
        # alpha (温度参数调整因子)
        if hasattr(current_data, 'alpha_t'):
            alpha_t = (current_data.alpha_t or 0)
            tau_base = getattr(data_pool, 'tau_base', 1.0)
            tau_t = tau_base * (1 + alpha_t)
            lines.append(f"alpha - Temperature adjustment factor (from Balance Agent): {alpha_t:.6f}")
            lines.append(f"  Determines tau (temperature parameter, range [2, 4]): tau = {tau_base} * (1 + {alpha_t:.6f}) = {tau_t:.6f}")
            lines.append(f"  Higher alpha → higher tau → more exploration/cooperation (more diverse bidding)")
            lines.append(f"  Lower alpha → lower tau → more competition (more aggressive bidding)")

        
        # 获取state向量并展开为独立变量
        state = None
        if hasattr(current_data, 'group_states') and self.group_id in current_data.group_states:
            state = current_data.group_states[self.group_id]
        
        if state is not None and len(state) >= 16:
            lines.append("")
            
            # timeleft
            lines.append(f"timeleft - Remaining time ratio: {state[0]:.4f} ({state[0]*100:.1f}% time left)")
            
            # bgtleft
            lines.append(f"bgtleft - Remaining budget ratio: {state[1]:.4f} ({state[1]*100:.1f}% budget left)")
            
            # avg_bid_all - 历史数据
            if state[2] > 0:
                lines.append(f"avg_bid_all - Historical avg bid (all past steps): {state[2]:.6f}")
            else:
                lines.append("avg_bid_all - Historical avg bid (all past steps): N/A")
            
            # avg_bid_last_3 - 近期数据
            if state[3] > 0:
                lines.append(f"avg_bid_last_3 - Recent avg bid (last 3 steps): {state[3]:.6f}")
            else:
                lines.append("avg_bid_last_3 - Recent avg bid (last 3 steps): N/A")
            
            # avg_leastWinningCost_all - 历史数据
            if state[4] > 0:
                lines.append(f"avg_leastWinningCost_all - Historical avg market winning price (all past): {state[4]:.6f}")
            else:
                lines.append("avg_leastWinningCost_all - Historical avg market winning price (all past): N/A")
            
            # avg_pValue_all - 历史数据
            if state[5] > 0:
                lines.append(f"avg_pValue_all - Historical avg pValue per PV (all past): {state[5]:.6f}")
            else:
                lines.append("avg_pValue_all - Historical avg pValue per PV (all past): N/A")
            
            # avg_conversionAction_all - 历史数据
            if state[6] > 0:
                lines.append(f"avg_conversionAction_all - Historical avg conversion rate (all past): {state[6]:.6f}")
            else:
                lines.append("avg_conversionAction_all - Historical avg conversion rate (all past): N/A")
            
            # avg_xi_all - 历史数据
            if state[7] > 0:
                lines.append(f"avg_xi_all - Historical avg win rate (all past): {state[7]:.6f}")
            else:
                lines.append("avg_xi_all - Historical avg win rate (all past): N/A")
            
            # avg_leastWinningCost_last_3 - 近期数据
            if state[8] > 0:
                lines.append(f"avg_leastWinningCost_last_3 - Recent avg market winning price (last 3): {state[8]:.6f}")
            else:
                lines.append("avg_leastWinningCost_last_3 - Recent avg market winning price (last 3): N/A")
            
            # avg_pValue_last_3 - 近期数据
            if state[9] > 0:
                lines.append(f"avg_pValue_last_3 - Recent avg pValue per PV (last 3): {state[9]:.6f}")
            else:
                lines.append("avg_pValue_last_3 - Recent avg pValue per PV (last 3): N/A")
            
            # avg_conversionAction_last_3 - 近期数据
            if state[10] > 0:
                lines.append(f"avg_conversionAction_last_3 - Recent avg conversion rate (last 3): {state[10]:.6f}")
            else:
                lines.append("avg_conversionAction_last_3 - Recent avg conversion rate (last 3): N/A")
            
            # avg_xi_last_3 - 近期数据
            if state[11] > 0:
                lines.append(f"avg_xi_last_3 - Recent avg win rate (last 3): {state[11]:.6f}")
            else:
                lines.append("avg_xi_last_3 - Recent avg win rate (last 3): N/A")
            
            # pValue_agg - 当前步骤实时数据（不是历史）
            lines.append(f"pValue_agg - **Current step aggregated pValue (KEY, real-time data)**: {state[12]:.6f}")
            
            # timeStepIndex_volume_agg - 当前步骤实时数据（不是历史）
            lines.append(f"timeStepIndex_volume_agg - Current step PV count (real-time data): {int(state[13])}")
            
            # last_3_timeStepIndexs_volume - 近期数据
            if state[14] > 0:
                lines.append(f"last_3_timeStepIndexs_volume - Total PV count in last 3 steps: {int(state[14])}")
            else:
                lines.append("last_3_timeStepIndexs_volume - Total PV count in last 3 steps: N/A")
            
            # historical_volume - 历史数据
            if state[15] > 0:
                lines.append(f"historical_volume - Cumulative PV count (all past steps): {int(state[15])}")
            else:
                lines.append("historical_volume - Cumulative PV count (all past steps): N/A")
        else:
            lines.append("")
            lines.append("## State Vector (16 dimensions)")
            lines.append("State vector not available for current timestep")
        
        # 添加关键指标说明
        lines.append("")
        lines.append("## Key Metrics in Trajectory")
        lines.append("")
        lines.append("reward - Total conversions in current step (discrete)")
        lines.append("reward_continuous - Sum of pValues from exposed PVs (**PRIMARY TARGET**)")
        lines.append("action - Ratio of total_bid / total_value (bidding aggressiveness)")
        
        return "\n".join(lines)
    
    def _analyze_bar_performance(self, data_pool: SharedDataPool) -> str:
        """分析历史bar设置的表现"""
        if len(data_pool.history) < 3:
            return """Historical data is limited. Consider:
- Conservative bars (negative adjustments) are easier to exceed but yield lower payments
- Aggressive bars (positive adjustments) yield higher payments when exceeded but have lower success rate
- Explore different levels to find the optimal balance"""
        
        history = data_pool.get_group_history(self.group_id, n_steps=20)
        
        # 统计成功率和平均奖励
        total_steps = len(history)
        success_count = sum(
            1 for d in history 
            if hasattr(d, 'reward') and d.reward.get(self.group_id, 0) > 0
        )
        success_rate = success_count / total_steps if total_steps > 0 else 0
        
        # 统计不同gamma范围的表现
        ranges = [
            (-0.5, -0.3, "Very Low"), 
            (-0.3, -0.1, "Low"), 
            (-0.1, 0.1, "Moderate"), 
            (0.1, 0.3, "High"), 
            (0.3, 0.5, "Very High")
        ]
        
        range_analysis = []
        for r_min, r_max, label in ranges:
            range_data = [
                d for d in history 
                if hasattr(d, 'gamma_t') and 
                r_min <= d.gamma_t.get(self.group_id, 0) < r_max
            ]
            
            if range_data:
                range_success = sum(
                    1 for d in range_data 
                    if hasattr(d, 'reward') and (d.reward.get(self.group_id, 0) or 0) > 0
                )
                range_success_rate = range_success / len(range_data)
                avg_reward = sum(
                    (d.reward.get(self.group_id, 0) or 0)
                    for d in range_data if hasattr(d, 'reward')
                ) / len(range_data)
                
                range_analysis.append(
                    f"  {label} bars [{r_min:.1f}, {r_max:.1f}): "
                    f"{len(range_data)} times, Success rate={range_success_rate:.1%}, "
                    f"Avg reward={avg_reward:.4f}"
                )
        
        lines = [
            f"Overall success rate (bar exceeded): {success_rate:.1%} ({success_count}/{total_steps} times)",
            "",
            "Performance by bar level:"
        ]
        lines.extend(range_analysis if range_analysis else ["  No sufficient data for range analysis"])
        
        lines.append("")
        lines.append("Key insight: Find the sweet spot - not too easy (low rewards) nor too hard (no rewards)")
        
        return "\n".join(lines)
    
    def update_reward(self, reward: float):
        """更新奖励历史"""
        self.reward_history.append(reward)
    
    def _format_bidding_reference(self, data_pool: SharedDataPool) -> str:
        """格式化算法给出的bidding factor参考值（BarAgent版本）"""
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            return "Baseline bidding factor (λ_base): Not available - will be provided by GAVE model"
        
        # 直接访问lambda_base[self.group_id]，如果不存在则抛出异常
        # 这样可以及时发现数据不一致问题，而不是使用默认值掩盖错误
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        
        # GAVE算法参考信息
        return f"""GAVE Introduction: GAVE (Generative Auto-Bidding with Value-Guided Explorations) is a Decision Transformer-based bidding method accepted by SIGIR'25. It uses a causal self-attention mechanism to learn from historical trajectory data and generate optimal bidding strategies. The model takes state sequences as input and outputs a bidding factor that balances value maximization under budget and CPA constraints.

The reference bidding factor it provides is: {lambda_base:.4f}."""
    
    def _format_recent_trajectory(self, data_pool: SharedDataPool) -> str:
        """
        格式化最近的trajectory数据（BarAgent版本 - 精简版）
        
        重点：反映bar设置的效果
        - 决策：gamma（bar调整因子）
        - 结果：bar_reward（z * 平台收入），beta>gamma状态
        - 关键状态：预算、时间、市场价格、pValue
        - CPA：成本效率
        """
        if self._omit_recent_trajectory():
            return "Recent trajectory context disabled by ablation."

        if len(data_pool.history) < 1:
            return "No historical trajectory data available yet."
        
        lines = ["## RECENT 5 STEPS TRAJECTORY DATA\n"]
        lines.append("**Your Goal**: Set a reasonable bar (gamma) to make bidding agents moderately exceed it")
        lines.append("**Reward**: You get platform revenue only when beta > gamma\n")
        
        # 获取最近5步的数据
        recent_data = data_pool.history[-5:]
        
        for i, data in enumerate(recent_data, 1):
            lines.append(f"### Step {len(data_pool.history) - len(recent_data) + i}")
            threshold_value = None
            
            # State向量
            if hasattr(data, 'group_states') and self.group_id in data.group_states:
                state = data.group_states[self.group_id]
                if len(state) >= 16:
                    lines.append(f"**State (16-dim):**")
                    lines.append(f"  timeleft={state[0]:.4f}, bgtleft={state[1]:.4f}")
                    lines.append(f"  avg_bid_all={state[2]:.6f}, avg_bid_last_3={state[3]:.6f}")
                    lines.append(f"  avg_market_price_all={state[4]:.6f}, avg_pValue_all={state[5]:.6f}")
                    lines.append(f"  avg_conversion_all={state[6]:.6f}, avg_winrate_all={state[7]:.6f}")
                    lines.append(f"  avg_market_price_last_3={state[8]:.6f}, avg_pValue_last_3={state[9]:.6f}")
                    lines.append(f"  avg_conversion_last_3={state[10]:.6f}, avg_winrate_last_3={state[11]:.6f}")
                    lines.append(f"  **pValue_agg={state[12]:.6f}** (current value opportunity)")
                    lines.append(f"  volume_current={int(state[13])}, volume_last_3={int(state[14])}, volume_all={int(state[15])}")
            
            # 决策信息
            if hasattr(data, 'gamma_t') and self.group_id in data.gamma_t:
                gamma = (data.gamma_t[self.group_id] or 0)
                lines.append(f"**Your Decision:** gamma={gamma:.4f}")
            
            if hasattr(data, 'beta_t') and self.group_id in data.beta_t:
                beta = (data.beta_t[self.group_id] or 0)
                exceeded = "✓ Yes" if beta > gamma else "✗ No"
                lines.append(f"**Bidding Agent Decision:** beta={beta:.4f} (exceeded bar: {exceeded})")
            
            # 结果信息
            if hasattr(data, 'bar_rewards') and self.group_id in data.bar_rewards:
                from ..distill import DATASET_BAR_REWARD_MEDIAN
                threshold_value = float(DATASET_BAR_REWARD_MEDIAN)
                
                bar_reward = (data.bar_rewards[self.group_id] or 0)
                
                # bar_reward是per-group的，需要除以广告主数量（来自固定分组配置）
                num_advertisers = self._resolve_num_advertisers(self.group_id, 16)
                
                avg_reward_per_advertiser = bar_reward / max(num_advertisers, 1)
                
                # 是否达到阈值（per-advertiser平均值 > 中位数）
                threshold_met = avg_reward_per_advertiser > threshold_value
                
                # 显示信息（只显示阈值判断）
                threshold_status = "✓ Success" if threshold_met else "✗ Below threshold"
                lines.append(f"**Outcome:** {threshold_status}")
                lines.append(f"  bar_reward={bar_reward:.4f} (avg/adv={avg_reward_per_advertiser:.4f}, threshold={threshold_value:.4f})")
            
            if hasattr(data, 'group_total_payments') and self.group_id in data.group_total_payments:
                payment = (data.group_total_payments[self.group_id] or 0)
                lines.append(f"  payment={payment:.4f}")
            
            lines.append("")
        
        return "\n".join(lines)


class BiddingAgent(BaseAgent):
    """
    出价智能体（每组一个）
    决定该组的出价参数
    
    输出：出价调整因子 beta_t
    出价参数：lambda_t = lambda_base * (1 + beta_t)
    
    奖励：r_bidding = z * r_TRCA
    其中 z = 1 if beta_t > gamma_t else 0
    r_TRCA = a_l * r_tot (Temperature-Regularized Credit Assignment)
    a_l = exp(b_l/tau) / Σ exp(b_k/tau)
    
    目标：最大化组的长期奖励
    """
    
    def __init__(
        self,
        group_id: int,
        llm: Any,
        reasoning_bank: Optional[Any] = None,
        retrieval_k: int = 1,
        prompt_mode: str = "full",
        beta_control_mode: str = "none",
    ):
        super().__init__(
            agent_id=f"bidding_agent_group_{group_id}",
            llm=llm,
            reasoning_bank=reasoning_bank,
            adjustment_range=[-0.5, 0.5],
            retrieval_k=retrieval_k,
            prompt_mode=prompt_mode,
        )
        self.group_id = group_id
        self.beta_control_mode = beta_control_mode
        
        # 奖励历史
        self.reward_history: List[float] = []

    def _current_memory_prior_snapshot(self, data_pool: SharedDataPool) -> Dict[str, Optional[float]]:
        current_data = data_pool.current_data if data_pool is not None else None
        if current_data is None:
            return {
                "timeleft": None,
                "bgtleft": None,
                "pacing_gap": None,
                "cpa_safety_ratio": None,
                "phase_bucket": "unknown",
                "pacing_bucket": "unknown",
                "cpa_bucket": "unknown",
            }

        state = None
        if hasattr(current_data, "group_states") and self.group_id in current_data.group_states:
            state = current_data.group_states[self.group_id]

        timeleft = float(state[0]) if state is not None and len(state) > 0 else None
        state_bgtleft = float(state[1]) if state is not None and len(state) > 1 else None
        weighted_bgtleft = None
        if hasattr(current_data, "budget_left_ratio"):
            weighted_bgtleft = self._get_group_metric(
                current_data,
                "budget_left_ratio",
                self.group_id,
                default=None,
            )
        bgtleft = weighted_bgtleft if weighted_bgtleft is not None else state_bgtleft
        pacing_gap = (bgtleft - timeleft) if bgtleft is not None and timeleft is not None else None
        cpa_ratio = self._get_group_cpa_snapshot(current_data, self.group_id).get("cpa_safety_ratio")
        value_snapshot = self._get_group_value_advantage(current_data, self.group_id)
        return {
            "timeleft": timeleft,
            "bgtleft": bgtleft,
            "pacing_gap": pacing_gap,
            "cpa_safety_ratio": cpa_ratio,
            "phase_bucket": self._phase_bucket(timeleft),
            "pacing_bucket": self._pacing_bucket(pacing_gap),
            "cpa_bucket": self._cpa_bucket(cpa_ratio),
            "group_value_advantage": value_snapshot["group_value_advantage"],
            "value_advantage_bucket": value_snapshot["value_advantage_bucket"],
        }

    def _memory_value(self, memory: Dict, key: str) -> str:
        value = memory.get(key)
        if value is not None:
            return str(value)
        text = "\n".join(
            str(memory.get(field, "") or "")
            for field in ("title", "description", "content", "lesson", "query")
        )
        patterns = (
            rf"\b{re.escape(key)}=([^;\s,\n]+)",
            rf"\b{re.escape(key)}:\s*([^;\n]+)",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1).strip().rstrip(".")
        return ""

    def _memory_float_value(self, memory: Dict, key: str) -> Optional[float]:
        value = self._memory_value(memory, key)
        if not value:
            return None
        try:
            return float(str(value).rstrip("x"))
        except (TypeError, ValueError):
            return None

    def _failure_memory_beta_bounds(
        self,
        memory: Dict,
        beta_bucket: str,
        gap: Optional[float],
        ratio: Optional[float],
        phase: str,
    ) -> Optional[Tuple[float, float, str]]:
        outcome = self._memory_value(memory, "outcome").lower()
        is_success = memory.get("is_success")
        if outcome != "failure" and is_success is not False:
            return None

        impact = self._memory_value(memory, "impact_type").lower()
        delta_p = self._memory_float_value(memory, "delta_P")
        delta_r = self._memory_float_value(memory, "delta_R")
        hurt_welfare = (
            impact in {"broad_spendout_hurt_welfare", "revenue_loss_without_welfare_gain"}
            or (delta_p is not None and delta_p < -10.0)
        )
        if not hurt_welfare:
            if impact == "underdelivery_hurt_welfare" and ratio is not None and ratio >= 1.08:
                return 0.05, 0.20, "failure_memory/underdelivery_recovery"
            return None

        if beta_bucket not in {"high_positive", "moderate_positive"}:
            return None

        severe_safe_recovery = (
            phase in {"late", "final"}
            and gap is not None
            and gap >= 0.25
            and ratio is not None
            and ratio >= 1.25
        )
        if impact == "revenue_loss_without_welfare_gain":
            # This failure means the historical behavior lost platform revenue
            # without enough welfare gain.  It should not cap beta downward;
            # let the normal positive pacing/CPA memory bounds protect revenue.
            return None

        upper = 0.10
        lower = -0.02
        if severe_safe_recovery:
            # Very late safe underspend needs a real recovery channel.  Keep the
            # guardrail active, but avoid choking budget spend down to near zero.
            lower = max(lower, 0.05)
            upper = max(upper, 0.22 if ratio >= 1.60 else 0.16)
        return lower, upper, f"{beta_bucket}/failure_guard:{impact or 'negative_delta'}"

    def _memory_cpa_compatible(self, memory_cpa: str, current_cpa: str) -> bool:
        if not memory_cpa or memory_cpa == "unknown" or current_cpa == "unknown":
            return True
        safe_set = {"mild_safe", "safe", "very_safe"}
        if memory_cpa in safe_set and current_cpa in safe_set:
            return True
        return memory_cpa == current_cpa

    def _memory_prior_bounds(
        self,
        memories: List[Dict],
        snapshot: Dict[str, Optional[float]],
    ) -> Optional[Tuple[float, float, str]]:
        if not memories:
            return None

        current_phase = str(snapshot.get("phase_bucket") or "unknown")
        current_pacing = str(snapshot.get("pacing_bucket") or "unknown")
        current_cpa = str(snapshot.get("cpa_bucket") or "unknown")
        gap = snapshot.get("pacing_gap")
        ratio = snapshot.get("cpa_safety_ratio")

        known_unsafe = ratio is not None and ratio < 1.0
        cpa_tight = ratio is not None and ratio < 1.05
        cpa_safe = ratio is not None and ratio >= 1.20
        group_value_advantage = snapshot.get("group_value_advantage")

        for memory in memories:
            beta_bucket = self._memory_value(memory, "beta_bucket")
            if beta_bucket not in {
                "high_positive",
                "moderate_positive",
                "near_zero",
                "near_zero_or_negative",
                "negative_or_zero",
            }:
                continue

            memory_phase = self._memory_value(memory, "phase_bucket") or self._memory_value(memory, "phase")
            memory_pacing = self._memory_value(memory, "pacing_bucket") or self._memory_value(memory, "pacing")
            memory_cpa = self._memory_value(memory, "cpa_bucket")
            if memory_phase and memory_phase != "unknown" and memory_phase != current_phase:
                continue
            if memory_pacing and memory_pacing != "unknown" and memory_pacing != current_pacing:
                continue
            if not self._memory_cpa_compatible(memory_cpa, current_cpa):
                continue

            failure_bounds = self._failure_memory_beta_bounds(
                memory=memory,
                beta_bucket=beta_bucket,
                gap=gap,
                ratio=ratio,
                phase=current_phase,
            )
            if failure_bounds is not None:
                return failure_bounds

            if known_unsafe or cpa_tight:
                return -0.30, 0.0, f"{beta_bucket}/cpa_guard"
            if beta_bucket == "high_positive":
                lower = 0.30 if cpa_safe else 0.10
                upper = 0.50 if cpa_safe else 0.25
            elif beta_bucket == "moderate_positive":
                lower = 0.12 if cpa_safe else 0.05
                upper = 0.40 if cpa_safe else 0.20
            elif beta_bucket == "near_zero_or_negative":
                lower = -0.30
                upper = -0.05 if gap is not None and gap <= -0.25 else 0.0
            elif beta_bucket == "negative_or_zero":
                lower, upper = -0.30, 0.0
            else:
                lower, upper = -0.05, 0.10

            if beta_bucket in {"high_positive", "moderate_positive"}:
                if group_value_advantage is None:
                    upper = min(upper, 0.30)
                    lower = min(lower, 0.08)
                elif group_value_advantage < 0.85:
                    upper = min(upper, 0.18)
                    lower = min(lower, 0.03)
                elif group_value_advantage < 1.05:
                    upper = min(upper, 0.26)
                    lower = min(lower, 0.08)
                if lower > upper:
                    lower = upper

            return lower, upper, beta_bucket

        return None

    def _postprocess_adjustment(
        self,
        adjustment: float,
        reason: str,
        data_pool: SharedDataPool,
        memories: List[Dict],
    ) -> Tuple[float, str]:
        if self.beta_control_mode not in {"memory-prior-clamp", "value-memory-prior"}:
            return adjustment, reason

        prior = self._memory_prior_bounds(
            memories=memories,
            snapshot=self._current_memory_prior_snapshot(data_pool),
        )
        if prior is None:
            return adjustment, reason

        lower, upper, source = prior
        controlled = max(lower, min(upper, float(adjustment)))
        if abs(controlled - float(adjustment)) <= 1e-9:
            return adjustment, reason

        import logging
        logger = logging.getLogger(__name__)
        logger.info(
            "[%s] Memory-prior beta clamp: %.4f -> %.4f via %s bounds [%.2f, %.2f]",
            self.agent_id,
            float(adjustment),
            controlled,
            source,
            lower,
            upper,
        )
        return controlled, f"{reason} | memory_prior_clamp={source} [{lower:+.2f},{upper:+.2f}]"
    
    def get_role_description(self) -> str:
        return f"""- You are a senior data analyst specializing in in-depth research and strategy development in the field of real-time bidding (RTB) advertising placement.
- You use advanced data analysis tools and algorithms to guide advertisers to gain an advantage in fierce market competition.
- Your goal is to maximize the sum of pValues from won impressions through data analysis and algorithm adjustments given the budget and CPA constraint for the Period.
- You need to adjust the bid based on historical decision-making, current environmental conditions, and algorithmic bidding recommendations."""

    def _format_beta_semantics_and_pacing(self, data_pool: SharedDataPool, lambda_base: float) -> str:
        """Bidding-specific guardrails for beta sign, budget pacing, and concurrent gamma."""
        lines = [
            "**Beta sign semantics (do not invert):**",
            f"- beta > 0 increases lambda above GAVE: lambda = {lambda_base:.4f} * (1 + beta). This raises bids, accelerates budget spend, and increases platform revenue pressure when CPA is safe.",
            f"- beta = 0 keeps the GAVE baseline: lambda = {lambda_base:.4f}.",
            "- beta < 0 decreases lambda below GAVE. This lowers bids and slows spending; it is conservative, not aggressive.",
            "- Never describe a negative beta as aggressive. If you want more wins/spend/revenue, move beta upward.",
            "- The same-timestep gamma is chosen concurrently by the Bar Agent, so you do not know the current gamma when choosing beta. Use historical gamma only as context, not as a hard current-step fact.",
            "",
            "**Budget pacing guidance:**",
        ]

        current_data = data_pool.current_data
        if not current_data:
            lines.append("- Current pacing data is unavailable; rely on recent trajectory and historical statistics.")
            return "\n".join(lines)

        state = None
        if hasattr(current_data, "group_states") and self.group_id in current_data.group_states:
            state = current_data.group_states[self.group_id]

        timeleft = float(state[0]) if state is not None and len(state) > 0 else None
        state_bgtleft = float(state[1]) if state is not None and len(state) > 1 else None
        weighted_bgtleft = None
        if hasattr(current_data, "budget_left_ratio"):
            weighted_bgtleft = self._get_group_metric(
                current_data,
                "budget_left_ratio",
                self.group_id,
                default=None,
            )
        # Prefer budget-weighted pacing over averaged state[1], because one
        # large-budget advertiser left unspent should dominate spend-out risk.
        bgtleft = weighted_bgtleft if weighted_bgtleft is not None else state_bgtleft

        snapshot = self._get_group_cpa_snapshot(current_data, self.group_id)
        current_pacing_bucket = "unknown"
        if timeleft is not None and bgtleft is not None:
            pacing_gap = bgtleft - timeleft
            current_pacing_bucket = self._pacing_bucket(pacing_gap)
            lines.append(
                f"- Current pacing: timeleft={timeleft:.4f}, budget-weighted bgtleft={bgtleft:.4f}, "
                f"bgtleft-timeleft={pacing_gap:.4f}."
            )
            if state_bgtleft is not None and weighted_bgtleft is not None:
                lines.append(f"- Simple-average bgtleft from state[1]: {state_bgtleft:.4f}. Use the budget-weighted value above for beta direction.")
            lines.append("- If bgtleft is materially higher than timeleft, the group is underspending relative to remaining time.")
            lines.append("- If bgtleft is materially lower than timeleft, the group is spending too fast.")
        else:
            lines.append("- Current timeleft/bgtleft are unavailable; infer pacing from budget and recent trajectory only.")

        current_cpa_bucket = self._cpa_bucket(snapshot.get("cpa_safety_ratio"))
        cpa_ratio = snapshot.get("cpa_safety_ratio")
        if cpa_ratio is None:
            recommended_direction = "near_zero_until_cpa_observed"
        elif cpa_ratio < 1.0:
            recommended_direction = "beta<=0_cpa_unsafe"
        elif current_pacing_bucket in {"severe_underspend", "underspend"} and cpa_ratio >= 1.08:
            recommended_direction = "positive_beta_spendout"
        elif current_pacing_bucket in {"severe_overspend", "overspend"}:
            recommended_direction = "beta<=0_spending_too_fast"
        elif current_pacing_bucket == "on_pace":
            recommended_direction = "near_zero_unless_safe_spendout_gap"
        else:
            recommended_direction = "near_zero"
        lines.append(
            f"- Current decision buckets: pacing_bucket={current_pacing_bucket}, "
            f"cpa_bucket={current_cpa_bucket}, recommended_beta_direction={recommended_direction}."
        )

        if snapshot["value_based_cpa"] is not None and snapshot["cpa_constraint"] > 0:
            cpa_status = "safe" if snapshot["value_based_cpa"] <= snapshot["cpa_constraint"] else "unsafe"
            safety_ratio_text = (
                f"{snapshot['cpa_safety_ratio']:.2f}x"
                if snapshot["cpa_safety_ratio"] is not None
                else "undefined because CPA is zero"
            )
            lines.append(
                f"- Value-based CPA status: {snapshot['value_based_cpa']:.4f} / "
                f"constraint {snapshot['cpa_constraint']:.4f} ({cpa_status}, "
                f"safety ratio {safety_ratio_text})."
            )
        else:
            lines.append("- Value-based CPA is not available yet; do not treat discrete conversions as the formal CPA.")

        value_snapshot = self._get_group_value_advantage(current_data, self.group_id)
        if value_snapshot["group_value_advantage"] is not None:
            lines.append(
                f"- Current group value advantage is {value_snapshot['group_value_advantage']:.2f}x "
                f"({value_snapshot['value_advantage_bucket']}) versus active groups."
            )
            lines.append(
                "- Use high positive beta mainly when both pacing/CPA and group value advantage support it; "
                "if value advantage is low, keep group beta moderate and let advertiser-level boosts select safe high-value advertisers."
            )

        lines.append("- When bgtleft > timeleft + 0.15 and value-based CPA is safe, prefer beta >= 0 to reduce underspending.")
        lines.append("- When bgtleft < timeleft - 0.15 or value-based CPA is above the constraint, reduce beta to protect budget/CPA.")
        lines.append("- CPA guardrail: if value-based CPA exceeds the constraint or the safety ratio is below 1.05x, choose beta <= 0.")
        lines.append("- CPA guardrail: if safety ratio is 1.05x-1.20x, use only mild beta in [0.0, 0.10] and only when underspending.")
        lines.append("- CPA guardrail: reserve beta > 0.25 for cases with both large budget slack and strong CPA safety ratio above 1.20x.")
        lines.append("- Avoid negative beta for an underspending group unless there is a concrete value-based CPA violation.")
        lines.append("- If budget-weighted bgtleft remains high late in the period and CPA is safe, prioritize spending out the remaining budget with a clearly positive beta.")

        if self.beta_control_mode != "none":
            lines.extend([
                "",
                "**Mode-specific beta discipline:**",
                f"- Active beta control mode: {self.beta_control_mode}.",
                "- Your first responsibility is to choose the correct beta direction: positive for safe underspending, negative for unsafe CPA or overspending, near zero when evidence is mixed.",
                "- Do not use the current gamma as an input; it is decided concurrently and is unavailable at this step.",
                "- Historical gamma can only suggest the market's typical threshold; it must not override budget pacing or CPA safety.",
                "- If your reasoning says the group needs more wins or revenue and CPA is safe, your beta should not be negative.",
                "- If your reasoning says CPA is unsafe or spend is too fast, your beta should not be strongly positive.",
            ])

        return "\n".join(lines)
    
    def get_insight_and_analysis_prompt(self, context: str, data_pool: SharedDataPool) -> str:
        """
        第一步prompt：同时生成insight(用作检索query) + 详细range analysis(700字)
        """
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
                raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
            if self.group_id not in data_pool.current_data.lambda_base:
                raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
            lambda_base = data_pool.current_data.lambda_base[self.group_id]
            beta_guidance = self._compact_text(
                self._format_beta_semantics_and_pacing(data_pool, lambda_base),
                max_chars=1200,
                max_lines=16,
            )
            analysis_schema = (
                '"analysis": "range analysis omitted; decide from current state, memory, and constraints"'
                if self._omit_range_analysis()
                else '''"range_analysis": {
    "lower_beta": "when beta<0 is best",
    "near_zero": "when beta around 0 is best",
    "higher_beta": "when beta>0 is best"
  }'''
            )
            return f"""Role: Bidding Agent for group {self.group_id}. Choose beta in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Final multiplier lambda = {lambda_base:.4f} * (1+beta). beta>0 raises bids/spend; beta<0 lowers bids/spend.
Goal: maximize reward_continuous/CPA-penalized welfare without budget or value-based CPA violation.

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Budget/CPA rules:
{beta_guidance}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory(data_pool), max_chars=900, max_lines=12)}

Stats: avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only:
{{
  "insight": "bidding diagnosis for retrieval, <=90 words",
  {analysis_schema}
}}
"""
        bidding_reference = self._format_bidding_reference(data_pool)
        history_summary = self._format_recent_trajectory(data_pool)
        current_values = self._format_current_values_with_explanation(data_pool)
        stats = data_pool.get_statistics()

        # 获取lambda_base用于prompt中的公式说明 - 必需数据，不存在则抛出异常
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        beta_guidance = self._format_beta_semantics_and_pacing(data_pool, lambda_base)

        return f"""# YOUR ROLE
{self.get_role_description()}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM FOR ADVERTISER
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average beta (your historical adjustment factor, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}
  This shows your typical bidding setting tendency - use it as a reference for consistency or change
- Average gamma (historical bar threshold from Bar Agent in your group, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}
  You give the bidding independently and simultaneously with the bar agent in your group. You don't know their current gamma, only historical patterns. The minimum bid bar for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + gamma).
- Average alpha (historical temperature adjustment from Balance Agent, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  Higher alpha → more exploration/cooperation (more diverse bidding), Lower → more competition (more aggressive bidding)
- These show typical patterns: beta is your adjustment, gamma is an unknown concurrent bar with only historical patterns available, alpha controls competition dynamics

**Important: Your beta will determine the final bidding strategy:**
- The bid for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + your_beta).
- Your beta directly impacts all PV bids proportionally
- Example: If lambda_base=0.5, beta=0.2, then lambda_t=0.6, and a PV with pValue=10 gets bid=6

# BETA SIGN SEMANTICS AND BUDGET PACING
{beta_guidance}

Now based on all the information above:
1. **Current environment variables** - Complete state information
2. **Bidding algorithm reference** - Lambda_base provided by GAVE model
3. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
4. **Historical adjustment statistics** - Your typical adjustment patterns
5. **Important** - Important things to keep in mind
Complete the following two tasks.

# YOUR TASK - PART 1: Generate Comprehensive Insight

Provide a detailed insight analyzing the current bidding environment. This insight will be used as a query to retrieve similar historical experiences from the knowledge base.

# YOUR TASK - PART 2: Compact Adjustment Range Analysis

Analyze the advantages and disadvantages of beta's each range compactly.

The 10 ranges: [-0.5,-0.4), [-0.4,-0.3), [-0.3,-0.2), [-0.2,-0.1), [-0.1,0.0), [0.0,0.1), [0.1,0.2), [0.2,0.3), [0.3,0.4), [0.4,0.5]

You must output a JSON in the following format, strictly adhering to a maximum word count of 700 words:
```json
{{
    "insight": "Your comprehensive bidding environment analysis here",
    "range_analysis": {{
        "[-0.5,-0.4)": "Analysis of this beta range",
        "[-0.4,-0.3)": "Analysis of this beta range",
        "[-0.3,-0.2)": "Analysis of this beta range",
        "[-0.2,-0.1)": "Analysis of this beta range",
        "[-0.1,0.0)": "Analysis of this beta range",
        "[0.0,0.1)": "Analysis of this beta range",
        "[0.1,0.2)": "Analysis of this beta range",
        "[0.2,0.3)": "Analysis of this beta range",
        "[0.3,0.4)": "Analysis of this beta range",
        "[0.4,0.5]": "Analysis of this beta range"
    }}
}}
```
"""
    
    def get_decision_prompt(self, context: str, data_pool: SharedDataPool, insight: str, analysis: str, memories: List[Dict] = None) -> str:
        """生成决策提示(基于第一步的insight和analysis，以及检索到的经验)"""
        if self._is_compact_prompt():
            stats = data_pool.get_statistics()
            if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
                raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
            if self.group_id not in data_pool.current_data.lambda_base:
                raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
            lambda_base = data_pool.current_data.lambda_base[self.group_id]
            beta_guidance = self._compact_text(
                self._format_beta_semantics_and_pacing(data_pool, lambda_base),
                max_chars=1200,
                max_lines=16,
            )
            memory_section = self._format_memories(memories) if memories else "No relevant historical experiences found."
            if self._is_memory_first_prompt():
                return f"""Role: Bidding Agent group {self.group_id}. Output beta in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
Use matching memory as the policy prior. If current phase/pacing/CPA matches a memory trigger, follow its beta direction unless CPA is unsafe.
lambda = {lambda_base:.4f} * (1+beta). beta>0 increases bids/spend; beta<0 decreases bids/spend.
Primary goal: reward_continuous and CPA-penalized welfare. Constraints: budget and value-based CPA.

Memory:
{memory_section}

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Budget/CPA rules:
{beta_guidance}

Stats: avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only, <=45 words:
{{"adjustment": 0.XXXX, "reason": "condition -> beta"}}
"""
            return f"""Role: Bidding Agent group {self.group_id}. Output beta in [{self.adjustment_range[0]}, {self.adjustment_range[1]}].
lambda = {lambda_base:.4f} * (1+beta). beta>0 increases bids/spend; beta<0 decreases bids/spend.
Primary goal: reward_continuous and CPA-penalized welfare. Constraints: budget and value-based CPA.

Insight: {self._compact_text(insight, max_chars=550, max_lines=7)}
Range analysis: {self._compact_text(analysis, max_chars=700, max_lines=8)}
Memory:
{memory_section}

Current state:
{self._format_group_state_compact(data_pool, self.group_id)}

Budget/CPA rules:
{beta_guidance}

Recent trajectory:
{self._compact_text(self._format_recent_trajectory(data_pool), max_chars=700, max_lines=10)}

Stats: avg_beta={stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}; avg_gamma={stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}; avg_alpha={stats.get('avg_alpha_t', 'N/A')}.

Return JSON only, <=60 words:
{{"adjustment": 0.XXXX, "reason": "why this beta"}}
"""
        # 格式化详细的环境信息
        current_values = self._format_current_values_with_explanation(data_pool)
        bidding_reference = self._format_bidding_reference(data_pool)
        history_summary = self._format_recent_trajectory(data_pool)
        stats = data_pool.get_statistics()

        # 获取lambda_base用于prompt中的公式说明 - 必需数据，不存在则抛出异常
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        beta_guidance = self._format_beta_semantics_and_pacing(data_pool, lambda_base)

        # 格式化memories section
        memory_section = self._format_memories(memories) if memories else "📌 **No relevant historical experiences found.**"
        
        prompt = f"""# YOUR ROLE
{self.get_role_description()}

# YOUR ENVIRONMENT ANALYSIS
This is your comprehensive analysis of the current bidding situation. Use it to understand the environment and context for your decision:
{insight}

# YOUR RANGE ANALYSIS  
This is your detailed evaluation of all 10 adjustment ranges, analyzing advantages and disadvantages of each. Use it to determine which range is most suitable:
{analysis}

# RELEVANT HISTORICAL EXPERIENCES
These are similar past situations. Learn from these experiences to inform your current decision:
{memory_section}

# CURRENT ENVIRONMENT VARIABLES (with explanations and current values)
{current_values}

# THE REFERENCE GIVEN BY THE BIDDING ALGORITHM FOR ADVERTISER
{bidding_reference}

# RECENT TRAJECTORY DATA
{history_summary}

# HISTORICAL ADJUSTMENT STATISTICS
- Average beta (your historical adjustment factor, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_beta_t', 'N/A')}
  This shows your typical bidding setting tendency - use it as a reference for consistency or change
- Average gamma (historical bar threshold from Bar Agent, range [-0.5, 0.5]): {stats.get(f'group_{self.group_id}_avg_gamma_t', 'N/A')}
  You give the bidding independently and simultaneously with the bar agent. You don't know their current gamma, only historical patterns. The minimum bid bar for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + gamma).
- Average alpha (historical temperature adjustment from Balance Agent, range [-0.5, 0.5]): {stats.get('avg_alpha_t', 'N/A')}
  Higher alpha → more exploration/cooperation (more diverse bidding), Lower → more competition (more aggressive bidding)
- These show typical patterns: beta is your adjustment, gamma is an unknown concurrent bar with only historical patterns available, alpha controls competition dynamics

**Important: Your beta will determine the final bidding strategy:**
- The bid for each PV in this timestep = pValue * {lambda_base:.4f} * (1 + your_beta).
- Your beta directly impacts all PV bids proportionally
- Example: If lambda_base=0.5, beta=0.2, then lambda_t=0.6, and a PV with pValue=10 gets bid=6

# BETA SIGN SEMANTICS AND BUDGET PACING
{beta_guidance}

# YOUR TASK: Make Final Bidding Adjustment Decision

Now based on all the information above:
1. **Your environment analysis** - Understanding of current bidding situation
2. **Your range analysis** - Detailed evaluation of each adjustment range's pros/cons
3. **Historical experiences** - Similar past situations and their outcomes
4. **Current environment variables** - Complete state information
5. **Bidding algorithm reference** - Lambda_base provided by GAVE model
6. **Recent trajectory data** - Past 5 steps with decisions, states, and outcomes
7. **Historical adjustment statistics** - Typical adjustment patterns
8. **Important** - Important things to keep in mind

Select the optimal bidding adjustment factor for this timestep.

**Decision Guidelines**:
- **Primary Goal**: Maximize reward_continuous (sum of pValues from won impressions)
- **Constraints**: Stay within budget and CPA constraint
- **Precision**: Use fine-grained values (e.g., 0.1234) for optimization
- **Learn from Past**: Reference similar situations in historical experiences
- **Pacing Rule**: If budget is being left unused and value-based CPA is safe, avoid negative beta unless there is a concrete CPA reason

**Adjustment Range**: [{self.adjustment_range[0]}, {self.adjustment_range[1]}]

You must output a JSON in the following format, strictly adhering to a maximum word count of 120 words:
```json
{{
    "adjustment": 0.XXXX,
    "reason": "Justify your beta"
}}
```
"""
        return prompt
    
    def _format_current_state(self, data_pool: SharedDataPool) -> str:
        """格式化当前环境状态(精简版,聚焦关键信息)"""
        if not data_pool.current_data:
            return "No current data available"
        
        state_lines = []
        timestep = len(data_pool.history)
        total_timesteps = getattr(data_pool, 'total_timesteps', 48)
        
        # 时间和预算(最关键的节奏信息)
        timeleft = (total_timesteps - timestep) / total_timesteps if total_timesteps > 0 else 0
        bgtleft = 0.5
        if hasattr(data_pool.current_data, 'budget_left_ratio'):
            bgtleft = data_pool.current_data.budget_left_ratio.get(self.group_id, 0.5)
        
        pacing_status = 'On Track' if abs(bgtleft - timeleft) < 0.15 else ('Underspending' if bgtleft > timeleft else 'Overspending')
        state_lines.append(f"Timestep {timestep}/{total_timesteps} | Time: {timeleft:.1%} left | Budget: {bgtleft:.1%} left | Status: {pacing_status}")
        
        # 市场竞争态势(简化)
        if len(data_pool.history) > 0:
            recent_data = data_pool.history[-1]
            avg_bid = recent_data.group_bids.get(self.group_id, 0) if hasattr(recent_data, 'group_bids') else 0
            # market_price暂时不可用，因为没有存储
            # if avg_bid > 0:
            #     state_lines.append(f"Your recent avg_bid: {avg_bid:.4f}")
        
        # 近期ROI表现
        if len(data_pool.history) >= 3:
            recent_3 = data_pool.history[-3:]
            avg_reward = sum((d.reward_continuous.get(self.group_id, 0) or 0) for d in recent_3 if hasattr(d, 'reward_continuous')) / 3
            avg_cost = sum((d.group_total_payments.get(self.group_id, 0) or 0) for d in recent_3 if hasattr(d, 'group_total_payments')) / 3
            roi = avg_reward / avg_cost if avg_cost > 0 else 0
            state_lines.append(f"Recent ROI (last 3 steps): {roi:.2f}x")
        
        return "\n".join(state_lines) if state_lines else "Limited state information available"
    
    def _format_bidding_reference(self, data_pool: SharedDataPool) -> str:
        """格式化算法给出的bidding factor参考值"""
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            return "Baseline bidding factor (λ_base): Not available - will be provided by GAVE model"
        
        # 获取lambda_base用于prompt中的公式说明 - 必需数据，不存在则抛出异常
        if not data_pool.current_data or not hasattr(data_pool.current_data, 'lambda_base'):
            raise ValueError(f"lambda_base data not available in current_data for {self.agent_id}")
        # 直接访问lambda_base[self.group_id]，如果不存在则抛出异常
        if self.group_id not in data_pool.current_data.lambda_base:
            raise KeyError(f"lambda_base missing for group_id {self.group_id}. Available groups: {list(data_pool.current_data.lambda_base.keys())}")
        lambda_base = data_pool.current_data.lambda_base[self.group_id]
        
        # GAVE算法参考信息（仿照FpBidder格式）
        return f"""GAVE Introduction: GAVE (Generative Auto-Bidding with Value-Guided Explorations) is a Decision Transformer-based bidding method accepted by SIGIR'25. It uses a causal self-attention mechanism to learn from historical trajectory data and generate optimal bidding strategies. The model takes state sequences as input and outputs a bidding factor that balances value maximization under budget and CPA constraints. Unlike traditional RL methods, GAVE leverages the generative power of transformers to explore value-guided bidding strategies in dynamic auction environments.

The reference bidding factor it provides is: {lambda_base:.4f}."""
    
    def _format_current_pv_data(self, data_pool: SharedDataPool) -> str:
        """
        格式化当前时间步的PV级别数据（广告位机会详情）
        这些是当前决策时刻可见的实际广告位信息
        """
        if not data_pool.current_data:
            return "No current PV data available"
        
        lines = ["# CURRENT TIMESTEP PV-LEVEL DATA (Actual Ad Opportunities)"]
        
        # 使用advertiser_values字段（已存在于TimeStepData中）
        if hasattr(data_pool.current_data, 'advertiser_values') and self.group_id in data_pool.current_data.advertiser_values:
            advertiser_values = data_pool.current_data.advertiser_values[self.group_id]
            
            if advertiser_values:
                pValues = list(advertiser_values.values())
                lines.append(f"\nTotal PV opportunities: {len(pValues)}")
                
                # 统计pValue分布
                lines.append(f"\npValue statistics:")
                lines.append(f"  - Mean: {sum(pValues)/len(pValues):.4f}")
                lines.append(f"  - Min: {min(pValues):.4f}, Max: {max(pValues):.4f}")
                lines.append(f"  - Total potential value (sum): {sum(pValues):.2f}")
                
                # 如果也有advertiser_bids，展示出价信息
                if hasattr(data_pool.current_data, 'advertiser_bids') and self.group_id in data_pool.current_data.advertiser_bids:
                    advertiser_bids = data_pool.current_data.advertiser_bids[self.group_id]
                    if advertiser_bids:
                        bids = list(advertiser_bids.values())
                        lines.append(f"\nBid statistics:")
                        lines.append(f"  - Mean bid: {sum(bids)/len(bids):.4f}")
                        lines.append(f"  - Total bid: {sum(bids):.2f}")
                
                # 展示前5个广告主的pValue作为样例
                lines.append(f"\nSample advertisers (first 5):")
                for i, (adv_id, pvalue) in enumerate(list(advertiser_values.items())[:5], 1):
                    bid_info = ""
                    if hasattr(data_pool.current_data, 'advertiser_bids') and self.group_id in data_pool.current_data.advertiser_bids:
                        bid = data_pool.current_data.advertiser_bids[self.group_id].get(adv_id, 0)
                        bid_info = f", bid={bid:.4f}"
                    lines.append(f"  Advertiser{adv_id}: pValue={pvalue:.4f}{bid_info}")
            else:
                lines.append("\nNo advertiser value data in current timestep.")
        else:
            # 如果没有advertiser_values，使用group_values或state聚合信息
            if hasattr(data_pool.current_data, 'group_values') and self.group_id in data_pool.current_data.group_values:
                group_value = data_pool.current_data.group_values[self.group_id]
                lines.append(f"\nGroup-level aggregated value: {group_value:.4f}")
            
            # 从state获取聚合信息
            if hasattr(data_pool.current_data, 'group_states') and self.group_id in data_pool.current_data.group_states:
                state = data_pool.current_data.group_states[self.group_id]
                if len(state) > 13:
                    pvalue_agg = state[12]  # state[12]: pValue_agg
                    volume_agg = int(state[13])  # state[13]: timeStepIndex_volume_agg
                    lines.append(f"\nAggregated info from state vector:")
                    lines.append(f"  - Current pValue aggregation (state[12]): {pvalue_agg:.4f}")
                    lines.append(f"  - Current PV volume (state[13]): {volume_agg}")
                    lines.append(f"  - Estimated total value potential: {pvalue_agg * volume_agg:.2f}")
        
        return "\n".join(lines)
    
    def _format_current_values_with_explanation(self, data_pool: SharedDataPool) -> str:
        """
        格式化当前所有环境变量：名称 - 解释：当前数值
        包括budget、CPAConstraint、timeStepIndex和16维state
        """
        lines = []
        
        # 获取当前数据
        if not data_pool.current_data:
            return "No current data available"
        
        current_data = data_pool.current_data
        timestep = len(data_pool.history)
        total_timesteps = getattr(data_pool, 'total_timesteps', 48)
        
        # 基本环境变量
        # timeStepIndex
        lines.append(f"timeStepIndex - Current time step in this episode: {timestep}")
        
        # budget
        if hasattr(current_data, 'budget') and self.group_id in current_data.budget:
            budget = current_data.budget[self.group_id]
            lines.append(f"budget - Total budget for entire episode: {budget:.2f}")
        
        # CPAConstraint
        if hasattr(current_data, 'cpa_constraint') and self.group_id in current_data.cpa_constraint:
            cpa = current_data.cpa_constraint[self.group_id]
            lines.append(f"CPAConstraint - Maximum cost per conversion: {cpa:.2f}")
        
        # 当前实际CPA（关键决策指标）：使用训练/评价一致的 value-based CPA
        cpa_line = self._format_value_based_cpa_line(current_data, self.group_id, critical=True)
        if cpa_line:
            lines.append(cpa_line)
        
        # alpha (温度参数调整因子)
        if hasattr(current_data, 'alpha_t'):
            alpha_t = (current_data.alpha_t or 0)
            tau_base = getattr(data_pool, 'tau_base', 1.0)
            tau_t = tau_base * (1 + alpha_t)
            lines.append(f"alpha - Temperature adjustment factor (from Balance Agent): {alpha_t:.6f}")
            lines.append(f"  Determines tau (temperature parameter, range [2, 4]): tau = {tau_base} * (1 + {alpha_t:.6f}) = {tau_t:.6f}")
            lines.append(f"  Higher alpha → higher tau → more exploration/cooperation (more diverse bidding)")
            lines.append(f"  Lower alpha → lower tau → more competition (more aggressive bidding)")

        
        # 获取state向量并展开为独立变量
        state = None
        if hasattr(current_data, 'group_states') and self.group_id in current_data.group_states:
            state = current_data.group_states[self.group_id]
        
        if state is not None and len(state) >= 16:
            lines.append("")
            
            # timeleft
            lines.append(f"timeleft - Remaining time ratio: {state[0]:.4f} ({state[0]*100:.1f}% time left)")
            
            # bgtleft
            lines.append(f"bgtleft - Remaining budget ratio: {state[1]:.4f} ({state[1]*100:.1f}% budget left)")
            
            # avg_bid_all - 历史数据
            if state[2] > 0:
                lines.append(f"avg_bid_all - Historical avg bid (all past steps): {state[2]:.6f}")
            else:
                lines.append("avg_bid_all - Historical avg bid (all past steps): N/A")
            
            # avg_bid_last_3 - 近期数据
            if state[3] > 0:
                lines.append(f"avg_bid_last_3 - Recent avg bid (last 3 steps): {state[3]:.6f}")
            else:
                lines.append("avg_bid_last_3 - Recent avg bid (last 3 steps): N/A")
            
            # avg_leastWinningCost_all - 历史数据
            if state[4] > 0:
                lines.append(f"avg_leastWinningCost_all - Historical avg market winning price (all past): {state[4]:.6f}")
            else:
                lines.append("avg_leastWinningCost_all - Historical avg market winning price (all past): N/A")
            
            # avg_pValue_all - 历史数据
            if state[5] > 0:
                lines.append(f"avg_pValue_all - Historical avg pValue per PV (all past): {state[5]:.6f}")
            else:
                lines.append("avg_pValue_all - Historical avg pValue per PV (all past): N/A")
            
            # avg_conversionAction_all - 历史数据
            if state[6] > 0:
                lines.append(f"avg_conversionAction_all - Historical avg conversion rate (all past): {state[6]:.6f}")
            else:
                lines.append("avg_conversionAction_all - Historical avg conversion rate (all past): N/A")
            
            # avg_xi_all - 历史数据
            if state[7] > 0:
                lines.append(f"avg_xi_all - Historical avg win rate (all past): {state[7]:.6f}")
            else:
                lines.append("avg_xi_all - Historical avg win rate (all past): N/A")
            
            # avg_leastWinningCost_last_3 - 近期数据
            if state[8] > 0:
                lines.append(f"avg_leastWinningCost_last_3 - Recent avg market winning price (last 3): {state[8]:.6f}")
            else:
                lines.append("avg_leastWinningCost_last_3 - Recent avg market winning price (last 3): N/A")
            
            # avg_pValue_last_3 - 近期数据
            if state[9] > 0:
                lines.append(f"avg_pValue_last_3 - Recent avg pValue per PV (last 3): {state[9]:.6f}")
            else:
                lines.append("avg_pValue_last_3 - Recent avg pValue per PV (last 3): N/A")
            
            # avg_conversionAction_last_3 - 近期数据
            if state[10] > 0:
                lines.append(f"avg_conversionAction_last_3 - Recent avg conversion rate (last 3): {state[10]:.6f}")
            else:
                lines.append("avg_conversionAction_last_3 - Recent avg conversion rate (last 3): N/A")
            
            # avg_xi_last_3 - 近期数据
            if state[11] > 0:
                lines.append(f"avg_xi_last_3 - Recent avg win rate (last 3): {state[11]:.6f}")
            else:
                lines.append("avg_xi_last_3 - Recent avg win rate (last 3): N/A")
            
            # pValue_agg - 当前步骤实时数据（不是历史）
            lines.append(f"pValue_agg - **Current step aggregated pValue (KEY, real-time data)**: {state[12]:.6f}")
            
            # timeStepIndex_volume_agg - 当前步骤实时数据（不是历史）
            lines.append(f"timeStepIndex_volume_agg - Current step PV count (real-time data): {int(state[13])}")
            
            # last_3_timeStepIndexs_volume - 近期数据
            if state[14] > 0:
                lines.append(f"last_3_timeStepIndexs_volume - Total PV count in last 3 steps: {int(state[14])}")
            else:
                lines.append("last_3_timeStepIndexs_volume - Total PV count in last 3 steps: N/A")
            
            # historical_volume - 历史数据
            if state[15] > 0:
                lines.append(f"historical_volume - Cumulative PV count (all past steps): {int(state[15])}")
            else:
                lines.append("historical_volume - Cumulative PV count (all past steps): N/A")
        else:
            lines.append("")
            lines.append("## State Vector (16 dimensions)")
            lines.append("State vector not available for current timestep")
        
        # 添加关键指标说明
        lines.append("")
        lines.append("## Key Metrics in Trajectory")
        lines.append("")
        lines.append("reward - Total conversions in current step (discrete)")
        lines.append("reward_continuous - Sum of pValues from exposed PVs (**PRIMARY TARGET**)")
        lines.append("action - Ratio of total_bid / total_value (bidding aggressiveness)")
        
        return "\n".join(lines)
    
    def _format_recent_trajectory(self, data_pool: SharedDataPool) -> str:
        """格式化最近的trajectory数据（完整版本，包含所有16维state和决策信息）"""
        if self._omit_recent_trajectory():
            return "Recent trajectory context disabled by ablation."

        if len(data_pool.history) < 1:
            return "No trajectory data available yet"
        
        lines = ["## RECENT 5 STEPS TRAJECTORY DATA\n"]
        lines.append("**Your Goal**: Maximize long-term social welfare (sum of pValues from won impressions)")
        lines.append("**Reward**: You get bidding_reward (z * social_welfare) only when beta > gamma\n")
        
        # 获取最近5步的数据
        recent_data = data_pool.history[-5:]
        
        for i, data in enumerate(recent_data, 1):
            step_idx = len(data_pool.history) - len(recent_data) + i
            lines.append(f"### Step {step_idx}:")
            
            # 决策和结果信息（这些是前五步已经完成的）
            reward = (data.bidding_rewards.get(self.group_id, 0) or 0) if hasattr(data, 'bidding_rewards') else 0
            reward_continuous = (getattr(data, 'reward_continuous', {}).get(self.group_id, 0) or 0) if hasattr(data, 'reward_continuous') else 0
            
            # lambda_base (基础出价参数) - 直接访问，不使用默认值
            if hasattr(data, 'lambda_base'):
                if self.group_id not in data.lambda_base:
                    raise KeyError(f"lambda_base missing for group_id {self.group_id} at step {step_idx}. Available groups: {list(data.lambda_base.keys())}")
                lambda_base = data.lambda_base[self.group_id]
            else:
                lambda_base = 1.0  # 历史数据可能不包含lambda_base
            
            # beta_t (调整因子)
            beta_t = (data.beta_t.get(self.group_id, 0) or 0) if hasattr(data, 'beta_t') else 0
            
            # gamma_t (bar调整因子 - Bar Agent设定的竞争基准)
            gamma_t = (data.gamma_t.get(self.group_id, 0) or 0) if hasattr(data, 'gamma_t') else 0
            
            # alpha_t (温度参数调整因子 - Balance Agent设定)
            alpha_t = (data.alpha_t or 0) if hasattr(data, 'alpha_t') else 0
            
            # 计算最终出价参数
            lambda_t = lambda_base * (1 + beta_t)
            
            lines.append(f"  **Decision & Outcome:**")
            lines.append(f"    - lambda_base (baseline bidding factor): {lambda_base:.6f}")
            lines.append(f"    - beta (your adjustment factor): {beta_t:.6f}")
            lines.append(f"    - gamma (bar threshold from Bar Agent): {gamma_t:.6f} - Your beta must exceed this for reward")
            lines.append(f"    - alpha (temperature adjustment from Balance Agent, range [-0.5, 0.5]): {alpha_t:.6f}")
            lines.append(f"      Higher alpha → more exploration/cooperation (more diverse bidding), Lower → more competition (more aggressive bidding)")
            lines.append(f"    - lambda (final bidding factor): {lambda_t:.6f}")
            lines.append(f"    - reward (discrete conversions): {reward:.2f}")
            lines.append(f"    - reward_continuous (sum of pValues, PRIMARY): {reward_continuous:.4f}")
            
            # 显示beta是否超过gamma (决定是否获得奖励)
            exceeded_bar = "✓ Yes" if beta_t > gamma_t else "✗ No"
            lines.append(f"    - **beta > gamma**: {exceeded_bar} (Required for reward eligibility)")
            
            # 完整的16维state向量
            if hasattr(data, 'group_states') and self.group_id in data.group_states:
                state = data.group_states[self.group_id]
                if len(state) >= 16:
                    lines.append(f"  **Environment State (16 dimensions):**")
                    lines.append(f"    - timeleft: {state[0]:.4f} ({state[0]*100:.1f}% time left)")
                    lines.append(f"    - bgtleft: {state[1]:.4f} ({state[1]*100:.1f}% budget left)")
                    lines.append(f"    - avg_bid_all: {state[2]:.6f}")
                    lines.append(f"    - avg_bid_last_3: {state[3]:.6f}")
                    lines.append(f"    - avg_leastWinningCost_all: {state[4]:.6f}")
                    lines.append(f"    - avg_pValue_all: {state[5]:.6f}")
                    lines.append(f"    - avg_conversionAction_all: {state[6]:.6f}")
                    lines.append(f"    - avg_xi_all: {state[7]:.6f}")
                    lines.append(f"    - avg_leastWinningCost_last_3: {state[8]:.6f}")
                    lines.append(f"    - avg_pValue_last_3: {state[9]:.6f}")
                    lines.append(f"    - avg_conversionAction_last_3: {state[10]:.6f}")
                    lines.append(f"    - avg_xi_last_3: {state[11]:.6f}")
                    lines.append(f"    - pValue_agg (current step aggregated): {state[12]:.6f}")
                    lines.append(f"    - timeStepIndex_volume_agg: {int(state[13])}")
                    lines.append(f"    - last_3_timeStepIndexs_volume: {int(state[14])}")
                    lines.append(f"    - historical_volume: {int(state[15])}")
                else:
                    lines.append(f"  **Environment State:** Partial state vector (length {len(state)})")
            else:
                lines.append(f"  **Environment State:** Not available")
            
            # CPA信息（如果有）：使用训练/评价一致的 value-based CPA
            cpa_line = self._format_value_based_cpa_line(
                data,
                self.group_id,
                label="  **CPA(value-based)**",
            )
            if cpa_line:
                lines.append(cpa_line)
            
            lines.append("")  # 空行分隔
        
        return "\n".join(lines)
    
    def update_reward(self, reward: float):
        """更新奖励历史"""
        self.reward_history.append(reward)


class AnalystAgent(BaseAgent):
    """
    数据分析师智能体
    负责分析广告主数据并生成最优分组策略
    
    输出：分组配置和分组质量评估
    
    该智能体基于数据驱动和大模型推理：
    1. 分析广告主的预算、CPA约束等特征
    2. 评估不同分组策略的优劣
    3. 使用大模型理解数据模式并提供建议
    4. 生成最终的分组配置
    
    与其他三个智能体的区别：
    - 运行在系统初始化阶段（而非每个时间步）
    - 输出是分组配置（而非调整因子）
    - 可以进行离线分析和在线调整
    """
    
    def __init__(
        self,
        llm: Any,
        reasoning_bank: Optional[Any] = None,
        n_groups: int = 4
    ):
        super().__init__(
            agent_id="analyst_agent",
            llm=llm,
            reasoning_bank=reasoning_bank,
            adjustment_range=(2, 10)  # 组数范围
        )
        self.n_groups = n_groups
        self.grouping_history: List[Dict] = []
        
    def get_role_description(self) -> str:
        return """You are a Data Analyst Agent responsible for analyzing advertiser characteristics 
        and determining the optimal grouping strategy for the multi-agent bidding system.
        
        Your expertise includes:
        1. Statistical analysis of advertiser features (budget, CPA constraints, historical performance)
        2. Understanding competition patterns and market dynamics
        3. Evaluating grouping quality using metrics like silhouette score, inter/intra-group variance
        4. Providing strategic recommendations based on business objectives
        
        Your grouping decisions impact:
        - How well agents can learn group-specific strategies
        - The competitive dynamics between groups
        - Overall system efficiency and performance
        
        You should balance:
        - Homogeneity within groups (similar strategies easier to learn)
        - Heterogeneity between groups (clear competitive structure)
        - Business interpretability (stakeholders understand the grouping)"""
    
    def get_insight_and_analysis_prompt(self, context: str, data_pool: Optional[SharedDataPool] = None) -> str:
        """AnalystAgent不需要insight阶段,只在analyze_and_group时调用"""
        return "AnalystAgent uses analyze_and_group method instead"
    
    def get_decision_prompt(self, context: str, data_pool: Optional[SharedDataPool] = None, insight: str = "", analysis: str = "", memories: List[Dict] = None) -> str:
        """生成分组决策提示"""
        # 这个方法主要用于符合基类接口，实际使用 analyze_and_group
        return "See analyze_and_group method for actual implementation"
    
    async def analyze_and_group(
        self,
        advertiser_features: Dict[int, Dict[str, float]],
        statistical_analysis: Dict[str, Any],
        previous_groupings: Optional[List[Dict]] = None
    ) -> Tuple[Dict[int, List[int]], str, str]:
        """
        分析广告主数据并生成分组建议
        
        Args:
            advertiser_features: {advertiser_id: {"budget": x, "cpa": y, ...}}
            statistical_analysis: 统计分析结果（均值、方差、相关性等）
            previous_groupings: 历史分组方案（如果有）
            
        Returns:
            (groups, insight, recommendation)
            groups: {group_id: [advertiser_ids]}
            insight: 分析洞察
            recommendation: 分组建议和理由
        """
        # 构建提示
        prompt = self._build_analysis_prompt(
            advertiser_features,
            statistical_analysis,
            previous_groupings
        )
        
        # 调用LLM
        try:
            # 分组分析需要输出多个组别和详细解释，使用8192 tokens
            response = await self._async_llm_call(prompt, max_tokens=8192)
            groups, insight, recommendation = self._parse_grouping_response(
                response,
                advertiser_features
            )
            
            # 记录分组历史
            self.grouping_history.append({
                "groups": groups,
                "insight": insight,
                "recommendation": recommendation,
                "timestamp": len(self.grouping_history)
            })
            
            return groups, insight, recommendation
            
        except Exception as e:
            print(f"Error in analyst decision: {e}")
            # 返回默认的K-means分组
            return self._fallback_grouping(advertiser_features), \
                   "Error occurred, using fallback K-means grouping", \
                   "Default grouping based on budget quantiles"
    
    def _build_analysis_prompt(
        self,
        advertiser_features: Dict[int, Dict[str, float]],
        statistical_analysis: Dict[str, Any],
        previous_groupings: Optional[List[Dict]]
    ) -> str:
        """构建数据分析提示"""
        # 格式化广告主特征
        features_str = self._format_features(advertiser_features)
        
        # 格式化统计分析
        stats_str = self._format_statistics(statistical_analysis)
        
        # 格式化历史分组（如果有）
        history_str = ""
        if previous_groupings:
            history_str = self._format_grouping_history(previous_groupings)
        
        prompt = f"""# YOUR ROLE
{self.get_role_description()}

# ADVERTISER FEATURES DATA
We have {len(advertiser_features)} advertisers with the following characteristics:

{features_str}

# STATISTICAL ANALYSIS
{stats_str}

# ANALYSIS FINDINGS FROM DATA
Based on preliminary data analysis, we found:

1. **Category Stability**: All advertisers maintain constant category indices (0-5)
   - 6 categories with 8 advertisers each
   
2. **Competition Pattern**: Category does NOT predict competition
   - Herfindahl Index (HHI) = 0.1667 (perfectly uniform distribution)
   - Every ad opportunity involves all 6 categories
   - 0% of opportunities show category clustering
   
3. **Budget vs Category**: Budget is the decisive factor
   - 81.3% of bids occur when budget is sufficient (≥10%)
   - All categories bid actively when budget allows
   - Category has minimal impact on bidding propensity

**Conclusion**: Do NOT group by category. Group by budget + CPA characteristics instead.

{history_str}

# YOUR TASK
Analyze the advertiser data and recommend an optimal grouping strategy for {self.n_groups} groups.

Your analysis should address:

1. **Feature Importance**: Which features (budget, CPA, historical performance) are most important for grouping?

2. **Grouping Strategy**: How should advertisers be grouped?
   - K-means clustering on normalized features?
   - Budget quantiles?
   - Budget × CPA quadrants?
   - Custom strategy?

3. **Group Characteristics**: What defines each group?
   - Average budget and CPA
   - Bidding aggressiveness (high budget + low CPA vs low budget + high CPA)
   - Strategic type (aggressive, efficient, exploratory, conservative)

4. **Quality Metrics**: Evaluate your grouping:
   - Within-group homogeneity (similar strategies)
   - Between-group heterogeneity (distinct competition)
   - Business interpretability

5. **Rationale**: Why is this grouping optimal for the multi-agent bidding system?

Please output your analysis in the following JSON format:
```json
{{
    "insight": "Your comprehensive data analysis and key findings (max 300 words)",
    "grouping_strategy": "k-means|quantile|quadrant|custom",
    "groups": {{
        "0": [list of advertiser IDs],
        "1": [list of advertiser IDs],
        ...
    }},
    "group_profiles": {{
        "0": {{"name": "Group name", "avg_budget": X, "avg_cpa": Y, "strategy_type": "..."}},
        "1": {{"name": "Group name", "avg_budget": X, "avg_cpa": Y, "strategy_type": "..."}},
        ...
    }},
    "quality_metrics": {{
        "estimated_silhouette_score": 0.XX,
        "within_group_variance": "low|medium|high",
        "between_group_variance": "low|medium|high",
        "interpretability": "low|medium|high"
    }},
    "recommendation": "Why this grouping is optimal and how it will benefit the multi-agent system (max 200 words)"
}}
```
"""
        return prompt
    
    def _format_features(self, features: Dict[int, Dict[str, float]]) -> str:
        """格式化广告主特征"""
        lines = ["Advertiser ID | Budget | CPA | Category"]
        lines.append("-" * 50)
        
        for adv_id, feat in sorted(features.items()):
            budget = feat.get('budget', 0)
            cpa = feat.get('cpa', 0)
            category = feat.get('category', 0)
            lines.append(f"{adv_id:12d} | {budget:6.0f} | {cpa:3.1f} | {int(category)}")
        
        return "\n".join(lines)
    
    def _format_statistics(self, stats: Dict[str, Any]) -> str:
        """格式化统计分析"""
        lines = []
        
        if 'budget' in stats:
            b = stats['budget']
            lines.append(f"Budget Statistics:")
            lines.append(f"  Mean: {b.get('mean', 0):.0f}")
            lines.append(f"  Std:  {b.get('std', 0):.0f}")
            lines.append(f"  Min:  {b.get('min', 0):.0f}")
            lines.append(f"  Q25:  {b.get('25%', 0):.0f}")
            lines.append(f"  Q50:  {b.get('50%', 0):.0f}")
            lines.append(f"  Q75:  {b.get('75%', 0):.0f}")
            lines.append(f"  Max:  {b.get('max', 0):.0f}")
        
        if 'cpa' in stats:
            c = stats['cpa']
            lines.append(f"\nCPA Statistics:")
            lines.append(f"  Mean: {c.get('mean', 0):.1f}")
            lines.append(f"  Std:  {c.get('std', 0):.1f}")
            lines.append(f"  Min:  {c.get('min', 0):.1f}")
            lines.append(f"  Max:  {c.get('max', 0):.1f}")
        
        if 'correlation' in stats:
            lines.append(f"\nBudget-CPA Correlation: {stats['correlation']:.3f}")
        
        return "\n".join(lines) if lines else "No statistical data available"
    
    def _format_grouping_history(self, history: List[Dict]) -> str:
        """格式化历史分组"""
        if not history:
            return ""
        
        lines = ["\n# PREVIOUS GROUPING ATTEMPTS"]
        for i, h in enumerate(history[-3:], 1):  # 最多显示最近3次
            lines.append(f"\n## Attempt {i}:")
            lines.append(f"Strategy: {h.get('strategy', 'unknown')}")
            lines.append(f"Insight: {h.get('insight', 'N/A')[:100]}...")
            if 'performance' in h:
                lines.append(f"Performance: {h['performance']}")
        
        return "\n".join(lines)
    
    def _parse_grouping_response(
        self,
        response: str,
        advertiser_features: Dict[int, Dict[str, float]]
    ) -> Tuple[Dict[int, List[int]], str, str]:
        """解析分组响应"""
        try:
            # 提取JSON
            pattern = r"```json\s*(\{.*?\})\s*```"
            match = re.search(pattern, response, re.DOTALL)
            
            if match:
                json_str = match.group(1)
            else:
                json_str = response
            
            # 清理JSON
            json_str = re.sub(r",\s*(?=[}\]])", "", json_str)
            
            data = json.loads(json_str)
            
            # 提取分组
            groups_data = data.get("groups", {})
            groups = {int(k): v for k, v in groups_data.items()}
            
            # 验证分组完整性
            all_advertisers = set(advertiser_features.keys())
            grouped_advertisers = set()
            for adv_list in groups.values():
                grouped_advertisers.update(adv_list)
            
            # 如果有遗漏的广告主，添加到最小的组
            missing = all_advertisers - grouped_advertisers
            if missing:
                min_group = min(groups.keys(), key=lambda k: len(groups[k]))
                groups[min_group].extend(list(missing))
            
            insight = data.get("insight", "")
            recommendation = data.get("recommendation", "")
            
            return groups, insight, recommendation
            
        except Exception as e:
            print(f"Error parsing grouping response: {e}")
            print(f"Response: {response[:300]}...")
            return self._fallback_grouping(advertiser_features), \
                   "Failed to parse LLM response", \
                   "Using fallback quantile grouping"
    
    def _fallback_grouping(
        self,
        advertiser_features: Dict[int, Dict[str, float]]
    ) -> Dict[int, List[int]]:
        """后备分组策略：按预算四分位分组"""
        import numpy as np
        
        # 按预算排序
        sorted_advertisers = sorted(
            advertiser_features.items(),
            key=lambda x: x[1].get('budget', 0),
            reverse=True
        )
        
        # 分组
        groups = {i: [] for i in range(self.n_groups)}
        advertisers_per_group = len(sorted_advertisers) // self.n_groups
        
        for i, (adv_id, _) in enumerate(sorted_advertisers):
            group_id = min(i // advertisers_per_group, self.n_groups - 1)
            groups[group_id].append(adv_id)
        
        return groups
    
    async def evaluate_grouping(
        self,
        groups: Dict[int, List[int]],
        advertiser_features: Dict[int, Dict[str, float]],
        performance_data: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        评估分组质量
        
        Args:
            groups: 分组配置
            advertiser_features: 广告主特征
            performance_data: 性能数据（如果有）
            
        Returns:
            评估指标字典
        """
        import numpy as np
        
        try:
            # 尝试导入sklearn
            try:
                from sklearn.metrics import silhouette_score
                from sklearn.preprocessing import StandardScaler
                has_sklearn = True
            except ImportError:
                has_sklearn = False
                print("Warning: sklearn not available, using simplified evaluation")
            
            if has_sklearn:
                # 准备数据
                X = []
                labels = []
                
                for group_id, advertisers in groups.items():
                    for adv_id in advertisers:
                        feat = advertiser_features.get(adv_id, {})
                        X.append([feat.get('budget', 0), feat.get('cpa', 0)])
                        labels.append(group_id)
                
                X = np.array(X)
                labels = np.array(labels)
                
                # 标准化
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # 计算轮廓系数
                silhouette = silhouette_score(X_scaled, labels)
                
                # 计算组内/组间方差
                total_mean = X_scaled.mean(axis=0)
                
                within_var = 0
                between_var = 0
                
                for group_id in groups.keys():
                    group_indices = [i for i, l in enumerate(labels) if l == group_id]
                    
                    if group_indices:
                        group_data = X_scaled[group_indices]
                        group_mean = group_data.mean(axis=0)
                        
                        within_var += np.var(group_data)
                        between_var += len(group_indices) * np.sum((group_mean - total_mean) ** 2)
                
                within_var /= len(groups)
                
                return {
                    "silhouette_score": float(silhouette),
                    "within_group_variance": float(within_var),
                    "between_group_variance": float(between_var),
                    "variance_ratio": float(between_var / (within_var + 1e-10)),
                    "n_groups": len(groups),
                    "group_sizes": [len(adv_list) for adv_list in groups.values()],
                    "performance_data": performance_data or {}
                }
            else:
                # 简化评估
                return {
                    "n_groups": len(groups),
                    "group_sizes": [len(adv_list) for adv_list in groups.values()],
                    "performance_data": performance_data or {},
                    "note": "sklearn not available, limited metrics"
                }
            
        except Exception as e:
            print(f"Error evaluating grouping: {e}")
            return {
                "error": str(e),
                "n_groups": len(groups)
            }
