import os
# 设置HuggingFace离线模式，避免连接huggingface.co
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from typing import Any, List, Dict, Optional
from .memory import MemoryBackend
from .distill import distill_agent_decision
from .async_chroma_writer import AsyncChromaWriter
import logging
import hashlib
import inspect
import re

# Placeholder for a generic Embedding Model interface.
# The user would provide a model with an `embed_documents` method.
EmbeddingModel = Any
LLM = Any

# 配置日志
logger = logging.getLogger(__name__)

class SEMAB:
    """
    The core class for the SEMAB library.
    Orchestrates memory storage, distillation, and retrieval.
    
    优化特性：
    1. Embedding模型一致性验证
    2. 自适应k值选择
    3. 增强的错误处理
    4. 详细的日志记录
    5. 支持多智能体类型的知识隔离
    """

    def __init__(
        self, 
        memory_backend: MemoryBackend, 
        embedding_model: EmbeddingModel, 
        llm: LLM,
        embedding_model_name: Optional[str] = None,
        auto_adapt_k: bool = True,
        agent_type: Optional[str] = None,
        use_async_writer: bool = True,
        training_mode: bool = False,
        retrieval_enabled: bool = True,
        memory_mode: str = "full",
        memory_design: str = "state-action",
        memory_relevance_threshold: Optional[float] = None,
    ):
        """
        初始化SEMAB
        
        Args:
            memory_backend: 记忆存储后端
            embedding_model: 向量化模型
            llm: 大语言模型
            embedding_model_name: 模型名称（用于一致性检查）
            auto_adapt_k: 是否自动调整检索记忆数量k
            agent_type: 智能体类型标识（如'balance'、'bar'、'bidding'），
                       用于日志记录和统计
            use_async_writer: 是否使用异步写入器（提升ChromaDB写入性能）
            training_mode: 训练模式（True=只写不读，False=正常读写）
            retrieval_enabled: 是否允许检索记忆
            memory_mode: 记忆消融模式：
                         full/no-retrieval/frozen/none/success-only/failure-only/raw-trajectory
            memory_design: 经验内容设计：
                         state-action/paper-concise/contrastive-guardrail/hybrid-guardrail/
                         online-bidding-rule
            memory_relevance_threshold: 可选，低于该相似度的检索结果不注入prompt
        """
        self.memory_backend = memory_backend
        self.embedding_model = embedding_model
        self.llm = llm
        self.auto_adapt_k = auto_adapt_k
        self.agent_type = agent_type or "unknown"
        self.retrieval_enabled = retrieval_enabled
        self.memory_mode = memory_mode
        self.memory_design = memory_design
        self.memory_relevance_threshold = memory_relevance_threshold
        
        # 🎯 训练模式：只写不读（大幅加速训练）
        self.training_mode = training_mode
        
        # 记录embedding模型信息用于一致性检查
        self.embedding_model_name = embedding_model_name or self._get_model_name()
        self.embedding_dim = None  # 在第一次编码时设置
        
        # 🚀 异步写入器（优化ChromaDB写入性能）
        self.use_async_writer = use_async_writer and self._memory_writes_enabled()
        self.async_writer = None
        if self.use_async_writer:
            self.async_writer = AsyncChromaWriter(
                memory_backend=memory_backend,
                batch_size=100,  # 每100条批量写入一次
                flush_interval=5.0  # 或者每5秒刷新一次
            )
            logger.info(f"SEMAB initialized with AsyncChromaWriter for agent_type '{self.agent_type}'")
        
        mode_str = "训练模式(只写不读)" if training_mode else "正常模式(读写)"
        logger.info(
            "SEMAB initialized for agent_type '%s' - %s - embedding model: %s - "
            "retrieval_enabled=%s - memory_mode=%s - memory_design=%s - "
            "auto_adapt_k=%s - memory_relevance_threshold=%s",
            self.agent_type,
            mode_str,
            self.embedding_model_name,
            self.retrieval_enabled,
            self.memory_mode,
            self.memory_design,
            self.auto_adapt_k,
            self.memory_relevance_threshold,
        )

    def _memory_writes_enabled(self) -> bool:
        """Whether this ablation mode should write new memory items."""
        return self.memory_mode not in {"none", "frozen", "no-write"}

    def _should_store_experience(self, is_success: bool) -> bool:
        """Filter memory writes for ablation variants."""
        if not self._memory_writes_enabled():
            return False
        if self.memory_mode == "success-only" and not is_success:
            return False
        if self.memory_mode == "failure-only" and is_success:
            return False
        return True

    def _query_line_value(self, query: str, key: str) -> Optional[str]:
        """Read a deterministic key from the retrieval query."""
        prefix = f"{key}:"
        for line in str(query or "").splitlines():
            if line.startswith(prefix):
                return line.split(":", 1)[1].strip()
        return None

    def _query_line_float(self, query: str, key: str) -> Optional[float]:
        value = self._query_line_value(query, key)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _parse_agent_adjustment(self, response: str) -> Optional[float]:
        """Extract the emitted beta/gamma/alpha adjustment from an agent JSON response."""
        text = str(response or "")
        for pattern in (
            r'"adjustment"\s*:\s*([-+]?\d+(?:\.\d+)?)',
            r"'adjustment'\s*:\s*([-+]?\d+(?:\.\d+)?)",
            r'\badjustment\b\s*[:=]\s*([-+]?\d+(?:\.\d+)?)',
            r'\bbeta\b\s*[:=]\s*([-+]?\d+(?:\.\d+)?)',
        ):
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except (TypeError, ValueError):
                    return None
        return None

    def _parse_auction_metric(self, auction_results: str, label: str) -> Optional[float]:
        """Extract a numeric metric from the formatted auction outcome text."""
        pattern = rf"{re.escape(label)}\s*:\s*([-+]?\d+(?:\.\d+)?)"
        match = re.search(pattern, str(auction_results or ""), flags=re.IGNORECASE)
        if not match:
            return None
        try:
            return float(match.group(1))
        except (TypeError, ValueError):
            return None

    def _parse_auction_flag(self, auction_results: str, label: str) -> Optional[bool]:
        """Extract a yes/no style flag from the formatted auction outcome text."""
        pattern = rf"{re.escape(label)}\s*:\s*([^\n]+)"
        match = re.search(pattern, str(auction_results or ""), flags=re.IGNORECASE)
        if not match:
            return None
        value = match.group(1).strip().lower()
        if "yes" in value or "true" in value or "✓" in value:
            return True
        if "no" in value or "false" in value or "✗" in value:
            return False
        return None

    def _beta_bucket_from_value(self, beta: Optional[float]) -> str:
        if beta is None:
            return "unknown"
        if beta <= -0.10:
            return "negative"
        if beta < -0.02:
            return "negative_or_zero"
        if beta <= 0.05:
            return "near_zero"
        if beta <= 0.25:
            return "moderate_positive"
        return "high_positive"

    def _should_keep_online_bidding_rule(
        self,
        is_success: bool,
        recommended_bucket: Optional[str],
        observed_beta: Optional[float],
        query_signature: Dict[str, str],
    ) -> bool:
        """Keep only rules that can affect spendout, plus clear failure corrections."""
        if recommended_bucket is None or observed_beta is None:
            return False

        pacing = query_signature.get("pacing_bucket")
        cpa_ratio = self._signature_float(query_signature, "cpa_safety_ratio")
        gap = self._signature_float(query_signature, "pacing_gap_bgtleft_minus_timeleft")

        # Non-neutral deterministic rules are exactly the memories we want the
        # prompt to reuse. Keep both aligned successes and correction memories;
        # retrieval later hard-filters by state bucket before injecting them.
        if recommended_bucket != "near_zero":
            return True

        if is_success:
            return bool(
                pacing == "on_pace"
                and gap is not None
                and gap >= 0.08
                and cpa_ratio is not None
                and cpa_ratio >= 1.20
            )

        if recommended_bucket in {"moderate_positive", "high_positive"}:
            return observed_beta <= 0.02
        if recommended_bucket in {"negative_or_zero", "near_zero_or_negative"}:
            return observed_beta > 0.08
        return False

    def _domain_aligned_bidding_outcome(
        self,
        is_success: bool,
        recommended_bucket: Optional[str],
        observed_beta: Optional[float],
    ) -> bool:
        """Judge whether the observed beta followed the deterministic spend/guard rule."""
        if recommended_bucket is None or observed_beta is None:
            return bool(is_success)

        if recommended_bucket == "high_positive":
            aligned = observed_beta >= 0.15
        elif recommended_bucket == "moderate_positive":
            aligned = observed_beta >= 0.05
        elif recommended_bucket in {"near_zero_or_negative", "negative_or_zero"}:
            aligned = observed_beta <= 0.08
        else:
            aligned = -0.10 <= observed_beta <= 0.15

        return bool(is_success) and bool(aligned)

    def _policy_text_for_beta_bucket(
        self,
        beta_bucket: str,
        pacing: str,
        cpa_bucket: str,
        gap: Optional[float],
        cpa_ratio: Optional[float],
    ) -> str:
        gap_text = "unknown" if gap is None else f"{gap:.3f}"
        ratio_text = "unknown" if cpa_ratio is None else f"{cpa_ratio:.2f}x"
        if beta_bucket == "high_positive":
            return (
                "Strong spendout rule: budget is far behind time and CPA has large safety margin; "
                "use a high positive beta to spend budget faster unless CPA becomes unsafe."
            )
        if beta_bucket == "moderate_positive":
            return (
                "Spendout rule: budget is behind time while CPA is safe; use a positive beta "
                "instead of staying near zero, because under-spend wastes welfare and revenue."
            )
        if beta_bucket == "near_zero_or_negative":
            return (
                "Overspend guardrail: budget is ahead of time; keep beta near zero or negative "
                "unless CPA-safe demand later becomes scarce."
            )
        if beta_bucket == "negative_or_zero":
            return (
                "CPA guardrail: CPA is unsafe or too tight; do not raise bids. Use beta near zero "
                "or negative until CPA safety recovers."
            )
        return (
            "Neutral pacing rule: current pacing does not justify a spendout boost. Keep beta near "
            f"zero and react only if pacing/CPA changes. State: pacing={pacing}, cpa={cpa_bucket}, "
            f"gap={gap_text}, cpa_ratio={ratio_text}."
        )

    def _build_online_bidding_rule(
        self,
        query: str,
        is_success: bool,
        agents_info: dict,
    ) -> List[Dict[str, Any]]:
        """
        Build compact, state-grounded BiddingAgent memories during training.

        This is the pipeline version of the offline cleanup: it avoids storing raw
        LLM reflections, parser failures, and long prompts in the memory DB.
        """
        agent_type = str(agents_info.get("agent_type", self.agent_type))
        if agent_type != "bidding":
            return []

        query_signature = self._merge_structured_signature(query, agents_info)
        recommended_bucket = self._recommended_beta_bucket(query_signature)
        observed_beta = self._parse_agent_adjustment(agents_info.get("agent_step2_response", ""))
        auction_results = str(agents_info.get("auction_results", "") or "")
        reward_continuous = self._parse_auction_metric(auction_results, "- reward_continuous (sum of pValues, PRIMARY)")
        reward_per_advertiser = self._parse_auction_metric(auction_results, "- reward_continuous per advertiser")
        beta_exceeds_gamma = self._parse_auction_flag(auction_results, "- beta > gamma")
        auction_metrics = agents_info.get("auction_metrics") if isinstance(agents_info, dict) else None
        if isinstance(auction_metrics, dict):
            if reward_continuous is None and auction_metrics.get("reward_continuous") is not None:
                reward_continuous = float(auction_metrics["reward_continuous"])
            if reward_per_advertiser is None and auction_metrics.get("reward_continuous_per_advertiser") is not None:
                reward_per_advertiser = float(auction_metrics["reward_continuous_per_advertiser"])
            if beta_exceeds_gamma is None and auction_metrics.get("beta_exceeds_gamma") is not None:
                beta_exceeds_gamma = bool(auction_metrics["beta_exceeds_gamma"])
        effective_success = self._domain_aligned_bidding_outcome(
            is_success=bool(is_success),
            recommended_bucket=recommended_bucket,
            observed_beta=observed_beta,
        )
        if not self._should_keep_online_bidding_rule(
            is_success=effective_success,
            recommended_bucket=recommended_bucket,
            observed_beta=observed_beta,
            query_signature=query_signature,
        ):
            return []

        phase = query_signature.get("phase_bucket", "unknown")
        pacing = query_signature.get("pacing_bucket", "unknown")
        cpa_bucket = query_signature.get("cpa_bucket", "unknown")
        gap = self._signature_float(query_signature, "pacing_gap_bgtleft_minus_timeleft")
        cpa_ratio = self._signature_float(query_signature, "cpa_safety_ratio")
        group_value_advantage = self._signature_float(query_signature, "group_value_advantage")
        value_advantage_bucket = query_signature.get("value_advantage_bucket", "unknown")
        lambda_base = self._query_line_float(query, "lambda_base")
        if lambda_base is None and isinstance(auction_metrics, dict) and auction_metrics.get("lambda_base") is not None:
            lambda_base = float(auction_metrics["lambda_base"])
        observed_bucket = self._beta_bucket_from_value(observed_beta)
        outcome = "success" if effective_success else "failure"
        title = f"Bidding rule: {pacing}/{cpa_bucket} -> {recommended_bucket}"

        policy = self._policy_text_for_beta_bucket(
            beta_bucket=str(recommended_bucket),
            pacing=pacing,
            cpa_bucket=cpa_bucket,
            gap=gap,
            cpa_ratio=cpa_ratio,
        )
        if not effective_success:
            policy = (
                "Failure correction: the observed beta conflicted with the deterministic pacing/CPA "
                f"rule. {policy}"
            )

        gap_text = "unknown" if gap is None else f"{gap:.4f}"
        cpa_ratio_text = "unknown" if cpa_ratio is None else f"{cpa_ratio:.4f}"
        value_adv_text = "unknown" if group_value_advantage is None else f"{group_value_advantage:.4f}"
        lambda_text = "unknown" if lambda_base is None else f"{lambda_base:.4f}"
        observed_text = "unknown" if observed_beta is None else f"{observed_beta:.4f}"
        reward_text = "unknown" if reward_continuous is None else f"{reward_continuous:.4f}"
        reward_per_adv_text = "unknown" if reward_per_advertiser is None else f"{reward_per_advertiser:.6f}"
        beta_gate_text = "unknown" if beta_exceeds_gamma is None else str(bool(beta_exceeds_gamma)).lower()

        content = "\n".join([
            "Agent type: bidding",
            f"Outcome: {outcome}",
            (
                "Trigger: "
                f"phase={phase}; pacing={pacing}; cpa_bucket={cpa_bucket}; "
                f"gap={gap_text}; cpa_safety_ratio={cpa_ratio_text}; "
                f"value_advantage_bucket={value_advantage_bucket}; "
                f"group_value_advantage={value_adv_text}; lambda_base={lambda_text}"
            ),
            (
                "Action: "
                f"recommended_beta_bucket={recommended_bucket}; observed_beta={observed_text}; "
                f"observed_beta_bucket={observed_bucket}"
            ),
            (
                "Observed result: "
                f"reward_continuous={reward_text}; "
                f"reward_continuous_per_advertiser={reward_per_adv_text}; "
                f"beta_exceeds_gamma={beta_gate_text}"
            ),
            f"Policy: {policy}",
            "Welfare guard: prefer high positive group beta only when group value advantage is neutral/high; "
            "when value advantage is low, keep group beta moderate and rely on advertiser-level selective boosts.",
            "Use only when phase, pacing, CPA bucket, and recommended beta direction match; otherwise ignore.",
        ])

        return [{
            "title": title,
            "description": (
                f"When phase={phase}, pacing={pacing}, CPA={cpa_bucket}, "
                f"prefer beta bucket {recommended_bucket}."
            ),
            "content": content,
            "metadata": {
                "memory_quality": "curated_bidding_rule",
                "memory_design": "online-bidding-rule",
                "phase_bucket": phase,
                "pacing_bucket": pacing,
                "cpa_bucket": cpa_bucket,
                "beta_bucket": str(recommended_bucket),
                "value_advantage_bucket": value_advantage_bucket,
                "group_value_advantage": value_adv_text,
                "observed_beta_bucket": observed_bucket,
                "observed_beta": observed_text,
                "reward_continuous": reward_text,
                "reward_continuous_per_advertiser": reward_per_adv_text,
                "beta_exceeds_gamma": beta_gate_text,
                "outcome": outcome,
                "is_success": effective_success,
                "pacing_gap_bgtleft_minus_timeleft": gap_text,
                "cpa_safety_ratio": cpa_ratio_text,
                "lambda_base": lambda_text,
            },
        }]

    def _build_contextual_memory_content(
        self,
        item: Dict[str, Any],
        query: str,
        is_success: bool,
        agents_info: dict,
    ) -> str:
        """Attach deterministic context to distilled lessons before embedding/storage."""
        agent_type = str(agents_info.get("agent_type", self.agent_type))
        outcome = "SUCCESS" if is_success else "FAILURE"
        title = str(item.get("title", "")).strip()
        description = str(item.get("description", "")).strip()
        lesson = str(item.get("content", "")).strip()
        auction_results = str(agents_info.get("auction_results", "")).strip()

        if self.memory_design == "online-bidding-rule":
            return lesson

        if self.memory_design == "paper-concise":
            parts = [
                f"Agent type: {agent_type}",
                f"Outcome: {outcome}",
                "Memory role: transferable reasoning strategy distilled from a completed trajectory.",
            ]
            if title:
                parts.append(f"Title: {title}")
            if description:
                parts.append(f"Description: {description}")
            if query:
                parts.extend([
                    "Generalized decision context:",
                    str(query).strip()[:1000],
                ])
            if lesson:
                parts.extend([
                    "Content:",
                    lesson[:900],
                ])
            return "\n".join(parts)

        if self.memory_design == "contrastive-guardrail" or (
            self.memory_design == "hybrid-guardrail" and not is_success
        ):
            policy = (
                "Positive rule: reuse this action only under matching phase/pacing/CPA conditions."
                if is_success
                else "Guardrail rule: avoid repeating this action under matching phase/pacing/CPA conditions; follow the correction."
            )
            parts = [
                f"Agent type: {agent_type}",
                f"Outcome: {outcome}",
                f"Contrastive usage: {policy}",
            ]
            if title:
                parts.append(f"Rule title: {title}")
            if description:
                parts.append(f"Rule summary: {description}")
            if query:
                parts.extend([
                    "Trigger state signature:",
                    str(query).strip()[:1600],
                ])
            if auction_results:
                parts.extend([
                    "Evidence from observed action and outcome:",
                    auction_results[:1000],
                ])
            if lesson:
                parts.extend([
                    "Actionable rule or correction:",
                    lesson[:1000],
                ])
            return "\n".join(parts)

        parts = [
            f"Agent type: {agent_type}",
            f"Outcome: {outcome}",
        ]
        if title:
            parts.append(f"Lesson title: {title}")
        if description:
            parts.append(f"Lesson summary: {description}")
        if query:
            parts.extend([
                "Decision context signature:",
                str(query).strip()[:1800],
            ])
        if auction_results:
            parts.extend([
                "Observed action and outcome:",
                auction_results[:1400],
            ])
        if lesson:
            parts.extend([
                "Actionable lesson:",
                lesson,
            ])

        return "\n".join(parts)
    
    def _get_model_name(self) -> str:
        """获取embedding模型名称"""
        if hasattr(self.embedding_model, 'model_name'):
            return self.embedding_model.model_name
        elif hasattr(self.embedding_model, '__class__'):
            return self.embedding_model.__class__.__name__
        return "UnknownModel"
    
    def _verify_embedding_consistency(self, embeddings: List[List[float]]) -> bool:
        """
        验证embedding维度一致性
        
        Args:
            embeddings: 生成的嵌入向量
            
        Returns:
            bool: 是否一致
        """
        if embeddings is None or (hasattr(embeddings, '__len__') and len(embeddings) == 0):
            return True
        
        current_dim = len(embeddings[0]) if isinstance(embeddings[0], list) else embeddings[0].shape[0]
        
        if self.embedding_dim is None:
            self.embedding_dim = current_dim
            logger.info(f"Embedding dimension set to: {self.embedding_dim}")
            return True
        
        if current_dim != self.embedding_dim:
            logger.warning(
                f"Embedding dimension mismatch! Expected: {self.embedding_dim}, "
                f"Got: {current_dim}. This may indicate using a different embedding model."
            )
            return False
        
        return True

    def _extract_query_signature(self, query: str) -> Dict[str, str]:
        """Extract deterministic state buckets from the retrieval query text."""
        fields: Dict[str, str] = {}
        for key in (
            "phase_bucket",
            "pacing_bucket",
            "cpa_bucket",
            "pacing_gap_bgtleft_minus_timeleft",
            "cpa_safety_ratio",
            "group_value_advantage",
            "value_advantage_bucket",
        ):
            for line in str(query or "").splitlines():
                if line.startswith(f"{key}:"):
                    fields[key] = line.split(":", 1)[1].strip()
                    break
        return fields

    def _signature_float(self, query_signature: Dict[str, str], key: str) -> Optional[float]:
        try:
            return float(query_signature[key])
        except (KeyError, TypeError, ValueError):
            return None

    def _merge_structured_signature(self, query: str, agents_info: dict) -> Dict[str, str]:
        """Build memory triggers from structured auction metrics first, query text second."""
        signature = self._extract_query_signature(query)
        metrics = agents_info.get("auction_metrics") if isinstance(agents_info, dict) else None
        if not isinstance(metrics, dict):
            return signature

        for key in (
            "phase_bucket",
            "pacing_bucket",
            "cpa_bucket",
            "cpa_safety_ratio",
            "group_value_advantage",
            "value_advantage_bucket",
        ):
            value = metrics.get(key)
            if value is not None:
                signature[key] = str(value)

        gap = metrics.get("pacing_gap_bgtleft_minus_timeleft")
        if gap is None:
            gap = metrics.get("pacing_gap")
        if gap is not None:
            signature["pacing_gap_bgtleft_minus_timeleft"] = str(gap)

        return signature

    def _recommended_beta_bucket(self, query_signature: Dict[str, str]) -> Optional[str]:
        """Infer the beta direction bucket from deterministic pacing and CPA state."""
        pacing = query_signature.get("pacing_bucket")
        gap = self._signature_float(query_signature, "pacing_gap_bgtleft_minus_timeleft")
        cpa_ratio = self._signature_float(query_signature, "cpa_safety_ratio")

        if not pacing or cpa_ratio is None:
            return None
        if cpa_ratio < 1.0:
            return "negative_or_zero"
        if pacing == "severe_underspend" and cpa_ratio >= 1.25:
            return "high_positive"
        if pacing in {"underspend", "severe_underspend"} and cpa_ratio >= 1.08:
            return "moderate_positive"
        if pacing == "on_pace" and gap is not None and gap >= 0.08 and cpa_ratio >= 1.25:
            return "moderate_positive"
        if pacing in {"overspend", "severe_overspend"}:
            return "near_zero_or_negative"
        return "near_zero"

    def _recommended_gamma_bucket(self, query_signature: Dict[str, str]) -> Optional[str]:
        """Infer the bar direction bucket from deterministic pacing and CPA state."""
        pacing = query_signature.get("pacing_bucket")
        gap = self._signature_float(query_signature, "pacing_gap_bgtleft_minus_timeleft")
        cpa_ratio = self._signature_float(query_signature, "cpa_safety_ratio")

        if not pacing:
            return None
        cpa_tight = cpa_ratio is not None and cpa_ratio < 1.05
        cpa_safe = cpa_ratio is not None and cpa_ratio >= 1.20
        if cpa_tight:
            return "higher_bar"
        if pacing in {"overspend", "severe_overspend"}:
            return "higher_bar"
        if pacing in {"underspend", "severe_underspend"} and not cpa_tight:
            return "lower_or_neutral_bar"
        if pacing == "on_pace" and gap is not None and gap >= 0.08 and cpa_safe:
            return "lower_or_neutral_bar"
        return "neutral_bar"

    def _is_state_compatible_memory(self, memory: Dict[str, Any], query_signature: Dict[str, str]) -> bool:
        """Hard-filter curated rules so low-similarity vector matches cannot flip pacing logic."""
        memory_quality = memory.get("memory_quality")
        if memory_quality not in {"curated_bidding_rule", "curated_bar_rule"}:
            return True

        query_pacing = query_signature.get("pacing_bucket")
        memory_pacing = memory.get("pacing_bucket")
        if query_pacing and memory_pacing and str(query_pacing) != str(memory_pacing):
            return False

        query_cpa = query_signature.get("cpa_bucket")
        memory_cpa = memory.get("cpa_bucket")
        if not self._cpa_bucket_compatible(query_cpa, memory_cpa):
            return False

        query_value_bucket = query_signature.get("value_advantage_bucket")
        memory_value_bucket = memory.get("value_advantage_bucket")
        if query_value_bucket and memory_value_bucket:
            query_value_bucket = str(query_value_bucket)
            memory_value_bucket = str(memory_value_bucket)
            if "unknown" not in {query_value_bucket, memory_value_bucket}:
                high_family = {"neutral", "high", "very_high"}
                if query_value_bucket == "low" and memory_value_bucket in {"high", "very_high"}:
                    return False
                if query_value_bucket in {"high", "very_high"} and memory_value_bucket == "low":
                    return False
                if query_value_bucket not in high_family and memory_value_bucket not in high_family:
                    return query_value_bucket == memory_value_bucket

        query_phase = query_signature.get("phase_bucket")
        memory_phase = memory.get("phase_bucket")
        if query_phase and memory_phase:
            compatible = {
                "early": {"early"},
                "middle": {"middle"},
                "late": {"late", "final"},
                "final": {"late", "final"},
            }
            if str(memory_phase) not in compatible.get(str(query_phase), {str(query_phase)}):
                return False

        if memory_quality == "curated_bidding_rule":
            recommended_bucket = self._recommended_beta_bucket(query_signature)
            memory_bucket = memory.get("beta_bucket")
            if recommended_bucket and memory_bucket and str(memory_bucket) != recommended_bucket:
                return False
            if str(memory_bucket) == "near_zero":
                cpa_ratio = self._signature_float(query_signature, "cpa_safety_ratio")
                if query_signature.get("pacing_bucket") == "on_pace" and (cpa_ratio is None or cpa_ratio >= 1.08):
                    return False
        elif memory_quality == "curated_bar_rule":
            recommended_bucket = self._recommended_gamma_bucket(query_signature)
            memory_bucket = memory.get("gamma_bucket")
            if recommended_bucket and memory_bucket and str(memory_bucket) != recommended_bucket:
                return False
        return True

    def _cpa_bucket_compatible(self, query_value: Optional[str], memory_value: Optional[str]) -> bool:
        """Allow transfer within safe CPA buckets while keeping tight/unsafe exact."""
        if not query_value or not memory_value:
            return True
        query = str(query_value)
        memory = str(memory_value)
        if query == memory:
            return True
        if query == "unknown" or memory == "unknown":
            return False
        safe_family = {"mild_safe", "safe", "very_safe"}
        if query in safe_family and memory in safe_family:
            return True
        return False

    async def add_experience(self, query: str, is_success: bool, agents_info: dict):
        """
        Adds a new experience to the bank (异步版本).
        This uses single-agent decision distillation and stores items to memory backend.
        
        优化：添加了详细的错误处理和日志
        异步优化：使用async/await实现真正的并发蒸馏
        
        Args:
            query: 任务查询
            is_success: 是否成功（由上游按粒度对齐后给出）
            agents_info: 当前agent蒸馏信息，必须包含
                        agent_step2_prompt, agent_step2_response, auction_results, agent_type
        """
        try:
            if not self._should_store_experience(is_success):
                logger.info(
                    "Skip memory write for agent_type '%s' because memory_mode=%s, is_success=%s",
                    self.agent_type,
                    self.memory_mode,
                    is_success,
                )
                return

            logger.debug(f"Adding experience for query: {query[:100]}...")
            logger.debug(f"Trajectory judged externally as: {'SUCCESS' if is_success else 'FAILURE'}")
            
            # 新链路：仅使用单agent决策蒸馏（每个大模型问答蒸馏一次）
            required_keys = ['agent_step2_prompt', 'agent_step2_response', 'auction_results', 'agent_type']
            if not (isinstance(agents_info, dict) and all(k in agents_info for k in required_keys)):
                logger.warning(
                    "Skip distillation: agents_info incomplete. Required keys: %s, got: %s",
                    required_keys,
                    list(agents_info.keys()) if isinstance(agents_info, dict) else type(agents_info).__name__,
                )
                return

            if self.memory_design == "online-bidding-rule":
                distilled_items = self._build_online_bidding_rule(
                    query=query,
                    is_success=bool(is_success),
                    agents_info=agents_info,
                )
            elif self.memory_mode == "raw-trajectory":
                distilled_items = [{
                    "title": f"{'Success' if is_success else 'Failure'} raw experience for {agents_info.get('agent_type', self.agent_type)}",
                    "description": "Raw agent prompt/response and auction result stored without LLM distillation.",
                    "content": "\n".join([
                        f"Query: {query}",
                        f"Success: {bool(is_success)}",
                        "Agent prompt:",
                        str(agents_info.get('agent_step2_prompt', ''))[:2000],
                        "Agent response:",
                        str(agents_info.get('agent_step2_response', ''))[:2000],
                        "Auction results:",
                        str(agents_info.get('auction_results', ''))[:2000],
                    ]),
                }]
            else:
                distill_result = distill_agent_decision(
                    agent_step2_prompt=agents_info.get('agent_step2_prompt', ''),
                    agent_step2_response=agents_info.get('agent_step2_response', ''),
                    auction_results=agents_info.get('auction_results', ''),
                    agent_type=agents_info.get('agent_type', self.agent_type),
                    llm=self.llm,
                    is_success=bool(is_success),
                    memory_design=self.memory_design,
                )
                if inspect.isawaitable(distill_result):
                    distilled_items = await distill_result
                else:
                    distilled_items = distill_result

            if not distilled_items:
                if self.memory_design == "online-bidding-rule":
                    logger.info(
                        "No online bidding rule stored for agent_type '%s' "
                        "(is_success=%s, memory_mode=%s)",
                        agents_info.get('agent_type', self.agent_type),
                        bool(is_success),
                        self.memory_mode,
                    )
                else:
                    logger.warning("No items distilled from agent decision")
                return

            logger.info(f"Distilled {len(distilled_items)} memory items")
            
            contextual_contents = [
                self._build_contextual_memory_content(
                    item=item,
                    query=query,
                    is_success=bool(is_success),
                    agents_info=agents_info,
                )
                for item in distilled_items
            ]

            # 🚀 优化1: 批量GPU计算embedding（绕过GIL限制）
            contents = contextual_contents
            import asyncio
            loop = asyncio.get_event_loop()
            
            # 使用批量编码，提升GPU利用率
            embeddings = await loop.run_in_executor(
                None, 
                lambda: self.embedding_model.encode(
                    contents, 
                    batch_size=32,  # 批量处理，充分利用GPU
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
            )
            
            # 验证embedding一致性
            if not self._verify_embedding_consistency(embeddings):
                logger.error("Embedding consistency check failed! Skipping this experience.")
                return

            # Prepare the items for storage in the memory backend.  The
            # deterministic context is embedded together with the LLM-distilled
            # lesson so retrieval can match on pacing/CPA/state, not only on a
            # generic strategy title.
            items_to_add = []
            for i, item in enumerate(distilled_items):
                contextual_content = contextual_contents[i]
                metadata = {
                    "title": item['title'],
                    "description": item['description'],
                    "content": contextual_content,
                    "lesson": str(item.get('content', '')),
                    "query": str(query)[:1800],
                    "agent_type": str(agents_info.get('agent_type', self.agent_type)),
                    "outcome": "success" if bool(is_success) else "failure",
                    "is_success": bool(is_success),  # 转换为Python原生bool (ChromaDB要求)
                    "embedding_model": self.embedding_model_name  # 添加模型信息
                }
                extra_metadata = item.get("metadata")
                if isinstance(extra_metadata, dict):
                    metadata.update({
                        str(k): v
                        for k, v in extra_metadata.items()
                        if v is not None
                    })
                items_to_add.append({
                    "embedding": embeddings[i].tolist() if hasattr(embeddings[i], 'tolist') else embeddings[i],
                    "metadata": metadata,
                    "document": contextual_content
                })

            # 🚀 优化2: 异步写入ChromaDB（避免SQLite写锁竞争）
            if self.use_async_writer and self.async_writer:
                # 使用异步队列，立即返回
                await self.async_writer.add_async(items_to_add)
                logger.info(f"Queued {len(items_to_add)} items for async write (no blocking!)")
            else:
                # 传统同步写入（会阻塞）
                await loop.run_in_executor(None, self.memory_backend.add, items_to_add)
                logger.info(f"Successfully added {len(items_to_add)} items to memory bank")
            
        except Exception as e:
            logger.error(f"Error adding experience: {e}", exc_info=True)
            raise

    async def retrieve_memories(
        self, 
        query: str, 
        k: int = 1,
        filter_success: Optional[bool] = None
    ) -> List[Dict]:
        """
        Retrieves the top k most relevant memories for a given query (异步版本).
        
        Args:
            query: 查询文本
            k: 检索数量（如果auto_adapt_k=True，会自动调整）
            filter_success: 可选，只检索成功/失败的记忆
            
        Returns:
            List[Dict]: 检索到的记忆列表
            
        优化：
        1. 自适应k值调整
        2. 可选的成功/失败过滤
        3. 添加相似度分数
        4. 异步执行，避免ChromaDB锁竞争
        """
        # 🎯 训练模式：跳过检索（只写不读）
        if self.training_mode:
            logger.info(f"🎯 [TRAINING MODE] Skipping retrieve (write-only mode)")
            return []

        if (not self.retrieval_enabled) or self.memory_mode in {"none", "no-retrieval"} or k <= 0:
            logger.info(
                "Skipping retrieve for agent_type '%s' because retrieval_enabled=%s, memory_mode=%s, k=%s",
                self.agent_type,
                self.retrieval_enabled,
                self.memory_mode,
                k,
            )
            return []
        
        import asyncio
        try:
            # 详细日志：记录查询内容
            logger.info(f"🔍 [RETRIEVE] Query text: {query[:200]}")
            logger.debug(f"Retrieving memories for query: {query[:100]}...")
            
            # 自适应k值调整
            if self.auto_adapt_k:
                adapted_k = self._adapt_k_value(query, k)
                logger.debug(f"Adapted k from {k} to {adapted_k}")
                k = adapted_k
            
            # 生成query embedding（异步GPU计算）
            loop = asyncio.get_event_loop()
            query_embedding = await loop.run_in_executor(
                None,
                lambda: self.embedding_model.encode(
                    query,
                    batch_size=1,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
            )
            
            # 验证embedding一致性
            if not self._verify_embedding_consistency([query_embedding]):
                logger.warning("Query embedding dimension mismatch!")
            
            # 从memory backend检索（异步ChromaDB查询）。如果要按成功/失败过滤，
            # 先取更大的候选池再过滤，避免最相似的少量样本全是另一类而返回空。
            candidate_k = k
            query_signature = self._extract_query_signature(query)
            use_state_filter = self.agent_type in {"bidding", "bar"} and bool(query_signature)
            if filter_success is not None:
                candidate_k = max(k, min(max(k * 8, 16), 64))
            if use_state_filter:
                backend_count = None
                count_fn = getattr(self.memory_backend, "count", None)
                if callable(count_fn):
                    try:
                        backend_count = int(count_fn())
                    except Exception:
                        backend_count = None
                state_candidate_cap = backend_count if backend_count and backend_count <= 512 else 512
                candidate_k = max(candidate_k, state_candidate_cap)
            memories = await loop.run_in_executor(None, self.memory_backend.query, query_embedding, candidate_k)
            
            # 如果需要，过滤成功/失败的记忆
            if filter_success is not None and memories:
                memories = [
                    m for m in memories 
                    if m.get('is_success', None) == filter_success
                ]

            if use_state_filter and memories:
                before_count = len(memories)
                memories = [
                    m for m in memories
                    if self._is_state_compatible_memory(m, query_signature)
                ]
                if len(memories) != before_count:
                    logger.info(
                        "Filtered memories by deterministic state signature %s: %s -> %s",
                        query_signature,
                        before_count,
                        len(memories),
                    )

            if self.memory_relevance_threshold is not None and memories:
                before_count = len(memories)
                memories = [
                    m for m in memories
                    if isinstance(m.get("similarity"), (int, float))
                    and float(m.get("similarity")) >= float(self.memory_relevance_threshold)
                ]
                if len(memories) != before_count:
                    logger.info(
                        "Filtered memories by relevance threshold %.4f: %s -> %s",
                        self.memory_relevance_threshold,
                        before_count,
                        len(memories),
                    )
            memories = memories[:k]
            
            # 详细日志：记录检索结果
            logger.info(f"Retrieved {len(memories)} memories")
            for i, mem in enumerate(memories, 1):
                similarity = mem.get('similarity')
                if similarity is None and 'distance' in mem:
                    similarity = 1 - mem.get('distance', 0)
                if similarity is None:
                    similarity = 'N/A'
                logger.info(f"  📚 Memory {i}: title='{mem.get('title', 'N/A')[:60]}', similarity={similarity}")
                logger.debug(f"      content={mem.get('content', 'N/A')[:150]}...")
            
            return memories
            
        except Exception as e:
            logger.error(f"Error retrieving memories: {e}", exc_info=True)
            raise RuntimeError(
                f"SEMAB retrieve failed for agent_type '{self.agent_type}': {e}"
            ) from e
    
    def _adapt_k_value(self, query: str, default_k: int) -> int:
        """
        根据查询复杂度自适应调整k值
        
        简单启发式：
        - 查询越长，可能需要更多上下文，增加k
        - 最小k=1，最大k=5
        
        Args:
            query: 查询文本
            default_k: 默认k值
            
        Returns:
            int: 调整后的k值
        """
        query_length = len(query.split())
        
        if query_length < 20:
            # 简单查询，少量记忆足够
            return min(default_k, 2)
        elif query_length < 50:
            # 中等复杂度
            return default_k
        else:
            # 复杂查询，需要更多上下文
            return min(default_k + 2, 5)
    
    def get_statistics(self) -> Dict:
        """
        获取SEMAB统计信息
        
        Returns:
            Dict: 统计信息
        """
        stats = {
            "agent_type": self.agent_type,
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim,
            "auto_adapt_k": self.auto_adapt_k
        }
        
        # 如果memory backend支持，获取记忆数量
        if hasattr(self.memory_backend, 'data'):
            stats["total_memories"] = len(self.memory_backend.data)
        elif hasattr(self.memory_backend, 'count'):
            stats["total_memories"] = self.memory_backend.count()
        
        # 如果有collection_name，也记录下来
        if hasattr(self.memory_backend, 'collection_name'):
            stats["collection_name"] = self.memory_backend.collection_name
        
        return stats
    
    def get_memory_count(self) -> int:
        """
        获取当前存储的记忆总数
        
        Returns:
            int: 记忆数量
        """
        if hasattr(self.memory_backend, 'count'):
            return self.memory_backend.count()
        elif hasattr(self.memory_backend, 'data'):
            return len(self.memory_backend.data)
        return 0
    
    async def flush_async_writer(self):
        """刷新异步写入器（确保所有待写入数据都写完）"""
        if self.use_async_writer and self.async_writer:
            await self.async_writer.flush()

    def ensure_async_writer_healthy(self):
        """检查异步写入器是否健康，若异常则立即抛错。"""
        if self.use_async_writer and self.async_writer:
            self.async_writer.ensure_healthy()
    
    async def shutdown_async_writer(self):
        """关闭异步写入器"""
        if self.use_async_writer and self.async_writer:
            await self.async_writer.shutdown()
            self.async_writer = None
