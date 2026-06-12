from typing import List, Dict, Any
import json
import logging
import time
import re
import asyncio
from datetime import datetime

from .multi_agent_bidding.repair_utils import safe_parse_json

# A placeholder for a generic LLM interface. In a real implementation,
# this would be a more specific type (for example, a LangChain model).
LLM = Any

# 配置日志
logger = logging.getLogger(__name__)

# --- 配置常量 ---
# 内容长度建议（仅在 Prompt 中提及，不强制检查）
MAX_CONTENT_LENGTH = 600
MIN_CONTENT_LENGTH = 220

# 数据集reward_continuous（社会福利，即所有成功曝光广告的pValue之和）统计
# 从全量688万行数据计算得出，用于判断trajectory是否成功
# 数据粒度：per advertiser per timestep（每行 = 1个广告主在1个timestep的数据）
# 均值：5.367120 中位数：0.023318（全量数据统计）
# 推荐使用中位数（更稳健，不受极端值影响，54.45%正值占比）
DATASET_REWARD_MEAN = 5.367120  # 保留用于向后兼容
DATASET_REWARD_MEDIAN = 0.023318  # 推荐使用此值（全量数据统计）

# BiddingAgent对应奖励阈值（训练奖励核心量 r_trca 的价值基准采用reward_continuous口径）
DATASET_BIDDING_REWARD_MEAN = DATASET_REWARD_MEAN
DATASET_BIDDING_REWARD_MEDIAN = DATASET_REWARD_MEDIAN

# BarAgent对应奖励阈值：通过 budget × (bgtleft_current - bgtleft_next) 估算
# 基于 trajectory_data.csv 全量可解析样本统计（bar_count=5,740,977）
DATASET_BAR_REWARD_MEAN = 58.683524
DATASET_BAR_REWARD_MEDIAN = 1.469172

# 向后兼容旧命名（语义等价于Bar阈值）
DATASET_PLATFORM_REVENUE_MEDIAN = DATASET_BAR_REWARD_MEDIAN

# 使用中位数作为成功判断阈值（更合理）
SUCCESS_THRESHOLD_REWARD = DATASET_REWARD_MEDIAN


def _fallback_distill_from_text(response_text: str, is_success: bool, max_items: int = 4) -> List[Dict[str, str]]:
    """Best-effort fallback: convert plain text bullets/paragraphs into memory items."""
    text = (response_text or "").strip()
    if not text:
        return []

    text = re.sub(r'^```(?:json|JSON)?\s*', '', text)
    text = re.sub(r'\s*```\s*$', '', text)

    candidates = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("-*")
        if len(line) >= 30 and not line.startswith("{") and not line.startswith("["):
            candidates.append(line)

    if not candidates:
        chunks = [c.strip() for c in re.split(r'\n\s*\n+', text) if c.strip()]
        candidates = [c for c in chunks if len(c) >= 30]

    memories: List[Dict[str, str]] = []
    for idx, content in enumerate(candidates[:max_items], start=1):
        title_prefix = "Strategy" if is_success else "Pitfall"
        memories.append({
            "title": f"{title_prefix} {idx}",
            "description": content[:100] + ("..." if len(content) > 100 else ""),
            "content": content,
        })

    return memories


async def distill_agent_decision(
    agent_step2_prompt: str,
    agent_step2_response: str,
    auction_results: str,
    agent_type: str,
    llm: LLM,
    is_success: bool,
    memory_design: str = "state-action",
    max_retries: int = 3
) -> List[Dict]:
    """
    蒸馏单个agent的决策为结构化记忆项（异步版本）
    
    独立蒸馏每个agent的决策到其专属知识库：
    - BiddingAgent → reasoning_bank_bidding
    - BarAgent → reasoning_bank_bar
    - BalanceAgent → reasoning_bank_balance
    
    Args:
        agent_step2_prompt: Agent的Step 2生成决策提示完整prompt
        agent_step2_response: Agent的Step 2 LLM响应
        auction_results: 当前timestep的拍卖结果
        agent_type: 'balance' | 'bar' | 'bidding'
        llm: 大语言模型实例
        is_success: 此次决策是否成功（based on reward等）
        max_retries: 最大重试次数
        
    Returns:
        List[Dict]: 结构化记忆项列表，每项包含title, description, content
    """
    logger = logging.getLogger(__name__)
    
    agent_name_map = {
        'balance': 'Balance Agent (Temperature Control)',
        'bar': 'Bar Agent (Threshold Setting)',
        'bidding': 'Bidding Agent (Bidding Adjustment)'
    }
    agent_name = agent_name_map.get(agent_type, f'Agent:{agent_type}')
    
    memory_design = (memory_design or "state-action").strip()
    if memory_design == "hybrid-guardrail":
        memory_design = "state-action" if is_success else "contrastive-guardrail"

    if memory_design == "paper-concise":
        design_instruction = f"""
# Memory Design: Paper-style concise ReasoningBank

Follow the ReasoningBank paper: distill at most 3 non-overlapping memory items from the completed trajectory.
Each item should be a transferable reasoning strategy, not a replay of raw logs.
For this bidding domain, do not mention exact period IDs, random wording, or one-off values unless they define a reusable trigger.
Prefer generalized numeric conditions such as phase, budget pacing gap, CPA safety bucket, lambda/base-bid relation, and whether the rule safely spends budget.
"""
        content_format_success = (
            f"Content: 1-3 sentences explaining why this worked and when to reuse it, "
            f"{MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        content_format_failure = (
            f"Content: 1-3 sentences explaining why this failed and how to avoid it, "
            f"{MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        max_items = 3
    elif memory_design == "contrastive-guardrail":
        design_instruction = f"""
# Memory Design: Contrastive guardrail ReasoningBank

Distill each item as a conditional positive rule or negative guardrail.
For SUCCESS, identify the trigger state, action, and observed improvement.
For FAILURE, identify the trigger state, wrong action, harmful outcome, and concrete correction.
Treat failures as counterfactual negative signals, not as generic warnings.
The memory must be directly usable to decide whether to raise/lower beta, gamma, or alpha in a future similar state.
"""
        content_format_success = (
            f"Content: Trigger: ... Positive action: ... Evidence: ... Reuse rule: ... "
            f"in English, {MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        content_format_failure = (
            f"Content: Trigger: ... Avoid: ... Failure evidence: ... Correction: ... "
            f"in English, {MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        max_items = 3
    else:
        design_instruction = f"""
# Memory Design: State-action outcome ReasoningBank

Each memory must preserve the decision state, chosen action, observed outcome, and reusable lesson.
Keep numeric triggers whenever available, especially phase/timeleft, bgtleft-timeleft gap, value-based CPA, CPA constraint/safety ratio, lambda_base, and beta/gamma/alpha relation.
Avoid generic advice unless the exact condition that makes it correct is included.
"""
        content_format_success = (
            f"Content: Condition: ... Action: ... Outcome: ... Lesson: ... "
            f"in English, {MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        content_format_failure = (
            f"Content: Condition: ... Wrong action: ... Outcome: ... Correction: ... "
            f"in English, {MIN_CONTENT_LENGTH}-{MAX_CONTENT_LENGTH} chars"
        )
        max_items = 3

    if is_success:
        prompt = f"""# YOUR ROLE

You are analyzing a SUCCESSFUL decision made by the **{agent_name}**, where the **LLM Response** successfully addressed the **Generation Decision Prompt** and achieved favorable **Current Timestep Auction Results** (Reward > Dataset Average {DATASET_REWARD_MEAN:.2f}).

{design_instruction}

# CURRENT TIMESTEP AGENT DECISION 

**Generation Decision Prompt**
(The instructions and context provided to the LLM before it generated the decision)

{agent_step2_prompt}

**LLM Response**
(The agent's actual decision output from the LLM)

{agent_step2_response}

**Auction Results (SUCCESSFUL)**
(The favorable outcome resulting from this agent's decision)

{auction_results}

# Agent Decision Distillation Task

Distill key winning strategies and core reasoning steps from this agent's decision process into a few memory items.

Each memory must be conditional and reusable. Preserve numeric triggers whenever available:
- timestep/phase, timeleft, bgtleft, bgtleft-timeleft pacing gap
- value-based CPA, CPA constraint, CPA safety ratio
- lambda_base, selected adjustment, beta/gamma/alpha relationships
- observed reward, platform revenue, and whether the action spent budget safely

Avoid generic advice such as "be cautious" or "increase bids" unless it includes the exact condition that made it correct.

You can extract at most {max_items} memory items. Do not repeat similar or overlapping items.
You must output a JSON string representing a list of these memory items, where each item is a dictionary containing a title, a short description, and concise content in the following format:
```json
[
    {{
        "title": "Strategy Name",
        "description": "Brief condition + action + outcome summary",
        "content": "{content_format_success}"
    }}
]
```
        """
    else:
        prompt = f"""# YOUR ROLE

You are analyzing a FAILED decision made by the **{agent_name}**, where the **LLM Response** failed to address the **Generation Decision Prompt** and achieved unfavorable **Current Timestep Auction Results** (Reward <= Dataset Average {DATASET_REWARD_MEAN:.2f}).

{design_instruction}

# CURRENT TIMESTEP AGENT DECISION 

**Generation Decision Prompt**
(The instructions and context provided to the LLM before it generated the decision)

{agent_step2_prompt}

**LLM Response**
(The agent's actual decision output from the LLM)

{agent_step2_response}

**Auction Results (FAILED)**
(The poor outcome resulting from this agent's decision)

{auction_results}

# Agent Decision Distillation Task

Analyze the failure and distill the critical lessons and failure patterns learned from this agent's decision process into a few memory items.

Each memory must be conditional and reusable. Preserve numeric triggers whenever available:
- timestep/phase, timeleft, bgtleft, bgtleft-timeleft pacing gap
- value-based CPA, CPA constraint, CPA safety ratio
- lambda_base, selected adjustment, beta/gamma/alpha relationships
- observed reward, platform revenue, and whether the action failed to spend budget or violated CPA

Avoid generic advice such as "be cautious" or "increase bids" unless it includes the exact condition that made it wrong.

You can extract at most {max_items} memory items. Do not repeat similar or overlapping items.
You must output a JSON string representing a list of these memory items, where each item is a dictionary containing a title, a short description, and concise content in the following format:
```json
[
    {{
        "title": "Critical Lesson",
        "description": "Brief condition + wrong action + correction summary",
        "content": "{content_format_failure}"
    }}
]
```
        """
    
    for attempt in range(max_retries):
        try:
            logger.info(f"[DISTILL-{agent_type.upper()}] Attempt {attempt + 1}/{max_retries} ({'SUCCESS' if is_success else 'FAILED'})")
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            logger.info(f"[DISTILL-{agent_type.upper()}-PROMPT] ===== PROMPT START ({timestamp}) =====")
            logger.info(f"[DISTILL-{agent_type.upper()}-PROMPT] Prompt Length: {len(prompt)} chars")
            logger.info(f"[DISTILL-{agent_type.upper()}-PROMPT]\n{prompt}")
            logger.info(f"[DISTILL-{agent_type.upper()}-PROMPT] ===== PROMPT END =====")

            # 调用LLM，不限制token数量（可能生成多个记忆项）
            # 每个轨迹可能提炼3-5个甚至更多记忆项，需要足够的输出空间
            logger.debug(f"[DISTILL-{agent_type.upper()}] >>> Sending prompt to LLM (async) <<<")

            # 真正的异步调用LLM（使用aask而不是invoke，实现真正的并发）
            if hasattr(llm, 'aask'):
                # SparkLLM等支持真正异步的LLM
                response_text = await llm.aask(prompt, max_tokens=8192)
                logger.debug(f"[DISTILL-{agent_type.upper()}] Called llm.aask() with max_tokens=8192 (true concurrency)")
            else:
                # 兜底：对于不支持aask的LLM，使用run_in_executor
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, llm.invoke, prompt)
                response_text = response.content if hasattr(response, 'content') else str(response)
                logger.debug(f"[DISTILL-{agent_type.upper()}] Called llm.invoke() via executor (fallback)")

            # === 记录大模型的回复 ===
            timestamp_response = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            logger.info(f"[DISTILL-{agent_type.upper()}-RESPONSE] ===== RESPONSE START ({timestamp_response}) =====")
            logger.info(f"[DISTILL-{agent_type.upper()}-RESPONSE] Response Length: {len(response_text)} chars")
            logger.info(f"[DISTILL-{agent_type.upper()}-RESPONSE]\n{response_text}")
            logger.info(f"[DISTILL-{agent_type.upper()}-RESPONSE] ===== RESPONSE END =====")

            logger.info(f"[DISTILL-{agent_type.upper()}] Response length: {len(response_text)} chars")
            logger.debug(f"[DISTILL-{agent_type.upper()}] Response preview: {response_text[:300]}...")

            try:
                # 清理可能的markdown代码块（使用agents.py的健壮方法）
                json_str = response_text

                # 第一步：尝试提取```json和```之间的内容（非贪婪匹配）
                json_match = re.search(r'```json\s*(.*?)```', response_text, re.DOTALL)
                if json_match:
                    logger.debug(f"[DISTILL-{agent_type.upper()}] Found JSON in markdown code block")
                    content = json_match.group(1).strip()
                    # 第二步：从提取的内容中找到完整的JSON数组（从第一个[到最后一个]）
                    json_array_match = re.search(r'(\[.*\])', content, re.DOTALL)
                    json_str = json_array_match.group(1) if json_array_match else content
                else:
                    # 如果没有结束标记，尝试从```json后提取到字符串末尾
                    json_match = re.search(r'```json\s*(\[.*\])', response_text, re.DOTALL)
                    json_str = json_match.group(1) if json_match else response_text.replace('```json', '').replace('```', '').strip()

                logger.debug(f"[DISTILL-{agent_type.upper()}] Cleaned JSON length: {len(json_str)} chars")
                
                success, parsed = safe_parse_json(json_str, max_retries=5)
                if not success:
                    raise json.JSONDecodeError("parse failed", json_str, 0)

                distilled_memories = parsed
                logger.info(f"[DISTILL-{agent_type.upper()}] ✓ Parsed JSON successfully")

                if isinstance(distilled_memories, dict):
                    logger.warning(f"[DISTILL-{agent_type.upper()}] Response is dict; wrapping as one memory item")
                    distilled_memories = [distilled_memories]
                elif not isinstance(distilled_memories, list):
                    logger.warning(f"[DISTILL-{agent_type.upper()}] ✗ Response is not a list: {type(distilled_memories)}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1)
                        continue
                    else:
                        return []

                # 验证并补全记忆项
                valid_memories = []
                for idx, mem in enumerate(distilled_memories[:max_items]):
                    if not isinstance(mem, dict):
                        logger.warning(f"[DISTILL-{agent_type.upper()}] Memory {idx} is not a dict: {type(mem)}")
                        continue

                    if 'content' not in mem:
                        logger.warning(f"[DISTILL-{agent_type.upper()}] Memory {idx} missing 'content' field")
                        continue
                    
                    if 'title' not in mem:
                        mem['title'] = f"{'Strategy' if is_success else 'Lesson'} {idx+1}"
                        logger.debug(f"[DISTILL-{agent_type.upper()}] Auto-generated title for memory {idx}")
                    if 'description' not in mem:
                        mem['description'] = mem['content'][:100] + ("..." if len(mem['content']) > 100 else "")
                        logger.debug(f"[DISTILL-{agent_type.upper()}] Auto-generated description for memory {idx}")

                    content_len = len(mem.get('content', ''))
                    if content_len < MIN_CONTENT_LENGTH:
                        logger.warning(f"[DISTILL-{agent_type.upper()}] Memory {idx} content short ({content_len} chars), may lack condition/action/outcome detail")
                    elif content_len > 1000:
                        logger.warning(f"[DISTILL-{agent_type.upper()}] Memory {idx} content too long ({content_len} chars), keeping full content")
                    
                    valid_memories.append(mem)
                    logger.info(f"[DISTILL-{agent_type.upper()}] ✓ Memory {idx+1}/{len(distilled_memories)}: '{mem['title'][:50]}...' ({content_len} chars)")
                    logger.debug(f"  Description: {mem['description'][:80]}...")
                
                if valid_memories:
                    logger.info(f"[DISTILL-{agent_type.upper()}] ✓ Successfully distilled {len(valid_memories)} high-quality memory items")
                    return valid_memories

                logger.warning(f"[DISTILL-{agent_type.upper()}] No valid memories found in response (attempt {attempt + 1})")
                
                if attempt < max_retries - 1:
                    logger.info(f"[DISTILL-{agent_type.upper()}] Retrying with improved guidance...")
                    await asyncio.sleep(1)
                    continue
                    
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning(f"[DISTILL-{agent_type.upper()}] Parse failed (attempt {attempt + 1}), trying fallback (recovered=false pending): {e}")
                logger.warning(f"[DISTILL-{agent_type.upper()}] Failed response: {response_text[:500]}...")
                fallback = _fallback_distill_from_text(response_text, is_success)
                if fallback:
                    logger.warning(f"[DISTILL-{agent_type.upper()}] Parse recovered via fallback (recovered=true, parser=fallback_text, items={len(fallback)})")
                    return fallback
                
                if attempt < max_retries - 1:
                    logger.info(f"[DISTILL-{agent_type.upper()}] Retrying in 1 second...")
                    await asyncio.sleep(1)
                    continue

        except Exception as e:
            logger.error(f"Error in distill_agent_decision (attempt {attempt + 1}): {e}", exc_info=True)
            if attempt < max_retries - 1:
                await asyncio.sleep(1)
            else:
                logger.error("All retry attempts failed for distill_agent_decision")
    
    logger.warning(f"[DISTILL-{agent_type.upper()}] All retries failed, returning empty")
    return []


def judge_trajectory(
    trajectory: str,
    query: str,
    llm: LLM,
    use_threshold: bool = True,
    max_retries: int = 3,
) -> bool:
    """
    判断trajectory是否成功
    
    策略1（优先）：如果use_threshold=True，尝试从trajectory中提取Reward值（对应reward_continuous）
              （这里的Reward对应CSV中的reward_continuous，即pValue之和，代表社会福利）
              若解析成功且 Reward > DATASET_REWARD_MEAN，则判定为成功
    
    策略2（兜底）：如果解析失败或use_threshold=False，则调用LLM进行判断
    
    Args:
        trajectory: 决策轨迹文本（格式示例：包含"Reward: 5.23"等信息）
        query: 查询/任务描述
        llm: 大语言模型实例
        use_threshold: 是否使用阈值判断（基于reward_continuous）
        max_retries: LLM调用最大重试次数
        
    Returns:
        bool: True表示成功，False表示失败
        
    注意：
        - trajectory中的"Reward"字段对应CSV数据中的reward_continuous
        - reward_continuous = 所有成功曝光广告的pValue之和（社会福利）
        - DATASET_REWARD_MEAN是从训练数据计算的平均值
    """
    if use_threshold:
        try:
            # 尝试从trajectory中提取Reward值（对应reward_continuous）
            # 支持格式：Reward: 5.23 或 Reward = 5.23
            m = re.search(r"Reward\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", trajectory)
            if m:
                val = float(m.group(1))
                is_success = val > SUCCESS_THRESHOLD_REWARD
                logger.debug(f"Threshold-based judgment: Reward={val:.2f}, Threshold={SUCCESS_THRESHOLD_REWARD:.2f}, Success={is_success}")
                return is_success
        except Exception:
            logger.debug('Failed to parse numeric Reward from trajectory; falling back to LLM')

    # 兜底：使用LLM判断
    prompt = f"""
    Given the following query and trajectory, determine if the trajectory successfully addresses the query.
    Respond with exactly one word: "Success" or "Failure".

    Query: {query}

    Trajectory:
    {trajectory}
    """

    for attempt in range(max_retries):
        try:
            logger.info(f'[LLM-JUDGE] Attempt {attempt + 1}/{max_retries}')
            logger.debug(f'[LLM-JUDGE] Prompt: {prompt[:300]}...')
            
            try:
                response = llm.invoke(prompt, max_tokens=50)
                logger.debug(f"[LLM-JUDGE] Used max_tokens=50")
            except TypeError:
                response = llm.invoke(prompt)
                logger.debug(f"[LLM-JUDGE] max_tokens not supported")

            response_text = response.content if hasattr(response, 'content') else str(response)
            is_success = 'success' in response_text.lower()
            logger.info(f"[LLM-JUDGE] Response: '{response_text.strip()}' -> {is_success}")
            return is_success

        except Exception as e:
            logger.warning(f'judge_trajectory attempt {attempt + 1} failed: {e}')
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                logger.error('All judge_trajectory retries failed')
                return False
