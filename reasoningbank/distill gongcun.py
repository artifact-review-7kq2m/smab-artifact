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
MAX_CONTENT_LENGTH = 120 

# 数据集reward_continuous（社会福利，即所有成功曝光广告的pValue之和）统计
# 从全量688万行数据计算得出，用于判断trajectory是否成功
# 数据粒度：per advertiser per timestep（每行 = 1个广告主在1个timestep的数据）
# 均值：5.367120 中位数：0.023318（全量数据统计）
# 推荐使用中位数（更稳健，不受极端值影响，54.45%正值占比）
DATASET_REWARD_MEAN = 5.367120  # 保留用于向后兼容
DATASET_REWARD_MEDIAN = 0.023318  # 推荐使用此值（全量数据统计）

# 平台收入中位数：通过budget × (bgtleft_current - bgtleft_next)估算
# 从100万样本计算，中位数1.461916（64.10%正值占比）
# 注：与social_welfare比率为62x，说明广告主花费远超获得价值（竞争激烈或流量质量低）
DATASET_PLATFORM_REVENUE_MEDIAN = 1.461916  # 平台收入中位数（bgtleft估算，per-step）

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


def extract_trajectory_metrics(trajectory: str) -> Dict[str, Any]:
    """
    从trajectory文本中提取关键指标，用于prompt增强
    
    Args:
        trajectory: 决策轨迹文本
        
    Returns:
        Dict: 包含提取的指标（如果找不到则为None）
    """
    metrics = {
        'reward': None,
        'action': None,
        'timeleft': None,
        'bgtleft': None,
        'timestep': None,
        'done': None
    }
    
    try:
        # 提取Reward
        m = re.search(r"Reward\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", trajectory)
        if m:
            metrics['reward'] = float(m.group(1))
        
        # 提取Action
        m = re.search(r"Action\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", trajectory)
        if m:
            metrics['action'] = float(m.group(1))
        
        # 提取State中的timeleft和bgtleft（假设格式为State: (timeleft, bgtleft, ...)）
        m = re.search(r"State\s*[:=]\s*\(\s*([-+]?[0-9]*\.?[0-9]+)\s*,\s*([-+]?[0-9]*\.?[0-9]+)", trajectory)
        if m:
            metrics['timeleft'] = float(m.group(1))
            metrics['bgtleft'] = float(m.group(2))
        
        # 提取Timestep
        m = re.search(r"[Tt]imestep\s*[:=]\s*(\d+)", trajectory)
        if m:
            metrics['timestep'] = int(m.group(1))
        
        # 提取Done
        m = re.search(r"Done\s*[:=]\s*([01])", trajectory)
        if m:
            metrics['done'] = int(m.group(1))
            
    except Exception as e:
        logger.debug(f"Failed to extract some metrics from trajectory: {e}")
    
    return metrics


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


async def distill_trajectory(
    trajectory: str, 
    query: str, 
    llm: LLM, 
    is_success: bool,
    max_retries: int = 3
) -> List[Dict]:
    """
    提炼trajectory为结构化记忆项（异步版本）
    
    Args:
        trajectory: 决策轨迹文本（包含Agent决策过程、Reward等信息）
        query: 查询/任务描述
        llm: 大语言模型实例
        is_success: trajectory是否成功（由judge_trajectory判断）
        max_retries: 最大重试次数
        
    Returns:
        List[Dict]: 结构化记忆项列表，每项包含title, description, content
        
    说明：
        1. Prompt中明确说明Reward字段对应社会福利（reward_continuous），
           即所有成功曝光广告的预估转化价值（pValue）之和
        2. 根据is_success区分成功策略和失败教训
        3. 要求LLM提炼核心推理步骤和策略
        4. 参考RTBAgent的多维度分析方法，提供具体的分析框架
        5. 使用异步调用，支持真正的并发执行
    """
    import asyncio
    
    # 提取trajectory中的关键指标，用于增强prompt
    metrics = extract_trajectory_metrics(trajectory)
    
    # 构建指标摘要（如果有可用数据）
    metrics_summary = ""
    if metrics['reward'] is not None:
        metrics_summary += f"\n- Trajectory Reward: {metrics['reward']:.6f} ({'above' if metrics['reward'] > SUCCESS_THRESHOLD_REWARD else 'below'} dataset median {SUCCESS_THRESHOLD_REWARD:.6f})"
    if metrics['action'] is not None:
        metrics_summary += f"\n- Average Action: {metrics['action']:.4f}"
    if metrics['timeleft'] is not None and metrics['bgtleft'] is not None:
        metrics_summary += f"\n- State at decision point: timeleft={metrics['timeleft']:.2f}, bgtleft={metrics['bgtleft']:.2f}"
        if abs(metrics['timeleft'] - metrics['bgtleft']) > 0.3:
            metrics_summary += " (⚠️ significant budget-time mismatch)"
    if metrics['timestep'] is not None:
        metrics_summary += f"\n- Timestep: {metrics['timestep']}/48"
    if metrics['done'] is not None and metrics['done'] == 1:
        metrics_summary += "\n- Episode terminated early (budget exhaustion or end of period)"
    
    if metrics_summary:
        metrics_summary = f"\n# EXTRACTED METRICS{metrics_summary}\n"
    
    # 🚀 检测是否为批量轨迹（包含多个timestep）
    is_batch = 'Batch Evolution' in trajectory or 'MULTI-STEP' in trajectory
    batch_info = ""
    if is_batch:
        # 提取批量信息
        num_steps_match = re.search(r'Processing (\d+) consecutive timesteps', trajectory)
        if num_steps_match:
            num_steps = num_steps_match.group(1)
            batch_info = f"\n⚠️  **BATCH MODE**: This trajectory contains {num_steps} consecutive timesteps. Focus on identifying patterns and trends across multiple steps, not just individual decisions.\n"

    if is_success:
        prompt = f"""
# YOUR ROLE
You are a professional bidding strategy analyst responsible for distilling successful bidding experiences into structured, actionable memory items.
{batch_info}
# CONTEXT
The following trajectory achieved successful performance (Reward > Dataset Average {DATASET_REWARD_MEAN:.2f}), demonstrating effective bidding strategies.
{metrics_summary}
# TRAJECTORY DATA
Query: {query}

Trajectory:
{trajectory}

# DATA INTERPRETATION GUIDE
- **Reward (reward_continuous)**: Sum of pValues from all successfully exposed ads (社会福利). Higher values indicate better overall campaign performance.
- **Action**: Bidding adjustment factor (bid = action × pValue). Reflects the aggressiveness of the bidding strategy.
- **State Features**: Include time remaining (timeleft), budget remaining (bgtleft), historical averages of bid, cost, CTR, conversion metrics, and traffic volume.
- **Done**: Episode termination indicator (1 = end of delivery period, 0 = ongoing).

# YOUR TASK
{"**BATCH MODE TASK**: Distill this multi-step trajectory into 4-6 structured memory items. Focus on:" if is_batch else "Distill this successful trajectory into 3-5 structured memory items. For EACH memory item, analyze from the following dimensions:"}

"""
    
    # 根据是否为批量模式动态构建任务说明
    if is_batch:
        task_lines = [
            "1. **Cross-Step Patterns**: Identify recurring successful strategies across multiple timesteps",
            "2. **Trend Analysis**: How did strategy effectiveness evolve across steps (early vs. late)",
            "3. **Adaptation Logic**: What adjustments were made and why (e.g., reward feedback, market changes)",
            "4. **Overall Effectiveness**: Combined performance metrics and key success factors",
            "5. **Replicable Multi-Step Strategies**: Conditions for applying similar sequential adjustments",
            "",
            "For single-step analysis within the batch, also include:",
            "1. **Decision Context Analysis**:",
            "   - What were the key environmental conditions (budget status, time progression, traffic patterns)?",
            "   - What specific state features triggered this decision?",
            "   - How did historical performance metrics influence the strategy?"
        ]
    else:
        task_lines = [
            "1. **Decision Context Analysis**:",
            "   - What were the key environmental conditions (budget status, time progression, traffic patterns)?",
            "   - What specific state features triggered this decision?",
            "   - How did historical performance metrics influence the strategy?"
        ]
    
    task_section = "\n".join(task_lines)
    
    # 构建示例格式
    num_items = "4-6" if is_batch else "3-5"
    title_words = "8-15 words for batch patterns" if is_batch else "5-10 words"
    desc_words = "20-35 words for multi-step insights" if is_batch else "15-25 words"
    content_words = "200 words for batch analysis" if is_batch else "150 words"

    if is_success:
        prompt = f"""
# YOUR ROLE
You are a professional bidding strategy analyst responsible for distilling successful bidding experiences into structured, actionable memory items.
{batch_info}
# CONTEXT
The following trajectory achieved successful performance (Reward > Dataset Average {DATASET_REWARD_MEAN:.2f}), demonstrating effective bidding strategies.
{metrics_summary}
# TRAJECTORY DATA
Query: {query}

Trajectory:
{trajectory}

# DATA INTERPRETATION GUIDE
- **Reward (reward_continuous)**: Sum of pValues from all successfully exposed ads (社会福利). Higher values indicate better overall campaign performance.
- **Action**: Bidding adjustment factor (bid = action × pValue). Reflects the aggressiveness of the bidding strategy.
- **State Features**: Include time remaining (timeleft), budget remaining (bgtleft), historical averages of bid, cost, CTR, conversion metrics, and traffic volume.
- **Done**: Episode termination indicator (1 = end of delivery period, 0 = ongoing).

# YOUR TASK
{("**BATCH MODE TASK**: Distill this multi-step trajectory into 4-6 structured memory items. Focus on:" if is_batch else "Distill this successful trajectory into 3-5 structured memory items. For EACH memory item, analyze from the following dimensions:")}

{task_section}

2. **Strategy Effectiveness**:
   - What bidding adjustment pattern was applied (aggressive/conservative/balanced)?
   - How did the action align with remaining budget and time constraints?
   - What was the relationship between bid levels and market prices (leastWinningCost)?

3. **Performance Outcomes**:
   - What specific metrics improved (Reward, conversion rate, cost efficiency)?
   - How did the strategy balance exposure volume vs. budget consumption?
   - What trade-offs were successfully managed?

4. **Replicable Insights**:
   - Under what conditions should this strategy be reapplied?
   - What are the key success factors that can be generalized?
   - What adjustment ranges or thresholds proved effective?

# OUTPUT FORMAT
You must output a JSON array with {num_items} memory items. Each item must contain:
- **title**: Concise strategy name ({title_words})
- **description**: One-sentence summary of the key success factor ({desc_words})
- **content**: Detailed analysis covering all dimensions above. Maximum {content_words}. Focus on specific metrics, conditions, and actionable logic.

Example format:
```json
[
    {{{{
        "title": "Early Budget Conservation with High-Value Targeting",
        "description": "Reduced bid adjustments in early periods while maintaining high pValue targeting achieved 25% better ROI",
        "content": "Context: Early timesteps (0-15) with 80%+ budget remaining and low historical traffic. Strategy: Applied conservative action values (0.8-0.9x pValue) while filtering for high pValue opportunities (>avg). Outcomes: Maintained 60%+ win rate on high-value impressions, conserved budget for peak traffic hours, achieved reward 1.3x above average. Replicability: Apply when timeleft > 0.7, bgtleft > 0.7, and avg_pValue_last_3 shows increasing trend. Key threshold: action < 0.95 for first 30% of delivery period."
    }}}}
]
```

Query: {query}
        """
    else:
        prompt = f"""
# YOUR ROLE
You are a professional bidding strategy analyst responsible for analyzing failed bidding attempts and extracting actionable lessons.

# CONTEXT
The following trajectory underperformed (Reward <= Dataset Median {SUCCESS_THRESHOLD_REWARD:.2f}), indicating suboptimal bidding strategies.
{metrics_summary}
# TRAJECTORY DATA
Query: {query}

Trajectory:
{trajectory}

# DATA INTERPRETATION GUIDE
- **Reward (reward_continuous)**: Sum of pValues from all successfully exposed ads (社会福利). Low values indicate missed opportunities or inefficient bidding.
- **Action**: Bidding adjustment factor (bid = action × pValue). May indicate over-bidding, under-bidding, or poor timing.
- **State Features**: Include time remaining (timeleft), budget remaining (bgtleft), historical averages of bid, cost, CTR, conversion metrics, and traffic volume.
- **Done**: Episode termination indicator. Early termination (done=1 before final timestep) may indicate budget exhaustion.

# YOUR TASK
Analyze this failed trajectory and extract 2-4 critical lessons. For EACH lesson, examine:

1. **Failure Root Cause**:
   - What specific decision or condition led to underperformance?
   - Was it due to overbidding (budget exhaustion), underbidding (missed opportunities), or poor timing?
   - Which state features were misinterpreted or ignored?

2. **Strategic Missteps**:
   - Did the action values deviate from optimal ranges given the context?
   - Were there mismatches between bid levels and market competition (leastWinningCost)?
   - Was budget pacing aligned with time progression (bgtleft vs timeleft)?

3. **Performance Impact**:
   - What specific metrics suffered (low reward, poor conversion, wasted budget)?
   - How much value was lost compared to baseline expectations?
   - Were there cascading effects (e.g., early budget depletion preventing later high-value bids)?

4. **Corrective Measures**:
   - What should have been done differently given the same state?
   - What thresholds or conditions should trigger alternative strategies?
   - How can similar failures be prevented in future scenarios?

# OUTPUT FORMAT
You must output a JSON array with 2-4 lessons learned. Each item must contain:
- **title**: Concise pitfall name (5-10 words)
- **description**: One-sentence summary of the error (15-25 words)
- **content**: Detailed failure analysis covering all 4 dimensions above. Maximum 150 words. Include specific metrics, wrong decisions, and concrete corrections.

Example format:
```json
[
    {{
        "title": "Aggressive Early Bidding Causes Budget Exhaustion",
        "description": "Applied action values >1.2 in first 20 timesteps, depleting 90% budget and missing high-value late traffic",
        "content": "Root Cause: Misinterpreted high early traffic volume as indication to bid aggressively (action 1.2-1.5) without considering time horizon. Impact: Spent 90% budget by timestep 20 (timeleft=0.58), forced to skip final 15 timesteps with 3x average pValue. Result: Total reward only 40% of dataset average. Correction: When timeleft > 0.5, limit action < 1.1 regardless of current traffic. Implement budget pacing rule: ensure bgtleft >= 0.8 × timeleft for first half of delivery. Watch for: avg_leastWinningCost_last_3 increasing trend should trigger action reduction, not increase."
    }}
]
```

Query: {query}
        """

    for attempt in range(max_retries):
        try:
            logger.info(f"[LLM-DISTILL] Attempt {attempt + 1}/{max_retries} (is_success={is_success})")
            
            # === 记录发送的prompt ===
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            logger.info(f"[LLM-DISTILL-PROMPT] ===== PROMPT START ({timestamp}) =====")
            logger.info(f"[LLM-DISTILL-PROMPT] Prompt Length: {len(prompt)} chars")
            logger.info(f"[LLM-DISTILL-PROMPT]\n{prompt}")
            logger.info(f"[LLM-DISTILL-PROMPT] ===== PROMPT END =====")
            
            # 调用LLM，不限制token数量（可能生成多个记忆项）
            # 每个轨迹可能提炼3-5个甚至更多记忆项，需要足够的输出空间
            logger.debug(f"[LLM-DISTILL] >>> Sending prompt to LLM (async) <<<")
            
            # 真正的异步调用LLM（使用aask而不是invoke，实现真正的并发）
            if hasattr(llm, 'aask'):
                # SparkLLM等支持真正异步的LLM
                response_text = await llm.aask(prompt, max_tokens=8192)
                logger.debug(f"[LLM-DISTILL] Called llm.aask() with max_tokens=8192 (true concurrency)")
            else:
                # 兜底：对于不支持aask的LLM，使用run_in_executor
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, llm.invoke, prompt)
                response_text = response.content if hasattr(response, 'content') else str(response)
                logger.debug(f"[LLM-DISTILL] Called llm.invoke() via executor (fallback)")
            
            # === 记录大模型的回复 ===
            timestamp_response = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            logger.info(f"[LLM-DISTILL-RESPONSE] ===== RESPONSE START ({timestamp_response}) =====")
            logger.info(f"[LLM-DISTILL-RESPONSE] Response Length: {len(response_text)} chars")
            logger.info(f"[LLM-DISTILL-RESPONSE]\n{response_text}")
            logger.info(f"[LLM-DISTILL-RESPONSE] ===== RESPONSE END =====")
            
            logger.info(f"[LLM-DISTILL] Response length: {len(response_text)} chars")
            logger.debug(f"[LLM-DISTILL] Response preview: {response_text[:300]}...")

            try:
                # 清理可能的markdown代码块（使用agents.py的健壮方法）
                json_str = response_text
                
                # 第一步：尝试提取```json和```之间的内容（非贪婪匹配）
                json_match = re.search(r'```json\s*(.*?)```', response_text, re.DOTALL)
                if json_match:
                    logger.debug(f"[LLM-DISTILL] Found JSON in markdown code block")
                    content = json_match.group(1).strip()
                    # 第二步：从提取的内容中找到完整的JSON数组（从第一个[到最后一个]）
                    json_array_match = re.search(r'(\[.*\])', content, re.DOTALL)
                    if json_array_match:
                        json_str = json_array_match.group(1)
                    else:
                        json_str = content
                else:
                    # 如果没有结束标记，尝试从```json后提取到字符串末尾
                    json_match = re.search(r'```json\s*(\[.*\])', response_text, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(1)
                    else:
                        # 移除markdown标记后再尝试
                        json_str = response_text.replace('```json', '').replace('```', '').strip()
                
                logger.debug(f"[LLM-DISTILL] Cleaned JSON length: {len(json_str)} chars")
                success, parsed = safe_parse_json(json_str, max_retries=5)
                if not success:
                    raise json.JSONDecodeError("safe_parse_json failed", json_str, 0)

                distilled_memories = parsed
                logger.info(f"[LLM-DISTILL] ✓ Parsed JSON successfully")
                
                if not isinstance(distilled_memories, list):
                    logger.warning(f"[LLM-DISTILL] ✗ Response is not a list: {type(distilled_memories)}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1)
                        continue
                    else:
                        return []
                
                # 验证结构和内容质量
                valid_memories = []
                for idx, mem in enumerate(distilled_memories):
                    if not isinstance(mem, dict):
                        logger.warning(f"[LLM-DISTILL] Memory {idx} is not a dict: {type(mem)}")
                        continue
                    
                    # 检查必需字段
                    if 'content' not in mem:
                        logger.warning(f"[LLM-DISTILL] Memory {idx} missing 'content' field")
                        continue
                    
                    # 补全缺失字段（为了兼容性）
                    if 'title' not in mem:
                        mem['title'] = f"{'Strategy' if is_success else 'Pitfall'} {idx+1}"
                        logger.debug(f"[LLM-DISTILL] Auto-generated title for memory {idx}")
                    if 'description' not in mem:
                        mem['description'] = mem['content'][:100] + "..." if len(mem['content']) > 100 else mem['content']
                        logger.debug(f"[LLM-DISTILL] Auto-generated description for memory {idx}")
                    
                    # 内容质量检查
                    content_len = len(mem.get('content', ''))
                    if content_len < 50:
                        logger.warning(f"[LLM-DISTILL] Memory {idx} content too short ({content_len} chars), may lack analytical depth")
                        # 仍然接受，但记录警告
                    elif content_len > 1000:
                        logger.warning(f"[LLM-DISTILL] Memory {idx} content too long ({content_len} chars), keeping full content")
                    
                    valid_memories.append(mem)
                    logger.info(f"[LLM-DISTILL] ✓ Memory {idx+1}/{len(distilled_memories)}: '{mem['title'][:50]}...' ({content_len} chars)")
                    logger.debug(f"  Description: {mem['description'][:80]}...")
                
                if valid_memories:
                    logger.info(f"[LLM-DISTILL] ✓ Successfully distilled {len(valid_memories)} high-quality memory items")
                    return valid_memories
                else:
                    logger.warning(f"[LLM-DISTILL] No valid memories found in response (attempt {attempt + 1})")
                    if attempt < max_retries - 1:
                        logger.info(f"[LLM-DISTILL] Retrying with improved guidance...")
                        await asyncio.sleep(1)
                        continue
                    
            except json.JSONDecodeError as e:
                logger.warning(
                    f"[LLM-DISTILL] Parse failed (attempt {attempt + 1}), trying fallback (recovered=false pending): {e}"
                )
                logger.warning(f"[LLM-DISTILL] Failed response: {response_text[:500]}...")

                fallback_memories = _fallback_distill_from_text(response_text, is_success=is_success)
                if fallback_memories:
                    logger.warning(
                        f"[LLM-DISTILL] Parse recovered via fallback (recovered=true, parser=fallback_text, items={len(fallback_memories)})"
                    )
                    return fallback_memories

                if attempt < max_retries - 1:
                    logger.info(f"[LLM-DISTILL] Retrying in 1 second...")
                    await asyncio.sleep(1)
                    continue

        except Exception as e:
            logger.error(f"Error in distill_trajectory (attempt {attempt + 1}): {e}", exc_info=True)
            if attempt < max_retries - 1:
                await asyncio.sleep(1)
            else:
                logger.error("All retry attempts failed for distill_trajectory")
    
    # 所有重试都失败
    logger.warning("Returning empty list after all retries failed")
    return []
