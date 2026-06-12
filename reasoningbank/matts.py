from typing import Any, List, Dict
import asyncio
from .bank import ReasoningBank
from .agent import format_memories_for_prompt, create_agent_executor

# A placeholder for a generic agent execution function.
# In a real implementation, this would be a proper agent class or function.
AgentExecutor = Any

def parallel_scaling(query: str, k: int, reasoning_bank: ReasoningBank, agent_executor: AgentExecutor) -> str:
    """
    Implements parallel scaling MaTTS.
    Generates k trajectories in parallel, learns from them, and synthesizes a final answer.
    
    优化：使用异步并发处理 distillation，大幅提升性能
    """
    # 1. Retrieve initial memories to guide the parallel generation.
    initial_memories = reasoning_bank.retrieve_memories(query, k=1)
    formatted_memories = format_memories_for_prompt(initial_memories)

    # 2. Generate k trajectories in parallel.
    # In a real implementation, this could be done with asyncio or threading.
    trajectories = []
    for _ in range(k):
        result = agent_executor.invoke({"memories": formatted_memories, "query": query})
        trajectory = result[agent_executor.output_key]
        trajectories.append(trajectory)

    # 3. Add the new experiences to the ReasoningBank to learn from them.
    # 优化：使用并发批量处理，而不是串行一个个添加
    asyncio.run(_batch_add_experiences(reasoning_bank, trajectories, query))

    # 4. Synthesize a final answer from the generated trajectories.
    trajectories_str = "\n---\n".join(trajectories)
    synthesis_prompt = f"""
    Given the following query and {k} proposed trajectories, select the best one or synthesize a final answer.

    Query: {query}

    Trajectories:
    {trajectories_str}
    """
    final_answer = reasoning_bank.llm.invoke(synthesis_prompt)
    return final_answer

def sequential_scaling(query: str, k: int, reasoning_bank: ReasoningBank, agent_executor: AgentExecutor) -> str:
    """
    Implements sequential scaling MaTTS.
    Iteratively refines a single trajectory k times.
    """
    trajectory = ""
    for _ in range(k):
        # 1. Retrieve memories to guide the current refinement step.
        memories = reasoning_bank.retrieve_memories(query, k=1)
        formatted_memories = format_memories_for_prompt(memories)

        # 2. Run the agent for one step of refinement.
        # The agent is prompted to refine the existing trajectory.
        refinement_prompt = f"""
        Based on the following memories, refine the current trajectory to better answer the query.

        Memories:
        {formatted_memories}

        Query: {query}

        Current Trajectory:
        {trajectory}

        Refined Trajectory:
        """
        # We create a new agent executor for the refinement prompt.
        # A more sophisticated implementation might use a single agent
        # that can handle both initial generation and refinement.
        refinement_agent = create_agent_executor(reasoning_bank.llm)
        result = refinement_agent.invoke({"memories": formatted_memories, "query": refinement_prompt})
        trajectory = result[refinement_agent.output_key]


    # 3. Add the final trajectory to the ReasoningBank.
    reasoning_bank.add_experience(trajectory, query)

    return trajectory


# ============================================================================
# 并发优化辅助函数
# ============================================================================

async def _batch_add_experiences(
    reasoning_bank: ReasoningBank,
    trajectories: List[str],
    query: str
):
    """
    批量并发添加多个 trajectory 的经验
    
    这是 parallel_scaling 的核心优化：
    - 原来：串行处理 k 个 trajectory，每个需要 judge + distill (约2秒)
    - 现在：并发处理所有 trajectory，总时间约2秒
    - 性能提升：k 倍
    
    Args:
        reasoning_bank: ReasoningBank 实例
        trajectories: trajectory 列表
        query: 查询文本
    """
    import logging
    from .distill import DATASET_REWARD_MEAN, MAX_CONTENT_LENGTH
    
    logger = logging.getLogger(__name__)
    logger.info(f"[MATTS-OPT] Batch processing {len(trajectories)} trajectories concurrently")
    
    # 阶段1：并发判断所有 trajectories
    judge_tasks = []
    for traj in trajectories:
        # 判断是否成功（支持异步）
        task = _async_judge_trajectory(traj, query, reasoning_bank.llm)
        judge_tasks.append(task)
    
    judge_results = await asyncio.gather(*judge_tasks)
    logger.info(f"[MATTS-OPT] Judged {len(trajectories)} trajectories (success: {sum(judge_results)})")
    
    # 阶段2：并发提炼所有 trajectories
    distill_tasks = []
    for traj, is_success in zip(trajectories, judge_results):
        task = _async_distill_trajectory(traj, query, reasoning_bank.llm, is_success)
        distill_tasks.append(task)
    
    distill_results = await asyncio.gather(*distill_tasks)
    
    # 阶段3：添加所有记忆到 memory backend
    total_added = 0
    for distilled_items in distill_results:
        if not distilled_items:
            continue
            
        # 生成 embeddings
        contents = [item['content'] for item in distilled_items]
        embeddings = reasoning_bank.embedding_model.encode(contents)
        
        # 准备存储项
        items_to_add = []
        for i, item in enumerate(distilled_items):
            items_to_add.append({
                "embedding": embeddings[i],
                "metadata": {
                    "title": item['title'],
                    "description": item['description'],
                    "content": item['content']
                },
                "document": item['content']
            })
        
        reasoning_bank.memory_backend.add(items_to_add)
        total_added += len(items_to_add)
    
    logger.info(f"[MATTS-OPT] Added {total_added} memories to bank")


async def _async_judge_trajectory(trajectory: str, query: str, llm: Any) -> bool:
    """
    异步判断 trajectory（复用同步函数的逻辑，但LLM调用改为异步）
    """
    from .distill import DATASET_REWARD_MEAN
    import re
    import logging
    
    logger = logging.getLogger(__name__)
    
    # 优先使用阈值判断（快速路径，不需要LLM）
    try:
        m = re.search(r"Reward\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)", trajectory)
        if m:
            val = float(m.group(1))
            return val > DATASET_REWARD_MEAN
    except Exception:
        pass
    
    # 兜底：使用 LLM 异步判断
    prompt = f"""
    Given the following query and trajectory, determine if the trajectory successfully addresses the query.
    Respond with exactly one word: "Success" or "Failure".

    Query: {query}
    Trajectory:
    {trajectory}
    """
    
    logger.info(f"[LLM-MATTS-JUDGE] Async judging trajectory")
    logger.debug(f"[LLM-MATTS-JUDGE] Prompt: {prompt[:300]}...")
    
    try:
        # 使用异步方法（已支持 max_tokens）
        response = await llm.ainvoke(prompt, max_tokens=50)
        response_text = response.content if hasattr(response, 'content') else str(response)
        is_success = 'success' in response_text.lower()
        logger.info(f"[LLM-MATTS-JUDGE] Response: '{response_text.strip()}' -> {is_success}")
        return is_success
    except Exception as e:
        logger.error(f"[LLM-MATTS-JUDGE] ✗ Async judge failed: {e}")
        return False


async def _async_distill_trajectory(
    trajectory: str,
    query: str,
    llm: Any,
    is_success: bool
) -> List[Dict]:
    """
    异步提炼 trajectory（复用同步函数的逻辑，但LLM调用改为异步）
    """
    from .distill import MAX_CONTENT_LENGTH, DATASET_REWARD_MEAN
    import json
    import re
    import logging
    
    logger = logging.getLogger(__name__)
    logger.info(f"[LLM-MATTS-DISTILL] Async distilling trajectory (is_success={is_success})")
    
    base_instruction = f"""
    You are a memory distillation engine for a multi-agent bidding system.
    
    Rules:
    1. Output strictly valid JSON list format (no markdown, no code blocks).
    2. Each item must have 'title', 'description', and 'content' fields.
    3. 'content' field MUST be concise (< {MAX_CONTENT_LENGTH} characters).
    4. In the trajectory, 'Reward' corresponds to social welfare (reward_continuous),
       which is the sum of pValues (estimated conversion values) from all successfully 
       exposed ads. Higher Reward means better overall system performance.
    5. Extract key reasoning steps and strategies that led to the outcome.
    """
    
    if is_success:
        prompt = f"""
        {base_instruction}
        
        The trajectory was SUCCESSFUL (Reward > dataset average {DATASET_REWARD_MEAN:.2f}).
        Extract key winning strategies and core reasoning steps.
        
        Output format example:
        [
            {{
                "title": "Strategy Name",
                "description": "Brief summary of what worked",
                "content": "Core logic and reasoning in English < {MAX_CONTENT_LENGTH} chars"
            }}
        ]

        Query: {query}
        
        Trajectory:
        {trajectory}
        """
    else:
        prompt = f"""
        {base_instruction}
        
        The trajectory FAILED (Reward <= dataset average {DATASET_REWARD_MEAN:.2f}).
        Analyze the failure and extract lessons on what to avoid.
        
        Output format example:
        [
            {{
                "title": "Pitfall Name",
                "description": "Brief error summary",
                "content": "What went wrong and how to correct it in English < {MAX_CONTENT_LENGTH} chars"
            }}
        ]

        Query: {query}
        
        Trajectory:
        {trajectory}
        """
    
    logger.debug(f"[LLM-MATTS-DISTILL] Prompt: {prompt[:400]}...")
    
    try:
        # 使用异步方法，不限制 max_tokens（可能生成多个记忆项）
        logger.debug(f"[LLM-MATTS-DISTILL] Calling ainvoke without max_tokens limit (multiple memories expected)")
        response = await llm.ainvoke(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        logger.info(f"[LLM-MATTS-DISTILL] Response length: {len(response_text)} chars")
        logger.debug(f"[LLM-MATTS-DISTILL] Response preview: {response_text[:300]}...")
        
        # 清理 markdown
        m = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
        if m:
            logger.debug(f"[LLM-MATTS-DISTILL] Found JSON in markdown code block")
            response_text = m.group(1)
        
        distilled = json.loads(response_text)
        logger.info(f"[LLM-MATTS-DISTILL] ✓ Parsed JSON successfully")
        
        if not isinstance(distilled, list):
            logger.warning(f"[LLM-MATTS-DISTILL] ✗ Response is not a list: {type(distilled)}")
            return []
        
        # 简化处理：只验证基本结构，不检查长度（与 distill.py 保持一致）
        valid = []
        for i, mem in enumerate(distilled):
            if not isinstance(mem, dict):
                logger.warning(f"[LLM-MATTS-DISTILL] Item {i} is not a dict: {type(mem)}")
                continue
            
            # 补全缺失字段
            title = mem.get('title', 'Strategy' if is_success else 'Pitfall')
            desc = mem.get('description', 'Extracted memory')
            content = mem.get('content', '')
            
            valid.append({
                'title': title,
                'description': desc,
                'content': content
            })
            logger.debug(f"[LLM-MATTS-DISTILL] Memory {i+1}: title='{title[:30]}', content_len={len(content)}")
        
        logger.info(f"[LLM-MATTS-DISTILL] ✓ Successfully distilled {len(valid)} memory items")
        
        return valid
        
    except Exception as e:
        logger.error(f"[LLM-MATTS-DISTILL] ✗ Async distill failed: {e}")
        logger.error(f"[LLM-MATTS-DISTILL] Exception details: {str(e)[:200]}")
        return []
