from typing import List, Dict, Any
import json
import logging
import time
import os
import re
from datetime import datetime

# A placeholder for a generic LLM interface. In a real implementation,
# this would be a more specific type (for example, a LangChain model).
LLM = Any

# 配置日志
logger = logging.getLogger(__name__)

# 监控文件路径
MONITOR_FILE = os.path.join(os.path.dirname(__file__), 'memory_monitor.json')

# --- 配置常量 ---
# 业务逻辑限制：用于 Python 校验
MAX_CONTENT_LENGTH = 120 

# API 调用限制：给足 JSON 格式和 120 字内容的余量
# 120汉字 ≈ 200 tokens，加上 JSON 结构和 Title/Description，300左右，400是安全且紧凑的上限
MAX_TOKENS = 400 

# 数据集平均reward_continuous（社会福利，即所有成功曝光广告的pValue之和）
# 从CSV数据计算得出，用于判断trajectory是否成功，均值：5.368226 中位数：0.023679
DATASET_REWARD_MEAN = 5.368226


def _save_monitor_record(record: Dict):
    """保存监控记录到文件"""
    try:
        if os.path.exists(MONITOR_FILE):
            with open(MONITOR_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = {"records": []}
        data["records"].append(record)
        with open(MONITOR_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        logger.exception('Failed to save monitor record')


def _check_and_fix_memory_length(
    memory: Dict, 
    llm: LLM, 
    max_rewrite_attempts: int = 2
) -> tuple[Dict, Dict]:
    """
    检查并修复单条记忆的长度
    
    Args:
        memory: 记忆项字典，包含title, description, content
        llm: 大语言模型实例
        max_rewrite_attempts: 最大重写尝试次数
        
    Returns:
        (修复后的记忆项, 统计信息)
    """
    content = memory.get('content', '')
    content_len = len(content)
    
    stats = {
        'original_length': content_len,
        'is_compliant': content_len <= MAX_CONTENT_LENGTH,
        'rewrite_attempts': 0,
        'was_truncated': False,
        'final_length': content_len
    }
    
    if stats['is_compliant']:
        return memory, stats
    
    logger.warning(f"Memory content exceeds {MAX_CONTENT_LENGTH} chars (actual: {content_len}). Attempting rewrite.")
    
    for attempt in range(max_rewrite_attempts):
        stats['rewrite_attempts'] += 1
        
        rewrite_prompt = f"""
        Compress the following content to under {MAX_CONTENT_LENGTH} characters.
        Keep core information. Output ONLY the compressed text.
        
        Content: {content}
        """
        
        try:
            logger.debug(f"Rewrite attempt {attempt + 1}/{max_rewrite_attempts}")
            try:
                response = llm.invoke(rewrite_prompt, max_tokens=MAX_TOKENS)
            except TypeError:
                response = llm.invoke(rewrite_prompt)
            
            # 处理响应
            if hasattr(response, 'content'):
                rewritten = response.content.strip()
            elif isinstance(response, str):
                rewritten = response.strip()
            else:
                rewritten = str(response).strip()
            
            # 清理可能的引号
            rewritten = rewritten.strip('"').strip("'")

            if len(rewritten) <= MAX_CONTENT_LENGTH:
                memory['content'] = rewritten
                stats['final_length'] = len(rewritten)
                logger.info(f"Successfully rewrote memory to {len(rewritten)} chars")
                return memory, stats
            else:
                logger.warning(f"Rewrite still too long: {len(rewritten)} chars")            
        except Exception as e:
            logger.error(f"Rewrite attempt {attempt + 1} failed: {e}")
    
    # 截断兜底
    logger.warning(f"All rewrite attempts failed. Truncating to {MAX_CONTENT_LENGTH} chars.")
    memory['content'] = content[:MAX_CONTENT_LENGTH]
    memory['_truncated'] = True
    stats['was_truncated'] = True
    stats['final_length'] = MAX_CONTENT_LENGTH
    
    return memory, stats


def judge_trajectory(
    trajectory: str, 
    query: str, 
    llm: LLM, 
    use_threshold: bool = True, 
    max_retries: int = 3
) -> bool:
    """
    判断trajectory是否成功
    
    策略1（优先）：如果use_threshold=True，尝试从trajectory文本中解析Reward值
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
                is_success = val > DATASET_REWARD_MEAN
                logger.debug(f"Threshold-based judgment: Reward={val:.2f}, Mean={DATASET_REWARD_MEAN:.2f}, Success={is_success}")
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
            logger.debug(f'Asking LLM to judge trajectory (attempt {attempt + 1}/{max_retries})')
            try:
                response = llm.invoke(prompt, max_tokens=50)
            except TypeError:
                response = llm.invoke(prompt)

            response_text = response.content if hasattr(response, 'content') else str(response)
            is_success = 'success' in response_text.lower()
            logger.debug(f"LLM judgment: {response_text[:100]} -> Success={is_success}")
            return is_success

        except Exception as e:
            logger.warning(f'judge_trajectory attempt {attempt + 1} failed: {e}')
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                logger.error('All judge_trajectory retries failed')
                return False


def distill_trajectory(
    trajectory: str, 
    query: str, 
    llm: LLM, 
    is_success: bool,
    max_retries: int = 3
) -> List[Dict]:
    """
    提炼trajectory为结构化记忆项
    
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
        4. 使用MAX_TOKENS限制输出，防止过长
        5. 对超长content进行二次压缩或截断
    """
    # 初始化监控记录
    monitor_record = {
        'timestamp': datetime.now().isoformat(),
        'query': query[:100] + '...' if len(query) > 100 else query,
        'is_success': is_success,
        'total_items': 0,
        'compliant_count': 0,
        'rewrite_count': 0,
        'truncated_count': 0,
        'status': 'PENDING',
        'item_details': []
    }
    
    # 构建prompt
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

    for attempt in range(max_retries):
        try:
            logger.debug(f"Distilling trajectory (attempt {attempt + 1}/{max_retries})")
            
            # 调用LLM，限制token数量
            try:
                response = llm.invoke(prompt, max_tokens=MAX_TOKENS)
            except TypeError:
                logger.debug("LLM does not support max_tokens parameter")
                response = llm.invoke(prompt)
            
            # 提取响应文本
            if hasattr(response, 'content'):
                response_text = response.content
            elif isinstance(response, str):
                response_text = response
            else:
                response_text = str(response)
            
            logger.debug(f"LLM Response length: {len(response_text)} chars")

            try:
                # 清理可能的markdown代码块
                json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
                if json_match:
                    response_text = json_match.group(1)
                
                distilled_memories = json.loads(response_text)
                
                if not isinstance(distilled_memories, list):
                    logger.warning(f"Response is not a list: {type(distilled_memories)}")
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    else:
                        monitor_record['status'] = 'FAILED'
                        _save_monitor_record(monitor_record)
                        return []
                
                valid_memories = []
                for idx, mem in enumerate(distilled_memories):
                    if not isinstance(mem, dict) or 'content' not in mem:
                        logger.warning(f"Invalid memory format at index {idx}: {mem}")
                        continue
                    
                    # 补全缺失字段
                    if 'title' not in mem:
                        mem['title'] = 'Strategy' if is_success else 'Pitfall'
                    if 'description' not in mem:
                        mem['description'] = 'Extracted memory'
                    
                    # 检查并修正长度（Python兜底机制）
                    fixed_mem, item_stats = _check_and_fix_memory_length(mem, llm)
                    valid_memories.append(fixed_mem)
                    
                    # 更新监控统计
                    monitor_record['total_items'] += 1
                    if item_stats['is_compliant']:
                        monitor_record['compliant_count'] += 1
                    if item_stats['rewrite_attempts'] > 0:
                        monitor_record['rewrite_count'] += 1
                    if item_stats['was_truncated']:
                        monitor_record['truncated_count'] += 1
                    
                    # 记录详细信息
                    monitor_record['item_details'].append({
                        'index': idx,
                        'title': mem.get('title', '')[:50],
                        **item_stats
                    })
                
                if valid_memories:
                    monitor_record['status'] = 'SUCCESS'
                    logger.info(f"Successfully distilled {len(valid_memories)} memory items")
                    logger.info(f"Quality: {monitor_record['compliant_count']}/{monitor_record['total_items']} compliant, "
                              f"{monitor_record['rewrite_count']} rewrites, {monitor_record['truncated_count']} truncations")
                    
                    # 保存监控记录
                    _save_monitor_record(monitor_record)
                    return valid_memories
                else:
                    logger.warning("No valid memories found in response")
                    if attempt < max_retries - 1:
                        time.sleep(1)
                        continue
                    
            except json.JSONDecodeError as e:
                logger.warning(f"JSON decode error (attempt {attempt + 1}): {e}")
                logger.debug(f"Response was: {response_text[:500]}...")
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue

        except Exception as e:
            logger.error(f"Error in distill_trajectory (attempt {attempt + 1}): {e}", exc_info=True)
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                logger.error("All retry attempts failed for distill_trajectory")
    
    # 所有重试都失败
    monitor_record['status'] = 'FAILED'
    _save_monitor_record(monitor_record)
    logger.warning("Returning empty list after all retries failed")
    return []
