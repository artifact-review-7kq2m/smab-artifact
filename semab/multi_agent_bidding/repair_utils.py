"""
JSON修复工具库 - 参考RTBAgent的修复策略
用于修复LLM输出中的JSON格式错误，支持重试和自动修复
"""

import json
import re
from typing import Union, Dict, Any, Optional, Tuple


def _strip_code_fence(text: str) -> str:
    """Strip markdown code fences while preserving inner content."""
    text = (text or "").strip()
    text = re.sub(r'^```(?:json|JSON)?\s*', '', text)
    text = re.sub(r'\s*```\s*$', '', text)
    return text.strip()


def _extract_first_json_like_block(text: str) -> str:
    """Extract first top-level JSON object/array when output has extra narration."""
    text = (text or "").strip()
    if not text:
        return text

    # Fast path for already-JSON payloads.
    if text.startswith('{') or text.startswith('['):
        return text

    # Stack-based extraction to avoid greedy over-capture.
    start_positions = [m.start() for m in re.finditer(r'[\[{]', text)]
    for start in start_positions:
        opener = text[start]
        closer = '}' if opener == '{' else ']'
        depth = 0
        in_string = False
        escaped = False

        for i in range(start, len(text)):
            ch = text[i]

            if escaped:
                escaped = False
                continue

            if ch == '\\':
                escaped = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1].strip()

        # If never fully closed, return suffix from first candidate.
        if depth > 0:
            return text[start:].strip()

    return text


def _sanitize_control_chars(text: str) -> str:
    """Escape raw control chars inside string literals to reduce JSON decode failures."""
    if not text:
        return text

    out = []
    in_string = False
    escaped = False

    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue

        if ch == '\\':
            out.append(ch)
            escaped = True
            continue

        if ch == '"':
            out.append(ch)
            in_string = not in_string
            continue

        if in_string and ch == '\n':
            out.append('\\n')
            continue
        if in_string and ch == '\r':
            out.append('\\r')
            continue
        if in_string and ch == '\t':
            out.append('\\t')
            continue

        if in_string and ord(ch) < 32:
            out.append(' ')
            continue

        out.append(ch)

    return ''.join(out)


def _quote_unquoted_keys(text: str) -> str:
    """Quote unquoted JSON object keys: {foo:1} -> {"foo":1}."""
    return re.sub(
        r'([\{,]\s*)([A-Za-z_][A-Za-z0-9_\- ]*)(\s*:)',
        lambda m: f'{m.group(1)}"{m.group(2).strip()}"{m.group(3)}',
        text,
    )


def _insert_missing_colons(text: str) -> str:
    """Insert missing colon after quoted keys: {"a" 1} -> {"a": 1}."""
    return re.sub(
        r'([\{,]\s*"[^"\\]*(?:\\.[^"\\]*)*")\s+(?=[\[{"0-9tfn\-])',
        r'\1: ',
        text,
    )


def _insert_missing_commas(text: str) -> str:
    """Insert missing commas between completed values and next key/value token."""
    text = re.sub(
        r'([0-9\]"}eE])\s+("[^"\\]*(?:\\.[^"\\]*)*"\s*:)',
        r'\1, \2',
        text,
    )
    text = re.sub(
        r'([}\]])\s+(\{)',
        r'\1, \2',
        text,
    )
    return text


def _trim_on_repeated_range_keys(text: str) -> str:
    """
    Domain rule: in range_analysis blocks, keep the first occurrence of each range key.

    LLM responses sometimes repeat the 10 range buckets multiple times; the second pass is
    often truncated/corrupted and poisons the whole payload. Once a duplicate bucket key
    is detected, trim the tail from that duplicate onward.
    """
    if not text:
        return text

    marker = '"range_analysis"'
    marker_pos = text.find(marker)
    if marker_pos == -1:
        return text

    block_start = text.find('{', marker_pos)
    if block_start == -1:
        return text

    # Match range-like keys such as "[-0.5,-0.4)": or malformed "[-0.5,-0.4): "
    key_pattern = re.compile(r'"(\[[^\n"]+?[\)\]])"?\s*:')
    seen = set()

    for m in key_pattern.finditer(text, block_start + 1):
        key = m.group(1)
        if key in seen:
            return text[:m.start()].rstrip()
        seen.add(key)

    return text


def _fix_malformed_range_keys(text: str) -> str:
    """
    Fix malformed range-analysis keys commonly produced by LLMs.

    Examples:
    - "[-0.5,-0.4): "value"   -> "[-0.5,-0.4)": "value"
    - "[0.4,0.5]: "value"     -> "[0.4,0.5]": "value"
    """
    if not text:
        return text

    # Key closing quote is misplaced after ':' (or missing before ':').
    text = re.sub(
        r'"(\[[^\n"]+?[\)\]])\s*:\s*"',
        r'"\1": "',
        text,
    )
    # Variant with an extra quote right after ':'
    text = re.sub(
        r'"(\[[^\n"]+?[\)\]])\s*:\s*"\s*',
        r'"\1": "',
        text,
    )
    return text


def _smartly_trim_to_last_complete_object(text: str) -> str:
    """
    For truncated JSON, find and trim to the last COMPLETE object/value
    instead of just adding closing brackets.

    Strategy:
    1. Close any unclosed string quotes first
    2. Find the last position where brackets are balanced
    3. Trim there and properly close remaining brackets

    This preserves complete records and discards incomplete partial data.
    """
    if not text:
        return text

    text = text.rstrip()
    if not text:
        return text

    text = _fix_malformed_range_keys(text)

    # Apply domain truncation rule before structural balancing.
    text = _trim_on_repeated_range_keys(text)

    # Step 1: Close any unclosed string
    if text.count('"') % 2 == 1:
        text += '"'

    # Step 2: Find all positions where open/close brackets are balanced
    balanced_positions = []
    open_count = 0
    close_count = 0

    in_string = False
    escaped = False

    for i, ch in enumerate(text):
        if escaped:
            escaped = False
            continue

        if ch == '\\' and in_string:
            escaped = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch in '{[':
            open_count += 1
        elif ch in '}]':
            close_count += 1

        if open_count > 0 and open_count == close_count:
            balanced_positions.append(i)

    # Step 3: Trim to last balanced position if found
    if balanced_positions:
        last_balanced = balanced_positions[-1]
        text = text[:last_balanced + 1]
    else:
        # No balanced section found; try to close what we have
        text = re.sub(r'[,:\[\{]\s*$', '', text)
        text = text.rstrip()

        open_braces = text.count('{')
        close_braces = text.count('}')
        open_brackets = text.count('[')
        close_brackets = text.count(']')

        if close_braces < open_braces:
            text += '}' * (open_braces - close_braces)
        if close_brackets < open_brackets:
            text += ']' * (open_brackets - close_brackets)

    # Remove dangling punctuation before final closers
    text = re.sub(r',\s*([}\]])', r'\1', text)
    text = re.sub(r':\s*([}\]])', r'\1', text)
    text = re.sub(r'":\s*$', '"', text)

    return text


def _close_unmatched_json_delimiters(text: str) -> str:
    """
    Use smart trimming first, then fallback to simple closing.

    This handles truncated JSON better by finding the last complete object/value
    instead of only naively adding brackets.
    """
    if not text:
        return text

    # First try smart trim (better for truncated responses)
    trimmed = _smartly_trim_to_last_complete_object(text)

    # Verify the result is valid or fallback to simple closing
    try:
        json.loads(trimmed)
        return trimmed
    except json.JSONDecodeError:
        # Smart trim didn't work; fallback to simple closing
        text = text.rstrip()

        if text.count('"') % 2 == 1:
            text += '"'

        open_braces = text.count('{')
        close_braces = text.count('}')
        open_brackets = text.count('[')
        close_brackets = text.count(']')

        if close_braces < open_braces:
            text += '}' * (open_braces - close_braces)
        if close_brackets < open_brackets:
            text += ']' * (open_brackets - close_brackets)

        text = re.sub(r',\s*([}\]])', r'\1', text)
        text = re.sub(r':\s*([}\]])', r'\1', text)
        return text


def repair_json_format(output: str) -> str:
    """
    修复常见的JSON格式错误
    - 移除多余的 [ 或 }
    - 移除JSON中的注释 (# 或 //)
    - 修复多余的引号和冒号
    """
    output = output.strip()
    
    # 修复开头多余的 [
    if output.startswith("[{"):
        output = output[1:]
    
    # 修复结尾多余的 ]
    if output.endswith("}]"):
        output = output[:-1]
    
    # 修复开头和结尾不匹配
    if output.startswith("{") and output.endswith("]"):
        output = output[:-1] + "}"
    
    # 移除JSON中的注释
    lines = output.split("\n")
    cleaned_lines = []
    
    for line in lines:
        # 找到第一个注释符号（不在引号内的情况）
        in_string = False
        escape_next = False
        comment_pos = -1
        
        for i, char in enumerate(line):
            if escape_next:
                escape_next = False
                continue
            
            if char == '\\':
                escape_next = True
                continue
            
            if char == '"':
                in_string = not in_string
                continue
            
            if not in_string and (line[i:i+1] == '#' or line[i:i+2] == '//'):
                comment_pos = i
                break
        
        if comment_pos != -1:
            line = line[:comment_pos].rstrip()
        
        cleaned_lines.append(line)
    
    return "\n".join(cleaned_lines)


def repair_invalid_json(output: str, error_msg: str = "") -> str:
    """
    根据JSON错误信息进行针对性修复
    
    支持修复的错误类型：
    - Expecting ',' delimiter
    - Expecting property name in double quotes
    - Unterminated string
    - Extra data
    
    Args:
        output: 错误的JSON字符串
        error_msg: JSON解析的错误信息，包含行列号
    
    Returns:
        修复后的JSON字符串
    """
    # 首先进行基本的格式修复
    output = repair_json_format(output)
    output = _sanitize_control_chars(output)
    output = _fix_malformed_range_keys(output)
    output = _quote_unquoted_keys(output)
    output = _insert_missing_colons(output)
    output = _insert_missing_commas(output)
    
    # 从错误信息中提取行号和列号
    pattern = r"line ([0-9]+) column ([0-9]+)"
    matches = re.findall(pattern, error_msg, re.DOTALL)
    
    if matches:
        try:
            line_no = int(matches[0][0]) - 1  # 转换为0索引
            col_no = int(matches[0][1]) - 1
            
            lines = output.split("\n")
            
            if 0 <= line_no < len(lines):
                line = lines[line_no].strip()
                
                # 修复常见错误
                # 1. 末尾多余的 ],
                if line.endswith("],"):
                    line = line.replace("],", "]")
                
                # 2. 末尾多余的 },
                elif line.endswith("},") and not output.endswith("}"):
                    line = line.replace("},", "}")
                
                # 3. 末尾缺少逗号
                elif not line.endswith(",") and not line.endswith("{") and not line.endswith("["):
                    if not line.endswith("}") and not line.endswith("]"):
                        line = f"{line},"
                
                # 4. 字符串未闭合
                elif line.count('"') % 2 == 1:
                    line = f'{line}"'
                
                lines[line_no] = line
                output = "\n".join(lines)
        
        except (IndexError, ValueError):
            pass
    
    # 按错误类别做针对性处理
    error_lower = (error_msg or "").lower()
    if "expecting ':' delimiter" in error_lower:
        output = _insert_missing_colons(output)
    elif "expecting ',' delimiter" in error_lower:
        output = _insert_missing_commas(output)
    elif "property name enclosed in double quotes" in error_lower:
        output = _quote_unquoted_keys(output)
    elif "unterminated string" in error_lower:
        output = _close_unmatched_json_delimiters(output)
    elif "invalid control character" in error_lower:
        output = _sanitize_control_chars(output)

    # 修复三引号（有时LLM会用三引号替代双引号）
    output = output.replace('"""', '"').replace("'''", '"')
    
    # 修复键名中的多余符号（特定于本项目的范围表示法）
    # "[-0.5,-0.4)]: -> "[-0.5,-0.4)":
    output = re.sub(r'(\[.*?\))\]:', r'\1":', output)
    # "[-0.5,-0.4)]" -> "[-0.5,-0.4)"
    output = re.sub(r'(\[.*?\))\]"', r'\1"', output)
    
    # 修复双冒号
    output = re.sub(r'"\s*:\s*:', '": ', output)

    # 修复区间键格式错误（例如 "[-0.5,-0.4): "value"）
    output = _fix_malformed_range_keys(output)

    # 领域规则：range_analysis如果出现重复区间键，只保留第一次结果
    output = _trim_on_repeated_range_keys(output)

    # 修复全角标点导致的JSON语法问题
    output = output.replace('：', ':').replace('，', ',')
    
    # 修复末尾多余的逗号
    output = re.sub(r',\s*}', '}', output)
    output = re.sub(r',\s*]', ']', output)

    # 对截断文本做最后的闭合修复
    output = _close_unmatched_json_delimiters(output)
    
    return output


def detect_truncation(response: str, max_tokens: int = 8192) -> Tuple[bool, Optional[str]]:
    """
    检测响应是否疑似被截断
    
    检查标志：
    1. 响应以不完整的JSON结尾（缺少闭合括号）
    2. 响应以不完整的单词结尾
    3. 估计token数接近max_tokens限制
    
    Returns:
        (is_truncated: bool, reason: str or None)
    """
    response = (response or "").strip()
    if not response:
        return False, None

    # 预处理：优先在JSON主体上做截断判断，避免markdown围栏干扰。
    json_candidate = _extract_first_json_like_block(_strip_code_fence(response))

    # 检查1: JSON未闭合（仅统计字符串外的结构符号）
    if json_candidate.startswith('{') or json_candidate.startswith('['):
        open_braces = 0
        close_braces = 0
        open_brackets = 0
        close_brackets = 0
        in_string = False
        escaped = False

        for ch in json_candidate:
            if escaped:
                escaped = False
                continue

            if ch == '\\':
                escaped = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == '{':
                open_braces += 1
            elif ch == '}':
                close_braces += 1
            elif ch == '[':
                open_brackets += 1
            elif ch == ']':
                close_brackets += 1

        if open_braces > close_braces:
            return True, "Unmatched opening braces in JSON"

        if open_brackets > close_brackets:
            return True, "Unmatched opening brackets in JSON"
    
    # 检查2: 以异常符号结尾（可能是截断）
    unusual_endings = [',', '":', '{', '[', ',"', '""]', ', ', ':]']
    for ending in unusual_endings:
        if json_candidate.endswith(ending):
            return True, f"Unusual ending pattern: {repr(ending)}"
    
    # 检查3: 估计token数（粗略计算：约4个字符=1个token）
    estimated_tokens = len(response) // 4
    if estimated_tokens > max_tokens * 0.95:  # 使用了95%以上的token
        return True, f"Token usage {estimated_tokens} exceeds 95% of limit {max_tokens}"
    
    # 检查4: 末尾3个字符都不是标点符号
    if len(response) > 10:
        last_char = response[-1]
        has_closed_code_fence = response.endswith("```")
        if (not has_closed_code_fence) and (last_char not in '.,};]\"\'`)'):
            # 可能被截断
            if response.count('\n') > 5:  # 有足够的内容
                return True, "Ends in middle of token/word"
    
    return False, None


def retry_parse_json_text(
    output: str, 
    max_retries: int = 3,
    strict: bool = False
) -> Union[Dict, list, str]:
    """
    重试解析JSON，自动修复后再次尝试
    
    Args:
        output: JSON文本
        max_retries: 最大重试次数
        strict: 是否以严格模式解析
    
    Returns:
        解析成功的对象，或原始字符串（如果全部失败）
    """
    output = _strip_code_fence(output)
    output = _extract_first_json_like_block(output)
    output = _fix_malformed_range_keys(output)
    output = _sanitize_control_chars(output)
    last_error = None

    for attempt in range(max_retries):
        try:
            # 尝试直接解析
            return json.loads(output, strict=strict)
        
        except json.JSONDecodeError as e:
            last_error = e
            error_msg = str(e)
            
            # 尝试修复
            if attempt < max_retries - 1:
                # 提取 -> 修复 -> 闭合 -> 继续重试
                output = _extract_first_json_like_block(output)
                output = repair_invalid_json(output, error_msg)
                output = _close_unmatched_json_delimiters(output)
                continue
            else:
                # 最后一次尝试失败
                break
    
    # 全部失败，返回原始字符串
    return output


def extract_json_from_markdown(response: str) -> Optional[str]:
    """
    从markdown代码块中提取JSON字符串
    
    支持:
    - ```json ... ```
    - ```JSON ... ```
    - ``` ... ```
    """
    response = (response or "").strip()
    
    # 尝试提取```json...```
    json_match = re.search(r'```(?:json|JSON)?\s*(.*?)```', response, re.DOTALL)
    if json_match:
        json_str = json_match.group(1).strip()
        return json_str if json_str else None
    
    # 如果没有找到，检查是否以```json开头但没有结束
    if response.startswith('```json') or response.startswith('```JSON'):
        json_str = response.split('\n', 1)[1] if '\n' in response else ""
        return json_str.strip() if json_str else None
    
    return None


def safe_parse_json(
    response: str,
    max_retries: int = 3,
    required_keys: Optional[list] = None
) -> Tuple[bool, Union[Dict, list, str, None]]:
    """
    安全的JSON解析流程（完整的修复+重试逻辑）
    
    步骤：
    1. 从markdown代码块中提取JSON（如果有）
    2. 修复基本格式错误
    3. 重试解析，自动修复
    
    Returns:
        (success: bool, data: Union[dict, list, str, None])
    """
    response = (response or "").strip()
    if not response:
        return False, None

    # 步骤1：尝试提取markdown中的JSON
    markdown_json = extract_json_from_markdown(response)
    if markdown_json:
        response = markdown_json
    else:
        # 允许模型返回自然语言前后夹杂JSON
        response = _extract_first_json_like_block(response)

    response = _strip_code_fence(response)
    
    # 步骤2：修复基本格式
    response = repair_json_format(response)
    
    # 步骤3：重试解析
    try:
        data = retry_parse_json_text(response, max_retries=max_retries)
        
        # 如果成功返回了dict或list，再做结构校验
        if isinstance(data, (dict, list)):
            is_valid, _ = validate_json_structure(data, required_keys=required_keys)
            if is_valid:
                return True, data
            return False, data
        
        # 如果返回了字符串（全部失败），继续处理
        return False, data
    
    except Exception:
        return False, None


def validate_json_structure(
    data: Union[Dict, list],
    required_keys: Optional[list] = None
) -> Tuple[bool, Optional[str]]:
    """
    验证解析后的JSON结构
    
    Args:
        data: 解析后的数据
        required_keys: 必须存在的键列表（仅对dict）
    
    Returns:
        (is_valid: bool, error_msg: str or None)
    """
    if not isinstance(data, (dict, list)):
        return False, f"Expected dict or list, got {type(data)}"
    
    if isinstance(data, dict) and required_keys:
        missing_keys = [k for k in required_keys if k not in data]
        if missing_keys:
            return False, f"Missing required keys: {missing_keys}"
    
    return True, None
