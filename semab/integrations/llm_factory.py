"""
Factory for creating the LLM instance used by SEMAB experiments.

The default remains config/llm_config.yaml, but experiments can set
SEMAB_LLM_CONFIG or LLM_CONFIG to point at a model-specific YAML file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def _mock_llm():
    from semab.multi_agent_bidding.mock_llm import MockLLM

    llm = MockLLM()
    print("✓ Using MockLLM for testing", flush=True)
    return llm


def _config_path(project_root: Path) -> Path:
    config_value = (
        os.environ.get("SEMAB_LLM_CONFIG")
        or os.environ.get("SEMAB_LLM_CONFIG")
        or os.environ.get("LLM_CONFIG")
    )
    if config_value:
        path = Path(config_value).expanduser()
        return path if path.is_absolute() else project_root / path
    return project_root / "config" / "llm_config.yaml"


def _load_llm_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("llm", data)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_api_key(llm_config: Dict[str, Any]) -> Optional[str]:
    env_names = []
    if llm_config.get("api_key_env"):
        env_names.append(llm_config["api_key_env"])
    env_names.extend(llm_config.get("api_key_envs") or [])
    for env_name in env_names:
        if env_name and os.environ.get(env_name):
            return os.environ[env_name]

    api_key = llm_config.get("api_key")
    if isinstance(api_key, str) and api_key.strip():
        placeholders = {"sk-", "sk-...", "your-api-key", "your-openai-api-key", "your-zhipuai-api-key"}
        if api_key.strip() not in placeholders:
            return api_key
    return None


def _create_spark_llm(llm_config: Dict[str, Any], use_gpu: bool):
    from semab.integrations.spark_llm import SparkLLMClient

    llm = SparkLLMClient(
        app_id=llm_config["app_id"],
        api_key=llm_config["api_key"],
        api_secret=llm_config["api_secret"],
        domain=llm_config["domain"],
        base_url=llm_config["base_url"],
    )

    gpu_info = " (Cloud GPU)" if use_gpu else ""
    print(f"✓ Using Spark LLM (讯飞星火){gpu_info}", flush=True)
    print(f"  Domain: {llm_config.get('domain')}", flush=True)
    return llm


def _create_openai_compatible_llm(llm_config: Dict[str, Any]):
    from semab.integrations.openai_compatible_llm import OpenAICompatibleLLMClient

    api_key = _resolve_api_key(llm_config)
    if not api_key:
        env_names = [llm_config.get("api_key_env")] + list(llm_config.get("api_key_envs") or [])
        env_hint = ", ".join(env_name for env_name in env_names if env_name) or "API key environment variable"
        raise ValueError(f"Missing API key. Set one of {env_hint} or provide api_key in the LLM config.")

    provider = str(llm_config.get("provider") or llm_config.get("api_type") or "openai-compatible")
    model = llm_config.get("model") or llm_config.get("domain")
    if not model:
        raise ValueError("OpenAI-compatible LLM config requires model")

    llm = OpenAICompatibleLLMClient(
        api_key=api_key,
        provider=provider,
        model=model,
        base_url=llm_config.get("base_url"),
        max_token=int(llm_config.get("max_token", 8192)),
        temperature=llm_config.get("temperature"),
        top_p=llm_config.get("top_p"),
        timeout=float(llm_config.get("timeout", 60)),
        max_retries=int(llm_config.get("max_retries", 2)),
        max_tokens_param=llm_config.get("max_tokens_param", "max_tokens"),
        request_params=llm_config.get("request_params") or {},
        extra_body=llm_config.get("extra_body") or {},
    )

    print(f"✓ Using {provider} LLM", flush=True)
    print(f"  Model: {model}", flush=True)
    if llm_config.get("base_url"):
        print(f"  Base URL: {llm_config['base_url']}", flush=True)
    if llm_config.get("api_key_env"):
        print(f"  API key env: {llm_config['api_key_env']}", flush=True)
    return llm


def _create_anthropic_llm(llm_config: Dict[str, Any]):
    from semab.integrations.anthropic_llm import AnthropicLLMClient

    api_key = _resolve_api_key(llm_config)
    if not api_key:
        env_names = [llm_config.get("api_key_env")] + list(llm_config.get("api_key_envs") or [])
        env_hint = ", ".join(env_name for env_name in env_names if env_name) or "ANTHROPIC_API_KEY"
        raise ValueError(f"Missing API key. Set one of {env_hint} or provide api_key in the LLM config.")

    model = llm_config.get("model")
    if not model:
        raise ValueError("Anthropic LLM config requires model")

    llm = AnthropicLLMClient(
        api_key=api_key,
        model=model,
        base_url=llm_config.get("base_url"),
        max_token=int(llm_config.get("max_token", 4096)),
        temperature=llm_config.get("temperature"),
        top_p=llm_config.get("top_p"),
        timeout=float(llm_config.get("timeout", 180)),
        max_retries=int(llm_config.get("max_retries", 3)),
        request_params=llm_config.get("request_params") or {},
    )

    print("✓ Using Anthropic Claude LLM", flush=True)
    print(f"  Model: {model}", flush=True)
    if llm_config.get("api_key_env"):
        print(f"  API key env: {llm_config['api_key_env']}", flush=True)
    return llm


def create_llm_from_config(project_root: Path, use_real_llm: bool = True, use_gpu: bool = True):
    """Create an LLM object compatible with SEMAB agents."""
    if not use_real_llm:
        return _mock_llm()

    project_root = Path(project_root)
    config_path = _config_path(project_root)

    try:
        llm_config = _load_llm_config(config_path)
        api_type = str(llm_config.get("api_type", "spark")).lower()
        print(f"✓ LLM config: {config_path}", flush=True)

        if api_type == "spark":
            return _create_spark_llm(llm_config, use_gpu=use_gpu)

        if api_type == "anthropic":
            return _create_anthropic_llm(llm_config)

        if api_type in {
            "openai",
            "openai-compatible",
            "deepseek",
            "zhipuai",
            "glm",
            "dashscope",
            "qwen",
            "gemini",
            "moonshot",
            "kimi",
            "xai",
        }:
            return _create_openai_compatible_llm(llm_config)

        raise ValueError(f"Unsupported llm.api_type: {api_type}")

    except Exception as exc:
        fallback_to_mock = True
        try:
            fallback_to_mock = bool(llm_config.get("fallback_to_mock", True))  # type: ignore[name-defined]
        except Exception:
            pass
        if _env_bool("SEMAB_LLM_STRICT") or _env_bool("SEMAB_LLM_STRICT") or not fallback_to_mock:
            raise

        print(f"❌ Failed to initialize real LLM: {exc}", flush=True)
        print("⚠️  Falling back to MockLLM", flush=True)
        return _mock_llm()
