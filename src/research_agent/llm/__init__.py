"""LLM access: Gemini REST client and the local quota tracker."""

from __future__ import annotations

from research_agent.config import AppConfig
from research_agent.llm.gemini import (
    PREPARE,
    ROUND,
    GeminiClient,
    LLMError,
    LLMResponse,
    parse_json_text,
)
from research_agent.llm.quota import Limits, QuotaExceeded, QuotaTracker


def limits_from_config(cfg: AppConfig) -> dict[str, Limits]:
    limits: dict[str, Limits] = {}
    if cfg.llm_model_fallback:
        limits[cfg.llm_model_fallback] = Limits(cfg.llm_fallback_daily_budget, cfg.llm_rpm)
    if cfg.second_model:
        limits[cfg.second_model] = Limits(cfg.llm_second_daily_budget, cfg.llm_strong_rpm)
    if cfg.llm_model_strong:
        limits[cfg.llm_model_strong] = Limits(cfg.llm_strong_daily_budget, cfg.llm_strong_rpm)
    if cfg.llm_model:
        limits[cfg.llm_model] = Limits(cfg.llm_daily_budget, cfg.llm_rpm)
    return dict(reversed(limits.items()))  # everyday model first


def quota_from_config(cfg: AppConfig, **kw) -> QuotaTracker:
    return QuotaTracker.in_dir(cfg.data_dir, limits_from_config(cfg), **kw)


def client_from_config(cfg: AppConfig, **kw) -> GeminiClient:
    if cfg.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not set in credentials.env")
    if not cfg.llm_model:
        raise LLMError("LLM_MODEL is not set in credentials.env")
    return GeminiClient(
        cfg.gemini_api_key,
        quota_from_config(cfg),
        model=cfg.llm_model,
        second=cfg.second_model,
        fallback=cfg.llm_model_fallback,
        thinking=cfg.thinking_level,
        **kw,
    )


def who_answered(cfg: AppConfig, asked: str | None, answered: str) -> str:
    """One sentence for the page and the terminal: which model wrote the ideas."""
    tiers = {
        cfg.llm_model_fallback: "Fallback",
        cfg.second_model: "Second strong",
        cfg.llm_model_strong: "Strong",
        cfg.llm_model: "Lite",
    }
    asked = asked or cfg.llm_model
    name = f"{tiers.get(answered, 'Gemini')} ({answered})"
    if asked == answered:
        return f"{name} wrote these ideas."
    return f"{tiers.get(asked, asked)} could not answer, so {name} wrote these ideas."


__all__ = [
    "PREPARE",
    "ROUND",
    "GeminiClient",
    "LLMError",
    "LLMResponse",
    "Limits",
    "QuotaExceeded",
    "QuotaTracker",
    "client_from_config",
    "limits_from_config",
    "parse_json_text",
    "quota_from_config",
    "who_answered",
]
