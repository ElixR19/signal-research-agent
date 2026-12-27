"""Application configuration.

Values are read from ``credentials.env`` and ``.env`` in the project root (both optional).
``credentials.env`` wins over ``.env``; real environment variables win over both.
The files are parsed with :func:`dotenv.dotenv_values`, so nothing is injected into
``os.environ`` (and therefore nothing leaks into child processes).

The API key is stored as a :class:`pydantic.SecretStr`, so ``repr()``/``str()`` and logging
never show its value. Call ``.get_secret_value()`` only at the point of use.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator

ENV_FILES = (".env", "credentials.env")  # later files override earlier ones

_KEYS = {
    "llm_model": "LLM_MODEL",
    "llm_model_strong": "LLM_MODEL_STRONG",
    "llm_model_second": "LLM_MODEL_SECOND",
    "llm_model_fallback": "LLM_MODEL_FALLBACK",
    "llm_thinking": "LLM_THINKING",
    "llm_daily_budget": "LLM_DAILY_BUDGET",
    "llm_strong_daily_budget": "LLM_STRONG_DAILY_BUDGET",
    "llm_second_daily_budget": "LLM_SECOND_DAILY_BUDGET",
    "llm_rpm": "LLM_RPM",
    "llm_strong_rpm": "LLM_STRONG_RPM",
    "llm_fallback_daily_budget": "LLM_FALLBACK_DAILY_BUDGET",
    "gemini_api_key": "GEMINI_API_KEY",
    "knowledge_dir": "KNOWLEDGE_DIR",
    "data_dir": "DATA_DIR",
}


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: cwd) to the first folder holding pyproject.toml."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    return here


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    root: Path
    llm_model: str | None = None  # everyday model (cheap, high daily limit)
    llm_model_strong: str | None = None  # better model for harder steps (low daily limit)
    # asked when the strong model does not answer; "none" switches it off
    llm_model_second: str | None = "gemini-3.6-flash"
    llm_model_fallback: str | None = None  # used when the others are busy or out of quota
    # Requests we allow ourselves, kept a little under the free-tier limits.
    llm_daily_budget: int = 450
    llm_strong_daily_budget: int = 18
    llm_second_daily_budget: int = 18  # Google does not publish a limit; its 429 ends the day
    llm_rpm: int = 14
    llm_strong_rpm: int = 4  # the strong model's free tier allows 5 RPM
    llm_fallback_daily_budget: int = 1000
    # How long the strong models think in a round: low, medium or high; "none" leaves it to Google,
    # as "Prepare ideas" always does.
    llm_thinking: str | None = "low"
    gemini_api_key: SecretStr | None = None
    knowledge_dir: Path = Path("private/knowledge")
    data_dir: Path = Path("private/results")

    @field_validator("*", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def second_model(self) -> str | None:
        """The second strong model, when there is a first one and it is not in use already."""
        name = self.llm_model_second
        used = (self.llm_model, self.llm_model_strong, self.llm_model_fallback)
        off = not self.llm_model_strong or not name or name.lower() == "none" or name in used
        return None if off else name

    @property
    def thinking_level(self) -> str | None:
        level = (self.llm_thinking or "none").lower()
        return None if level == "none" else level

    def model_post_init(self, context: object, /) -> None:
        # Resolve relative directories against the project root.
        for name in ("knowledge_dir", "data_dir"):
            path = getattr(self, name)
            if path is None:
                path = type(self).model_fields[name].default
            if not path.is_absolute():
                object.__setattr__(self, name, (self.root / path).resolve())


def load_config(root: Path | None = None, *, use_environ: bool = True) -> AppConfig:
    root = find_project_root(root)
    merged: dict[str, str | None] = {}
    for filename in ENV_FILES:
        path = root / filename
        if path.is_file():
            merged.update(dotenv_values(path))
    if use_environ:
        for env_name in _KEYS.values():
            if env_name in os.environ:
                merged[env_name] = os.environ[env_name]
    values = {field: merged.get(env) for field, env in _KEYS.items() if merged.get(env)}
    return AppConfig(root=root, **values)
