"""Configuration: load DeepSeek settings from environment / .env."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when configuration is invalid or incomplete."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    base_url: str
    timeout: float


def get_settings() -> Settings:
    """Read DeepSeek settings from the environment (`.env` loaded first).

    ``load_dotenv`` does not override variables already present in the
    environment, so explicit env vars (e.g. set by tests) take precedence.
    """
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "DEEPSEEK_API_KEY is missing or empty. Set it in .env (see .env.example)."
        )
    return Settings(
        api_key=api_key,
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=float(os.environ.get("DEEPSEEK_TIMEOUT", "60")),
    )
