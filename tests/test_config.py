"""Tests for rag_query.config — Settings + get_settings + missing-key validation."""

import pytest

from rag_query.config import ConfigError, Settings, get_settings


def _disable_dotenv(monkeypatch):
    """Keep the real .env out of config tests; control env fully via monkeypatch."""
    monkeypatch.setattr("rag_query.config.load_dotenv", lambda *a, **k: False)


def test_missing_api_key_raises(monkeypatch):
    _disable_dotenv(monkeypatch)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        get_settings()


def test_empty_api_key_raises(monkeypatch):
    _disable_dotenv(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    with pytest.raises(ConfigError):
        get_settings()


def test_defaults_when_only_key_set(monkeypatch):
    _disable_dotenv(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    s = get_settings()
    assert s.api_key == "sk-test"
    assert s.model == "deepseek-chat"
    assert s.base_url == "https://api.deepseek.com"
    assert s.timeout == 60.0


def test_custom_overrides(monkeypatch):
    _disable_dotenv(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.com")
    monkeypatch.setenv("DEEPSEEK_TIMEOUT", "120")
    s = get_settings()
    assert s.model == "deepseek-reasoner"
    assert s.base_url == "https://example.com"
    assert s.timeout == 120.0


def test_settings_is_immutable():
    s = Settings(api_key="k", model="m", base_url="u", timeout=1.0)
    with pytest.raises(Exception):
        s.api_key = "changed"  # type: ignore[misc]
