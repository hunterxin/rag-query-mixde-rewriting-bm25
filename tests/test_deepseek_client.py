"""Tests for rag_query.deepseek_client — OpenAI-compatible DeepSeek wrapper."""

from rag_query.config import Settings
from rag_query.deepseek_client import DeepSeekClient

_TEST_SETTINGS = Settings(
    api_key="sk-test",
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    timeout=60.0,
)


def test_chat_returns_assistant_content(fake_openai_factory):
    fake = fake_openai_factory(responses="hello world")
    client = DeepSeekClient(_TEST_SETTINGS, openai_client=fake)
    assert client.chat(system="sys", user="u") == "hello world"


def test_chat_sends_system_and_user_messages(fake_openai_factory):
    fake = fake_openai_factory(responses="hi")
    client = DeepSeekClient(_TEST_SETTINGS, openai_client=fake)
    client.chat(system="be helpful", user="what is 2+2")
    call = fake.create_calls[0]
    assert call["model"] == "deepseek-chat"
    assert call["messages"] == [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "what is 2+2"},
    ]
    assert call["timeout"] == 60.0
    assert "response_format" not in call


def test_chat_json_mode_sets_response_format(fake_openai_factory):
    fake = fake_openai_factory(responses='{"keywords": ["a"]}')
    client = DeepSeekClient(_TEST_SETTINGS, openai_client=fake)
    result = client.chat(system="s", user="u", json_mode=True)
    assert result == '{"keywords": ["a"]}'
    assert fake.create_calls[0]["response_format"] == {"type": "json_object"}


def test_chat_plain_mode_omits_response_format(fake_openai_factory):
    fake = fake_openai_factory(responses="plain")
    client = DeepSeekClient(_TEST_SETTINGS, openai_client=fake)
    client.chat(system="s", user="u", json_mode=False)
    assert "response_format" not in fake.create_calls[0]
