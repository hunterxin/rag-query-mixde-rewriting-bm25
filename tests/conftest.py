"""Shared test fixtures and fakes.

Fakes follow the dependency-injection seams in ``rag_query``:

- ``FakeDeepSeekClient`` — stands in for ``DeepSeekClient`` in component tests
  (rewriter / keywords / preprocessor). It returns canned chat content and
  records the prompts passed to ``chat()`` so prompt construction is assertable.
- ``FakeOpenAI`` — stands in for the real ``openai.OpenAI`` client in
  ``DeepSeekClient`` tests, mimicking ``client.chat.completions.create(...)``.
"""

import pytest


class FakeDeepSeekClient:
    def __init__(self, content="fake response", json_content=None):
        self._content = content
        self._json_content = json_content
        self.calls = []

    def chat(self, system, user, json_mode=False):
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        if json_mode and self._json_content is not None:
            return self._json_content
        return self._content


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = [responses] if isinstance(responses, str) else list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._responses.pop(0) if self._responses else ""
        return _FakeResponse(content)


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class FakeOpenAI:
    """Mimics ``openai.OpenAI``: ``client.chat.completions.create(**kwargs)``."""

    def __init__(self, responses):
        self._completions = _FakeCompletions(responses)
        self.chat = _FakeChat(self._completions)

    @property
    def create_calls(self):
        return self._completions.calls


@pytest.fixture
def fake_client_factory():
    """Returns the ``FakeDeepSeekClient`` class; tests instantiate with desired content."""
    return FakeDeepSeekClient


@pytest.fixture
def fake_openai_factory():
    """Returns the ``FakeOpenAI`` class; tests instantiate with desired responses."""
    return FakeOpenAI
