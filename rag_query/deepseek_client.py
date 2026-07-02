"""DeepSeek client — OpenAI-compatible wrapper.

DeepSeek's API is OpenAI-compatible, so we use the ``openai`` SDK pointed at
DeepSeek's base URL. The ``chat`` method is the single seam the higher-level
components depend on; tests inject a fake ``openai_client`` to avoid network.
"""

from __future__ import annotations

from rag_query.config import Settings


class DeepSeekClient:
    def __init__(self, settings: Settings, openai_client=None):
        self.settings = settings
        if openai_client is None:
            from openai import OpenAI

            openai_client = OpenAI(
                api_key=settings.api_key,
                base_url=settings.base_url,
                timeout=settings.timeout,
            )
        self._client = openai_client

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        """Send a system+user chat completion and return the assistant content.

        When ``json_mode`` is set, the model is asked to return JSON via
        ``response_format`` — used by keyword extraction for structured output.
        """
        kwargs: dict = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "timeout": self.settings.timeout,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(**kwargs)
        return response.choices[0].message.content
