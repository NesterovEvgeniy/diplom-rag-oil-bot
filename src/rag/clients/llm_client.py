from dataclasses import dataclass
from typing import Any

import httpx

from src.settings import get_settings


class LLMClientError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    content: str
    model: str = ""
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] | None = None


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int | float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_base_url = base_url if base_url is not None else settings.llm_base_url
        self.base_url = resolved_base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model = model if model is not None else settings.llm_model
        self.timeout = timeout if timeout is not None else settings.llm_timeout
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_tokens = max_tokens if max_tokens is not None else settings.llm_max_tokens

    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self._validate_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        resolved_temperature = temperature if temperature is not None else self.temperature
        resolved_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        if resolved_temperature is not None:
            payload["temperature"] = resolved_temperature
        if resolved_max_tokens is not None:
            payload["max_tokens"] = resolved_max_tokens

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.endpoint, headers=self._headers(), json=payload)
                response.raise_for_status()
                response_data = response.json()
            return self._parse_chat_response(response_data)
        except httpx.HTTPError as exc:
            raise LLMClientError("llm request failed") from exc
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError("invalid llm response") from exc

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not isinstance(system_prompt, str):
            raise ValueError("system_prompt must be a string")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)

    def check_health(self) -> bool:
        try:
            self.complete("Ты помощник.", "Ответь одним словом: ok", max_tokens=5)
        except (ValueError, LLMClientError):
            return False
        return True

    def _validate_messages(self, messages: list[dict[str, str]]) -> None:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must not be empty")
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("messages must contain dict items")
            if "role" not in message:
                raise ValueError("message role is required")
            if "content" not in message:
                raise ValueError("message content is required")
            if not isinstance(message["content"], str):
                raise ValueError("message content must be a string")

    def _parse_chat_response(self, response_data: dict[str, Any]) -> LLMResponse:
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError("llm response does not contain choices")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise LLMClientError("llm response choice has invalid format")
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise LLMClientError("llm response choice does not contain message")
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMClientError("llm response message does not contain content")
        reasoning_content = message.get("reasoning_content") or ""
        if not isinstance(reasoning_content, str):
            reasoning_content = ""

        usage = response_data.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        return LLMResponse(
            content=content,
            model=str(response_data.get("model", "")),
            reasoning_content=reasoning_content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            raw=response_data,
        )


def get_llm_client() -> LLMClient:
    return LLMClient()


llmclient = LLMClient


__all__ = [
    "LLMClient",
    "LLMClientError",
    "LLMResponse",
    "get_llm_client",
    "llmclient",
]
