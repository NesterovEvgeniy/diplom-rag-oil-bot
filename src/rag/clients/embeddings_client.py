from typing import Any

import httpx

from src.settings import get_settings


class EmbeddingsClientError(RuntimeError):
    pass


class EmbeddingsClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        embed_dim: int | None = None,
        timeout: int | float | None = None,
    ) -> None:
        settings = get_settings()
        resolved_base_url = base_url if base_url is not None else settings.embed_base_url
        self.base_url = resolved_base_url.rstrip("/")
        self.endpoint = f"{self.base_url}/embeddings"
        self.api_key = api_key if api_key is not None else settings.embed_api_key
        self.model = model if model is not None else settings.embed_model
        self.embed_dim = embed_dim if embed_dim is not None else settings.embed_dim
        self.timeout = timeout if timeout is not None else settings.embed_timeout

    def _headers(self) -> dict[str, str]:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must not be empty")
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain only non-empty strings")

        payload = {"model": self.model, "input": texts}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.endpoint, headers=self._headers(), json=payload)
                response.raise_for_status()
                response_data = response.json()
            return self._parse_embeddings_response(response_data, expected_count=len(texts))
        except httpx.HTTPError as exc:
            raise EmbeddingsClientError("embedding request failed") from exc
        except EmbeddingsClientError:
            raise
        except Exception as exc:
            raise EmbeddingsClientError("invalid embedding response") from exc

    def _parse_embeddings_response(
        self,
        response_data: dict[str, Any],
        expected_count: int,
    ) -> list[list[float]]:
        data = response_data.get("data")
        if not isinstance(data, list):
            raise EmbeddingsClientError("embedding response does not contain data")
        if len(data) != expected_count:
            raise EmbeddingsClientError("embedding response count does not match input count")

        embeddings: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingsClientError("embedding response item has invalid format")
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingsClientError("embedding value has invalid format")
            if len(embedding) != self.embed_dim:
                raise EmbeddingsClientError("embedding dimension does not match expected dimension")
            embeddings.append([float(value) for value in embedding])
        return embeddings

    def check_health(self) -> bool:
        try:
            self.embed_text("test")
        except (ValueError, EmbeddingsClientError):
            return False
        return True


def get_embeddings_client() -> EmbeddingsClient:
    return EmbeddingsClient()


embeddingsclient = EmbeddingsClient


__all__ = [
    "EmbeddingsClient",
    "EmbeddingsClientError",
    "embeddingsclient",
    "get_embeddings_client",
]
