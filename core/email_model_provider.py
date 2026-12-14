"""Provider adapters that reuse the existing email classifier and its usage trace."""
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, HttpUrl, field_validator
from typing import Literal


class EmailModelProvider(BaseModel):
    protocol: Literal["anthropic", "openai"]
    base_url: HttpUrl
    model: str = Field(min_length=1, max_length=200)

    @field_validator("base_url")
    @classmethod
    def validate_endpoint(cls, value):
        if value.scheme != "https" or value.username or value.password or value.query or value.fragment:
            raise ValueError("Expected an HTTPS API base URL without credentials, query, or fragment")
        return value

    def client(self, http, api_key):
        if self.protocol == "anthropic":
            from anthropic import AsyncAnthropic
            return AsyncAnthropic(base_url=str(self.base_url), api_key=api_key, max_retries=0, http_client=http)
        return OpenAIChatClient(http, str(self.base_url), api_key)


class OpenAIChatClient:
    def __init__(self, http, base_url, api_key):
        self.http = http
        self.base_url = base_url
        self.api_key = api_key
        self.messages = self

    async def create(self, *, model, messages, max_tokens, temperature, extra_body=None):
        host = urlsplit(self.base_url).hostname
        body = {"model": model, "messages": messages, **(extra_body or {})}
        if host == "api.openai.com":
            body["max_completion_tokens"] = max_tokens
        else:
            body.update(max_tokens=max_tokens, temperature=temperature)

        response = await self.http.post(
            self.base_url.rstrip("/") + "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        response.raise_for_status()
        payload = response.json()
        choices = payload.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        return SimpleNamespace(content=[content] if isinstance(content, str) else [],
                               model=payload.get("model"), usage=normalize_usage(payload.get("usage")))


def normalize_usage(raw):
    if not isinstance(raw, dict):
        return {}
    prompt = raw.get("prompt_tokens")
    details = raw.get("prompt_tokens_details") or {}
    cached = raw.get("prompt_cache_hit_tokens", details.get("cached_tokens") if isinstance(details, dict) else None)
    uncached = raw.get("prompt_cache_miss_tokens")
    if type(prompt) is int and type(cached) is int and 0 <= cached <= prompt:
        uncached = prompt - cached
    return {"total_input_tokens": prompt, "input_tokens": uncached, "cache_read_input_tokens": cached,
            "output_tokens": raw.get("completion_tokens")}
