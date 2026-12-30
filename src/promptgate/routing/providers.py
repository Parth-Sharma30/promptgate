"""Unified async LLM provider adapters for Ollama, Gemini, and Groq."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import Protocol

import httpx

from promptgate.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayConfig,
    UsageStats,
)
from promptgate.trimmer import estimate_tokens


class ProviderError(RuntimeError):
    """Error raised when an upstream provider call fails or is unavailable."""

    def __init__(
        self,
        message: str,
        provider: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class UpstreamProvider(Protocol):
    """Protocol implemented by all PromptGate upstream LLM providers."""

    name: str

    def is_configured(self) -> bool:
        """Return True if this provider has required credentials or runs locally."""
        ...

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        """Execute a chat completion request and return an OpenAI-compatible response."""
        ...


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def _estimate_prompt_tokens(messages: list[ChatMessage]) -> int:
    return sum(estimate_tokens(msg.content) for msg in messages)


def _resolve_model(request: ChatCompletionRequest, override: str | None, fallback: str) -> str:
    if override:
        return override
    if request.model and request.model.lower() != "auto":
        return request.model
    return fallback


class OllamaProvider:
    """Async local Ollama adapter calling /api/chat via httpx."""

    name = "ollama"

    def __init__(
        self,
        default_model: str = "llama3.2:latest",
        host: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.default_model = default_model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout = timeout

    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        chosen_model = _resolve_model(request, model, self.default_model)
        options: dict[str, object] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

        payload: dict[str, object] = {
            "model": chosen_model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": False,
            "options": options,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.host}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Ollama HTTP {exc.response.status_code}: {exc.response.text}",
                provider=self.name,
                status_code=exc.response.status_code,
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ProviderError(f"Ollama request failed: {exc}", provider=self.name) from exc

        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderError(
                "Unexpected Ollama response structure: missing message.content.",
                provider=self.name,
            )

        raw_prompt = data.get("prompt_eval_count")
        raw_comp = data.get("eval_count")
        prompt_tokens = (
            int(raw_prompt)
            if isinstance(raw_prompt, int)
            else _estimate_prompt_tokens(request.messages)
        )
        completion_tokens = (
            int(raw_comp) if isinstance(raw_comp, int) else estimate_tokens(content)
        )

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=str(data.get("model") or chosen_model),
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=content))],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


class GeminiProvider:
    """Async Google Gemini adapter executing google-genai inside asyncio.to_thread."""

    name = "gemini"

    def __init__(
        self,
        default_model: str = "gemini-3.1-flash-lite",
        api_key: str | None = None,
    ) -> None:
        self.default_model = default_model
        self._explicit_api_key = api_key

    def _get_api_key(self) -> str | None:
        return self._explicit_api_key or os.environ.get("GEMINI_API_KEY")

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    def _call_sync(self, request: ChatCompletionRequest, chosen_model: str, api_key: str) -> str:
        from google import genai
        from google.genai import types

        system_parts = [m.content for m in request.messages if m.role.lower() == "system"]
        convo_parts = [
            f"{m.role}: {m.content}" for m in request.messages if m.role.lower() != "system"
        ]
        prompt_text = "\n".join(convo_parts) if convo_parts else ""

        config_kwargs: dict[str, object] = {"temperature": request.temperature}
        if system_parts:
            config_kwargs["system_instruction"] = "\n\n".join(system_parts)
        if request.max_tokens is not None:
            config_kwargs["max_output_tokens"] = request.max_tokens

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=chosen_model,
            contents=prompt_text,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return str(response.text or "")

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        api_key = self._get_api_key()
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is not set.", provider=self.name)

        chosen_model = _resolve_model(request, model, self.default_model)
        # Intentional broad catch: SDK/network errors must convert to ProviderError for failover.
        try:
            content = await asyncio.to_thread(self._call_sync, request, chosen_model, api_key)
        except Exception as exc:
            raw_code = getattr(exc, "code", None)
            status_code = raw_code if isinstance(raw_code, int) else None
            raise ProviderError(
                f"Gemini request failed: {exc}",
                provider=self.name,
                status_code=status_code,
            ) from exc

        prompt_tokens = _estimate_prompt_tokens(request.messages)
        completion_tokens = estimate_tokens(content)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=chosen_model,
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=content))],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


class GroqProvider:
    """Async Groq OpenAI-compatible chat completions adapter via httpx."""

    name = "groq"

    def __init__(
        self,
        default_model: str = "openai/gpt-oss-120b",
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.default_model = default_model
        self._explicit_api_key = api_key
        self.timeout = timeout

    def _get_api_key(self) -> str | None:
        return self._explicit_api_key or os.environ.get("GROQ_API_KEY")

    def is_configured(self) -> bool:
        return bool(self._get_api_key())

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        api_key = self._get_api_key()
        if not api_key:
            raise ProviderError("GROQ_API_KEY is not set.", provider=self.name)

        chosen_model = _resolve_model(request, model, self.default_model)
        payload: dict[str, object] = {
            "model": chosen_model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        headers = {"Authorization": f"Bearer {api_key}"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json=payload,
                    headers=headers,
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Groq HTTP {exc.response.status_code}: {exc.response.text}",
                provider=self.name,
                status_code=exc.response.status_code,
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ProviderError(f"Groq request failed: {exc}", provider=self.name) from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError(
                "Unexpected Groq response structure: missing choices[0].",
                provider=self.name,
            )
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderError(
                "Unexpected Groq response structure: missing message.content.",
                provider=self.name,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        raw_prompt = usage.get("prompt_tokens")
        raw_comp = usage.get("completion_tokens")
        prompt_tokens = (
            int(raw_prompt)
            if isinstance(raw_prompt, int)
            else _estimate_prompt_tokens(request.messages)
        )
        completion_tokens = (
            int(raw_comp) if isinstance(raw_comp, int) else estimate_tokens(content)
        )

        return ChatCompletionResponse(
            id=str(data.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            created=int(data.get("created") or time.time()),
            model=str(data.get("model") or chosen_model),
            choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=content))],
            usage=UsageStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


def build_default_providers(cfg: GatewayConfig) -> dict[str, UpstreamProvider]:
    """Construct default async providers configured from GatewayConfig and environment."""
    _load_dotenv_if_available()
    prov_cfg = cfg.routing.providers

    ollama_model = (
        os.environ.get("OLLAMA_MODEL")
        or (prov_cfg["ollama"].default_model if "ollama" in prov_cfg else "llama3.2:latest")
    )
    gemini_model = (
        os.environ.get("GEMINI_MODEL")
        or (prov_cfg["gemini"].default_model if "gemini" in prov_cfg else "gemini-3.1-flash-lite")
    )
    groq_model = (
        os.environ.get("GROQ_MODEL")
        or (prov_cfg["groq"].default_model if "groq" in prov_cfg else "openai/gpt-oss-120b")
    )

    return {
        "ollama": OllamaProvider(default_model=ollama_model),
        "gemini": GeminiProvider(default_model=gemini_model),
        "groq": GroqProvider(default_model=groq_model),
    }
