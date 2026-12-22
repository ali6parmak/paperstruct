"""AI provider adapters (Ollama, OpenAI-compatible and Anthropic).

All providers expose a narrow chat/stream/models interface used by the RAG,
translation and review features. Configuration is server-side; API keys are
read from settings and never returned by status endpoints or logged.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx
from pydantic import SecretStr

from paperstruct.config import Settings
from paperstruct.errors import AiModelError, AiUnavailableError

logger = logging.getLogger(__name__)


class AIProvider(Protocol):
    """Narrow provider contract. Implementations own their HTTP protocol."""

    provider_id: str
    display_name: str
    remote: bool

    def status(self) -> dict[str, Any]: ...

    def list_models(self) -> list[str]: ...

    def resolve_model(self, requested: str | None = None) -> str: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        format: str | None = None,
        temperature: float = 0.1,
        timeout: float | None = None,
    ) -> str: ...

    def astream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]: ...


# ---------------------------------------------------------------------------
# Shared helpers


def _timeout_for(settings: Settings, *, is_ollama: bool = False) -> float:
    if settings.ai_timeout is not None:
        return settings.ai_timeout
    if is_ollama:
        return settings.ollama_timeout
    return 180.0


def _secret_value(secret: SecretStr | str | None) -> str:
    if isinstance(secret, SecretStr):
        return secret.get_secret_value().strip()
    return str(secret or "").strip()


def _extract_error_message(response: httpx.Response, body: bytes | None = None) -> str:
    raw = body
    if raw is None:
        try:
            raw = response.content
        except Exception:
            raw = b""
    text = ""
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
    except Exception:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            text = str(error.get("message") or error.get("type") or error.get("code") or "")
        elif error:
            text = str(error)
        if not text:
            text = str(payload.get("message") or payload.get("detail") or "")
    if not text and raw:
        text = raw.decode("utf-8", errors="replace").strip()[:300]
    return text or f"HTTP {response.status_code}"


def _raise_http_error(response: httpx.Response, provider_name: str, *, body: bytes | None = None) -> None:
    if response.status_code < 400:
        return
    message = _extract_error_message(response, body)
    status = response.status_code
    if status in {401, 403}:
        raise AiUnavailableError(
            f"{provider_name} authentication failed (HTTP {status}): {message}. Check the configured API key."
        )
    if status == 404:
        raise AiModelError(
            f"{provider_name} endpoint or model was not found: {message}",
            code="model_not_found",
            status_code=400,
        )
    if status == 429:
        raise AiModelError(
            f"{provider_name} rate limit reached: {message}",
            code="ai_rate_limited",
            status_code=429,
        )
    raise AiModelError(
        f"{provider_name} returned HTTP {status}: {message}",
        code="ai_model_error",
        status_code=502,
    )


def _net_error(exc: httpx.HTTPError, provider_name: str, base_url: str) -> AiUnavailableError:
    return AiUnavailableError(
        f"Cannot reach {provider_name} at {base_url}: {exc}. Check the provider URL and network connection."
    )


def _timeout_error(provider_name: str, timeout: float | None) -> AiUnavailableError:
    seconds = f"{timeout:.0f}s" if timeout is not None else "the configured timeout"
    return AiUnavailableError(
        f"{provider_name} timed out after {seconds}. Try a faster model, smaller context or increase PAPERSTRUCT_AI_TIMEOUT.",
        code="ai_timeout",
        status_code=504,
    )


def _parse_model_list(payload: Any) -> list[str]:
    items: Any = payload
    if isinstance(payload, dict):
        for key in ("data", "models"):
            if key in payload:
                items = payload[key]
                break
        else:
            # Some gateways return a mapping keyed by provider/model id.
            if payload and all(isinstance(value, dict) for value in payload.values()):
                names: list[str] = []
                for key, value in payload.items():
                    models = value.get("models") if isinstance(value, dict) else None
                    if isinstance(models, dict):
                        names.extend(str(name) for name in models)
                    elif isinstance(models, list):
                        for entry in models:
                            if isinstance(entry, dict):
                                candidate = entry.get("id") or entry.get("name")
                                if candidate:
                                    names.append(str(candidate))
                    elif isinstance(key, str):
                        names.append(key)
                return sorted(set(names))
            items = []
    if not isinstance(items, list):
        return []
    names: list[str] = []
    for item in items:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            candidate = item.get("id") or item.get("name") or item.get("model")
            if candidate:
                names.append(str(candidate))
    return sorted({name for name in names if name})


def _match_model(requested: str, models: list[str]) -> str | None:
    if requested in models:
        return requested
    base = requested.split(":")[0]
    for name in models:
        if name.split(":")[0] == base:
            return name
    # OpenAI-style ids may include a provider prefix supplied by the user.
    tail = requested.rsplit("/", 1)[-1]
    for name in models:
        if name == tail or name.endswith("/" + tail):
            return name
    return None


def _choose_default(requested_default: str, models: list[str]) -> str | None:
    if not models:
        return None
    if requested_default:
        matched = _match_model(requested_default, models)
        if matched:
            return matched
    return models[0]


def _standard_status(
    *,
    provider_id: str,
    display_name: str,
    remote: bool,
    available: bool,
    url: str,
    models: list[str],
    default_model: str | None,
    error: str | None,
) -> dict[str, Any]:
    return {
        "provider": provider_id,
        "provider_name": display_name,
        "remote": remote,
        "available": available,
        "ready": bool(available and default_model),
        "url": url,
        "models": models,
        "default_model": default_model,
        "error": error,
    }


def _extract_openai_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return "" if content is None else str(content)


# ---------------------------------------------------------------------------
# Ollama (local native API)


def _ollama_unavailable(base_url: str, detail: str | None = None) -> AiUnavailableError:
    message = (
        f"Cannot reach Ollama at {base_url}. Start it with `ollama serve` and pull a model "
        "(e.g. `ollama pull llama3.2`)."
    )
    if detail:
        message = f"{message} ({detail})"
    return AiUnavailableError(message, detail=detail)


class OllamaClient:
    provider_id = "ollama"
    display_name = "Ollama (local)"
    remote = False

    def __init__(
        self,
        settings: Settings,
        *,
        sync_transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (settings.ai_base_url or settings.ollama_url).rstrip("/")
        self.timeout = _timeout_for(settings, is_ollama=True)
        self.default_model = (settings.ai_model or settings.ollama_model).strip()
        self._sync_transport = sync_transport
        self._async_transport = async_transport

    def _sync_client(self, *, timeout: float | None = None) -> httpx.Client:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(read_timeout, connect=2.0),
            transport=self._sync_transport,
        )

    def _async_client(self, *, timeout: float | None = None) -> httpx.AsyncClient:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(read_timeout, connect=3.0),
            transport=self._async_transport,
        )

    def list_models(self) -> list[str]:
        try:
            with self._sync_client(timeout=4.0) as client:
                response = client.get("/api/tags")
                if response.status_code >= 400:
                    raise _ollama_unavailable(self.base_url, f"HTTP {response.status_code}")
                data = response.json()
        except httpx.TimeoutException as exc:
            raise _ollama_unavailable(self.base_url, "timed out") from exc
        except httpx.HTTPError as exc:
            raise _ollama_unavailable(self.base_url, str(exc)) from exc
        except ValueError as exc:
            raise _ollama_unavailable(self.base_url, "invalid response") from exc
        models: list[str] = _parse_model_list(data)
        return models

    def status(self) -> dict[str, Any]:
        try:
            models = self.list_models()
        except AiUnavailableError as exc:
            return _standard_status(
                provider_id=self.provider_id,
                display_name=self.display_name,
                remote=self.remote,
                available=False,
                url=self.base_url,
                models=[],
                default_model=None,
                error=exc.message,
            )
        default_model = _choose_default(self.default_model, models)
        return _standard_status(
            provider_id=self.provider_id,
            display_name=self.display_name,
            remote=self.remote,
            available=True,
            url=self.base_url,
            models=models,
            default_model=default_model,
            error=None if models else "Ollama is running but no models are installed. Run `ollama pull llama3.2`.",
        )

    def resolve_model(self, requested: str | None = None) -> str:
        models = self.list_models()
        if not models:
            raise AiUnavailableError(
                "Ollama is running but has no models installed. Run `ollama pull llama3.2` first.",
                detail="no_models",
            )
        if requested and requested.strip():
            matched = _match_model(requested.strip(), models)
            if not matched:
                raise AiModelError(
                    f"Ollama model {requested!r} is not installed. Available models: {', '.join(models)}.",
                    code="model_not_found",
                    status_code=400,
                )
            return matched
        resolved = _choose_default(self.default_model, models)
        if not resolved:
            raise AiUnavailableError("No Ollama models are installed.", detail="no_models")
        return resolved

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        format: str | None = None,
        temperature: float = 0.1,
        timeout: float | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if format:
            payload["format"] = format
        try:
            with self._sync_client(timeout=timeout) as client:
                response = client.post("/api/chat", json=payload)
                if response.status_code >= 400:
                    message = _extract_error_message(response)
                    if response.status_code == 404:
                        raise AiModelError(message, code="model_not_found", status_code=400)
                    raise AiModelError(message, code="ai_model_error", status_code=502)
                data = response.json()
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise AiUnavailableError(
                f"Ollama timed out after {timeout or self.timeout:.0f}s. Try a smaller/faster model or increase PAPERSTRUCT_AI_TIMEOUT.",
                code="ai_timeout",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise _ollama_unavailable(self.base_url, str(exc)) from exc
        except ValueError as exc:
            raise AiModelError("Ollama returned invalid JSON.", code="ai_model_error", status_code=502) from exc
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if content is None and isinstance(data, dict):
            content = data.get("response")
        return str(content or "")

    async def astream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            async with self._async_client() as client, client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    message = _extract_error_message(response, body)
                    if response.status_code == 404:
                        raise AiModelError(message, code="model_not_found", status_code=400)
                    raise AiModelError(message, code="ai_model_error", status_code=502)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(data, dict) and data.get("error"):
                        raise AiModelError(str(data["error"]), code="ai_model_error", status_code=502)
                    message_data = data.get("message") if isinstance(data, dict) else None
                    content = message_data.get("content") if isinstance(message_data, dict) else None
                    if content is None and isinstance(data, dict):
                        content = data.get("response")
                    if content:
                        yield str(content)
                    if isinstance(data, dict) and data.get("done"):
                        break
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise AiUnavailableError(
                "Ollama timed out while generating a response.",
                code="ai_timeout",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise _ollama_unavailable(self.base_url, str(exc)) from exc


# ---------------------------------------------------------------------------
# OpenAI-compatible API (OpenAI, OpenRouter, OpenCode, custom gateways)


class OpenAICompatibleClient:
    def __init__(
        self,
        settings: Settings,
        *,
        provider_id: str,
        display_name: str,
        default_base_url: str,
        default_models_url: str | None = None,
        require_api_key: bool = False,
        extra_headers: dict[str, str] | None = None,
        sync_transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.display_name = display_name
        self.remote = True
        self.default_model = settings.ai_model.strip()
        self.base_url = (settings.ai_base_url or default_base_url).rstrip("/")
        self.models_url = _resolve_url(
            settings.ai_models_url
            or default_models_url
            or (f"{self.base_url}/models" if self.base_url else "")
        )
        self.requires_base_url = not bool(self.base_url)
        self.require_api_key = require_api_key
        self.api_key = _secret_value(settings.ai_api_key)
        self.timeout = _timeout_for(settings)
        self.extra_headers = dict(extra_headers or {})
        self._sync_transport = sync_transport
        self._async_transport = async_transport

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _config_error(self) -> str | None:
        if self.requires_base_url:
            return "Set PAPERSTRUCT_AI_BASE_URL for the openai_compatible provider."
        if self.require_api_key and not self.api_key:
            return f"Set PAPERSTRUCT_AI_API_KEY to use {self.display_name}."
        return None

    def _chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _sync_client(self, *, timeout: float | None = None) -> httpx.Client:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.Client(
            timeout=httpx.Timeout(read_timeout, connect=3.0),
            transport=self._sync_transport,
        )

    def _async_client(self, *, timeout: float | None = None) -> httpx.AsyncClient:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.AsyncClient(
            timeout=httpx.Timeout(read_timeout, connect=3.0),
            transport=self._async_transport,
        )

    def list_models(self) -> list[str]:
        config_error = self._config_error()
        if config_error:
            raise AiUnavailableError(config_error)
        try:
            with self._sync_client(timeout=8.0) as client:
                response = client.get(self.models_url, headers=self._auth_headers())
            if response.status_code >= 400:
                _raise_http_error(response, self.display_name)
            return _parse_model_list(response.json())
        except (AiUnavailableError, AiModelError):
            raise
        except httpx.TimeoutException as exc:
            raise AiUnavailableError(
                f"{self.display_name} timed out while listing models at {self.models_url}."
            ) from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.models_url) from exc
        except ValueError as exc:
            raise AiModelError(
                f"{self.display_name} returned invalid JSON for the model list.",
                code="ai_model_error",
                status_code=502,
            ) from exc

    def status(self) -> dict[str, Any]:
        config_error = self._config_error()
        if config_error:
            return _standard_status(
                provider_id=self.provider_id,
                display_name=self.display_name,
                remote=self.remote,
                available=False,
                url=self.base_url,
                models=[],
                default_model=None,
                error=config_error,
            )
        try:
            models = self.list_models()
        except (AiUnavailableError, AiModelError) as exc:
            return _standard_status(
                provider_id=self.provider_id,
                display_name=self.display_name,
                remote=self.remote,
                available=False,
                url=self.base_url,
                models=[],
                default_model=None,
                error=exc.message,
            )
        default_model = _choose_default(self.default_model, models)
        return _standard_status(
            provider_id=self.provider_id,
            display_name=self.display_name,
            remote=self.remote,
            available=True,
            url=self.base_url,
            models=models,
            default_model=default_model,
            error=None if models else f"{self.display_name} returned no models.",
        )

    def resolve_model(self, requested: str | None = None) -> str:
        config_error = self._config_error()
        if config_error:
            raise AiUnavailableError(config_error)
        models = self.list_models()
        if not models:
            raise AiUnavailableError(f"{self.display_name} returned no models.")
        if requested and requested.strip():
            matched = _match_model(requested.strip(), models)
            if not matched:
                raise AiModelError(
                    f"Model {requested!r} is not available from {self.display_name}. "
                    f"Available models: {', '.join(models[:20])}{'…' if len(models) > 20 else ''}.",
                    code="model_not_found",
                    status_code=400,
                )
            return matched
        resolved = _choose_default(self.default_model, models)
        if not resolved:
            raise AiUnavailableError(f"{self.display_name} returned no models.")
        return resolved

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        format: str | None = None,
        temperature: float = 0.1,
        timeout: float | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        try:
            with self._sync_client(timeout=timeout) as client:
                response = client.post(self._chat_url(), json=payload, headers=self._auth_headers())
            if response.status_code >= 400:
                _raise_http_error(response, self.display_name)
            try:
                data = response.json()
            except ValueError as exc:
                raise AiModelError(
                    f"{self.display_name} returned invalid JSON.",
                    code="ai_model_error",
                    status_code=502,
                ) from exc
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise _timeout_error(self.display_name, timeout or self.timeout) from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.base_url) from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise AiModelError(
                f"{self.display_name} returned no choices.",
                code="ai_model_error",
                status_code=502,
            )
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        return _extract_openai_content(content)

    async def astream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        try:
            async with self._async_client() as client, client.stream(
                "POST", self._chat_url(), json=payload, headers=self._auth_headers()
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    _raise_http_error(response, self.display_name, body=body)
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if not data_text or data_text == "[DONE]":
                        if data_text == "[DONE]":
                            break
                        continue
                    try:
                        data = json.loads(data_text)
                    except ValueError:
                        continue
                    if isinstance(data, dict) and data.get("error"):
                        error = data["error"]
                        message = (
                            error.get("message") if isinstance(error, dict) else str(error)
                        )
                        raise AiModelError(
                            f"{self.display_name}: {message}",
                            code="ai_model_error",
                            status_code=502,
                        )
                    choices = data.get("choices") if isinstance(data, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0] if isinstance(choices[0], dict) else {}
                    delta = choice.get("delta") if isinstance(choice, dict) else None
                    content = delta.get("content") if isinstance(delta, dict) else None
                    text = _extract_openai_content(content)
                    if text:
                        yield text
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise _timeout_error(self.display_name, self.timeout) from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.base_url) from exc


def _resolve_url(value: str) -> str:
    return value.strip().rstrip("/")


# ---------------------------------------------------------------------------
# Anthropic Messages API (Claude)


class AnthropicClient:
    provider_id = "anthropic"
    display_name = "Anthropic (Claude)"
    remote = True
    default_base_url = "https://api.anthropic.com/v1"

    def __init__(
        self,
        settings: Settings,
        *,
        sync_transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (settings.ai_base_url or self.default_base_url).rstrip("/")
        self.default_model = settings.ai_model.strip()
        self.api_key = _secret_value(settings.ai_api_key)
        self.timeout = _timeout_for(settings)
        self._sync_transport = sync_transport
        self._async_transport = async_transport

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

    def _config_error(self) -> str | None:
        if not self.api_key:
            return "Set PAPERSTRUCT_AI_API_KEY to use Anthropic (Claude)."
        return None

    def _sync_client(self, *, timeout: float | None = None) -> httpx.Client:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.Client(
            timeout=httpx.Timeout(read_timeout, connect=3.0),
            transport=self._sync_transport,
        )

    def _async_client(self, *, timeout: float | None = None) -> httpx.AsyncClient:
        read_timeout = timeout if timeout is not None else self.timeout
        return httpx.AsyncClient(
            timeout=httpx.Timeout(read_timeout, connect=3.0),
            transport=self._async_transport,
        )

    def list_models(self) -> list[str]:
        config_error = self._config_error()
        if config_error:
            raise AiUnavailableError(config_error)
        try:
            with self._sync_client(timeout=8.0) as client:
                response = client.get(f"{self.base_url}/models", headers=self._headers())
            if response.status_code >= 400:
                _raise_http_error(response, self.display_name)
            return _parse_model_list(response.json())
        except (AiUnavailableError, AiModelError):
            raise
        except httpx.TimeoutException as exc:
            raise AiUnavailableError(
                f"{self.display_name} timed out while listing models.") from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.base_url) from exc
        except ValueError as exc:
            raise AiModelError(
                f"{self.display_name} returned invalid JSON for the model list.",
                code="ai_model_error",
                status_code=502,
            ) from exc

    def status(self) -> dict[str, Any]:
        config_error = self._config_error()
        if config_error:
            return _standard_status(
                provider_id=self.provider_id,
                display_name=self.display_name,
                remote=self.remote,
                available=False,
                url=self.base_url,
                models=[],
                default_model=None,
                error=config_error,
            )
        try:
            models = self.list_models()
        except (AiUnavailableError, AiModelError) as exc:
            return _standard_status(
                provider_id=self.provider_id,
                display_name=self.display_name,
                remote=self.remote,
                available=False,
                url=self.base_url,
                models=[],
                default_model=None,
                error=exc.message,
            )
        default_model = _choose_default(self.default_model, models)
        return _standard_status(
            provider_id=self.provider_id,
            display_name=self.display_name,
            remote=self.remote,
            available=True,
            url=self.base_url,
            models=models,
            default_model=default_model,
            error=None if models else f"{self.display_name} returned no models.",
        )

    def resolve_model(self, requested: str | None = None) -> str:
        config_error = self._config_error()
        if config_error:
            raise AiUnavailableError(config_error)
        models = self.list_models()
        if not models:
            raise AiUnavailableError(f"{self.display_name} returned no models.")
        if requested and requested.strip():
            matched = _match_model(requested.strip(), models)
            if not matched:
                raise AiModelError(
                    f"Model {requested!r} is not available from {self.display_name}. "
                    f"Available models: {', '.join(models[:20])}{'…' if len(models) > 20 else ''}.",
                    code="model_not_found",
                    status_code=400,
                )
            return matched
        resolved = _choose_default(self.default_model, models)
        if not resolved:
            raise AiUnavailableError(f"{self.display_name} returned no models.")
        return resolved

    def _request_payload(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        stream: bool,
        temperature: float,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        chat: list[dict[str, str]] = []
        for item in messages:
            role = str(item.get("role", ""))
            content = str(item.get("content", ""))
            if role == "system":
                if content.strip():
                    system_parts.append(content)
                continue
            if role not in {"user", "assistant"}:
                role = "user"
            if chat and chat[-1]["role"] == role:
                chat[-1]["content"] = f"{chat[-1]['content']}\n\n{content}"
            else:
                chat.append({"role": role, "content": content})
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 8192,
            "messages": chat,
            "temperature": temperature,
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        return payload

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        format: str | None = None,
        temperature: float = 0.1,
        timeout: float | None = None,
    ) -> str:
        payload = self._request_payload(messages, model, stream=False, temperature=temperature)
        try:
            with self._sync_client(timeout=timeout) as client:
                response = client.post(f"{self.base_url}/messages", json=payload, headers=self._headers())
            if response.status_code >= 400:
                _raise_http_error(response, self.display_name)
            try:
                data = response.json()
            except ValueError as exc:
                raise AiModelError(
                    f"{self.display_name} returned invalid JSON.",
                    code="ai_model_error",
                    status_code=502,
                ) from exc
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise _timeout_error(self.display_name, timeout or self.timeout) from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.base_url) from exc
        return _extract_anthropic_content(data)

    async def astream_chat(
        self,
        messages: list[dict[str, str]],
        model: str,
        *,
        temperature: float = 0.1,
    ) -> AsyncIterator[str]:
        payload = self._request_payload(messages, model, stream=True, temperature=temperature)
        try:
            async with self._async_client() as client, client.stream(
                "POST", f"{self.base_url}/messages", json=payload, headers=self._headers()
            ) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    _raise_http_error(response, self.display_name, body=body)
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if not data_text or data_text == "[DONE]":
                        continue
                    try:
                        event = json.loads(data_text)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    event_type = event.get("type")
                    if event_type == "error":
                        error = event.get("error") or {}
                        message = error.get("message") if isinstance(error, dict) else str(error)
                        raise AiModelError(
                            f"{self.display_name}: {message}",
                            code="ai_model_error",
                            status_code=502,
                        )
                    if event_type == "content_block_delta":
                        delta = event.get("delta")
                        if isinstance(delta, dict) and delta.get("type") in {"text_delta", "text"}:
                            text = delta.get("text")
                            if text:
                                yield str(text)
                    elif event_type == "message_stop":
                        break
        except (AiModelError, AiUnavailableError):
            raise
        except httpx.TimeoutException as exc:
            raise _timeout_error(self.display_name, self.timeout) from exc
        except httpx.HTTPError as exc:
            raise _net_error(exc, self.display_name, self.base_url) from exc


def _extract_anthropic_content(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    blocks = data.get("content")
    if isinstance(blocks, list):
        parts: list[str] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(data.get("text") or "")


# ---------------------------------------------------------------------------
# Factory and presets


OPENAI_COMPATIBLE_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "display_name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "require_api_key": True,
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "require_api_key": True,
        "extra_headers": {
            "HTTP-Referer": "https://github.com/ali6parmak/paperstruct",
            "X-Title": "Paperstruct",
        },
    },
    "opencode": {
        "display_name": "OpenCode",
        "base_url": "https://opencode.ai/inference/openai/v1",
        "models_url": "https://opencode.ai/inference/v1/models",
        "require_api_key": True,
    },
    "openai_compatible": {
        "display_name": "OpenAI-compatible",
        "base_url": "",
        "require_api_key": False,
    },
}


def create_ai_provider(
    settings: Settings,
    *,
    sync_transport: httpx.BaseTransport | None = None,
    async_transport: httpx.AsyncBaseTransport | None = None,
) -> AIProvider:
    provider = settings.ai_provider.strip().lower()
    if provider == "ollama":
        return OllamaClient(
            settings,
            sync_transport=sync_transport,
            async_transport=async_transport,
        )
    if provider in {"anthropic", "claude"}:
        return AnthropicClient(
            settings,
            sync_transport=sync_transport,
            async_transport=async_transport,
        )
    preset = OPENAI_COMPATIBLE_PRESETS.get(provider)
    if preset is None:
        raise AiUnavailableError(
            f"Unsupported AI provider {provider!r}. Configure PAPERSTRUCT_AI_PROVIDER as "
            "'ollama', 'openai', 'openrouter', 'opencode', 'openai_compatible' or 'anthropic'."
        )
    return OpenAICompatibleClient(
        settings,
        provider_id=provider,
        display_name=str(preset["display_name"]),
        default_base_url=str(preset["base_url"]),
        default_models_url=preset.get("models_url"),
        require_api_key=bool(preset.get("require_api_key", False)),
        extra_headers=preset.get("extra_headers"),
        sync_transport=sync_transport,
        async_transport=async_transport,
    )
