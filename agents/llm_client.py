"""Reusable Google Gemini LLM client using the google-genai SDK."""

from __future__ import annotations

import time
from typing import Any

from google import genai
from google.genai import errors, types

import config
from tools.tool_logger import log_tool_call


class LLMClientError(RuntimeError):
    """Raised when a Gemini API call fails or returns an invalid response."""


def _is_key_missing(api_key: str) -> bool:
    """Return True if the API key is empty or still a placeholder."""
    if not api_key:
        return True
    return api_key.lower().startswith(("your_", "replace_", "example_"))


@log_tool_call("gemini_generate")
def generate_text(
    prompt: str,
    system_instruction: str | None = None,
    model: str | None = None,
    response_mime_type: str | None = None,
    response_schema: Any = None,
    timeout_ms: int = 30000,
    agent_name: str = "system",
) -> str:
    """Send a prompt to Gemini and return the text response."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise LLMClientError("Prompt cannot be empty.")

    api_key = config.GEMINI_API_KEY
    if _is_key_missing(api_key):
        raise LLMClientError(
            "GEMINI_API_KEY is not configured in .env. "
            "Please add your key before calling Gemini."
        )

    target_model = model or config.GEMINI_MODEL
    config_kwargs: dict[str, Any] = {}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        config_kwargs["response_schema"] = response_schema

    gen_config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

    max_attempts = 3
    response = None
    for attempt in range(1, max_attempts + 1):
        try:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            response = client.models.generate_content(
                model=target_model,
                contents=prompt.strip(),
                config=gen_config,
            )
            break
        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            message = str(exc)
            if status_code == 503 or "UNAVAILABLE" in message.upper():
                if attempt < max_attempts:
                    time.sleep(2 * attempt)
                    continue
            if status_code == 429 or "RESOURCE_EXHAUSTED" in message.upper():
                raise LLMClientError(
                    "Gemini API rate limit reached (429 / RESOURCE_EXHAUSTED). "
                    "Please wait and try again."
                ) from exc
            raise LLMClientError(f"Gemini API error ({status_code}): {message}") from exc
        except TimeoutError as exc:
            raise LLMClientError(
                f"Gemini API request timed out after {timeout_ms} ms."
            ) from exc
        except Exception as exc:
            if "timed out" in str(exc).lower() or "timeout" in type(exc).__name__.lower():
                raise LLMClientError(
                    f"Gemini API request timed out after {timeout_ms} ms."
                ) from exc
            raise LLMClientError(
                f"Unexpected Gemini client error ({type(exc).__name__}): {exc}"
            ) from exc

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise LLMClientError("Gemini returned an empty response.")

    return text.strip()
