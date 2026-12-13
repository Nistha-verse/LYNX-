"""
Groq LLM provider.

API key is read from the GROQ_API_KEY environment variable.
Never logs or surfaces the key.

Handles:
  - Timeouts (groq.APITimeoutError)
  - Rate limits (groq.RateLimitError)
  - Network failures (groq.APIConnectionError)
  - Invalid/unexpected responses
  - Generic provider errors (groq.APIStatusError)
"""

import logging
import os
import time
from dataclasses import dataclass, field

import groq

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAX_TOKENS = 1024


@dataclass
class ProviderResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    usage_is_estimated: bool = False
    error: str | None = None


class GroqProvider:
    """Thin wrapper around the Groq SDK."""

    def __init__(self, timeout: float = _DEFAULT_TIMEOUT) -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set."
            )
        self._client = groq.Groq(api_key=api_key, timeout=timeout)
        self._timeout = timeout

    def complete(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int = _DEFAULT_MAX_TOKENS,
        temperature: float = 0.7,
    ) -> ProviderResponse:
        """
        Send a chat completion request to Groq.

        Args:
            model:      Groq model identifier (e.g. "openai/gpt-oss-20b").
            messages:   OpenAI-format message list.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.

        Returns:
            ProviderResponse with content, token usage, and latency.

        Raises:
            GroqProviderError on unrecoverable failures.
        """
        start = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except groq.APITimeoutError as exc:
            raise GroqProviderError(f"Request timed out after {self._timeout}s") from exc
        except groq.RateLimitError as exc:
            raise GroqProviderError("Rate limit exceeded") from exc
        except groq.APIConnectionError as exc:
            raise GroqProviderError("Network connection failed") from exc
        except groq.APIStatusError as exc:
            raise GroqProviderError(
                f"Provider error {exc.status_code}"
            ) from exc

        latency = time.monotonic() - start

        choice = response.choices[0]
        content = choice.message.content or ""

        usage = response.usage
        if usage is not None:
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
            total_tokens = usage.total_tokens
            estimated = False
        else:
            # Usage not reported — mark as estimated
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            estimated = True
            logger.warning("Provider did not return token usage for model %s", model)

        return ProviderResponse(
            content=content,
            model=response.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=latency,
            usage_is_estimated=estimated,
        )


class GroqProviderError(Exception):
    """Raised when the Groq provider returns an unrecoverable error."""
