"""
LYNX pipeline: inference → routing → provider execution.

Keeps routing decisions separate from provider execution.
Records model selected, routing reason, latency, token usage, and fallback status.

Fallback policy (configurable via config.json key "fallback_to_big"):
  - If SMALL fails and fallback_to_big is true, retry with BIG.
  - If BIG fails, return a provider error — no further fallback.
  - Fallback is recorded in the response (fallback_used, fallback_reason).
  - The original routing decision is always preserved in the response.
"""

import logging
import time
from dataclasses import dataclass, field

from lynx.model import LYNX
from lynx.provider import GroqProvider, GroqProviderError, ProviderResponse
from lynx.router import LYNXRouter, RoutingDecision

logger = logging.getLogger(__name__)


@dataclass
class PipelineRequest:
    question: str
    system_prompt: str = "You are a helpful assistant."
    max_tokens: int = 1024
    temperature: float = 0.7
    history: list[dict] | None = None


@dataclass
class PipelineResponse:
    question: str
    answer: str
    selected_model: str          # model that actually answered
    model_size: str              # "SMALL" or "BIG"
    routing_reason: str
    original_model: str          # model chosen by classifier (before any fallback)
    original_model_size: str
    small_probability: float
    big_probability: float
    threshold: float
    # Token usage — use input_tokens/output_tokens per spec
    input_tokens: int
    output_tokens: int
    total_tokens: int
    usage_is_estimated: bool
    # Cost — None when pricing is unknown
    estimated_cost: float | None
    cost_status: str             # "unavailable" | "estimated" | "measured"
    # Latency in milliseconds per spec
    classifier_latency_ms: float
    provider_latency_ms: float
    total_latency_ms: float
    # Fallback
    fallback_used: bool
    fallback_reason: str | None
    error: str | None = None

    # Legacy aliases kept for backward compatibility with existing tests
    @property
    def classifier_latency_seconds(self) -> float:
        return self.classifier_latency_ms / 1000.0

    @property
    def provider_latency_seconds(self) -> float:
        return self.provider_latency_ms / 1000.0

    @property
    def total_latency_seconds(self) -> float:
        return self.total_latency_ms / 1000.0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens

    @property
    def completion_tokens(self) -> int:
        return self.output_tokens


class LYNXPipeline:
    """
    Orchestrates the full LYNX request lifecycle.

    Instantiate once and reuse — model is loaded once at construction.
    """

    def __init__(
        self,
        lynx: LYNX | None = None,
        router: LYNXRouter | None = None,
        provider: GroqProvider | None = None,
        fallback_to_big: bool = True,
    ) -> None:
        self._lynx = lynx or LYNX()
        self._router = router or LYNXRouter()
        self._provider = provider or GroqProvider()
        self._fallback_to_big = fallback_to_big

    def run(self, request: PipelineRequest) -> PipelineResponse:
        """
        Execute the full pipeline for one question.

        Steps:
          1. Validate input.
          2. Run LYNX classifier.
          3. Route to model.
          4. Call provider; if SMALL fails and fallback enabled, escalate to BIG.
          5. Return structured response with full metadata.
        """
        question = request.question.strip()
        if not question:
            return self._error_response(request, "Question must not be empty.")

        # 1. Classify
        t0 = time.monotonic()
        classification = self._lynx.predict(question)
        classifier_latency_ms = (time.monotonic() - t0) * 1000.0

        # 2. Route
        decision: RoutingDecision = self._router.route(
            small_probability=classification["small_probability"],
            big_probability=classification["big_probability"],
        )
        logger.info("Routing decision: %s — %s", decision.model_size, decision.reason)

        messages = [
            {"role": "system", "content": request.system_prompt},
        ]
        if request.history:
            for msg in request.history:
                role = msg.get("role")
                content = msg.get("content")
                if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": question})

        # 3. Call provider with optional fallback
        provider_resp, fallback_used, fallback_reason = self._call_with_fallback(
            decision=decision,
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        if provider_resp is None:
            # Both primary and fallback failed — error already set
            return self._error_response(
                request,
                fallback_reason or "Provider call failed.",
                decision,
                classification,
                classifier_latency_ms,
            )

        provider_latency_ms = provider_resp.latency_seconds * 1000.0
        total_latency_ms = classifier_latency_ms + provider_latency_ms

        # Determine which model actually answered
        if fallback_used:
            actual_model = self._router.big_model
            actual_size = "BIG"
        else:
            actual_model = decision.selected_model
            actual_size = decision.model_size

        estimated_cost, cost_status = _compute_cost(
            model=actual_model,
            total_tokens=provider_resp.total_tokens,
            usage_is_estimated=provider_resp.usage_is_estimated,
        )

        return PipelineResponse(
            question=question,
            answer=provider_resp.content,
            selected_model=actual_model,
            model_size=actual_size,
            routing_reason=decision.reason,
            original_model=decision.selected_model,
            original_model_size=decision.model_size,
            small_probability=classification["small_probability"],
            big_probability=classification["big_probability"],
            threshold=decision.threshold,
            input_tokens=provider_resp.prompt_tokens,
            output_tokens=provider_resp.completion_tokens,
            total_tokens=provider_resp.total_tokens,
            usage_is_estimated=provider_resp.usage_is_estimated,
            estimated_cost=estimated_cost,
            cost_status=cost_status,
            classifier_latency_ms=classifier_latency_ms,
            provider_latency_ms=provider_latency_ms,
            total_latency_ms=total_latency_ms,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )

    def _call_with_fallback(
        self,
        decision: RoutingDecision,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
    ) -> tuple[ProviderResponse | None, bool, str | None]:
        """
        Call the primary model; if it fails and fallback is enabled, try BIG.

        Returns (response, fallback_used, fallback_reason).
        response is None only if all attempts failed.
        """
        try:
            resp = self._provider.complete(
                model=decision.selected_model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp, False, None
        except GroqProviderError as primary_exc:
            logger.warning("Primary model %s failed: %s", decision.selected_model, primary_exc)

            # Only escalate if primary was SMALL and fallback is enabled
            if self._fallback_to_big and decision.model_size == "SMALL":
                fallback_model = self._router.big_model
                logger.info("Escalating to fallback model %s", fallback_model)
                try:
                    resp = self._provider.complete(
                        model=fallback_model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    reason = f"SMALL model failed ({primary_exc}); escalated to BIG"
                    return resp, True, reason
                except GroqProviderError as fallback_exc:
                    logger.error("Fallback model %s also failed: %s", fallback_model, fallback_exc)
                    return None, True, f"Both models failed. Primary: {primary_exc}. Fallback: {fallback_exc}"

            return None, False, str(primary_exc)

    @staticmethod
    def _error_response(
        request: PipelineRequest,
        error: str,
        decision: RoutingDecision | None = None,
        classification: dict | None = None,
        classifier_latency_ms: float = 0.0,
    ) -> PipelineResponse:
        return PipelineResponse(
            question=request.question,
            answer="",
            selected_model=decision.selected_model if decision else "",
            model_size=decision.model_size if decision else "",
            routing_reason=decision.reason if decision else "",
            original_model=decision.selected_model if decision else "",
            original_model_size=decision.model_size if decision else "",
            small_probability=classification["small_probability"] if classification else 0.0,
            big_probability=classification["big_probability"] if classification else 0.0,
            threshold=decision.threshold if decision else 0.0,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            usage_is_estimated=True,
            estimated_cost=None,
            cost_status="unavailable",
            classifier_latency_ms=classifier_latency_ms,
            provider_latency_ms=0.0,
            total_latency_ms=classifier_latency_ms,
            fallback_used=False,
            fallback_reason=None,
            error=error,
        )


def _compute_cost(
    model: str,
    total_tokens: int,
    usage_is_estimated: bool,
) -> tuple[float | None, str]:
    """
    Return (estimated_cost_usd, cost_status).

    Pricing for openai/gpt-oss-20b and openai/gpt-oss-120b is not publicly
    documented. Returns (None, "unavailable") until pricing is configured.
    """
    from lynx.benchmark import _PRICE_PER_1K
    price = _PRICE_PER_1K.get(model)
    if price is None or price == 0.0:
        return None, "unavailable"
    if usage_is_estimated:
        return (total_tokens / 1000.0) * price, "estimated"
    return (total_tokens / 1000.0) * price, "measured"
