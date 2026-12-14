"""
LYNX benchmark and evaluation pipeline.

Evaluates four routing strategies:
  - always_small:  always route to small model
  - always_big:    always route to big model
  - lynx:          use LYNX classifier routing
  - random:        random routing baseline (seeded for reproducibility)

Metrics computed:
  - routing_accuracy       — fraction of routing decisions matching correct_labels
  - small_selection_rate   — fraction of queries routed to SMALL
  - big_escalation_rate    — fraction of queries routed to BIG
  - avg_latency_seconds    — mean per-query latency (provider + classifier)
  - total_tokens           — sum of all tokens used
  - estimated_cost_usd     — cost estimate using documented pricing assumptions
  - cost_is_estimated      — always True (pricing assumptions may be stale)

Pricing assumptions (ESTIMATED — verify against current Groq pricing):
  openai/gpt-oss-20b:  $0.00 / 1K tokens  (placeholder — update when known)
  openai/gpt-oss-120b: $0.00 / 1K tokens  (placeholder — update when known)

These models are not publicly listed with confirmed per-token pricing.
Do not treat estimated_cost_usd as accurate billing data.
"""

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent

# Pricing per 1K tokens — ESTIMATED, not confirmed.
# Update these values when official pricing is available.
_PRICE_PER_1K: dict[str, float] = {
    "openai/gpt-oss-20b": 0.0,
    "openai/gpt-oss-120b": 0.0,
}


def compute_metrics(
    decisions: list[str],
    correct_labels: list[str],
    answers: list[str],
    ground_truth: list[str],
    latencies: list[float] | None = None,
    token_counts: list[int] | None = None,
    model_names: list[str] | None = None,
) -> dict:
    """
    Compute benchmark metrics from routing decisions and answers.

    Args:
        decisions:      List of "SMALL" or "BIG" routing decisions.
        correct_labels: Ground-truth routing labels ("SMALL"/"BIG").
        answers:        Model-generated answers.
        ground_truth:   Reference answers for task accuracy.
        latencies:      Per-query latency in seconds (optional).
        token_counts:   Per-query total token count (optional).
        model_names:    Per-query model identifier (optional, for cost).

    Returns:
        Dict of metric name → value.
    """
    n = len(decisions)
    if n == 0:
        return {}

    small_count = sum(1 for d in decisions if d == "SMALL")
    big_count = n - small_count

    routing_correct = sum(
        1 for d, c in zip(decisions, correct_labels) if d == c
    )

    task_correct = sum(
        1 for a, g in zip(answers, ground_truth) if a.strip() == g.strip()
    )

    avg_latency = (sum(latencies) / n) if latencies else None
    total_tokens = sum(token_counts) if token_counts else None

    estimated_cost = 0.0
    if token_counts and model_names:
        for tokens, model in zip(token_counts, model_names):
            price = _PRICE_PER_1K.get(model, 0.0)
            estimated_cost += (tokens / 1000.0) * price

    metrics: dict = {
        "n": n,
        "routing_accuracy": routing_correct / n,
        "task_accuracy": task_correct / n,
        "small_selection_rate": small_count / n,
        "big_escalation_rate": big_count / n,
        "estimated_cost_usd": estimated_cost,
        "cost_is_estimated": True,
    }
    if avg_latency is not None:
        metrics["avg_latency_seconds"] = avg_latency
    if total_tokens is not None:
        metrics["total_tokens"] = total_tokens

    return metrics


@dataclass
class BenchmarkResult:
    strategy: str
    metrics: dict
    config_snapshot: dict = field(default_factory=dict)


def run_benchmark(
    questions: list[str],
    correct_labels: list[str],
    ground_truth: list[str],
    call_model: Callable[[str, str], tuple[str, float, int]],
    seed: int = 42,
) -> list[BenchmarkResult]:
    """
    Run all four routing strategies against a dataset.

    Args:
        questions:      Input questions.
        correct_labels: Ground-truth routing labels per question.
        ground_truth:   Reference answers per question.
        call_model:     fn(model_id, question) → (answer, latency_s, tokens)
        seed:           Random seed for the random baseline.

    Returns:
        List of BenchmarkResult, one per strategy.

    NOTE: This function calls call_model with real model identifiers.
    Do not substitute mock outputs in production benchmark runs.
    """
    with open(_BASE / "config.json", encoding="utf-8") as fh:
        config = json.load(fh)

    small_model = config["small_model"]
    big_model = config["big_model"]

    from lynx.model import LYNX
    from lynx.router import LYNXRouter

    lynx = LYNX()
    router = LYNXRouter(config=config)

    strategies = {
        "always_small": lambda q: small_model,
        "always_big": lambda q: big_model,
        "random": None,  # handled separately with seed
        "lynx": None,    # handled separately with classifier
    }

    rng = random.Random(seed)
    results = []

    for strategy_name in ("always_small", "always_big", "random", "lynx"):
        logger.info("Running strategy: %s", strategy_name)
        decisions, answers, latencies, tokens, models_used = [], [], [], [], []

        for question, correct_label in zip(questions, correct_labels):
            if strategy_name == "always_small":
                model = small_model
                size = "SMALL"
            elif strategy_name == "always_big":
                model = big_model
                size = "BIG"
            elif strategy_name == "random":
                size = rng.choice(["SMALL", "BIG"])
                model = small_model if size == "SMALL" else big_model
            else:  # lynx
                pred = lynx.predict(question)
                dec = router.route(pred["small_probability"], pred["big_probability"])
                model = dec.selected_model
                size = dec.model_size

            answer, latency, token_count = call_model(model, question)
            decisions.append(size)
            answers.append(answer)
            latencies.append(latency)
            tokens.append(token_count)
            models_used.append(model)

        metrics = compute_metrics(
            decisions=decisions,
            correct_labels=correct_labels,
            answers=answers,
            ground_truth=ground_truth,
            latencies=latencies,
            token_counts=tokens,
            model_names=models_used,
        )
        results.append(BenchmarkResult(
            strategy=strategy_name,
            metrics=metrics,
            config_snapshot={
                "threshold": config["threshold"],
                "small_model": small_model,
                "big_model": big_model,
                "seed": seed,
            },
        ))

    return results
