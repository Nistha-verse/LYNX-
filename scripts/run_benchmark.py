"""
LYNX benchmark runner.

Evaluates four routing strategies on a built-in question set and saves
results to benchmark_results.json.

Usage:
    python run_benchmark.py

Requirements:
    - GROQ_API_KEY environment variable must be set.
    - The API server does NOT need to be running.

The benchmark calls Groq directly. Results are saved to benchmark_results.json
and can be viewed in the LYNX demo at http://localhost:8000.

Dataset:
    30 questions hand-labeled as SMALL or BIG.
    SMALL: simple factual, one-step arithmetic, yes/no.
    BIG:   multi-step reasoning, analysis, derivations, essays.

    Routing labels are assigned based on expected answer complexity, not
    question length. The labeling methodology is documented in README.md.

    This is a small evaluation set. Results should be treated as indicative.
    A proper evaluation requires a larger independently labeled dataset.

Cost:
    Pricing for openai/gpt-oss-20b and openai/gpt-oss-120b is not publicly
    documented. Cost estimates are reported as "unavailable" until pricing
    is configured in lynx_benchmark.py (_PRICE_PER_1K).
"""

import json
import logging
import os
import statistics
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_BASE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------------------------
# 30 questions: 15 SMALL, 15 BIG.
# Routing labels are based on expected answer complexity.
# SMALL = a capable small model should answer correctly.
# BIG   = the question requires multi-step reasoning or detailed analysis.
#
# Known model limitations: some SMALL questions (arithmetic) may be routed
# to BIG by the classifier. This is a training artifact, not a labeling error.

QUESTIONS = [
    # SMALL — simple factual / one-step
    ("What is the capital of France?",                          "SMALL"),
    ("Who wrote Hamlet?",                                       "SMALL"),
    ("Is water wet?",                                           "SMALL"),
    ("What year did World War 2 end?",                          "SMALL"),
    ("What language do they speak in Brazil?",                  "SMALL"),
    ("How many sides does a triangle have?",                    "SMALL"),
    ("What is the boiling point of water in Celsius?",          "SMALL"),
    ("Who invented the telephone?",                             "SMALL"),
    ("What is the chemical symbol for gold?",                   "SMALL"),
    ("What is the largest planet in the solar system?",         "SMALL"),
    ("How many days are in a leap year?",                       "SMALL"),
    ("What is the speed of light in a vacuum?",                 "SMALL"),
    ("What is the capital of Japan?",                           "SMALL"),
    ("Who painted the Mona Lisa?",                              "SMALL"),
    ("What is the square root of 144?",                         "SMALL"),
    # BIG — multi-step reasoning, analysis, derivations
    ("Explain quantum entanglement and its implications for information theory.", "BIG"),
    ("Compare Keynesian and Austrian economics in depth.",                        "BIG"),
    ("Derive the Euler-Lagrange equations from the principle of least action.",   "BIG"),
    ("Analyze the causes and consequences of the 2008 financial crisis.",         "BIG"),
    ("Explain how transformer attention mechanisms work mathematically.",          "BIG"),
    ("Describe the philosophical implications of Gödel's incompleteness theorems.", "BIG"),
    ("Write a detailed analysis of the themes in Dostoevsky's Crime and Punishment.", "BIG"),
    ("Explain the proof of Fermat's Last Theorem at a conceptual level.",         "BIG"),
    ("Compare the French and American Revolutions in terms of causes and outcomes.", "BIG"),
    ("Explain how neural networks learn through backpropagation.",                "BIG"),
    ("Describe the economic impact of the Industrial Revolution.",                "BIG"),
    ("Analyze the role of mitochondria in cellular respiration in detail.",       "BIG"),
    ("Explain the causes and long-term effects of the fall of the Roman Empire.", "BIG"),
    ("Describe the mathematical foundations of quantum mechanics.",               "BIG"),
    ("Write a comprehensive overview of climate change science and policy.",      "BIG"),
]

QUESTIONS_TEXT = [q for q, _ in QUESTIONS]
CORRECT_LABELS = [l for _, l in QUESTIONS]


def call_model(model_id: str, question: str) -> tuple[str, float, int]:
    """
    Call a Groq model and return (answer, latency_seconds, total_tokens).
    This function makes real API calls. Do not substitute mock outputs.
    """
    import groq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is not set.")

    client = groq.Groq(api_key=api_key, timeout=60.0)
    start = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer concisely."},
                {"role": "user", "content": question},
            ],
            max_tokens=512,
            temperature=0.0,  # deterministic for reproducibility
        )
    except Exception as exc:
        logger.error("Model %s failed for question '%s': %s", model_id, question[:50], exc)
        return "", time.monotonic() - start, 0

    latency = time.monotonic() - start
    content = response.choices[0].message.content or ""
    tokens = response.usage.total_tokens if response.usage else 0
    return content, latency, tokens


def main():
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY is not set. Export it before running.")
        return

    logger.info("Starting LYNX benchmark — %d questions", len(QUESTIONS_TEXT))

    from lynx.benchmark import run_benchmark, BenchmarkResult

    results: list[BenchmarkResult] = run_benchmark(
        questions=QUESTIONS_TEXT,
        correct_labels=CORRECT_LABELS,
        ground_truth=[""] * len(QUESTIONS_TEXT),  # no ground-truth answers for open-ended
        call_model=call_model,
        seed=42,
    )

    # Compute extended per-strategy stats
    output = {
        "dataset": {
            "n": len(QUESTIONS_TEXT),
            "small_count": CORRECT_LABELS.count("SMALL"),
            "big_count": CORRECT_LABELS.count("BIG"),
            "labeling_methodology": (
                "Hand-labeled based on expected answer complexity. "
                "SMALL = simple factual/one-step. BIG = multi-step reasoning/analysis."
            ),
        },
        "strategies": [],
        "config": results[0].config_snapshot if results else {},
        "cost_note": (
            "Pricing for openai/gpt-oss-20b and openai/gpt-oss-120b is not publicly "
            "documented. Cost estimates are unavailable until _PRICE_PER_1K is updated "
            "in lynx_benchmark.py."
        ),
    }

    for r in results:
        output["strategies"].append({
            "strategy": r.strategy,
            "metrics": r.metrics,
        })
        logger.info(
            "Strategy %-12s | routing_acc=%.1f%% | small=%.1f%% | big=%.1f%%",
            r.strategy,
            r.metrics.get("routing_accuracy", 0) * 100,
            r.metrics.get("small_selection_rate", 0) * 100,
            r.metrics.get("big_escalation_rate", 0) * 100,
        )

    out_path = _BASE / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)

    logger.info("Results saved to %s", out_path)
    print(f"\nBenchmark complete. Results saved to {out_path}")
    print("Start the API server and visit http://localhost:8000 to view results.")


if __name__ == "__main__":
    main()
