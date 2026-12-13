# LYNX — Lightweight Neural Yield eXchange

An intelligent LLM routing system that classifies incoming questions by complexity and directs them to either a small or large language model, reducing inference cost while maintaining acceptable answer quality.

---

## Problem statement

Running every query through a large, expensive model is wasteful. Many questions — factual lookups, simple arithmetic, short answers — can be answered adequately by a smaller model at a fraction of the cost. LYNX learns to predict which model tier is appropriate for a given question.

---

## Architecture

```
Question
   │
   ▼
LYNXClassifier (DeBERTa-v3-base encoder + MLP head)
   │  P(SMALL), P(BIG)
   ▼
LYNXRouter (threshold from config.json)
   │  selected model + reason
   ▼
GroqProvider (openai/gpt-oss-20b or openai/gpt-oss-120b)
   │  answer + token usage + latency
   ▼
PipelineResponse
```

### Classifier architecture (confirmed from checkpoint)

```
classifier.0  Linear(768 → 256)
classifier.1  GELU
classifier.2  LayerNorm(256)
classifier.3  Dropout(0.1)
classifier.4  Linear(256 → 128)
classifier.5  GELU
classifier.6  LayerNorm(128)
classifier.7  Dropout(0.1)
classifier.8  Linear(128 → 2)
```

- Encoder: DeBERTa-v3-base, stored as float16.
- Pooling: **attention-mask-weighted mean pooling** over all token positions.
- The mean representation is cast to float32 before the classifier head (encoder is float16, classifier weights are float32).

### Routing

- `big_probability >= threshold` → BIG model (`openai/gpt-oss-120b`)
- `big_probability < threshold` → SMALL model (`openai/gpt-oss-20b`)
- Default threshold: `0.5` (natural decision boundary for softmax output)

---

## Classifier investigation and pooling fix

### What was wrong

The original inference implementation used **CLS-token pooling** (index 0 of `last_hidden_state`). This produced ~90–95% P(BIG) for **all** inputs regardless of complexity:

```
"what is 2+2?"                    → 94.7% BIG   (wrong)
"what is capital of france"       → 90.5% BIG   (wrong)
"explain quantum entanglement"    → 92.4% BIG   (wrong)
"write a full analysis of WW1"    → 92.7% BIG   (wrong)
```

The model was not discriminating at all. CLS-token pooling accuracy on a 16-question evaluation set: **43.8%** (worse than random — it simply predicted BIG for everything).

### Root cause

The model was trained with **mean pooling** but deployed with CLS-token pooling. This is a training/inference mismatch.

Evidence: switching to mean pooling immediately produces meaningful discrimination:

```
"what is capital of france"       →  3.1% BIG   (correct → SMALL)
"who wrote hamlet?"               →  1.4% BIG   (correct → SMALL)
"is water wet?"                   →  2.4% BIG   (correct → SMALL)
"explain quantum entanglement"    → 60.8% BIG   (correct → BIG)
"derive euler-lagrange equations" → 99.5% BIG   (correct → BIG)
"compare keynesian/austrian econ" → 99.0% BIG   (correct → BIG)
```

Mean pooling accuracy on the same 16-question set: **75.0%**.

### What was corrected

1. `lynx_model.py` — switched `LYNXClassifier.forward()` from CLS-token pooling to attention-mask-weighted mean pooling.
2. `config.json` — updated threshold from `0.25` to `0.5` (the natural decision boundary for a softmax output; the previous 0.25 was calibrated for CLS pooling behavior).

### What remains uncertain

The original training code is not available. Mean pooling is inferred from behavioral evidence (it produces meaningful discrimination; CLS pooling does not). The exact training hyperparameters, dataset, and training procedure are unknown.

### Known model limitations

The classifier has genuine limitations that cannot be fixed without retraining:

- Some simple arithmetic questions ("what is 2+2?", "what is 100 divided by 4?") score high P(BIG) even with mean pooling. This appears to be a training data artifact.
- Some complex questions score low P(BIG) ("write a 2000 word essay on climate change policy" → 2.8% BIG). The model does not reliably detect all complexity signals.
- Evaluated accuracy on a 30-question set: **70.0%** at threshold=0.5.

The classifier provides useful signal for many question types but is not reliable enough to be used without human oversight in production.

---

## Files

| File | Purpose |
|---|---|
| `lynx_model.py` | `LYNXClassifier` (nn.Module) and `LYNX` inference class |
| `lynx_router.py` | `LYNXRouter` — maps probabilities to model selection |
| `lynx_provider.py` | `GroqProvider` — Groq API calls with error handling |
| `lynx_pipeline.py` | `LYNXPipeline` — wires classifier → router → provider |
| `lynx_api.py` | FastAPI application (`/health`, `/classify`, `/chat`) |
| `lynx_benchmark.py` | Benchmark pipeline and metric computation |
| `test_lynx.py` | Automated test suite (57 tests) |
| `config.json` | Model names, threshold, max_length |
| `encoder/` | DeBERTa-v3-base weights (safetensors) |
| `tokenizer/` | DebertaV2Tokenizer |
| `lynx_transformer.pth` | Trained LYNX classifier checkpoint |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Configuration

All runtime configuration is in `config.json`:

```json
{
    "threshold": 0.5,
    "small_model": "openai/gpt-oss-20b",
    "big_model": "openai/gpt-oss-120b",
    "max_length": 128
}
```

Set the Groq API key as an environment variable — never hardcode it:

```bash
set GROQ_API_KEY=your_key_here   # Windows
export GROQ_API_KEY=your_key_here  # Linux/macOS
```

---

## Running the API

```bash
uvicorn lynx_api:app --host 0.0.0.0 --port 8000
```

The `/chat` endpoint requires `GROQ_API_KEY`. Without it, the server starts but `/chat` returns 503. `/classify` and `/health` work without a key.

### Endpoints

**GET /health**
```json
{"status": "ok", "model": "LYNX", "version": "0.1.0", "provider_configured": true}
```

**POST /classify**
```json
{"question": "What is 2+2?"}
```
Returns classifier output and routing decision without calling an LLM.

**POST /chat**
```json
{
  "question": "What is 2+2?",
  "system_prompt": "You are a helpful assistant.",
  "max_tokens": 1024,
  "temperature": 0.7
}
```
Returns the full pipeline response including answer, routing metadata, and token usage.

---

## Running tests

```bash
python -m pytest test_lynx.py -v
```

57 tests covering:
- Model loading and checkpoint compatibility
- Inference (single, batch, empty)
- Routing decisions and threshold boundaries
- Provider success, timeout, rate limit, network failure
- Pipeline fallback behavior
- API validation and HTTP status codes
- Pooling strategy regression tests (documents and verifies the mean-pooling fix)
- Benchmark metric calculations

Tests mock all external provider calls. No Groq API key is required to run the test suite.

---

## Benchmark

```python
from lynx_benchmark import run_benchmark

results = run_benchmark(
    questions=[...],
    correct_labels=[...],   # "SMALL" or "BIG" per question
    ground_truth=[...],     # reference answers
    call_model=your_fn,     # fn(model_id, question) -> (answer, latency_s, tokens)
)
```

Evaluates four strategies: `always_small`, `always_big`, `lynx`, `random`.

**Important:** `call_model` must use real provider calls in production benchmark runs. Do not substitute mock outputs.

Estimated cost in benchmark output uses placeholder pricing (`$0.00/1K tokens`) because `openai/gpt-oss-20b` and `openai/gpt-oss-120b` do not have publicly confirmed per-token pricing. Update `_PRICE_PER_1K` in `lynx_benchmark.py` when pricing is available.

---

## Classifier evaluation results

Evaluated on a 30-question set (15 SMALL, 15 BIG) using mean pooling with threshold=0.5:

| Metric | Value |
|---|---|
| Accuracy | 70.0% (21/30) |
| SMALL precision | ~83% |
| BIG precision | ~63% |
| SMALL recall | ~60% |
| BIG recall | ~87% |

The classifier tends to over-predict BIG (higher recall for BIG, lower recall for SMALL). This means it errs on the side of using the larger model, which is conservative from a quality perspective but reduces cost savings.

**Before fix (CLS pooling):** 43.8% accuracy — effectively always predicted BIG.
**After fix (mean pooling):** 70.0% accuracy — meaningful discrimination.

These results are from a small hand-labeled evaluation set. They should be treated as indicative, not definitive. A proper evaluation requires a larger, independently labeled dataset.

---

## Known limitations

1. **Pooling strategy inferred, not confirmed.** Mean pooling is used because it produces meaningful discrimination; the original training code is unavailable. If the model was trained with a different strategy, these results would differ.

2. **Classifier accuracy is moderate.** 70% accuracy on a 30-question set means roughly 1 in 3 routing decisions may be wrong. The classifier is not reliable enough for production use without monitoring.

3. **Some simple arithmetic routes to BIG.** Questions like "what is 2+2?" and "what is 100 divided by 4?" score high P(BIG) even with mean pooling. This appears to be a training data artifact and cannot be fixed without retraining.

4. **Benchmark cost estimates are placeholders.** The Groq models used do not have publicly documented per-token pricing. All cost estimates are `$0.00` until updated.

5. **No streaming support.** The `/chat` endpoint returns complete responses only.

6. **Single-process model loading.** The LYNX model is loaded once at API startup. Multi-worker deployments will load one copy per worker.

7. **No production benchmark results.** A full benchmark with real Groq API calls has not been run. The benchmark framework is implemented and ready, but requires a Groq API key and a labeled dataset.

---

## Screenshots

![LYNX Chat UI - Routing Decision](assets/screenshot-1.png)

![LYNX Chat UI - Model Response](assets/screenshot-2.png)
