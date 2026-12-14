"""
LYNX backend test suite.

Covers:
  - Model loading and checkpoint compatibility
  - Inference (single, batch, empty, whitespace)
  - Routing decisions and threshold boundaries
  - Provider success and failure paths
  - Fallback / error propagation
  - API validation and responses
  - Benchmark metric calculations

External provider calls are mocked in all unit tests.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

_BASE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def lynx():
    from lynx.model import LYNX
    return LYNX()


@pytest.fixture(scope="module")
def router():
    from lynx.router import LYNXRouter
    return LYNXRouter()


@pytest.fixture(scope="module")
def config():
    with open(_BASE / "config.json", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 1. Model loading and checkpoint compatibility
# ---------------------------------------------------------------------------

class TestModelLoading:
    def test_loads_without_error(self, lynx):
        assert lynx is not None

    def test_model_in_eval_mode(self, lynx):
        assert not lynx.model.training

    def test_encoder_parameter_count(self, lynx):
        n = sum(p.numel() for p in lynx.model.encoder.parameters())
        assert n == 183_831_552

    def test_classifier_parameter_count(self, lynx):
        n = sum(p.numel() for p in lynx.model.classifier.parameters())
        assert n == 230_786

    def test_checkpoint_keys_match(self):
        from lynx.model import LYNXClassifier
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(str(_BASE / "encoder"), local_files_only=True)
        model = LYNXClassifier(encoder)
        checkpoint = torch.load(
            _BASE / "lynx_transformer.pth", map_location="cpu", weights_only=True
        )
        missing, unexpected = model.load_state_dict(checkpoint, strict=True), None
        # load_state_dict returns _IncompatibleKeys; strict=True raises on mismatch
        # reaching here means it succeeded

    def test_encoder_weights_match_checkpoint(self):
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(str(_BASE / "encoder"), local_files_only=True)
        checkpoint = torch.load(
            _BASE / "lynx_transformer.pth", map_location="cpu", weights_only=True
        )
        ck_enc = {k.removeprefix("encoder."): v for k, v in checkpoint.items() if k.startswith("encoder.")}
        for key, tensor in ck_enc.items():
            assert torch.equal(tensor, encoder.state_dict()[key]), f"Mismatch: {key}"

    def test_device_is_cpu_or_cuda(self, lynx):
        assert lynx.device in ("cpu", "cuda")


# ---------------------------------------------------------------------------
# 2. Inference
# ---------------------------------------------------------------------------

class TestInference:
    def test_single_returns_dict(self, lynx):
        result = lynx.predict("What is 2 + 2?")
        assert isinstance(result, dict)

    def test_single_has_required_keys(self, lynx):
        result = lynx.predict("What is 2 + 2?")
        assert set(result.keys()) == {"question", "prediction", "small_probability", "big_probability"}

    def test_prediction_is_valid_label(self, lynx):
        result = lynx.predict("What is 2 + 2?")
        assert result["prediction"] in ("SMALL", "BIG")

    def test_probabilities_sum_to_one(self, lynx):
        result = lynx.predict("What is 2 + 2?")
        total = result["small_probability"] + result["big_probability"]
        assert abs(total - 1.0) < 1e-5

    def test_probabilities_in_range(self, lynx):
        result = lynx.predict("What is 2 + 2?")
        assert 0.0 <= result["small_probability"] <= 1.0
        assert 0.0 <= result["big_probability"] <= 1.0

    def test_batch_returns_list(self, lynx):
        results = lynx.predict(["What is 2+2?", "Explain quantum entanglement in detail."])
        assert isinstance(results, list)
        assert len(results) == 2

    def test_batch_each_has_required_keys(self, lynx):
        results = lynx.predict(["a", "b"])
        for r in results:
            assert "prediction" in r
            assert "small_probability" in r

    def test_empty_list_returns_empty_list(self, lynx):
        assert lynx.predict([]) == []

    def test_question_preserved_in_result(self, lynx):
        q = "What is the capital of France?"
        result = lynx.predict(q)
        assert result["question"] == q

    def test_deterministic_output(self, lynx):
        q = "What is 2 + 2?"
        r1 = lynx.predict(q)
        r2 = lynx.predict(q)
        assert r1["small_probability"] == r2["small_probability"]
        assert r1["big_probability"] == r2["big_probability"]


# ---------------------------------------------------------------------------
# 3. Routing decisions and threshold boundaries
# ---------------------------------------------------------------------------

class TestRouting:
    def test_big_probability_above_threshold_routes_big(self, router, config):
        threshold = config["threshold"]
        decision = router.route(small_probability=1 - threshold, big_probability=threshold)
        assert decision.model_size == "BIG"
        assert decision.selected_model == config["big_model"]

    def test_big_probability_below_threshold_routes_small(self, router, config):
        threshold = config["threshold"]
        below = threshold - 0.01
        decision = router.route(small_probability=1 - below, big_probability=below)
        assert decision.model_size == "SMALL"
        assert decision.selected_model == config["small_model"]

    def test_exactly_at_threshold_routes_big(self, router, config):
        t = config["threshold"]
        decision = router.route(small_probability=1 - t, big_probability=t)
        assert decision.model_size == "BIG"

    def test_decision_contains_reason(self, router):
        decision = router.route(0.8, 0.2)
        assert isinstance(decision.reason, str)
        assert len(decision.reason) > 0

    def test_decision_contains_threshold(self, router, config):
        decision = router.route(0.8, 0.2)
        assert decision.threshold == config["threshold"]

    def test_zero_big_probability_routes_small(self, router):
        decision = router.route(1.0, 0.0)
        assert decision.model_size == "SMALL"

    def test_one_big_probability_routes_big(self, router):
        decision = router.route(0.0, 1.0)
        assert decision.model_size == "BIG"

    def test_custom_threshold(self):
        from lynx.router import LYNXRouter
        custom_config = {
            "threshold": 0.9,
            "small_model": "small",
            "big_model": "big",
        }
        r = LYNXRouter(config=custom_config)
        assert r.route(0.2, 0.8).model_size == "SMALL"
        assert r.route(0.05, 0.95).model_size == "BIG"


# ---------------------------------------------------------------------------
# 4. Provider success and failure
# ---------------------------------------------------------------------------

class TestProvider:
    def _make_mock_response(self):
        usage = MagicMock()
        usage.prompt_tokens = 10
        usage.completion_tokens = 20
        usage.total_tokens = 30

        choice = MagicMock()
        choice.message.content = "42"

        resp = MagicMock()
        resp.choices = [choice]
        resp.usage = usage
        resp.model = "openai/gpt-oss-20b"
        return resp

    def test_success_returns_provider_response(self):
        from lynx.provider import GroqProvider

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_client.chat.completions.create.return_value = self._make_mock_response()

                provider = GroqProvider()
                resp = provider.complete(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": "hi"}],
                )

        assert resp.content == "42"
        assert resp.prompt_tokens == 10
        assert resp.total_tokens == 30
        assert not resp.usage_is_estimated

    def test_missing_api_key_raises(self):
        from lynx.provider import GroqProvider

        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
                GroqProvider()

    def test_timeout_raises_provider_error(self):
        import groq as groq_lib
        from lynx.provider import GroqProvider, GroqProviderError

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_client.chat.completions.create.side_effect = groq_lib.APITimeoutError(
                    request=MagicMock()
                )
                provider = GroqProvider()
                with pytest.raises(GroqProviderError, match="timed out"):
                    provider.complete("model", [{"role": "user", "content": "hi"}])

    def test_rate_limit_raises_provider_error(self):
        import groq as groq_lib
        from lynx.provider import GroqProvider, GroqProviderError

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_client.chat.completions.create.side_effect = groq_lib.RateLimitError(
                    message="rate limit", response=MagicMock(), body={}
                )
                provider = GroqProvider()
                with pytest.raises(GroqProviderError, match="Rate limit"):
                    provider.complete("model", [{"role": "user", "content": "hi"}])

    def test_network_failure_raises_provider_error(self):
        import groq as groq_lib
        from lynx.provider import GroqProvider, GroqProviderError

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_client.chat.completions.create.side_effect = groq_lib.APIConnectionError(
                    request=MagicMock()
                )
                provider = GroqProvider()
                with pytest.raises(GroqProviderError, match="Network"):
                    provider.complete("model", [{"role": "user", "content": "hi"}])

    def test_missing_usage_marks_estimated(self):
        from lynx.provider import GroqProvider

        mock_resp = self._make_mock_response()
        mock_resp.usage = None

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}):
            with patch("groq.Groq") as mock_groq_cls:
                mock_client = MagicMock()
                mock_groq_cls.return_value = mock_client
                mock_client.chat.completions.create.return_value = mock_resp

                provider = GroqProvider()
                resp = provider.complete("model", [{"role": "user", "content": "hi"}])

        assert resp.usage_is_estimated


# ---------------------------------------------------------------------------
# 5. Pipeline fallback behavior
# ---------------------------------------------------------------------------

class TestPipeline:
    def _mock_provider(self, content="answer"):
        from lynx.provider import ProviderResponse
        provider = MagicMock()
        provider.complete.return_value = ProviderResponse(
            content=content,
            model="openai/gpt-oss-20b",
            prompt_tokens=5,
            completion_tokens=10,
            total_tokens=15,
            latency_seconds=0.1,
        )
        return provider

    def test_empty_question_returns_error(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="   "))
        assert resp.error is not None

    def test_valid_question_returns_answer(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider("42"))
        resp = pipeline.run(PipelineRequest(question="What is 2+2?"))
        assert resp.answer == "42"
        assert resp.error is None

    def test_provider_error_propagates_to_response(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import GroqProviderError

        provider = MagicMock()
        provider.complete.side_effect = GroqProviderError("timeout")
        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=provider)
        resp = pipeline.run(PipelineRequest(question="What is 2+2?"))
        assert resp.error == "timeout"
        assert resp.answer == ""

    def test_response_contains_routing_metadata(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="What is 2+2?"))
        assert resp.selected_model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
        assert resp.model_size in ("SMALL", "BIG")
        assert isinstance(resp.routing_reason, str)

    def test_latency_fields_are_positive(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="What is 2+2?"))
        assert resp.classifier_latency_seconds > 0
        assert resp.provider_latency_seconds >= 0
        assert resp.total_latency_seconds >= resp.classifier_latency_seconds


# ---------------------------------------------------------------------------
# 6. API validation and responses
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def api_client(lynx, router):
    """TestClient with mocked pipeline (no real Groq calls)."""
    from lynx.provider import ProviderResponse

    mock_provider = MagicMock()
    mock_provider.complete.return_value = ProviderResponse(
        content="The answer is 42.",
        model="openai/gpt-oss-20b",
        prompt_tokens=8,
        completion_tokens=6,
        total_tokens=14,
        latency_seconds=0.05,
    )

    from lynx.pipeline import LYNXPipeline
    pipeline = LYNXPipeline(lynx=lynx, router=router, provider=mock_provider)

    from lynx import api as lynx_api
    lynx_api._state["lynx"] = lynx
    lynx_api._state["router"] = router
    lynx_api._state["pipeline"] = pipeline
    with open(_BASE / "config.json", encoding="utf-8") as fh:
        lynx_api._state["config"] = json.load(fh)

    return TestClient(lynx_api.app, raise_server_exceptions=False)


class TestAPI:
    def test_health_returns_200(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200

    def test_health_contains_status_ok(self, api_client):
        resp = api_client.get("/health")
        assert resp.json()["status"] == "ok"

    def test_classify_valid_question(self, api_client):
        resp = api_client.post("/classify", json={"question": "What is 2+2?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("SMALL", "BIG")
        assert "selected_model" in data
        assert "routing_reason" in data

    def test_classify_empty_question_returns_422(self, api_client):
        resp = api_client.post("/classify", json={"question": ""})
        assert resp.status_code == 422

    def test_classify_whitespace_only_returns_422(self, api_client):
        resp = api_client.post("/classify", json={"question": "   "})
        assert resp.status_code == 422

    def test_classify_missing_field_returns_422(self, api_client):
        resp = api_client.post("/classify", json={})
        assert resp.status_code == 422

    def test_chat_valid_question(self, api_client):
        resp = api_client.post("/chat", json={"question": "What is 2+2?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "The answer is 42."
        assert "selected_model" in data
        assert "total_latency_seconds" in data

    def test_chat_empty_question_returns_422(self, api_client):
        resp = api_client.post("/chat", json={"question": ""})
        assert resp.status_code == 422

    def test_chat_invalid_max_tokens_returns_422(self, api_client):
        resp = api_client.post("/chat", json={"question": "hi", "max_tokens": 0})
        assert resp.status_code == 422

    def test_chat_invalid_temperature_returns_422(self, api_client):
        resp = api_client.post("/chat", json={"question": "hi", "temperature": 3.0})
        assert resp.status_code == 422

    def test_chat_no_provider_returns_503(self, lynx, router):
        from lynx import api as lynx_api
        from fastapi.testclient import TestClient

        lynx_api._state["lynx"] = lynx
        lynx_api._state["router"] = router
        lynx_api._state["pipeline"] = None
        with open(_BASE / "config.json", encoding="utf-8") as fh:
            lynx_api._state["config"] = json.load(fh)

        client = TestClient(lynx_api.app, raise_server_exceptions=False)
        resp = client.post("/chat", json={"question": "What is 2+2?"})
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# 7. Pooling strategy regression tests
#    These tests document the confirmed training/inference mismatch fix.
#    Mean pooling is the correct strategy; CLS pooling produced ~90-95% P(BIG)
#    for all inputs regardless of complexity.
# ---------------------------------------------------------------------------

class TestPoolingRegression:
    """Regression tests for the mean-pooling fix.

    These verify that the model now discriminates between simple and complex
    questions. They do NOT assert exact probability values because the model
    has genuine limitations (some simple arithmetic questions still score high).
    They assert directional correctness on questions where the model is known
    to work correctly.
    """

    def test_simple_factual_routes_small(self, lynx):
        """Simple factual questions should have low P(BIG) with mean pooling."""
        result = lynx.predict("what is the capital of france")
        assert result["big_probability"] < 0.15, (
            f"Expected P(BIG) < 0.15 for simple factual question, "
            f"got {result['big_probability']:.4f}. "
            f"This may indicate CLS pooling is being used instead of mean pooling."
        )

    def test_simple_yes_no_routes_small(self, lynx):
        """Simple yes/no questions should have low P(BIG)."""
        result = lynx.predict("is water wet?")
        assert result["big_probability"] < 0.15, (
            f"Expected P(BIG) < 0.15 for yes/no question, "
            f"got {result['big_probability']:.4f}"
        )

    def test_complex_analysis_routes_big(self, lynx):
        """Complex analysis questions should have high P(BIG)."""
        result = lynx.predict("derive the euler lagrange equations from first principles")
        assert result["big_probability"] > 0.85, (
            f"Expected P(BIG) > 0.85 for complex derivation, "
            f"got {result['big_probability']:.4f}"
        )

    def test_complex_comparison_routes_big(self, lynx):
        """Complex comparison questions should have high P(BIG)."""
        result = lynx.predict("compare keynesian and austrian economics in depth")
        assert result["big_probability"] > 0.85, (
            f"Expected P(BIG) > 0.85 for complex comparison, "
            f"got {result['big_probability']:.4f}"
        )

    def test_cls_pooling_would_fail(self, lynx):
        """Confirm that CLS pooling gives near-identical high P(BIG) for all inputs.

        This test documents the original bug: CLS pooling produces ~90%+ P(BIG)
        for simple questions, which is wrong. Mean pooling (now used) gives
        low P(BIG) for simple factual questions.
        """
        import torch
        simple_q = "what is the capital of france"
        inputs = lynx.tokenizer(
            simple_q, return_tensors="pt", truncation=True,
            max_length=128, padding="max_length"
        )
        inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            out = lynx.model.encoder(**inputs)
            # CLS pooling (the old, wrong approach)
            cls = out.last_hidden_state[:, 0, :].float()
            logits_cls = lynx.model.classifier(cls)
            pb_cls = torch.softmax(logits_cls, dim=-1)[0][1].item()
            # Mean pooling (the correct approach)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            mean = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1)
            logits_mean = lynx.model.classifier(mean)
            pb_mean = torch.softmax(logits_mean, dim=-1)[0][1].item()

        # CLS pooling should give high P(BIG) (the bug)
        assert pb_cls > 0.85, f"CLS pooling should give high P(BIG), got {pb_cls:.4f}"
        # Mean pooling should give low P(BIG) (the fix)
        assert pb_mean < 0.15, f"Mean pooling should give low P(BIG), got {pb_mean:.4f}"

    def test_mean_pooling_better_than_cls_on_simple_questions(self, lynx):
        """Mean pooling should correctly classify more simple questions than CLS."""
        import torch
        simple_questions = [
            "what is the capital of france",
            "who wrote hamlet?",
            "is water wet?",
            "what year did ww2 end?",
            "what language do they speak in brazil?",
        ]
        mean_correct = 0
        cls_correct = 0
        for q in simple_questions:
            inputs = lynx.tokenizer(
                q, return_tensors="pt", truncation=True,
                max_length=128, padding="max_length"
            )
            inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                out = lynx.model.encoder(**inputs)
                cls = out.last_hidden_state[:, 0, :].float()
                pb_cls = torch.softmax(lynx.model.classifier(cls), dim=-1)[0][1].item()
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                mean = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1)
                pb_mean = torch.softmax(lynx.model.classifier(mean), dim=-1)[0][1].item()
            if pb_mean < 0.5:
                mean_correct += 1
            if pb_cls < 0.5:
                cls_correct += 1
        assert mean_correct > cls_correct, (
            f"Mean pooling ({mean_correct}/{len(simple_questions)}) should outperform "
            f"CLS pooling ({cls_correct}/{len(simple_questions)}) on simple questions"
        )


# ---------------------------------------------------------------------------
# 8. Benchmark metric calculations
# ---------------------------------------------------------------------------

class TestBenchmarkMetrics:
    """Unit tests for benchmark calculation logic (no LLM calls)."""

    def test_small_selection_rate(self):
        from lynx.benchmark import compute_metrics

        decisions = ["SMALL", "SMALL", "BIG", "SMALL"]
        metrics = compute_metrics(decisions, correct_labels=["SMALL"] * 4, answers=["a"] * 4, ground_truth=["a"] * 4)
        assert abs(metrics["small_selection_rate"] - 0.75) < 1e-9

    def test_big_escalation_rate(self):
        from lynx.benchmark import compute_metrics

        decisions = ["SMALL", "BIG", "BIG"]
        metrics = compute_metrics(decisions, correct_labels=["SMALL"] * 3, answers=["a"] * 3, ground_truth=["a"] * 3)
        assert abs(metrics["big_escalation_rate"] - 2 / 3) < 1e-9

    def test_routing_accuracy(self):
        from lynx.benchmark import compute_metrics

        decisions = ["SMALL", "BIG", "SMALL", "BIG"]
        correct = ["SMALL", "BIG", "BIG", "BIG"]
        metrics = compute_metrics(decisions, correct_labels=correct, answers=["a"] * 4, ground_truth=["a"] * 4)
        assert abs(metrics["routing_accuracy"] - 0.75) < 1e-9

    def test_cost_estimate_is_labeled(self):
        from lynx.benchmark import compute_metrics

        decisions = ["SMALL", "BIG"]
        metrics = compute_metrics(
            decisions,
            correct_labels=["SMALL", "BIG"],
            answers=["a", "b"],
            ground_truth=["a", "b"],
            token_counts=[100, 200],
        )
        assert "estimated_cost_usd" in metrics
        assert metrics["cost_is_estimated"] is True


# ---------------------------------------------------------------------------
# 9. Fallback behavior
# ---------------------------------------------------------------------------

class TestFallback:
    """Tests for SMALL→BIG fallback when primary model fails."""

    def _make_provider_response(self, content="fallback answer"):
        from lynx.provider import ProviderResponse
        return ProviderResponse(
            content=content,
            model="openai/gpt-oss-120b",
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
            latency_seconds=0.2,
        )

    def test_small_failure_escalates_to_big_when_enabled(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import GroqProviderError

        provider = MagicMock()
        # Force SMALL to fail, BIG to succeed
        provider.complete.side_effect = [
            GroqProviderError("SMALL timeout"),
            self._make_provider_response("fallback answer"),
        ]
        # Use a router that always routes to SMALL
        from lynx.router import LYNXRouter
        small_router = LYNXRouter(config={
            "threshold": 0.99,  # almost never BIG
            "small_model": "openai/gpt-oss-20b",
            "big_model": "openai/gpt-oss-120b",
        })
        pipeline = LYNXPipeline(lynx=lynx, router=small_router, provider=provider, fallback_to_big=True)
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.fallback_used is True
        assert resp.answer == "fallback answer"
        assert resp.error is None
        assert resp.fallback_reason is not None

    def test_fallback_disabled_returns_error(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import GroqProviderError
        from lynx.router import LYNXRouter

        provider = MagicMock()
        provider.complete.side_effect = GroqProviderError("timeout")
        small_router = LYNXRouter(config={
            "threshold": 0.99,
            "small_model": "openai/gpt-oss-20b",
            "big_model": "openai/gpt-oss-120b",
        })
        pipeline = LYNXPipeline(lynx=lynx, router=small_router, provider=provider, fallback_to_big=False)
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.fallback_used is False
        assert resp.error is not None

    def test_big_failure_returns_error_no_further_fallback(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import GroqProviderError
        from lynx.router import LYNXRouter

        provider = MagicMock()
        provider.complete.side_effect = GroqProviderError("BIG timeout")
        big_router = LYNXRouter(config={
            "threshold": 0.0,  # always BIG
            "small_model": "openai/gpt-oss-20b",
            "big_model": "openai/gpt-oss-120b",
        })
        pipeline = LYNXPipeline(lynx=lynx, router=big_router, provider=provider, fallback_to_big=True)
        resp = pipeline.run(PipelineRequest(question="explain quantum entanglement"))
        assert resp.error is not None
        # Provider should only be called once (no further fallback from BIG)
        assert provider.complete.call_count == 1

    def test_no_fallback_when_primary_succeeds(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import ProviderResponse

        provider = MagicMock()
        provider.complete.return_value = ProviderResponse(
            content="direct answer",
            model="openai/gpt-oss-20b",
            prompt_tokens=5,
            completion_tokens=5,
            total_tokens=10,
            latency_seconds=0.1,
        )
        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=provider, fallback_to_big=True)
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.fallback_used is False
        assert resp.fallback_reason is None


# ---------------------------------------------------------------------------
# 10. New pipeline response fields
# ---------------------------------------------------------------------------

class TestPipelineResponseFields:
    """Tests for the extended PipelineResponse fields added in Phase 4."""

    def _mock_provider(self, content="answer"):
        from lynx.provider import ProviderResponse
        provider = MagicMock()
        provider.complete.return_value = ProviderResponse(
            content=content,
            model="openai/gpt-oss-20b",
            prompt_tokens=8,
            completion_tokens=12,
            total_tokens=20,
            latency_seconds=0.1,
        )
        return provider

    def test_ms_latency_fields_present(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.classifier_latency_ms > 0
        assert resp.provider_latency_ms > 0
        assert resp.total_latency_ms >= resp.classifier_latency_ms + resp.provider_latency_ms - 1

    def test_ms_and_seconds_latency_consistent(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert abs(resp.classifier_latency_ms / 1000.0 - resp.classifier_latency_seconds) < 1e-9
        assert abs(resp.provider_latency_ms / 1000.0 - resp.provider_latency_seconds) < 1e-9

    def test_input_output_tokens_match_provider(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.input_tokens == 8
        assert resp.output_tokens == 12
        assert resp.total_tokens == 20

    def test_legacy_token_aliases(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.prompt_tokens == resp.input_tokens
        assert resp.completion_tokens == resp.output_tokens

    def test_cost_status_unavailable_when_no_pricing(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest

        pipeline = LYNXPipeline(lynx=lynx, router=router, provider=self._mock_provider())
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        # Pricing for these models is not configured — cost must be None, not $0.00
        assert resp.cost_status == "unavailable"
        assert resp.estimated_cost is None

    def test_original_model_preserved_after_fallback(self, lynx, router):
        from lynx.pipeline import LYNXPipeline, PipelineRequest
        from lynx.provider import GroqProviderError, ProviderResponse
        from lynx.router import LYNXRouter

        provider = MagicMock()
        provider.complete.side_effect = [
            GroqProviderError("SMALL failed"),
            ProviderResponse(
                content="big answer",
                model="openai/gpt-oss-120b",
                prompt_tokens=5,
                completion_tokens=5,
                total_tokens=10,
                latency_seconds=0.1,
            ),
        ]
        small_router = LYNXRouter(config={
            "threshold": 0.99,
            "small_model": "openai/gpt-oss-20b",
            "big_model": "openai/gpt-oss-120b",
        })
        pipeline = LYNXPipeline(lynx=lynx, router=small_router, provider=provider, fallback_to_big=True)
        resp = pipeline.run(PipelineRequest(question="what is the capital of france"))
        assert resp.original_model == "openai/gpt-oss-20b"
        assert resp.original_model_size == "SMALL"
        assert resp.selected_model == "openai/gpt-oss-120b"
        assert resp.model_size == "BIG"
        assert resp.fallback_used is True


# ---------------------------------------------------------------------------
# 11. OpenAI-compatible endpoint
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def api_client_with_pipeline(lynx, router):
    """Fresh TestClient with pipeline set — used by OpenAI endpoint tests."""
    from lynx.provider import ProviderResponse
    from lynx.pipeline import LYNXPipeline
    from lynx import api as lynx_api

    mock_provider = MagicMock()
    mock_provider.complete.return_value = ProviderResponse(
        content="The answer is 42.",
        model="openai/gpt-oss-20b",
        prompt_tokens=8,
        completion_tokens=6,
        total_tokens=14,
        latency_seconds=0.05,
    )
    pipeline = LYNXPipeline(lynx=lynx, router=router, provider=mock_provider)
    lynx_api._state["lynx"] = lynx
    lynx_api._state["router"] = router
    lynx_api._state["pipeline"] = pipeline
    with open(_BASE / "config.json", encoding="utf-8") as fh:
        lynx_api._state["config"] = json.load(fh)
    return TestClient(lynx_api.app, raise_server_exceptions=False)


class TestOpenAIEndpoint:
    """Tests for the /v1/chat/completions OpenAI-compatible endpoint."""

    def test_valid_request_returns_200(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={
                "model": "lynx",
                "messages": [{"role": "user", "content": "What is 2+2?"}],
            },
        )
        assert resp.status_code == 200

    def test_response_has_openai_shape(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={
                "model": "lynx",
                "messages": [{"role": "user", "content": "What is 2+2?"}],
            },
        )
        data = resp.json()
        assert "id" in data
        assert "choices" in data
        assert "usage" in data
        assert data["object"] == "chat.completion"
        assert len(data["choices"]) == 1
        assert data["choices"][0]["message"]["role"] == "assistant"

    def test_response_contains_lynx_metadata(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={
                "model": "lynx",
                "messages": [{"role": "user", "content": "What is 2+2?"}],
            },
        )
        data = resp.json()
        lynx_meta = data["choices"][0]["lynx"]
        assert "model_size" in lynx_meta
        assert "routing_reason" in lynx_meta
        assert "small_probability" in lynx_meta
        assert "big_probability" in lynx_meta
        assert "fallback_used" in lynx_meta

    def test_no_user_message_returns_422(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={
                "model": "lynx",
                "messages": [{"role": "system", "content": "You are helpful."}],
            },
        )
        assert resp.status_code == 422

    def test_system_prompt_extracted(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={
                "model": "lynx",
                "messages": [
                    {"role": "system", "content": "You are a math tutor."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
            },
        )
        assert resp.status_code == 200

    def test_no_provider_returns_503(self, lynx, router, api_client_with_pipeline):
        from lynx import api as lynx_api
        from fastapi.testclient import TestClient
        from lynx.provider import ProviderResponse
        from lynx.pipeline import LYNXPipeline

        # Save current pipeline so we can restore it
        saved_pipeline = lynx_api._state.get("pipeline")

        lynx_api._state["pipeline"] = None
        client = TestClient(lynx_api.app, raise_server_exceptions=False)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "lynx", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 503

        # Restore pipeline for subsequent tests
        lynx_api._state["pipeline"] = saved_pipeline

    def test_usage_fields_present(self, api_client_with_pipeline):
        resp = api_client_with_pipeline.post(
            "/v1/chat/completions",
            json={"model": "lynx", "messages": [{"role": "user", "content": "hi"}]},
        )
        usage = resp.json()["usage"]
        assert "prompt_tokens" in usage
        assert "completion_tokens" in usage
        assert "total_tokens" in usage
