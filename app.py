"""
Gradio UI entrypoint for LYNX (used by Hugging Face Spaces).
"""

import json
import os
from pathlib import Path

import gradio as gr

from lynx_model import LYNX
from lynx_pipeline import LYNXPipeline, PipelineRequest
from lynx_provider import GroqProvider
from lynx_router import LYNXRouter

_BASE = Path(__file__).resolve().parent
with open(_BASE / "config.json", encoding="utf-8") as fh:
    _CONFIG = json.load(fh)

_LYNX = LYNX()
_ROUTER = LYNXRouter(config=_CONFIG)


def _get_pipeline() -> LYNXPipeline | None:
    if not os.environ.get("GROQ_API_KEY"):
        return None
    provider = GroqProvider()
    return LYNXPipeline(
        lynx=_LYNX,
        router=_ROUTER,
        provider=provider,
        fallback_to_big=_CONFIG.get("fallback_to_big", True),
    )


_PIPELINE = _get_pipeline()


def classify_question(question: str) -> dict:
    q = (question or "").strip()
    if not q:
        return {"error": "Please enter a non-empty question."}
    pred = _LYNX.predict(q)
    decision = _ROUTER.route(
        small_probability=pred["small_probability"],
        big_probability=pred["big_probability"],
    )
    return {
        "prediction": pred["prediction"],
        "selected_model": decision.selected_model,
        "model_size": decision.model_size,
        "small_probability": round(pred["small_probability"], 4),
        "big_probability": round(pred["big_probability"], 4),
        "routing_reason": decision.reason,
        "threshold": decision.threshold,
    }


def chat_question(
    question: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[str, dict]:
    q = (question or "").strip()
    if not q:
        return "Please enter a non-empty question.", {}

    pipeline = _PIPELINE or _get_pipeline()
    if pipeline is None:
        return (
            "GROQ_API_KEY is not set. Add it in Space Settings -> Variables and secrets "
            "to enable /chat, or use the Classify tab.",
            classify_question(q),
        )

    resp = pipeline.run(
        PipelineRequest(
            question=q,
            system_prompt=system_prompt or "You are a helpful assistant.",
            max_tokens=int(max_tokens),
            temperature=float(temperature),
        )
    )
    meta = {
        "selected_model": resp.selected_model,
        "model_size": resp.model_size,
        "routing_reason": resp.routing_reason,
        "small_probability": round(resp.small_probability, 4),
        "big_probability": round(resp.big_probability, 4),
        "fallback_used": resp.fallback_used,
        "fallback_reason": resp.fallback_reason,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "total_tokens": resp.total_tokens,
        "classifier_latency_ms": round(resp.classifier_latency_ms, 1),
        "provider_latency_ms": round(resp.provider_latency_ms, 1),
        "total_latency_ms": round(resp.total_latency_ms, 1),
    }
    if resp.error:
        return f"Error: {resp.error}", meta
    return resp.answer, meta


with gr.Blocks(title="LYNX — Lightweight Neural Yield eXchange") as demo:
    gr.Markdown(
        "# LYNX — Intelligent LLM Router\n"
        "Classifies incoming questions by complexity with DeBERTa-v3-base and routes "
        "them to either a small (`openai/gpt-oss-20b`) or large (`openai/gpt-oss-120b`) model."
    )

    with gr.Tab("Chat"):
        chat_in = gr.Textbox(
            label="Question",
            placeholder="Ask a simple or complex question...",
            lines=3,
        )
        with gr.Accordion("Advanced options", open=False):
            sys_in = gr.Textbox(
                label="System prompt",
                value="You are a helpful assistant.",
            )
            max_tok_in = gr.Slider(
                minimum=64, maximum=4096, value=1024, step=64, label="Max tokens"
            )
            temp_in = gr.Slider(
                minimum=0.0, maximum=2.0, value=0.7, step=0.1, label="Temperature"
            )
        chat_btn = gr.Button("Submit", variant="primary")
        ans_out = gr.Markdown(label="Answer")
        meta_out = gr.JSON(label="Routing & Usage Metadata")
        chat_btn.click(
            fn=chat_question,
            inputs=[chat_in, sys_in, max_tok_in, temp_in],
            outputs=[ans_out, meta_out],
        )

    with gr.Tab("Classify Only"):
        cls_in = gr.Textbox(
            label="Question",
            placeholder="Test routing without calling an LLM...",
            lines=3,
        )
        cls_btn = gr.Button("Classify", variant="primary")
        cls_out = gr.JSON(label="Classification & Routing")
        cls_btn.click(fn=classify_question, inputs=cls_in, outputs=cls_out)


if __name__ == "__main__":
    demo.launch(ssr_mode=False)

