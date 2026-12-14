"""
Gradio UI entrypoint for LYNX (used by Hugging Face Spaces).
"""

import json
import os
from pathlib import Path

try:
    import spaces

    _gpu_decorator = spaces.GPU
except Exception:

    def _gpu_decorator(fn):
        return fn


import gradio as gr

from lynx.model import LYNX
from lynx.pipeline import LYNXPipeline, PipelineRequest
from lynx.provider import GroqProvider
from lynx.router import LYNXRouter

_BASE = Path(__file__).resolve().parent
with open(_BASE / "config.json", encoding="utf-8") as fh:
    _CONFIG = json.load(fh)

_LYNX = LYNX()
_ROUTER = LYNXRouter(config=_CONFIG)


@_gpu_decorator
def _predict_complexity(question: str) -> dict:
    return _LYNX.predict(question)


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
    pred = _predict_complexity(q)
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


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


def chat_turn(
    message: str,
    history: list[dict],
    classifier_mode: bool,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[str, list[dict], object]:
    q = (message or "").strip()
    history = list(history or [])
    if not q:
        return "", history, gr.update(visible=classifier_mode)

    pipeline = _PIPELINE or _get_pipeline()
    if pipeline is None:
        err = (
            "GROQ_API_KEY is not set. Add it in Space Settings -> Variables and secrets "
            "to enable Chat, or use the Classify tab."
        )
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": err})
        return "", history, gr.update(value=classify_question(q), visible=classifier_mode)

    clean_history = [
        {
            "role": m["role"],
            "content": _extract_text(m["content"]).split("\n\n<sub>")[0],
        }
        for m in history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]

    resp = pipeline.run(
        PipelineRequest(
            question=q,
            system_prompt=system_prompt or "You are a helpful assistant.",
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            history=clean_history,
        )
    )

    meta = {
        "selected_model": resp.selected_model,
        "model_size": resp.model_size,
        "routing_reason": resp.routing_reason,
        "small_probability": round(resp.small_probability, 4),
        "big_probability": round(resp.big_probability, 4),
        "fallback_used": resp.fallback_used,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "total_tokens": resp.total_tokens,
        "classifier_latency_ms": round(resp.classifier_latency_ms, 1),
        "provider_latency_ms": round(resp.provider_latency_ms, 1),
        "total_latency_ms": round(resp.total_latency_ms, 1),
    }

    answer = f"Error: {resp.error}" if resp.error else f"{resp.answer}\n\n<sub>`{resp.selected_model}`</sub>"
    history.append({"role": "user", "content": q})
    history.append({"role": "assistant", "content": answer})
    return "", history, gr.update(value=meta, visible=classifier_mode)


def toggle_classifier(enabled: bool):
    return gr.update(visible=enabled)


def clear_thread():
    return [], [], {}


_CSS = """
body, .gradio-container {
  background: #0c0c0c !important;
  color: #ededed !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.lynx-header {
  border-bottom: 1px solid #262626;
  padding-bottom: 12px;
  margin-bottom: 8px;
}
.lynx-logo {
  color: #c8ff00;
  font-weight: 700;
  font-size: 20px;
  letter-spacing: 0.1em;
}
.lynx-sub {
  color: #888;
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
button.primary {
  background: #c8ff00 !important;
  color: #0c0c0c !important;
  font-weight: 600 !important;
  border: none !important;
}
"""

with gr.Blocks(title="LYNX — Intelligent LLM Router") as demo:
    gr.HTML(
        '<div class="lynx-header">'
        '<div class="lynx-logo">LYNX</div>'
        '<div class="lynx-sub">Lightweight Neural Yield eXchange · Intelligent LLM Router</div>'
        "</div>"
    )

    with gr.Tab("Chat"):
        saved_history = gr.BrowserState([], storage_key="lynx_hf_chat_history")

        with gr.Row():
            clf_toggle = gr.Checkbox(label="Classifier Mode", value=False)
            new_chat_btn = gr.Button("New Chat", size="sm")

        chatbot = gr.Chatbot(height=460, label="Conversation")

        with gr.Row():
            msg_box = gr.Textbox(
                placeholder="Message LYNX… (Enter to send)",
                show_label=False,
                scale=8,
                lines=1,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)

        meta_box = gr.JSON(label="Classifier & Routing Details", visible=False)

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

        clf_toggle.change(
            fn=toggle_classifier, inputs=clf_toggle, outputs=meta_box
        )
        new_chat_btn.click(
            fn=clear_thread, inputs=None, outputs=[chatbot, saved_history, meta_box]
        )

        def _chat_and_save(
            message, history, clf_mode, sys_prompt, max_tok, temp
        ):
            cleared, new_hist, meta_upd = chat_turn(
                message, history, clf_mode, sys_prompt, max_tok, temp
            )
            return cleared, new_hist, new_hist, meta_upd

        send_btn.click(
            fn=_chat_and_save,
            inputs=[msg_box, chatbot, clf_toggle, sys_in, max_tok_in, temp_in],
            outputs=[msg_box, chatbot, saved_history, meta_box],
        )
        msg_box.submit(
            fn=_chat_and_save,
            inputs=[msg_box, chatbot, clf_toggle, sys_in, max_tok_in, temp_in],
            outputs=[msg_box, chatbot, saved_history, meta_box],
        )
        demo.load(fn=lambda h: h or [], inputs=saved_history, outputs=chatbot)

    with gr.Tab("Classify"):
        cls_in = gr.Textbox(
            label="Question",
            placeholder="Test routing without calling an LLM…",
            lines=3,
        )
        cls_btn = gr.Button("Classify", variant="primary")
        cls_out = gr.JSON(label="Classification & Routing")
        cls_btn.click(fn=classify_question, inputs=cls_in, outputs=cls_out)


if __name__ == "__main__":
    demo.launch(ssr_mode=False, css=_CSS)
