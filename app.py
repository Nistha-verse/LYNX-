"""
Gradio UI entrypoint for LYNX (used by Hugging Face Spaces).
"""

import inspect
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


@_gpu_decorator
def _predict_complexity(question: str) -> dict:
    return _LYNX.predict(question)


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


@_gpu_decorator
def _run_pipeline_turn(
    q: str,
    clean_history: list[dict],
    system_prompt: str,
    max_tokens: int,
    temperature: float,
):
    pipeline = _PIPELINE or _get_pipeline()
    if pipeline is None:
        return None
    return pipeline.run(
        PipelineRequest(
            question=q,
            system_prompt=system_prompt or "You are a helpful assistant.",
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            history=clean_history,
        )
    )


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

    try:
        clean_history = [
            {
                "role": m["role"],
                "content": _extract_text(m["content"]).split("\n\n<sub>")[0],
            }
            for m in history
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]

        resp = _run_pipeline_turn(
            q, clean_history, system_prompt, max_tokens, temperature
        )
        if resp is None:
            err = (
                "GROQ_API_KEY is not set. Add it in Space Settings -> Variables "
                "and secrets to enable Chat, or use the Classify tab."
            )
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": err})
            return "", history, gr.update(
                value=classify_question(q), visible=classifier_mode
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

        answer = (
            f"Error: {resp.error}"
            if resp.error
            else f"{resp.answer}\n\n<sub>`{resp.selected_model}`</sub>"
        )
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})
        return "", history, gr.update(value=meta, visible=classifier_mode)
    except Exception as exc:
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": f"Error: {exc}"})
        return "", history, gr.update(visible=classifier_mode)


def toggle_classifier(enabled: bool):
    return gr.update(visible=enabled)


def clear_thread():
    return [], {}


_CSS = """
:root {
  --lynx-bg: #0c0c0c;
  --lynx-surface: #141414;
  --lynx-surface-2: #1c1c1c;
  --lynx-border: #262626;
  --lynx-accent: #c8ff00;
  --lynx-text: #ededed;
  --lynx-muted: #8a8a8a;
}

body, .gradio-container {
  background: var(--lynx-bg) !important;
  color: var(--lynx-text) !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  max-width: 960px !important;
  margin: 0 auto !important;
}

.lynx-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  border-bottom: 1px solid var(--lynx-border);
  padding: 14px 4px;
  margin-bottom: 10px;
}
.lynx-logo {
  color: var(--lynx-accent);
  font-weight: 800;
  font-size: 20px;
  letter-spacing: 0.12em;
  line-height: 1.1;
}
.lynx-sub {
  color: var(--lynx-muted);
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-top: 2px;
}
.lynx-pill {
  font-size: 11px;
  color: #44cc88;
  background: rgba(68, 204, 136, 0.1);
  border: 1px solid rgba(68, 204, 136, 0.3);
  padding: 4px 10px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
}

.lynx-toolbar {
  background: var(--lynx-surface) !important;
  border: 1px solid var(--lynx-border) !important;
  border-radius: 10px !important;
  padding: 6px 12px !important;
  align-items: center !important;
}

.gradio-container .panel,
.gradio-container .block {
  background: var(--lynx-surface) !important;
  border-color: var(--lynx-border) !important;
  border-radius: 12px !important;
}

.gradio-container textarea,
.gradio-container input[type="text"] {
  background: var(--lynx-bg) !important;
  color: var(--lynx-text) !important;
  border: 1px solid var(--lynx-border) !important;
  border-radius: 10px !important;
}
.gradio-container textarea:focus {
  border-color: var(--lynx-accent) !important;
}

button.primary {
  background: var(--lynx-accent) !important;
  color: #0c0c0c !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 10px !important;
}
button.primary:hover {
  opacity: 0.9 !important;
}

button.secondary {
  background: var(--lynx-surface-2) !important;
  color: var(--lynx-text) !important;
  border: 1px solid var(--lynx-border) !important;
  border-radius: 8px !important;
}

.tab-nav button.selected {
  color: var(--lynx-accent) !important;
  border-color: var(--lynx-accent) !important;
}
"""

_chatbot_kwargs: dict = {
    "height": 480,
    "show_label": False,
    "placeholder": "<strong>LYNX</strong><br>Ask anything in a continuous thread. Toggle <b>Classifier Mode</b> to inspect routing decisions.",
}
if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
    _chatbot_kwargs["type"] = "messages"

with gr.Blocks(title="LYNX — Lightweight Neural Yield eXchange") as demo:
    gr.HTML(
        '<div class="lynx-header">'
        '<div><div class="lynx-logo">LYNX</div>'
        '<div class="lynx-sub">Lightweight Neural Yield eXchange · Intelligent LLM Router</div></div>'
        '<div class="lynx-pill">● Ready</div>'
        "</div>"
    )

    with gr.Tab("Chat"):
        with gr.Row(elem_classes=["lynx-toolbar"]):
            clf_toggle = gr.Checkbox(label="Classifier Mode", value=False, scale=3)
            new_chat_btn = gr.Button("New Chat", size="sm", variant="secondary", scale=1)

        chatbot = gr.Chatbot(**_chatbot_kwargs)

        with gr.Row():
            msg_box = gr.Textbox(
                placeholder="Message LYNX… (Enter to send)",
                show_label=False,
                scale=8,
                lines=1,
                autofocus=True,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)

        meta_box = gr.JSON(label="Classifier & Routing Details", visible=False)

        with gr.Accordion("Model & Generation Settings", open=False):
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
            fn=clear_thread, inputs=None, outputs=[chatbot, meta_box]
        )
        send_btn.click(
            fn=chat_turn,
            inputs=[msg_box, chatbot, clf_toggle, sys_in, max_tok_in, temp_in],
            outputs=[msg_box, chatbot, meta_box],
        )
        msg_box.submit(
            fn=chat_turn,
            inputs=[msg_box, chatbot, clf_toggle, sys_in, max_tok_in, temp_in],
            outputs=[msg_box, chatbot, meta_box],
        )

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
