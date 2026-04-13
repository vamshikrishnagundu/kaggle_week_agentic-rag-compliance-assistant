"""Mock frontend runner for RAG Regulators UI.

This standalone script launches the Gradio chat UI with a mock response engine,
so the interface can be previewed without requiring OpenAI credentials or an
existing FAISS index.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import gradio as gr

APP_TITLE = "⚖️ RAG Regulators"
EXAMPLE_QUESTIONS = [
    "What are the fines under GDPR?",
    "What makes an AI system high-risk under the EU AI Act?",
    "What are the four functions of the NIST AI RMF?",
    "How do the fines compare between the EU AI Act and GDPR?",
]


def format_sources(results: list[dict]) -> str:
    """Return a mock markdown-formatted source block."""
    if not results:
        return ""

    lines = ["", "---", "📚 **Sources**"]
    for r in results:
        lines.append(
            f"- **{r['source']}** — page {r['page']} "
            f"*(relevance: {r['score']:.2f})*"
        )
    return "\n".join(lines)


def mock_chat(message: str, history: list) -> tuple[list[dict], str]:
    """Return a mocked chat reply and keep the message history."""
    reply = (
        "This is a mock response to preview the UI. "
        "The real RAG answer would appear here once the backend is connected."
    )
    mock_sources = [
        {"source": "EU AI Act", "page": 12, "score": 0.92},
        {"source": "GDPR", "page": 7, "score": 0.83},
    ]
    reply_text = reply + format_sources(mock_sources)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply_text},
    ]
    return history, ""


theme = gr.themes.Soft(
    primary_hue="slate",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#f8f9fb",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e2e6ea",
    block_shadow="0 1px 4px rgba(0,0,0,0.06)",
    button_primary_background_fill="#1e3a5f",
    button_primary_background_fill_hover="#274d80",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="#eef1f6",
    button_secondary_text_color="#1e3a5f",
)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:
        gr.HTML("""
        <div style="
            display:flex; align-items:center; gap:14px;
            padding:20px 0 8px; border-bottom:2px solid #e2e6ea; margin-bottom:8px;
        ">
            <div style="font-size:2.4rem; line-height:1;">⚖️</div>
            <div>
                <h1 style="margin:0; font-size:1.6rem; font-weight:700;
                           color:#1e3a5f; letter-spacing:-0.5px;">
                    RAG Regulators
                </h1>
                <p style="margin:2px 0 0; font-size:0.85rem; color:#64748b;">
                    Grounded Q&amp;A on GDPR · EU AI Act · NIST AI RMF
                </p>
            </div>
        </div>
        """)

        chatbot = gr.Chatbot(
            label="",
            show_label=False,
            height=480,
            avatar_images=(
                None,
                "https://em-content.zobj.net/source/twitter/376/balance-scale_2696-fe0f.png",
            ),
            render_markdown=True,
        )

        with gr.Row():
            msg_box = gr.Textbox(
                placeholder="Ask a question about GDPR, the EU AI Act, or the NIST AI RMF…",
                show_label=False,
                scale=8,
                container=False,
                autofocus=True,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1, min_width=80)

        with gr.Accordion("💡 Example questions", open=False):
            gr.Examples(
                examples=EXAMPLE_QUESTIONS,
                inputs=msg_box,
                label="",
            )

        gr.HTML("""
        <p style="text-align:center; font-size:0.78rem; color:#94a3b8; margin-top:12px;">
            Answers shown are mocked for UI preview only.
        </p>
        """)

        send_btn.click(mock_chat, [msg_box, chatbot], [chatbot, msg_box])
        msg_box.submit(mock_chat, [msg_box, chatbot], [chatbot, msg_box])

    return demo


if __name__ == "__main__":
    build_ui().launch(theme=theme)
