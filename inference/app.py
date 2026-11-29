"""FinQuery Gradio demo (Hugging Face Space, free CPU hardware).

The model id comes from the FINQUERY_MODEL_ID environment variable (set as a
Space variable by infrastructure/hf_publisher.py).
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr  # noqa: E402

from inference.predict import FinQueryPredictor  # noqa: E402

TITLE = "FinQuery — Financial Reasoning Model"
DESCRIPTION = "A compact financial reasoning model fine-tuned on the IBM FinQA dataset."
DISCLAIMER = "For educational and research purposes only. Not financial advice."
MODEL_ID = os.environ.get("FINQUERY_MODEL_ID", "")

# Illustrative examples written for this demo (not taken from the training data).
EXAMPLES = [
    ["Revenue in 2022: $100 million.\nRevenue in 2023: $125 million.", "",
     "What was the percentage increase in revenue from 2022 to 2023?"],
    ["The company reports operating results in millions of dollars.",
     "| | 2023 | 2022 |\n| net sales | 4,820 | 4,310 |\n| cost of sales | 2,950 | 2,705 |\n| operating income | 910 | 745 |",
     "What was the operating margin in 2023?"],
    ["Quarterly dividends declared per share are shown below.",
     "quarter | dividend per share\nfirst quarter | 0.42\nsecond quarter | 0.42\nthird quarter | 0.45\nfourth quarter | 0.45",
     "What was the average quarterly dividend per share?"],
]

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        if not MODEL_ID:
            raise gr.Error("FINQUERY_MODEL_ID is not configured for this Space.")
        _predictor = FinQueryPredictor(MODEL_ID, backend="transformers", device="cpu")
    return _predictor


def answer(context, table, question):
    t0 = time.time()
    try:
        out = get_predictor().predict(context or "", table or "", question or "")
    except ValueError as e:
        raise gr.Error(str(e))
    status = out["execution_status"]
    status = ("✅ executed successfully" if status == "ok" else f"⚠️ {status}") + f" · {time.time() - t0:.1f}s"
    return out["answer"] or "(no answer — the generated program could not be executed)", \
        out["reasoning"], out["calculation"], out["program"], status


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{DESCRIPTION}\n\n**{DISCLAIMER}**")
    with gr.Row():
        with gr.Column():
            context = gr.Textbox(label="Financial context", lines=6, max_length=12000,
                                 placeholder="Paste report text, one fact per line or sentence…")
            table = gr.Textbox(label="Financial table (optional)", lines=6, max_length=8000,
                               placeholder="| | 2023 | 2022 |\n| revenue | 125 | 100 |")
            question = gr.Textbox(label="Financial question", lines=2, max_length=500)
            btn = gr.Button("Ask FinQuery", variant="primary")
        with gr.Column():
            ans = gr.Textbox(label="Answer")
            reasoning = gr.Textbox(label="Reasoning", lines=5)
            calc = gr.Textbox(label="Calculation")
            program = gr.Textbox(label="Generated FinQA program")
            status = gr.Textbox(label="Execution status")
    gr.Examples(EXAMPLES, inputs=[context, table, question])
    gr.Markdown(
        "The model writes a FinQA program (e.g. `subtract(125, 100), divide(#0, 100)`); a whitelisted "
        "arithmetic interpreter executes it — model output is never run as code. Running on free CPU "
        "hardware: long inputs can take 20–60 s. The first request also loads the model.\n\n"
        f"_{DISCLAIMER}_ Dataset: FinQA (Chen et al., 2021).")
    btn.click(answer, inputs=[context, table, question], outputs=[ans, reasoning, calc, program, status],
              concurrency_limit=1)

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
