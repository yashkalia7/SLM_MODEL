"""FinQuery inference: model -> FinQA program -> safe execution -> answer bundle.

CLI examples:
    python inference/predict.py --model <hf-user>/finquery \
        --context "Revenue in 2022: $100 million. Revenue in 2023: $125 million." \
        --question "What was the percentage increase in revenue from 2022 to 2023?"

    python inference/predict.py --backend ollama --model finquery --table-file table.csv --question "..."

Output (JSON): answer, reasoning, calculation, program, execution_status.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import finqa  # noqa: E402

MAX_INPUT_CHARS = 20000
MAX_QUESTION_CHARS = 500


_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def normalize_numbers(text: str) -> str:
    """'4,820,000' -> '4820000' (FinQA's format; commas would split program arguments)."""
    return _THOUSANDS.sub("", text or "")


def _split_context(text: str) -> list:
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9$(])", text) if p.strip()]
    return parts


def validate_inputs(context: str, table: str, question: str) -> None:
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question is too long (max {MAX_QUESTION_CHARS} characters).")
    if len(context or "") + len(table or "") > MAX_INPUT_CHARS:
        raise ValueError(f"Context + table are too long (max {MAX_INPUT_CHARS} characters in total).")
    if not (context or "").strip() and not (table or "").strip():
        raise ValueError("Please provide financial context and/or a table.")


class FinQueryPredictor:
    def __init__(self, model_id: str, backend: str = "transformers", device: str = "auto",
                 ollama_url: str = "http://localhost:11434", max_prompt_tokens: int = 1900):
        self.model_id = model_id
        self.backend = backend
        self.ollama_url = ollama_url.rstrip("/")
        self.max_prompt_tokens = max_prompt_tokens
        self.tok = self.model = None
        if backend == "transformers":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = device
            dtype = torch.float16 if device == "cuda" else torch.float32
            self.tok = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
            if device == "cpu":
                torch.set_num_threads(max(1, os.cpu_count() or 1))
        elif backend != "ollama":
            raise ValueError("backend must be 'transformers' or 'ollama'")

    def build_prompt(self, context: str, table_rows: list, question: str) -> str:
        count = (lambda s: len(self.tok(s, add_special_tokens=False)["input_ids"])) if self.tok else (lambda s: len(s) // 3)
        prompt, _ = finqa.fit_prompt(_split_context(context), [], table_rows, question, count, self.max_prompt_tokens)
        return prompt

    def generate(self, user_prompt: str, max_new_tokens: int = 128) -> str:
        msgs = [{"role": "system", "content": finqa.SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
        if self.backend == "ollama":
            body = json.dumps({"model": self.model_id, "messages": msgs, "stream": False,
                               "options": {"temperature": 0, "num_predict": max_new_tokens}}).encode()
            req = urllib.request.Request(f"{self.ollama_url}/api/chat", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["message"]["content"]
        import torch

        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def predict(self, context: str, table: str, question: str) -> dict:
        validate_inputs(context, table, question)
        rows = [[normalize_numbers(c) for c in r] for r in finqa.parse_table_text(table)]
        prompt = self.build_prompt(normalize_numbers(context), rows, question.strip())
        raw = self.generate(prompt)
        program = finqa.extract_program_text(raw)
        result = finqa.explain(program, question, rows)
        result["raw_output"] = raw
        result.pop("value", None)
        return result


def main():
    ap = argparse.ArgumentParser(description="FinQuery local inference")
    ap.add_argument("--model", default=os.environ.get("FINQUERY_MODEL_ID", ""), help="HF repo id, local dir, or Ollama model name")
    ap.add_argument("--backend", choices=["transformers", "ollama"], default="transformers")
    ap.add_argument("--context", default="")
    ap.add_argument("--context-file")
    ap.add_argument("--table", default="", help="table text: rows on lines, cells separated by | , or tabs")
    ap.add_argument("--table-file")
    ap.add_argument("--question", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if not a.model:
        ap.error("--model is required (or set FINQUERY_MODEL_ID)")
    ctx = open(a.context_file, encoding="utf-8").read() if a.context_file else a.context
    tbl = open(a.table_file, encoding="utf-8").read() if a.table_file else a.table
    p = FinQueryPredictor(a.model, backend=a.backend, device=a.device)
    print(json.dumps(p.predict(ctx, tbl, a.question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
