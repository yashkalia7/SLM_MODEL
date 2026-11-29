"""Write project_metadata.json for a personal portfolio website.

Only real, recorded values are written: URLs come from the pipeline state
(set after a successful publish) and metrics from evaluation/metrics.json.
Missing values are null - never placeholders that look real.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from infrastructure.utils import ROOT, read_json, write_json


def build_metadata(cfg: dict, state) -> dict:
    metrics_path = ROOT / "evaluation" / "metrics.json"
    m = read_json(metrics_path) if metrics_path.exists() else {}
    res = m.get("results", {})
    ft_test = res.get("finetuned", {}).get("test", {})
    base_test = res.get("base", {}).get("test", {})

    def pct(v):
        return None if v is None else round(100 * v, 1)

    urls = state.get("urls", {})
    return {
        "name": cfg["display_name"],
        "slug": cfg["project"],
        "description": cfg["short_description"],
        "summary": ("Fine-tuned a 1.5B-parameter LLM with LoRA to translate financial questions over report text and "
                    "tables into executable FinQA reasoning programs, executed by a safe arithmetic interpreter. "
                    "Trained remotely on Kaggle's free GPUs, orchestrated end-to-end from a local CLI, published to "
                    "the Hugging Face Hub with a public Gradio demo."),
        "base_model": cfg["base_model"]["id"],
        "method": "LoRA supervised fine-tuning (program generation + safe execution)",
        "dataset": {"name": "FinQA", "url": f"https://huggingface.co/datasets/{cfg['dataset']['hub_id']}",
                    "source": cfg["dataset"]["source_repo"], "license": cfg["dataset"]["license"]},
        "model_url": urls.get("model"),
        "gguf_url": urls.get("gguf"),
        "demo_url": urls.get("space"),
        "source_code_url": urls.get("github"),
        "metrics": {
            "test_execution_accuracy_pct": pct(ft_test.get("execution_accuracy")),
            "test_numerical_accuracy_pct": pct(ft_test.get("numerical_accuracy")),
            "test_exact_answer_accuracy_pct": pct(ft_test.get("exact_answer_accuracy")),
            "test_valid_program_pct": pct(ft_test.get("program_valid_rate")),
            "base_model_test_execution_accuracy_pct": pct(base_test.get("execution_accuracy")),
            "validation_loss_best": (m.get("training") or {}).get("validation_loss_best"),
            "test_examples": ft_test.get("n"),
        },
        "tags": cfg.get("portfolio", {}).get("tags", []),
        "stack": ["PyTorch", "Hugging Face Transformers", "PEFT/LoRA", "Kaggle CLI", "Gradio", "llama.cpp/GGUF"],
        "cost": "USD 0 (Kaggle free GPU, Hugging Face free tier)",
        "disclaimer": cfg["demo"]["disclaimer"],
        "updated_at": dt.date.today().isoformat(),
    }


def write_metadata(cfg: dict, state, path: Path = None) -> Path:
    path = Path(path or ROOT / "project_metadata.json")
    write_json(path, build_metadata(cfg, state))
    return path
