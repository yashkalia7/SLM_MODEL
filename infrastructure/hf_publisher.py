"""Publish model, GGUF and demo Space to the Hugging Face Hub.

Auth: token from the environment (HF_TOKEN / hf_token in .env) - never hardcoded,
never printed. Publishing is refused unless the training run AND the evaluation
completed successfully (and never for smoke runs).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi

from infrastructure.utils import ROOT, _SECRETS, log, read_json

FORBIDDEN_NAMES = {".env", "kaggle.json", "access_token", "credentials.json", "state.json", "token"}
TEXT_EXT = {".json", ".md", ".txt", ".py", ".yaml", ".yml", ".jinja", ".jsonl", ".log", ""}


class PublishRefused(RuntimeError):
    pass


def scan_for_secrets(folder: Path) -> None:
    """Refuse to upload credential files or any file containing a known secret."""
    for p in Path(folder).rglob("*"):
        if not p.is_file():
            continue
        if p.name.lower() in FORBIDDEN_NAMES or p.suffix.lower() in {".pem", ".key"}:
            raise PublishRefused(f"refusing to upload credential-like file: {p.name}")
        if p.suffix.lower() in TEXT_EXT and p.stat().st_size < 50 * 2**20:
            text = p.read_text(encoding="utf-8", errors="ignore")
            for s in _SECRETS:
                if s and s in text:
                    raise PublishRefused(f"secret value found in {p.name}; aborting upload")
            if "hf_" in text and __import__("re").search(r"\bhf_[A-Za-z0-9]{30,}\b", text):
                raise PublishRefused(f"something that looks like a HF token is in {p.name}; aborting")


def _fmt(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


class HFPublisher:
    def __init__(self, token: str, cfg: dict):
        self.api = HfApi(token=token)
        self.token = token
        self.cfg = cfg
        who = self.api.whoami()
        self.username = who["name"]

    def repo_id(self, key: str) -> str:
        return f"{self.username}/{self.cfg['publish'][key]}"

    # --------------------------------------------------------------- checks
    @staticmethod
    def assert_publishable(run_dir: Path, state) -> dict:
        if state.get("is_smoke"):
            raise PublishRefused("smoke runs are never published")
        rs_path = next(iter((run_dir / "kaggle_output").rglob("run_status.json")), None)
        if not rs_path:
            raise PublishRefused("no run_status.json from Kaggle - training did not finish")
        rs = read_json(rs_path)
        if rs.get("status") != "success":
            raise PublishRefused(f"Kaggle run status is '{rs.get('status')}', not success")
        if not state.step_done("retrieve") or not state.step_done("evaluate"):
            raise PublishRefused("training retrieval and evaluation must both succeed before publishing")
        metrics = ROOT / "evaluation" / "metrics.json"
        if not metrics.exists():
            raise PublishRefused("evaluation/metrics.json missing")
        m = read_json(metrics)
        if m.get("smoke_run"):
            raise PublishRefused("evaluation metrics come from a smoke run")
        return m

    # ----------------------------------------------------------- model card
    def model_card(self, metrics: dict, training: dict, gguf_repo: Optional[str], space_url: Optional[str]) -> str:
        c = self.cfg
        repo = self.repo_id("model_repo")
        res = metrics.get("results", {})
        rows = []
        for label in ("base", "finetuned"):
            for split in ("validation", "test"):
                s = res.get(label, {}).get(split)
                if s:
                    name = "FinQuery (fine-tuned)" if label == "finetuned" else f"{c['base_model']['id']} ({s.get('few_shot', 0)}-shot)"
                    rows.append(f"| {name} | {split} | {s['n']} | {_fmt(s['execution_accuracy'])} | "
                                f"{_fmt(s['numerical_accuracy'])} | {_fmt(s['exact_answer_accuracy'])} | "
                                f"{_fmt(s['program_valid_rate'])} |")
        t = c["training"]
        tags = "\n".join(f"- {x}" for x in c["publish"]["tags"])
        return f"""---
license: {c['publish']['license']}
base_model: {c['base_model']['id']}
datasets:
- {c['dataset']['hub_id']}
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
{tags}
---

# FinQuery — Financial Reasoning Model

{c['short_description']}

FinQuery reads a financial report excerpt (text + table) and a question, and writes a **FinQA reasoning
program** such as `subtract(125, 100), divide(#0, 100)`. The program is executed by a small, whitelisted
arithmetic interpreter (`finqa_interpreter.py` in this repo — never Python `eval`), which returns the
answer, step-by-step reasoning and the calculation.

> ⚠️ **For educational and research purposes only. Not financial advice.** The model makes mistakes
> (see the error analysis below) and must not be used for real-world financial decisions.

- **Base model:** [`{c['base_model']['id']}`](https://huggingface.co/{c['base_model']['id']}) ({c['base_model']['params']} parameters, {c['base_model']['license']})
- **Fine-tuning:** LoRA (r={t['lora']['r']}, alpha={t['lora']['alpha']}, dropout={t['lora']['dropout']}, all attention + MLP projections), merged into the base weights (fp16). The raw adapter is in `adapter/`.
- **Dataset:** FinQA ({c['dataset']['hub_id']}; original release {c['dataset']['source_repo']}, commit `{c['dataset']['source_commit'][:7]}`)
- **Demo:** {space_url or 'n/a'}
- **GGUF / Ollama:** {('https://huggingface.co/' + gguf_repo) if gguf_repo else 'n/a'}

## Results

Test split used only once, for this final evaluation (checkpoint selection used validation loss).

| Model | Split | N | Execution acc. | Numerical acc. (±1%) | Exact answer acc. | Valid program |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

- *Execution accuracy*: the executed program's value equals the gold executed value (FinQA-style, 5 dp).
- *Numerical accuracy*: within 1% of gold (allowing ×100 percentage scaling).
- *Exact answer*: equals the human-written answer at its own precision.
- *Valid program*: parses and executes without error.

Best validation loss: {training.get('validation_loss_best')} · steps: {training.get('global_steps')} ·
training time: {round((training.get('train_runtime_sec') or 0) / 60)} min on {', '.join(d['name'] for d in (training.get('gpu') or {}).get('devices', [])) or 'GPU'} (Kaggle, free tier).
Full report: `evaluation_report.md`.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
import importlib.util

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)

# safe interpreter shipped with the model
spec = importlib.util.spec_from_file_location("finqa", hf_hub_download(repo, "finqa_interpreter.py"))
finqa = importlib.util.module_from_spec(spec); spec.loader.exec_module(finqa)

context = ["Revenue in 2022: $100 million", "Revenue in 2023: $125 million"]
question = "What was the percentage increase in revenue from 2022 to 2023?"
messages = [{{"role": "system", "content": finqa.SYSTEM_PROMPT}},
            {{"role": "user", "content": finqa.build_user_prompt(context, [], question)}}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
out = model.generate(inputs, max_new_tokens=128, do_sample=False)
program = finqa.extract_program_text(tok.decode(out[0, inputs.shape[1]:], skip_special_tokens=True))
print(finqa.explain(program, question))   # answer, reasoning, calculation, execution_status
```

Tables are passed as a list of rows, e.g. `[["", "2023", "2022"], ["revenue", "125", "100"]]`.

## Training details

- Objective: supervised fine-tuning on (system + context + table + question) → `Program: <gold FinQA program>`;
  loss on the program tokens only. Programs are the dataset's own annotations — no synthetic examples.
- Data: {training.get('train_examples', 'n/a')} training / {training.get('validation_examples', 'n/a')} validation examples; contexts longer than
  {c['prompt']['max_prompt_tokens']} tokens are trimmed (training keeps the annotated evidence sentences; evaluation does not use annotations).
- Hyper-parameters: {t['epochs']} epochs, lr {t['learning_rate']} ({t['lr_scheduler']}, warmup {t['warmup_ratio']}), effective batch {t['global_batch_size']},
  max sequence {t['max_seq_len']}, gradient checkpointing, mixed precision ({training.get('precision')}).
- Base-model comparison uses {c['evaluation']['base_few_shot']} few-shot demonstrations from the training split.

## Limitations

- FinQA covers earnings reports of S&P 500 companies (1999–2019); other domains, languages or formats are untested.
- Typical failure modes: selecting the wrong figure, wrong sign/direction of a change, percent vs. absolute confusion.
- Long documents are truncated; FinQA's original systems use a retriever, this model reads the (trimmed) context directly.
- Program execution guarantees arithmetic is done correctly, not that the right numbers were chosen.

## Licence and attribution

- Model weights: {c['publish']['license']} (inherits from the base model, {c['base_model']['license']}).
- Dataset: FinQA by Chen et al. (EMNLP 2021) — {c['dataset']['license']}. Please cite:

```bibtex
@inproceedings{{chen2021finqa,
  title={{FinQA: A Dataset of Numerical Reasoning over Financial Data}},
  author={{Chen, Zhiyu and Chen, Wenhu and Smiley, Charese and Shah, Sameena and Borova, Iana and Langdon, Dylan and Moussa, Reema and Beane, Matt and Huang, Ting-Hao and Routledge, Bryan R and Wang, William Yang}},
  booktitle={{Proceedings of EMNLP 2021}},
  pages={{3697--3711}},
  year={{2021}}
}}
```
"""

    # -------------------------------------------------------------- uploads
    def publish_model(self, out_dir: Path, metrics: dict, training: dict, gguf_repo: Optional[str],
                      space_url: Optional[str]) -> str:
        repo = self.repo_id("model_repo")
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            for p in (out_dir / "merged").iterdir():
                shutil.copy2(p, stage / p.name)
            shutil.copytree(out_dir / "train" / "adapter", stage / "adapter")
            shutil.copy2(ROOT / "tasks" / "finqa.py", stage / "finqa_interpreter.py")
            for f in ("metrics.json", "evaluation_report.md", "example_predictions.json"):
                if (ROOT / "evaluation" / f).exists():
                    shutil.copy2(ROOT / "evaluation" / f, stage / f)
            if (out_dir / "train" / "loss_curve.png").exists():
                shutil.copy2(out_dir / "train" / "loss_curve.png", stage / "loss_curve.png")
            (stage / "README.md").write_text(self.model_card(metrics, training, gguf_repo, space_url), encoding="utf-8")
            scan_for_secrets(stage)
            self.api.create_repo(repo, repo_type="model", private=self.cfg["defaults"]["publish"]["private"], exist_ok=True)
            self.api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(stage),
                                   commit_message="FinQuery: fine-tuned model, adapter, card and evaluation")
        url = f"https://huggingface.co/{repo}"
        log(f"model published: {url}")
        return url

    def publish_gguf(self, out_dir: Path) -> Optional[str]:
        ggufs = sorted((out_dir / "gguf").glob("*.gguf")) if (out_dir / "gguf").exists() else []
        if not ggufs:
            log("no GGUF file produced - skipping GGUF repo", "WARN")
            return None
        repo = self.repo_id("gguf_repo")
        gguf = ggufs[0]
        from tasks import finqa

        system = finqa.SYSTEM_PROMPT.replace('"""', "'''")
        modelfile = (f"FROM ./{gguf.name}\n"
                     f'SYSTEM """{system}"""\n'
                     "PARAMETER temperature 0\nPARAMETER num_ctx 4096\nPARAMETER stop <|im_end|>\n")
        readme = f"""---
license: {self.cfg['publish']['license']}
base_model: {self.repo_id('model_repo')}
tags: [gguf, llama.cpp, ollama, finance, finqa]
---

# FinQuery GGUF ({gguf.stem.split('-')[-1]})

GGUF export of [{self.repo_id('model_repo')}](https://huggingface.co/{self.repo_id('model_repo')}) for llama.cpp and Ollama
(converted with llama.cpp `convert_hf_to_gguf.py`, tag `{self.cfg['export']['llama_cpp_tag']}`).
For educational and research purposes only. Not financial advice.

## Ollama

```bash
ollama run hf.co/{repo}:{gguf.stem.split('-')[-1]}
```
or with the bundled `Modelfile` (sets the FinQuery system prompt):
```bash
huggingface-cli download {repo} --local-dir finquery-gguf && cd finquery-gguf
ollama create finquery -f Modelfile && ollama run finquery
```

Send the user message in this format (the reply is `Program: ...`, execute it with
`finqa_interpreter.py` from the main repo or `python inference/predict.py --backend ollama ...`):

```
Context:
<report sentences>

Table:
<row> | <cell> | <cell>

Question: <question>
```

## llama.cpp

```bash
llama-cli -m {gguf.name} -sys "<system prompt from Modelfile>" -p "<user message>" -n 128 --temp 0
```
"""
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "Modelfile").write_text(modelfile, encoding="utf-8")
            (stage / "README.md").write_text(readme, encoding="utf-8")
            scan_for_secrets(stage)
            self.api.create_repo(repo, repo_type="model", private=self.cfg["defaults"]["publish"]["private"], exist_ok=True)
            self.api.upload_folder(repo_id=repo, folder_path=str(stage), commit_message="Modelfile + README")
            self.api.upload_file(repo_id=repo, path_or_fileobj=str(gguf), path_in_repo=gguf.name,
                                 commit_message=f"Add {gguf.name}")
        url = f"https://huggingface.co/{repo}"
        log(f"GGUF published: {url}")
        return url

    def publish_space(self, wait_minutes: int = 30) -> str:
        d = self.cfg["demo"]
        repo = self.repo_id("space_repo")
        model_repo = self.repo_id("model_repo")
        readme = f"""---
title: FinQuery
emoji: 📊
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: {d['gradio_version']}
python_version: "{d['python_version']}"
app_file: app.py
pinned: false
license: {self.cfg['publish']['license']}
models:
- {model_repo}
datasets:
- {self.cfg['dataset']['hub_id']}
short_description: Financial reasoning over reports with FinQA programs
---

# {d['title']}

{d['description']} Model: [{model_repo}](https://huggingface.co/{model_repo}).

{d['disclaimer']}
"""
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            shutil.copy2(ROOT / "inference" / "app.py", stage / "app.py")
            (stage / "inference").mkdir()
            shutil.copy2(ROOT / "inference" / "predict.py", stage / "inference" / "predict.py")
            (stage / "inference" / "__init__.py").write_text("", encoding="utf-8")
            (stage / "tasks").mkdir()
            shutil.copy2(ROOT / "tasks" / "finqa.py", stage / "tasks" / "finqa.py")
            shutil.copy2(ROOT / "tasks" / "__init__.py", stage / "tasks" / "__init__.py")
            shutil.copy2(ROOT / "inference" / "space_requirements.txt", stage / "requirements.txt")
            (stage / "README.md").write_text(readme, encoding="utf-8")
            scan_for_secrets(stage)
            self.api.create_repo(repo, repo_type="space", space_sdk="gradio",
                                 private=self.cfg["defaults"]["publish"]["private"], exist_ok=True)
            self.api.add_space_variable(repo, "FINQUERY_MODEL_ID", model_repo)
            self.api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(stage),
                                   commit_message="FinQuery Gradio demo")
        url = f"https://huggingface.co/spaces/{repo}"
        log(f"Space uploaded: {url} - waiting for build")
        deadline = time.time() + wait_minutes * 60
        stage_name = None
        while time.time() < deadline:
            rt = self.api.get_space_runtime(repo)
            if rt.stage != stage_name:
                stage_name = rt.stage
                log(f"Space stage: {stage_name}")
            if stage_name == "RUNNING":
                return url
            if stage_name in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
                raise RuntimeError(f"Space failed to start ({stage_name}); see logs at {url}?logs=container")
            time.sleep(30)
        raise RuntimeError(f"Space did not reach RUNNING within {wait_minutes} min (last stage {stage_name})")
