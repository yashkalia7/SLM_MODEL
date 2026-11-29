# Architecture

```
 local machine (Windows, no GPU)                    Kaggle (free GPU T4 x2)                 Hugging Face (free)
 ───────────────────────────────                    ───────────────────────                 ───────────────────
 create_model.py --project finquery
  1 validate  python, CLIs, auth, disk
  2 prepare   prepare_data.py (local check)
              kaggle_notebook.py ── .ipynb ──push──▶ notebook (sources embedded)
  3 submit    kaggle kernels push --accelerator       ├ gpu_check   (fails fast if no GPU)
  4 retrieve  kaggle kernels status (poll)            ├ install     (pinned libs)
              kaggle kernels output / logs ◀──────────├ prepare_data (FinQA @ pinned commit, sha256)
              verify run_status.json == success       ├ train       (LoRA, DDP, checkpoints, time budget)
  5 evaluate  evaluate.py report (local)              ├ evaluate    (fine-tuned GPU0 ‖ base GPU1)
  6 publish   hf_publisher.py ─────────────────────────────────────────────────────────────▶ model repo
  7 deploy    hf_publisher.py ─────────────────────────────────────────────────────────────▶ GGUF repo, Space
  8 portfolio project_metadata.json                   ├ merge + gguf
                                                      └ run_status.json + manifest.json (sha256)
```

## Modules

| Path | Role | Project-specific? |
|---|---|---|
| `config.yaml` | defaults + one block per project | per project |
| `tasks/finqa.py` | dataset loading, prompt format, **safe DSL interpreter**, metrics | yes (task plugin) |
| `training/prepare_data.py` | raw splits → prompt/target JSONL + stats | generic |
| `training/train.py` | LoRA SFT with HF Trainer (loss on target only) | generic |
| `training/evaluate.py` | batched generation, scoring via task, report | generic |
| `training/export.py` | merge adapter; GGUF via llama.cpp | generic |
| `training/kaggle_notebook.py` | builds the Kaggle notebook + metadata | generic |
| `infrastructure/kaggle_runner.py` | Kaggle CLI wrapper (push, status, logs, output) | generic |
| `infrastructure/hf_publisher.py` | model card, uploads, Space deploy, secret scan | mostly generic |
| `infrastructure/portfolio_updater.py` | `project_metadata.json` | generic |
| `inference/predict.py`, `inference/app.py` | CLI and Gradio demo | task-flavoured |

## Adding a project (e.g. ClauseGuard, ScamShield)
1. Write `tasks/<task>.py` implementing `load_splits`, `raw_to_hf_record`, `to_example`, `few_shot_messages`,
   `score_prediction`, `summarize` (see `tasks/__init__.py`) and register it in `TASKS`.
2. Add `projects: <name>:` to `config.yaml` (dataset, base model, training, evaluation, publish names).
3. Add the task file to `EMBEDDED_FILES` in `training/kaggle_notebook.py`.
4. Run `python create_model.py --project <name> --smoke`, then without `--smoke`.

## Reliability and safety
- **Success is explicit.** The notebook writes `run_status.json`. The orchestrator treats a run as successful only if
  the Kaggle kernel is `COMPLETE` **and** every required stage reports `success`. Publishing additionally requires
  that the local evaluation step succeeded and that it was not a smoke run.
- **Bounded waiting.** Kaggle pushes are retried at most twice and quota errors stop immediately. Status polling has
  a hard 12.5 h deadline and tolerates 5 consecutive network errors.
- **Resumable.** Checkpoints are saved every 100 steps. The training time budget (7 h) stops and saves before
  Kaggle's 12 h limit. `--resume-training` uploads checkpoints as a private Kaggle dataset and resubmits.
  `state.json` lets any step be re-run with `--from <step>`.
- **No test leakage.** The test split is never loaded by `train.py`. Checkpoint selection uses validation loss.
  Few-shot demos for the base model come from train. `prepare_data.py` checks (question, report) overlap.
- **Secrets.** Read from env / `.env` (also `../.env`), passed to the Kaggle CLI through its environment, redacted
  from all logs, never sent to Kaggle (the notebook needs no credentials), and every upload folder is scanned for
  secret values and credential files before upload.
- **Model output is never code.** Programs are parsed by a regex grammar into whitelisted ops with literal or
  reference arguments. Limits apply to step count, program length, exponent and magnitude.
