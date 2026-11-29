"""Generate a self-contained Kaggle notebook (+ kernel-metadata.json) from the project code.

The project's task/training sources are embedded in the notebook, so the
kernel needs no extra Kaggle datasets and the run is fully reproducible from
this repository. No credentials are embedded: the notebook only downloads a
public dataset (pinned commit + SHA-256) and a public base model.

    python training/kaggle_notebook.py --project finquery [--smoke] --username <kaggle-user>
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EMBEDDED_FILES = [
    "tasks/__init__.py",
    "tasks/finqa.py",
    "training/__init__.py",
    "training/prepare_data.py",
    "training/train.py",
    "training/evaluate.py",
    "training/export.py",
]

CELL_SETUP = r'''# 1) Runtime + GPU detection, run-status bookkeeping
import base64, datetime, glob, hashlib, json, os, shutil, subprocess, sys, time, traceback
RUN_NAME = "__RUN_NAME__"
SRC = "/tmp/finquery_src"
DATA = "/tmp/finquery_data"
OUT = "/kaggle/working/finquery_out"
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/logs", exist_ok=True)
STATUS_PATH = f"{OUT}/run_status.json"
status = {"run_name": RUN_NAME, "status": "running", "stages": {},
          "started_at": datetime.datetime.utcnow().isoformat() + "Z"}

def save_status():
    with open(STATUS_PATH, "w") as f:
        json.dump(status, f, indent=2)

class stage:
    def __init__(self, name, required=True):
        self.name, self.required = name, required
    def __enter__(self):
        self.t0 = time.time()
        status["stages"][self.name] = {"status": "running", "required": self.required}
        save_status(); print(f"\n===== STAGE {self.name} =====", flush=True)
    def __exit__(self, et, ev, tb):
        st = status["stages"][self.name]
        st["seconds"] = round(time.time() - self.t0, 1)
        if et is None:
            st["status"] = "success"
        else:
            st["status"] = "failed"; st["error"] = f"{et.__name__}: {str(ev)[-1500:]}"
            if self.required:
                status["status"] = "failed"; status["failed_stage"] = self.name
        save_status()
        return not self.required  # swallow errors of optional stages

def run(cmd, log_name, env=None):
    """Run a command, stream output to the notebook log and to OUT/logs/<log_name>."""
    print("$", " ".join(cmd), flush=True)
    with open(f"{OUT}/logs/{log_name}", "a") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, **(env or {})}, cwd=SRC)
        for line in p.stdout:
            if "it/s]" in line or "s/it]" in line:
                continue  # drop progress-bar spam
            sys.stdout.write(line); lf.write(line)
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"{cmd[:3]} exited with code {rc} (see logs/{log_name})")

with stage("gpu_check"):
    print(sys.version)
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    print(smi.stdout or smi.stderr)
    import torch
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(i)
        gpus.append({"index": i, "name": p.name, "total_gb": round(total / 2**30, 1),
                     "free_gb": round(free / 2**30, 1), "capability": f"{p.major}.{p.minor}"})
        print(f"GPU {i}: {p.name} | {free / 2**30:.1f} GB free / {total / 2**30:.1f} GB | sm_{p.major}{p.minor}")
    status["gpus"] = gpus
    N_GPUS = len(gpus)
    if N_GPUS == 0:
        raise RuntimeError("No GPU available in this Kaggle session (accelerator off or GPU quota exhausted).")
'''

CELL_INSTALL = r'''# 2) Pinned dependencies (torch comes from the Kaggle image)
with stage("install"):
    run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *__PIP__], "install.log")
    code = ("import json, torch, transformers, peft, accelerate, datasets; "
            "print(json.dumps({m.__name__: m.__version__ for m in (torch, transformers, peft, accelerate, datasets)}))")
    vers = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print(vers.stdout or vers.stderr)
    status["library_versions"] = json.loads(vers.stdout.strip().splitlines()[-1])
'''

CELL_SOURCES = r'''# 3) Project sources (embedded by training/kaggle_notebook.py) + resolved run config
with stage("write_sources"):
    FILES = __FILES__
    for rel, b64 in FILES.items():
        path = os.path.join(SRC, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(base64.b64decode(b64))
    RUN_CONFIG = __RUN_CONFIG__
    RC = f"{SRC}/run_config.json"
    with open(RC, "w") as f:
        json.dump(RUN_CONFIG, f, indent=2)
    shutil.copy(RC, f"{OUT}/run_config.json")
    print("wrote", len(FILES), "source files")
'''

CELL_PREPARE = r'''# 4) Load + inspect + preprocess FinQA (official splits; test kept for final evaluation only)
with stage("prepare_data"):
    run([sys.executable, "training/prepare_data.py", "--run-config", RC, "--out-dir", DATA,
         "--cache-dir", "/tmp/hf_dl"], "prepare_data.log", env={"HF_DATASETS_DISABLE_PROGRESS_BARS": "1"})
    shutil.copy(f"{DATA}/data_stats.json", f"{OUT}/data_stats.json")
'''

CELL_TRAIN = r'''# 5) LoRA fine-tuning (DDP across all GPUs), resumable from attached checkpoints
with stage("train"):
    resume = sorted(glob.glob("/kaggle/input/*/**/checkpoints", recursive=True))
    extra = ["--resume-from", resume[0]] if resume else []
    if resume:
        print("found checkpoints to resume from:", resume[0])
    env = {"TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    script = ["training/train.py", "--run-config", RC, "--data-dir", DATA, "--out-dir", f"{OUT}/train", *extra]
    if N_GPUS > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={N_GPUS}", *script]
    else:
        cmd = [sys.executable, *script]
    run(cmd, "train.log", env=env)
    tm = json.load(open(f"{OUT}/train/training_metrics.json"))
    status["training"] = {k: tm[k] for k in ("global_steps", "validation_loss_best", "train_runtime_sec",
                                             "stopped_by_time_budget")}
    print(status["training"])
'''

CELL_EVAL = r'''# 6) Evaluation: fine-tuned vs base model on validation + test (one GPU each, in parallel)
with stage("evaluate"):
    EVAL = RUN_CONFIG["evaluation"]
    preds = f"{OUT}/predictions"; os.makedirs(preds, exist_ok=True)
    base_id = RUN_CONFIG["base_model"]["id"]
    def jobs_for(label):
        cmds = []
        for split in EVAL["splits"]:
            c = [sys.executable, "training/evaluate.py", "generate", "--run-config", RC,
                 "--data", f"{DATA}/{split}.jsonl", "--model", base_id, "--label", label,
                 "--out", f"{preds}/{label}_{split}.jsonl"]
            if label == "finetuned":
                c += ["--adapter", f"{OUT}/train/adapter"]
            else:
                c += ["--few-shot", str(EVAL.get("base_few_shot", 0)), "--few-shot-from", f"{DATA}/train.jsonl"]
            cmds.append(c)
        return cmds
    labels = ["finetuned"] + (["base"] if EVAL.get("compare_base_model") else [])
    procs = []
    for i, label in enumerate(labels):
        gpu = str(i % max(1, N_GPUS))
        script = " && ".join(" ".join(f"'{a}'" for a in c) for c in jobs_for(label))
        logf = open(f"{OUT}/logs/eval_{label}.log", "w")
        p = subprocess.Popen(["bash", "-c", script], cwd=SRC, stdout=logf, stderr=subprocess.STDOUT,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        procs.append((label, p, logf))
        if N_GPUS < 2:
            p.wait()  # single GPU: run sequentially
    failed = []
    for label, p, logf in procs:
        rc = p.wait(); logf.close()
        print(f"--- eval {label} (exit {rc}) ---")
        print("".join(open(f"{OUT}/logs/eval_{label}.log").readlines()[-12:]))
        if rc != 0:
            failed.append(label)
    if "finetuned" in failed:
        raise RuntimeError("fine-tuned model evaluation failed")
    if failed:
        status["base_eval_failed"] = True

with stage("report"):
    run([sys.executable, "training/evaluate.py", "report", "--run-config", RC, "--pred-dir", f"{OUT}/predictions",
         "--training-metrics", f"{OUT}/train/training_metrics.json", "--out-dir", f"{OUT}/evaluation"], "report.log")
'''

CELL_EXPORT = r'''# 7) Export: merged fp16 model (+ GGUF for llama.cpp / Ollama, optional)
with stage("merge"):
    run([sys.executable, "training/export.py", "merge", "--run-config", RC, "--adapter", f"{OUT}/train/adapter",
         "--out", f"{OUT}/merged"], "export.log")
if RUN_CONFIG["export"].get("gguf"):
    with stage("gguf", required=False):
        run([sys.executable, "training/export.py", "gguf", "--run-config", RC, "--merged", f"{OUT}/merged",
             "--out", f"{OUT}/gguf", "--workdir", "/tmp"], "gguf.log")
'''

CELL_FINAL = r'''# 8) Finalise: manifest with checksums + overall status (local runner trusts ONLY this file)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = []
for p in sorted(glob.glob(f"{OUT}/**/*", recursive=True)):
    if os.path.isfile(p) and "/checkpoints/" not in p and not p.endswith("run_status.json"):
        manifest.append({"path": os.path.relpath(p, OUT), "bytes": os.path.getsize(p), "sha256": sha256(p)})
with open(f"{OUT}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
required_ok = all(s["status"] == "success" for s in status["stages"].values() if s.get("required"))
status["status"] = "success" if required_ok and status["status"] != "failed" else "failed"
status["finished_at"] = datetime.datetime.utcnow().isoformat() + "Z"
save_status()
print(json.dumps(status, indent=2))
if status["status"] != "success":
    raise SystemExit("Run FAILED - see run_status.json and logs/")
'''


def _encode_sources() -> dict:
    out = {}
    for rel in EMBEDDED_FILES:
        out[rel] = base64.b64encode((ROOT / rel).read_bytes()).decode("ascii")
    return out


def kernel_slug(cfg: dict) -> str:
    return f"{cfg['run_name']}-training"


def build_kernel(cfg: dict, username: str, out_dir: Path) -> dict:
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = kernel_slug(cfg)
    run_cfg = {k: v for k, v in cfg.items() if k != "defaults"}
    pip = cfg["defaults"]["kaggle"]["pip_packages"]

    def fill(src: str) -> str:
        return (src.replace("__RUN_NAME__", cfg["run_name"])
                .replace("__PIP__", json.dumps(pip))
                .replace("__FILES__", json.dumps(_encode_sources()))
                .replace("__RUN_CONFIG__", repr(json.loads(json.dumps(run_cfg)))))

    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells = [
        new_markdown_cell(
            f"# {cfg['display_name']} — training run `{cfg['run_name']}`\n\n"
            f"Auto-generated by `training/kaggle_notebook.py`; do not edit by hand.\n\n"
            f"Base model: `{cfg['base_model']['id']}` · Dataset: FinQA (`{cfg['dataset']['hub_id']}`, "
            f"commit `{cfg['dataset']['source_commit'][:7]}`) · Method: LoRA program generation.\n\n"
            "Outputs (in `/kaggle/working/finquery_out`): adapter, merged model, GGUF, predictions, metrics, "
            "logs and `run_status.json` (the local orchestrator only trusts `status == success`)."),
        new_code_cell(fill(CELL_SETUP)),
        new_code_cell(fill(CELL_INSTALL)),
        new_code_cell(fill(CELL_SOURCES)),
        new_code_cell(fill(CELL_PREPARE)),
        new_code_cell(fill(CELL_TRAIN)),
        new_code_cell(fill(CELL_EVAL)),
        new_code_cell(fill(CELL_EXPORT)),
        new_code_cell(fill(CELL_FINAL)),
    ]
    nb_name = f"{slug}.ipynb"
    nbformat.write(nb, str(out_dir / nb_name))

    kcfg = cfg["defaults"]["kaggle"]
    meta = {
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": str(kcfg.get("is_private", True)).lower(),
        "enable_gpu": "true",
        "enable_internet": str(kcfg.get("enable_internet", True)).lower(),
        "machine_shape": kcfg.get("accelerator", "NvidiaTeslaT4"),
        "dataset_sources": list(cfg.get("_resume_datasets", [])),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"dir": str(out_dir), "slug": slug, "id": meta["id"], "notebook": nb_name}


def main():
    from infrastructure.utils import artifacts_dir, load_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="finquery")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--username", required=True)
    a = ap.parse_args()
    cfg = load_config(a.project, smoke=a.smoke)
    info = build_kernel(cfg, a.username, artifacts_dir(cfg) / "kaggle_kernel")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
