"""Central orchestrator:  python create_model.py --project finquery

Steps (each recorded in artifacts/<run>/state.json, so re-running resumes):
  1 validate   environment, CLIs, credentials (never printed), packages, disk
  2 prepare    dataset -> training files (local check) + Kaggle notebook
  3 submit     push notebook to Kaggle (GPU T4 x2), record kernel id/version
  4 retrieve   monitor until finished, download artifacts + logs; verify run_status == success
  5 evaluate   rebuild metrics/report locally from the downloaded predictions
  6 publish    model + GGUF to the Hugging Face Hub (only after 4 and 5 succeeded)
  7 deploy     Gradio demo as a Hugging Face Space
  8 portfolio  project_metadata.json

Examples:
  python create_model.py --project finquery --smoke          # cheap end-to-end pipeline check (no publishing)
  python create_model.py --project finquery                  # full run
  python create_model.py --project finquery --from retrieve  # resume monitoring an already-submitted job
  python create_model.py --project finquery --until prepare  # only build the notebook (ready to submit)
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from infrastructure.utils import (  # noqa: E402
    State, artifacts_dir, get_credential, load_config, load_env_files, log, read_json, write_json)

STEPS = ["validate", "prepare", "submit", "retrieve", "evaluate", "publish", "deploy", "portfolio"]
SMOKE_STEPS = ["validate", "prepare", "submit", "retrieve", "evaluate"]


class StepFailed(RuntimeError):
    pass


# ---------------------------------------------------------------- step 1
def step_validate(cfg, state, args):
    problems, info = [], {}
    py = sys.version_info
    need = tuple(int(x) for x in cfg["defaults"]["min_python"].split("."))
    info["python"] = platform.python_version()
    if py[:2] < need:
        problems.append(f"Python >= {cfg['defaults']['min_python']} required (found {info['python']})")

    env_files = load_env_files(cfg)
    info["env_files"] = [Path(p).name + " (" + str(Path(p).parent.name) + ")" for p in env_files]

    for mod in ("yaml", "nbformat", "huggingface_hub", "kaggle"):
        if importlib.util.find_spec(mod) is None:  # find_spec: `import kaggle` would try to authenticate
            problems.append(f"python package '{mod}' missing -> pip install -r requirements.txt")

    # Kaggle
    from infrastructure.kaggle_runner import KaggleRunner, KaggleError

    k_user = get_credential(cfg, "kaggle_username")
    k_token = get_credential(cfg, "kaggle_token")
    if not k_user:
        problems.append("Kaggle username missing: set KAGGLE_USERNAME (name or profile URL) in .env")
    try:
        kr = KaggleRunner(k_user or "", k_token)
        info["kaggle_cli"] = kr.version()
        if not kr.check_auth():
            problems.append("Kaggle authentication failed: set KAGGLE_API_TOKEN in .env "
                            "(kaggle.com -> Settings -> API -> Generate New Token) or run `kaggle auth login`")
        else:
            info["kaggle_auth"] = "ok"
    except KaggleError as e:
        problems.append(str(e))

    # Hugging Face
    hf_token = get_credential(cfg, "hf_token")
    needs_hf = not cfg["is_smoke"]
    if not hf_token:
        (problems if needs_hf else []).append("Hugging Face token missing: set HF_TOKEN in .env (a WRITE token)")
    else:
        try:
            from huggingface_hub import HfApi

            who = HfApi(token=hf_token).whoami()
            tok = who.get("auth", {}).get("accessToken", {})
            role = tok.get("role")
            info["hf_user"] = who.get("name")
            info["hf_token_role"] = role
            if role == "read":
                problems.append("HF token is read-only; create a WRITE (or fine-grained repo.write) token")
            elif role == "fineGrained":
                scoped = {p for s in (tok.get("fineGrained") or {}).get("scoped", [])
                          if s.get("entity", {}).get("name") == who.get("name") for p in s.get("permissions", [])}
                if "repo.write" not in scoped and needs_hf:
                    problems.append("fine-grained HF token lacks repo.write on your namespace")
        except Exception as e:
            (problems if needs_hf else []).append(f"Hugging Face authentication failed ({type(e).__name__})")

    free_gb = shutil.disk_usage(ROOT).free / 2**30
    info["free_disk_gb"] = round(free_gb, 1)
    need_gb = 3 if cfg["is_smoke"] else cfg["defaults"]["min_free_disk_gb"]  # smoke skips weight downloads
    if free_gb < need_gb:
        problems.append(f"only {free_gb:.1f} GB free disk; need >= {need_gb} GB "
                        "(the full run downloads the merged model + GGUF, ~5 GB)")
    for k, v in info.items():
        log(f"  {k}: {v}")
    if problems:
        for p in problems:
            log(p, "ERROR")
        raise StepFailed("environment validation failed")
    state.set("kaggle_username", k_user)
    state.set("hf_username", info.get("hf_user"))


# ---------------------------------------------------------------- step 2
def run_config_path(cfg) -> Path:
    p = artifacts_dir(cfg) / "run_config.json"
    write_json(p, {k: v for k, v in cfg.items() if k != "defaults"})
    return p


def step_prepare(cfg, state, args):
    rc = run_config_path(cfg)
    data_dir = artifacts_dir(cfg) / "data"
    log("preparing data locally (validates download, checksums, schema, token budget)")
    r = subprocess.run([sys.executable, str(ROOT / "training" / "prepare_data.py"), "--run-config", str(rc),
                        "--out-dir", str(data_dir), "--cache-dir", str(ROOT / "artifacts" / "_cache")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**__import__("os").environ, "HF_DATASETS_DISABLE_PROGRESS_BARS": "1"})
    for line in r.stdout.splitlines():
        if line.startswith("[") and "Downloading" not in line:
            log("  " + line[:220])
    if r.returncode != 0:
        log(r.stderr[-2000:], "ERROR")
        raise StepFailed("data preparation failed")
    from training.kaggle_notebook import build_kernel

    cfg["_resume_datasets"] = state.get("resume_datasets", [])
    info = build_kernel(cfg, state.get("kaggle_username"), artifacts_dir(cfg) / "kaggle_kernel")
    state.set("kernel", info)
    log(f"notebook ready: {info['dir']}  (kernel id {info['id']})")


# ---------------------------------------------------------------- step 3
def _runner(cfg, state):
    from infrastructure.kaggle_runner import KaggleRunner

    load_env_files(cfg)
    return KaggleRunner(state.get("kaggle_username") or get_credential(cfg, "kaggle_username"),
                        get_credential(cfg, "kaggle_token"))


def step_submit(cfg, state, args):
    from infrastructure.kaggle_runner import QuotaExhausted

    kernel = state.get("kernel")
    if not kernel:
        raise StepFailed("no notebook prepared; run the prepare step first")
    sub = state.get("submission")
    if sub and sub.get("status") in ("submitted",) and not args.resubmit:
        log(f"already submitted (version {sub.get('version')}); use --resubmit to push a new run")
        return
    kr = _runner(cfg, state)
    log(f"pushing {kernel['id']} to Kaggle with accelerator {cfg['defaults']['kaggle']['accelerator']} ...")
    try:
        res = kr.push(kernel["dir"], cfg["defaults"]["kaggle"]["accelerator"],
                      max_attempts=cfg["defaults"]["kaggle"].get("max_submit_attempts", 2))
    except QuotaExhausted as e:
        log(f"Kaggle GPU quota appears exhausted: {e}", "ERROR")
        log(f"The job is ready to submit later:  python create_model.py --project {cfg['project']}"
            f"{' --smoke' if cfg['is_smoke'] else ''} --from submit", "ERROR")
        raise StepFailed("GPU quota exhausted")
    # Kaggle identifies the account by token; trust the owner in the returned URL over the configured name
    m = re.search(r"kaggle\.com/code/([^/]+)/([^/?#\s]+)", res.get("url") or "")
    if m and f"{m.group(1)}/{m.group(2)}" != kernel["id"]:
        log(f"Kaggle reports the kernel as {m.group(1)}/{m.group(2)} (configured: {kernel['id']}); "
            f"using Kaggle's value. Consider setting KAGGLE_USERNAME={m.group(1)} in .env", "WARN")
        kernel["id"] = f"{m.group(1)}/{m.group(2)}"
        state.set("kernel", kernel)
        state.set("kaggle_username", m.group(1))
    state.set("submission", {"status": "submitted", "version": res["version"], "url": res["url"],
                             "pushed_at": time.time()})
    log(f"submitted version {res['version']}: {res['url']}")


# ---------------------------------------------------------------- step 4
def step_retrieve(cfg, state, args):
    sub, kernel = state.get("submission"), state.get("kernel")
    if not sub:
        raise StepFailed("nothing submitted yet")
    kr = _runner(cfg, state)
    k = cfg["defaults"]["kaggle"]
    log(f"monitoring {kernel['id']} (poll every {k['poll_interval_sec']}s, max {k['max_wait_hours']}h) ...")
    final = kr.wait(kernel["id"], poll_sec=k["poll_interval_sec"], max_hours=k["max_wait_hours"],
                    pushed_at=sub.get("pushed_at"))
    out_dir = artifacts_dir(cfg) / "kaggle_output"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    (out_dir / "kernel_log.txt").write_text(kr.logs(kernel["id"]), encoding="utf-8")
    log(f"kernel finished with status {final}; downloading outputs ...")
    # smoke runs never publish, so skip the multi-GB weight files (their presence is checked via manifest.json)
    pattern = r"^(?!.*\.(safetensors|gguf)$).*$" if cfg["is_smoke"] else None
    try:
        kr.download_output(kernel["id"], str(out_dir), file_pattern=pattern)
    except Exception as e:
        log(f"output download failed: {e}", "WARN")
    man_path = next(iter(out_dir.rglob("manifest.json")), None)
    if man_path:
        man = read_json(man_path)
        big = [f"{m['path']} ({m['bytes'] / 2**30:.2f} GB)" for m in man if m["path"].endswith((".safetensors", ".gguf"))]
        log("remote model files: " + (", ".join(big) if big else "none"))
    rs_path = next(iter(out_dir.rglob("run_status.json")), None)
    rs = read_json(rs_path) if rs_path else {}
    state.set("remote_status", {"kernel_status": final, "run_status": rs.get("status"),
                                "failed_stage": rs.get("failed_stage"), "stages": {
                                    n: s.get("status") for n, s in rs.get("stages", {}).items()}})
    sub["status"] = "finished"
    state.set("submission", sub)
    if final != "COMPLETE" or rs.get("status") != "success":
        stage = rs.get("failed_stage")
        err = (rs.get("stages", {}).get(stage, {}) or {}).get("error", "") if stage else ""
        log(f"remote run did NOT succeed (kernel={final}, run_status={rs.get('status')}, stage={stage}) {err[-600:]}",
            "ERROR")
        if stage == "gpu_check":
            log("No GPU was attached: the weekly Kaggle GPU quota may be used up, or the account is not "
                "phone-verified. Re-run later with --from submit --resubmit.", "ERROR")
        ck = next(iter(out_dir.rglob("checkpoints")), None)
        if ck and any(ck.glob("checkpoint-*")) and stage == "train":
            log("checkpoints were saved; to resume:  python create_model.py --project "
                f"{cfg['project']} --resume-training", "ERROR")
        log(f"logs: {out_dir / 'kernel_log.txt'} and {out_dir}/**/logs/", "ERROR")
        raise StepFailed("remote training run failed")
    log("remote run succeeded: " + json.dumps(state.get("remote_status")["stages"]))


# ---------------------------------------------------------------- step 5
def step_evaluate(cfg, state, args):
    out = next(iter((artifacts_dir(cfg) / "kaggle_output").rglob("run_status.json")), None)
    if not out:
        raise StepFailed("no downloaded Kaggle outputs")
    run_root = out.parent
    preds = run_root / "predictions"
    if not preds.exists() or not any(preds.glob("finetuned_*.jsonl")):
        raise StepFailed("fine-tuned predictions missing from Kaggle output")
    eval_dir = ROOT / "evaluation" if not cfg["is_smoke"] else artifacts_dir(cfg) / "evaluation"
    r = subprocess.run([sys.executable, str(ROOT / "training" / "evaluate.py"), "report", "--run-config",
                        str(run_config_path(cfg)), "--pred-dir", str(preds), "--training-metrics",
                        str(run_root / "train" / "training_metrics.json"), "--out-dir", str(eval_dir)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        log(r.stderr[-2000:], "ERROR")
        raise StepFailed("report generation failed")
    m = read_json(eval_dir / "metrics.json")
    for label, splits in m["results"].items():
        for split, s in splits.items():
            log(f"  {label:9s} {split:10s} n={s['n']:5d} exec={s['execution_accuracy']} "
                f"num={s['numerical_accuracy']} exact={s['exact_answer_accuracy']} valid={s['program_valid_rate']}")
    if m.get("training"):
        log(f"  best validation loss: {m['training'].get('validation_loss_best')}")
    log(f"report: {eval_dir / 'evaluation_report.md'}")
    state.set("run_root", str(run_root))


# ---------------------------------------------------------------- step 6/7
def _publisher(cfg):
    from infrastructure.hf_publisher import HFPublisher

    load_env_files(cfg)
    tok = get_credential(cfg, "hf_token")
    if not tok:
        raise StepFailed("HF_TOKEN missing")
    return HFPublisher(tok, cfg)


def step_publish(cfg, state, args):
    from infrastructure.hf_publisher import HFPublisher, PublishRefused

    state.data["is_smoke"] = cfg["is_smoke"]
    try:
        metrics = HFPublisher.assert_publishable(artifacts_dir(cfg), state)
    except PublishRefused as e:
        raise StepFailed(f"publishing refused: {e}")
    pub = _publisher(cfg)
    run_root = Path(state.get("run_root"))
    training = read_json(run_root / "train" / "training_metrics.json")
    urls = state.get("urls", {})
    if cfg["export"].get("gguf"):
        urls["gguf"] = pub.publish_gguf(run_root)
    space_url = f"https://huggingface.co/spaces/{pub.repo_id('space_repo')}"
    gguf_repo = urls["gguf"].split("huggingface.co/")[-1] if urls.get("gguf") else None
    urls["model"] = pub.publish_model(run_root, metrics, training, gguf_repo, space_url)
    state.set("urls", urls)


def step_deploy(cfg, state, args):
    if not state.get("urls", {}).get("model"):
        raise StepFailed("model not published; cannot deploy demo")
    pub = _publisher(cfg)
    urls = state.get("urls", {})
    try:
        urls["space"] = pub.publish_space()
    except RuntimeError as e:
        raise StepFailed(str(e))
    state.set("urls", urls)


def step_portfolio(cfg, state, args):
    from infrastructure.portfolio_updater import write_metadata

    p = write_metadata(cfg, state)
    log(f"wrote {p}")


STEP_FUNCS = {"validate": step_validate, "prepare": step_prepare, "submit": step_submit,
              "retrieve": step_retrieve, "evaluate": step_evaluate, "publish": step_publish,
              "deploy": step_deploy, "portfolio": step_portfolio}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run; never publishes")
    ap.add_argument("--from", dest="from_step", choices=STEPS)
    ap.add_argument("--until", choices=STEPS)
    ap.add_argument("--only", choices=STEPS)
    ap.add_argument("--resubmit", action="store_true", help="push a new Kaggle run even if one was submitted")
    ap.add_argument("--resume-training", action="store_true",
                    help="upload downloaded checkpoints as a private Kaggle dataset and resubmit")
    args = ap.parse_args()

    cfg = load_config(args.project, smoke=args.smoke)
    state = State(cfg)
    load_env_files(cfg)
    steps = SMOKE_STEPS if args.smoke else STEPS
    if args.resume_training:
        ck = next(iter((artifacts_dir(cfg) / "kaggle_output").rglob("checkpoints")), None)
        if not ck:
            raise SystemExit("no downloaded checkpoints to resume from")
        kr = _runner(cfg, state)
        ds = kr.upload_resume_dataset(str(ck.parent), f"{cfg['run_name']}-resume", f"{cfg['run_name']}-resume")
        state.set("resume_datasets", [ds])
        args.from_step, args.resubmit = "prepare", True
        log(f"uploaded checkpoints as private dataset {ds}; resubmitting")
    if args.only:
        steps = [args.only]
    else:
        if args.from_step:
            steps = steps[steps.index(args.from_step):] if args.from_step in steps else []
        if args.until:
            steps = steps[: steps.index(args.until) + 1] if args.until in steps else steps
    if "validate" not in steps:
        steps = ["validate"] + steps  # credentials must always be checked/loaded

    log(f"project={cfg['project']} run={cfg['run_name']} steps={steps}")
    for name in steps:
        log(f"===== STEP {STEPS.index(name) + 1}: {name} =====")
        t0 = time.time()
        try:
            STEP_FUNCS[name](cfg, state, args)
        except Exception as e:  # StepFailed, KaggleError, network errors...
            if not isinstance(e, StepFailed) and "Kaggle" not in type(e).__name__:
                raise
            if "timed out" in str(e) and "QUEUED" in str(e):
                log("The Kaggle job never left the queue. Check kaggle.com -> 'View Active Events' for other "
                    "GPU sessions and Settings -> quota; then re-run with --from retrieve (or --from submit --resubmit).",
                    "ERROR")
            state.mark(name, "failed", error=str(e))
            log(f"step '{name}' failed: {e}", "ERROR")
            sys.exit(1)
        except KeyboardInterrupt:
            state.mark(name, "interrupted")
            log("interrupted - re-run with --from " + name + " to continue", "WARN")
            sys.exit(130)
        state.mark(name, "success", seconds=round(time.time() - t0, 1))
    log("pipeline finished: " + ", ".join(steps))
    urls = state.get("urls")
    if urls:
        for k, v in urls.items():
            log(f"  {k}: {v}")


if __name__ == "__main__":
    main()
