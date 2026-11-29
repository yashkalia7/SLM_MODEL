"""Evaluation: generate programs, execute them safely, score, and report.

Generate predictions (GPU on Kaggle, or CPU locally with --limit):
    python training/evaluate.py generate --run-config rc.json --data data/test.jsonl \
        --model Qwen/Qwen2.5-1.5B-Instruct [--adapter out/adapter] --label finetuned \
        --out preds/finetuned_test.jsonl [--few-shot-from data/train.jsonl --few-shot 2]

Build the report from prediction files (cheap, CPU):
    python training/evaluate.py report --run-config rc.json --pred-dir preds \
        --training-metrics out/training_metrics.json --out-dir evaluation/

Metrics (see tasks/finqa.py for exact definitions):
    execution_accuracy  - executed program value == gold executed value (FinQA official style)
    numerical_accuracy  - executed value within 1% of gold (allowing x100 percentage scaling)
    exact_answer_accuracy - value equals the human-written gold answer at its precision
    program_exact_match - generated program string == gold program (normalised)
    program_valid_rate  - generated program parses and executes without error
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import get_task  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------- generate
def load_model(model_id, adapter, dtype_name, device, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype_name == "auto":
        if device == "cuda":
            major = torch.cuda.get_device_capability(0)[0]
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = getattr(torch, dtype_name)
    tok_src = adapter if adapter and os.path.exists(os.path.join(adapter, "tokenizer_config.json")) else model_id
    tok = AutoTokenizer.from_pretrained(tok_src, revision=None if tok_src == adapter else revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 attn_implementation="sdpa").to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model, tok, device, str(dtype).replace("torch.", "")


def generate(args):
    import torch

    cfg = json.load(open(args.run_config, encoding="utf-8"))
    task = get_task(cfg["task"])
    ecfg = cfg["evaluation"]
    exs = read_jsonl(args.data)
    if args.limit:
        exs = exs[: args.limit]
    shots = []
    if args.few_shot and args.few_shot_from:
        shots = task.few_shot_messages(read_jsonl(args.few_shot_from), args.few_shot)
    model, tok, device, dtype = load_model(args.model, args.adapter, args.dtype or ecfg.get("dtype", "auto"),
                                           args.device, cfg["base_model"].get("revision") if not os.path.isdir(args.model) else None)
    print(f"[eval] {args.label}: {len(exs)} examples | device={device} dtype={dtype} | few-shot demos={len(shots) // 2}",
          flush=True)

    def render(e):
        msgs = [{"role": "system", "content": e["system"]}] + shots + [{"role": "user", "content": e["prompt"]}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [render(e) for e in exs]
    order = sorted(range(len(exs)), key=lambda i: -len(prompts[i]))
    outputs = [None] * len(exs)
    bs = args.batch_size or ecfg.get("batch_size", 8)
    t0 = time.time()
    for bi in range(0, len(order), bs):
        idx = order[bi: bi + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens or ecfg.get("max_new_tokens", 128),
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            outputs[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        done = min(bi + bs, len(order))
        if (bi // bs) % 10 == 0 or done == len(order):
            print(f"[eval] {args.label}: {done}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for e, out in zip(exs, outputs):
        r = task.score_prediction(e, out)
        r["split"] = e.get("split")
        rows.append(task.make_json_safe(r))
    write_jsonl(args.out, rows)
    summ = task.summarize(rows)
    summ.update({"label": args.label, "model": args.model, "adapter": args.adapter, "dtype": dtype,
                 "few_shot": len(shots) // 2, "seconds": round(time.time() - t0, 1)})
    with open(args.out.replace(".jsonl", ".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2)
    print("[eval]", json.dumps({k: summ[k] for k in ("execution_accuracy", "numerical_accuracy",
                                                     "exact_answer_accuracy", "program_valid_rate")}), flush=True)


# ------------------------------------------------------------------- report
def _fmt_pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def report(args):
    cfg = json.load(open(args.run_config, encoding="utf-8"))
    task = get_task(cfg["task"])
    os.makedirs(args.out_dir, exist_ok=True)
    results = {}
    for fn in sorted(os.listdir(args.pred_dir)):
        if fn.endswith(".jsonl"):
            label, split = fn[:-6].rsplit("_", 1)
            rows = read_jsonl(os.path.join(args.pred_dir, fn))
            results.setdefault(label, {})[split] = {"summary": task.summarize(rows), "rows": rows}
            sp = os.path.join(args.pred_dir, fn.replace(".jsonl", ".summary.json"))
            if os.path.exists(sp):
                meta = json.load(open(sp, encoding="utf-8"))
                results[label][split]["summary"].update(
                    {k: meta.get(k) for k in ("model", "adapter", "dtype", "few_shot", "seconds")})
    if not results:
        raise SystemExit(f"no prediction files in {args.pred_dir}")
    tm = json.load(open(args.training_metrics, encoding="utf-8")) if args.training_metrics and os.path.exists(
        args.training_metrics) else {}

    metrics = {
        "project": cfg["project"],
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "base_model": cfg["base_model"]["id"],
        "dataset": cfg["dataset"]["hub_id"],
        "smoke_run": cfg.get("is_smoke", False),
        "training": {k: tm.get(k) for k in ("validation_loss_best", "validation_loss_final_model", "train_loss_final",
                                            "global_steps", "epochs_completed", "train_runtime_sec",
                                            "stopped_by_time_budget", "precision", "world_size", "gpu")} if tm else None,
        "results": {label: {split: v["summary"] for split, v in d.items()} for label, d in results.items()},
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # example predictions: successes and failures from the fine-tuned test run
    ft = results.get("finetuned", {})
    src = ft.get("test") or ft.get("validation") or next(iter(next(iter(results.values())).values()))
    rows = src["rows"]
    k = cfg["evaluation"].get("num_report_examples", 25)
    correct = [r for r in rows if r["execution_correct"]][: k // 2]
    failed = [r for r in rows if not r["execution_correct"]][: k - len(correct)]
    with open(os.path.join(args.out_dir, "example_predictions.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "finetuned/" + ("test" if ft.get("test") else "validation"),
                   "correct": correct, "failed": failed}, f, indent=2, ensure_ascii=False)

    # markdown report
    L = []
    L.append(f"# {cfg['display_name']} — Evaluation Report\n")
    L.append(f"_Generated {metrics['generated_at']}_  ")
    if cfg.get("is_smoke"):
        L.append("\n> **SMOKE RUN** — tiny subset and a few training steps; numbers are NOT meaningful.\n")
    L.append(f"\n**Base model:** `{cfg['base_model']['id']}`  \n**Dataset:** FinQA ({cfg['dataset']['hub_id']}, "
             f"source commit `{cfg['dataset']['source_commit'][:7]}`)  \n")
    L.append("Test split was used **only** for this final evaluation (no training, no checkpoint selection).\n")
    if tm:
        L.append("\n## Training\n")
        L.append(f"- Best validation loss: **{tm.get('validation_loss_best')}** ")
        L.append(f"- Steps: {tm.get('global_steps')} (epochs {tm.get('epochs_completed')}), runtime "
                 f"{round((tm.get('train_runtime_sec') or 0) / 60, 1)} min, precision {tm.get('precision')}, "
                 f"GPUs {tm.get('world_size')}")
        if tm.get("stopped_by_time_budget"):
            L.append("- ⚠️ Training was stopped early by the time budget.")
    L.append("\n## Results\n")
    L.append("| Model | Split | N | Execution acc. | Numerical acc. (±1%) | Exact answer acc. | Program exact match | Valid program rate |")
    L.append("|---|---|---|---|---|---|---|---|")
    for label in sorted(results, key=lambda x: (x != "base", x)):
        for split in ("validation", "test"):
            if split in results[label]:
                s = results[label][split]["summary"]
                name = label + (f" ({s.get('few_shot')}-shot)" if label == "base" and s.get("few_shot") else "")
                L.append(f"| {name} | {split} | {s['n']} | {_fmt_pct(s['execution_accuracy'])} | "
                         f"{_fmt_pct(s['numerical_accuracy'])} | {_fmt_pct(s['exact_answer_accuracy'])} | "
                         f"{_fmt_pct(s['program_exact_match'])} | {_fmt_pct(s['program_valid_rate'])} |")
    L.append("\nMetric definitions: *execution accuracy* = program executed by the safe interpreter returns the gold "
             "executed value (rounded to 5 dp, FinQA-style); *numerical* = within 1% allowing ×100 percentage scaling; "
             "*exact answer* = equals the human-written answer at its own precision; *valid program* = parses and "
             "executes. Execution is done by a whitelisted interpreter — model output is never `eval`'d.\n")

    src_summary = src["summary"]
    L.append("\n## Error analysis (fine-tuned model)\n")
    L.append("| Category | Count |\n|---|---|")
    for c, n in sorted(src_summary["error_categories"].items(), key=lambda x: -x[1]):
        L.append(f"| {c} | {n} |")
    L.append("\n**By number of reasoning steps**\n\n| Steps | N | Execution acc. |\n|---|---|---|")
    for kname, v in src_summary["by_steps"].items():
        L.append(f"| {kname.replace('_steps', '')} | {v['n']} | {_fmt_pct(v['execution_accuracy'])} |")
    t = src_summary["table_op_questions"]
    L.append(f"\nQuestions needing table aggregation ops: {t['n']} (execution acc. {_fmt_pct(t['execution_accuracy'])}).\n")
    errs = {}
    for r in rows:
        if r["error"]:
            key = r["error"].split(":")[0]
            errs[key] = errs.get(key, 0) + 1
    if errs:
        L.append("**Most common execution/parse errors:** " +
                 ", ".join(f"{k} ({v})" for k, v in sorted(errs.items(), key=lambda x: -x[1])[:6]) + "\n")
    L.append("\n### Sample failures\n")
    for r in failed[:8]:
        L.append(f"- **Q:** {r['question']}  \n  predicted `{r['program'] or r['generated'][:120]}` → "
                 f"{r['value']} ({r['category']}{': ' + r['error'] if r['error'] else ''})  \n"
                 f"  gold `{r['gold_program']}` → {r['gold_exe_ans']}")
    L.append("\n## Limitations\n")
    L.append("- FinQA covers S&P 500 earnings reports (1999–2019); performance on other documents is unknown.\n"
             "- The model can pick the wrong numbers from the context even when the program shape is right "
             "(`wrong_value`).\n- Long reports are truncated to the prompt budget; evidence may be cut.\n"
             "- Not suitable for real-world financial decisions. For educational and research purposes only.\n")
    with open(os.path.join(args.out_dir, "evaluation_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("[report] wrote", args.out_dir)
    print(json.dumps(metrics["results"], indent=1)[:3000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--run-config", required=True)
    g.add_argument("--data", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--adapter", default=None)
    g.add_argument("--label", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--few-shot", type=int, default=0)
    g.add_argument("--few-shot-from", default=None)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--batch-size", type=int, default=0)
    g.add_argument("--max-new-tokens", type=int, default=0)
    g.add_argument("--dtype", default=None)
    g.add_argument("--device", default="auto")
    r = sub.add_parser("report")
    r.add_argument("--run-config", required=True)
    r.add_argument("--pred-dir", required=True)
    r.add_argument("--training-metrics", default=None)
    r.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    generate(a) if a.cmd == "generate" else report(a)


if __name__ == "__main__":
    main()
