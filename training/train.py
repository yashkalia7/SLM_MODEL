"""LoRA supervised fine-tuning (prompt -> FinQA program).

Usage (single GPU / CPU):   python training/train.py --run-config rc.json --data-dir data --out-dir out
Usage (multi GPU, DDP):     torchrun --nproc_per_node=2 training/train.py ...

- Loss is computed on the target (program) tokens only.
- Detects GPU and precision at runtime (bf16 on Ampere+, fp16 on T4, fp32 on CPU).
- Checkpoints every N steps; resumable (auto-detects the latest checkpoint in
  --out-dir/checkpoints or --resume-from); stops cleanly when the time budget is hit.
- Model selection uses validation loss only (the test split is never loaded here).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print("[train]", *a, flush=True)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode(ex, tok, max_len):
    msgs = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["prompt"]}]
    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_str = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex["target"]}], tokenize=False)
    if full_str.startswith(prompt_str):
        target_str = full_str[len(prompt_str):]
    else:  # template re-renders history differently; fall back to target + eos
        target_str = ex["target"] + (tok.eos_token or "")
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_str, add_special_tokens=False)["input_ids"]
    ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return {"input_ids": ids, "labels": labels, "too_long": len(ids) > max_len}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class TimeBudget(TrainerCallback):
    def __init__(self, minutes):
        self.deadline = time.time() + minutes * 60
        self.hit = False

    def on_step_end(self, args, state, control, **kw):
        if time.time() > self.deadline and not self.hit:
            self.hit = True
            log(f"time budget reached at step {state.global_step}; saving and stopping")
            control.should_training_stop = True
            control.should_save = True
            control.should_evaluate = True
        return control


class JsonLogger(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kw):
        if is_main() and logs:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **logs}) + "\n")


def gpu_info():
    if not torch.cuda.is_available():
        return {"cuda": False}
    out = {"cuda": True, "devices": []}
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out["devices"].append({"name": p.name, "total_gb": round(p.total_memory / 2**30, 1),
                               "capability": f"{p.major}.{p.minor}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume-from", default=None, help="checkpoint dir (or parent dir) to resume from")
    ap.add_argument("--device", default="auto", help="auto|cpu")
    args = ap.parse_args()

    cfg = json.load(open(args.run_config, encoding="utf-8"))
    tcfg = cfg["training"]
    set_seed(tcfg.get("seed", 42))
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    adapter_dir = os.path.join(args.out_dir, "adapter")

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    info = gpu_info()
    log("gpu:", json.dumps(info), "| world size:", world)
    bf16 = use_cuda and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8
    fp16 = use_cuda and not bf16
    log(f"precision: {'bf16' if bf16 else 'fp16' if fp16 else 'fp32'} (AMP over fp32 master weights)")

    base = cfg["base_model"]
    tok = AutoTokenizer.from_pretrained(base["id"], revision=base.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    max_len = tcfg["max_seq_len"]
    data = {}
    for split in ("train", "validation"):
        rows = [encode(e, tok, max_len) for e in read_jsonl(os.path.join(args.data_dir, f"{split}.jsonl"))]
        dropped = sum(r["too_long"] for r in rows)
        data[split] = [r for r in rows if not r["too_long"]]
        log(f"{split}: {len(data[split])} examples ({dropped} dropped > {max_len} tokens)")

    model = AutoModelForCausalLM.from_pretrained(
        base["id"], revision=base.get("revision"), dtype=torch.float32 if not bf16 else torch.bfloat16,
        attn_implementation="sdpa")
    model.config.use_cache = False
    if tcfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model

    l = tcfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"], target_modules=l["target_modules"],
        bias="none", task_type="CAUSAL_LM"))
    if is_main():
        model.print_trainable_parameters()

    per_dev = tcfg["per_device_batch_size"]
    grad_acc = max(1, tcfg["global_batch_size"] // (per_dev * world))
    every = tcfg["eval_and_save_every_steps"]
    steps_per_epoch = math.ceil(len(data["train"]) / (per_dev * world * grad_acc))
    log(f"per-device batch {per_dev} x grad-acc {grad_acc} x world {world}; ~{steps_per_epoch} steps/epoch")

    targs = TrainingArguments(
        output_dir=ckpt_dir,
        per_device_train_batch_size=per_dev,
        per_device_eval_batch_size=per_dev,
        gradient_accumulation_steps=grad_acc,
        num_train_epochs=tcfg["epochs"],
        max_steps=tcfg.get("max_steps", -1) or -1,
        learning_rate=tcfg["learning_rate"],
        lr_scheduler_type=tcfg["lr_scheduler"],
        warmup_ratio=tcfg["warmup_ratio"],
        weight_decay=tcfg.get("weight_decay", 0.0),
        logging_steps=max(1, min(10, every // 2)),
        eval_strategy="steps",
        eval_steps=every,
        save_strategy="steps",
        save_steps=every,
        save_total_limit=tcfg.get("save_total_limit", 3),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=False,  # already enabled on the model above
        ddp_find_unused_parameters=False if world > 1 else None,
        group_by_length=True,
        length_column_name="length",
        dataloader_num_workers=2 if use_cuda else 0,
        remove_unused_columns=False,
        report_to="none",
        seed=tcfg.get("seed", 42),
        use_cpu=not use_cuda,
        save_safetensors=True,
    )

    for split in data:
        for r in data[split]:
            r["length"] = len(r["input_ids"])
            r.pop("too_long", None)

    budget = TimeBudget(tcfg.get("max_train_minutes", 600))
    trainer = Trainer(
        model=model, args=targs, train_dataset=ListDataset(data["train"]), eval_dataset=ListDataset(data["validation"]),
        data_collator=Collator(tok.pad_token_id),
        callbacks=[budget, JsonLogger(os.path.join(args.out_dir, "train_log.jsonl"))],
    )

    resume = None
    for cand in [args.resume_from, ckpt_dir]:
        if cand and os.path.isdir(cand):
            if os.path.basename(cand.rstrip("/\\")).startswith("checkpoint-"):
                resume = cand
            else:
                cks = sorted(glob.glob(os.path.join(cand, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[-1]))
                resume = cks[-1] if cks else None
            if resume:
                break
    if resume:
        log("resuming from", resume)

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    final_eval = trainer.evaluate()
    elapsed = time.time() - t0

    if is_main():
        trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
        tok.save_pretrained(adapter_dir)
        hist = trainer.state.log_history
        evals = [h for h in hist if "eval_loss" in h]
        trains = [h for h in hist if "loss" in h]
        metrics = {
            "base_model": base["id"],
            "train_examples": len(data["train"]),
            "validation_examples": len(data["validation"]),
            "global_steps": trainer.state.global_step,
            "epochs_completed": trainer.state.epoch,
            "train_runtime_sec": round(elapsed, 1),
            "train_loss_final": trains[-1]["loss"] if trains else None,
            "train_loss_mean": result.training_loss,
            "validation_loss_best": trainer.state.best_metric,
            "validation_loss_final_model": final_eval.get("eval_loss"),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "validation_loss_curve": [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in evals],
            "train_loss_curve": [{"step": h["step"], "loss": h["loss"]} for h in trains],
            "stopped_by_time_budget": budget.hit,
            "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
            "world_size": world,
            "gradient_accumulation": grad_acc,
            "gpu": info,
            "resumed_from": resume,
            "hyperparameters": tcfg,
        }
        with open(os.path.join(args.out_dir, "training_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.figure(figsize=(7, 4))
            if trains:
                plt.plot([h["step"] for h in trains], [h["loss"] for h in trains], label="train loss")
            if evals:
                plt.plot([h["step"] for h in evals], [h["eval_loss"] for h in evals], "o-", label="validation loss")
            plt.xlabel("step"), plt.ylabel("loss"), plt.legend(), plt.title("FinQuery LoRA fine-tuning")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "loss_curve.png"), dpi=120)
        except Exception as e:  # plotting is optional
            log("plot skipped:", type(e).__name__)
        log("done:", json.dumps({k: metrics[k] for k in ("global_steps", "validation_loss_best", "train_runtime_sec")}))
        if not math.isfinite(final_eval.get("eval_loss", float("nan"))):
            raise SystemExit("validation loss is not finite -> treating training as failed")


if __name__ == "__main__":
    main()
