"""Download, inspect and preprocess the dataset into prompt/target JSONL files.

Usage:  python training/prepare_data.py --run-config run_config.json --out-dir data/
Runs identically on Kaggle and locally. Uses only the official splits; the test
split is processed but never used for training or model selection.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import get_task  # noqa: E402


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    cfg = json.load(open(args.run_config, encoding="utf-8"))
    task = get_task(cfg["task"])
    os.makedirs(args.out_dir, exist_ok=True)
    cache = args.cache_dir or os.path.join(args.out_dir, "_download_cache")

    raw = task.load_splits(cfg["dataset"], cache)
    records = {split: [task.raw_to_hf_record(ex) for ex in exs] for split, exs in raw.items()}

    # Inspect with Hugging Face Datasets (schema + sizes) -------------------
    try:
        from datasets import Dataset, DatasetDict

        dd = DatasetDict({
            s: Dataset.from_list([{k: (json.dumps(v) if k in ("table", "gold_inds") else v) for k, v in r.items()}
                                  for r in recs])
            for s, recs in records.items()
        })
        print(dd)
        print("features:", dd["train"].features)
    except ImportError:
        print("[warn] datasets not installed; skipping DatasetDict inspection")

    # Leakage guard: no test question/context may appear in train -------------
    train_keys = {(r["question"].strip().lower(), r["id"].split("-")[0]) for r in records["train"]}
    overlap = sum((r["question"].strip().lower(), r["id"].split("-")[0]) in train_keys for r in records["test"])
    print(f"[leakage check] test examples whose (question, report) also appear in train: {overlap}")

    # Tokeniser for length budgeting ------------------------------------------
    count_tokens = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["base_model"]["id"], revision=cfg["base_model"].get("revision"))
        count_tokens = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    except Exception as e:  # pragma: no cover
        print(f"[warn] tokenizer unavailable ({type(e).__name__}); no token-budget truncation")

    limits = cfg.get("data_limits") or {}
    stats = {"source": cfg["dataset"].get("source_repo"), "commit": cfg["dataset"].get("source_commit"),
             "test_train_overlap": overlap, "splits": {}}
    for split, recs in records.items():
        if limits.get(split):
            recs = recs[: limits[split]]
        exs = [task.to_example(r, split, cfg["prompt"], count_tokens) for r in recs]
        path = os.path.join(args.out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for e in exs:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        lens = [count_tokens(e["prompt"]) for e in exs] if count_tokens else [len(e["prompt"]) for e in exs]
        ops = Counter(op for e in exs for op in __import__("re").findall(r"([a-z_]+)\(", e["gold_program"]))
        stats["splits"][split] = {
            "n": len(exs),
            "prompt_len_unit": "tokens" if count_tokens else "chars",
            "prompt_len_median": statistics.median(lens) if lens else 0,
            "prompt_len_p90": _pct(lens, 0.9),
            "prompt_len_max": max(lens) if lens else 0,
            "truncated": sum(e["prompt_truncated"] for e in exs),
            "steps": dict(Counter(e["n_steps"] for e in exs)),
            "ops": dict(ops),
            "empty_gold_answer": sum(1 for e in exs if not e["gold_answer"].strip()),
        }
        print(f"[{split}] {stats['splits'][split]}")
    with open(os.path.join(args.out_dir, "data_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
