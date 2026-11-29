"""Export: merge the LoRA adapter into the base model and (optionally) convert to GGUF.

    python training/export.py merge --run-config rc.json --adapter out/adapter --out out/merged
    python training/export.py gguf  --run-config rc.json --merged out/merged --out out/gguf --workdir /tmp

GGUF conversion uses llama.cpp's official convert_hf_to_gguf.py at a pinned tag
(Qwen2 architecture is supported by llama.cpp / Ollama). Output type q8_0 needs
no compiled binaries.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def merge(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.load(open(args.run_config, encoding="utf-8"))
    base = cfg["base_model"]
    model = AutoModelForCausalLM.from_pretrained(base["id"], revision=base.get("revision"), dtype=torch.float16)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.generation_config.do_sample = False
    for k in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, k, None)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    print("[export] merged model ->", args.out)


def gguf(args):
    cfg = json.load(open(args.run_config, encoding="utf-8"))
    ex = cfg["export"]
    repo = os.path.join(args.workdir, "llama.cpp")
    if not os.path.isdir(repo):
        subprocess.run(["git", "clone", "--depth", "1", "--branch", ex["llama_cpp_tag"],
                        "https://github.com/ggml-org/llama.cpp", repo], check=True)
    # converter deps (without touching torch/transformers already installed)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf", "numpy<3"], check=False)
    os.makedirs(args.out, exist_ok=True)
    name = f"{cfg['project']}-{ex['gguf_outtype']}.gguf".replace("_", "-").replace("-q8-0", "-Q8_0")
    out_file = os.path.join(args.out, name)
    subprocess.run([sys.executable, os.path.join(repo, "convert_hf_to_gguf.py"), args.merged,
                    "--outtype", ex["gguf_outtype"], "--outfile", out_file], check=True)
    print("[export] gguf ->", out_file, f"({os.path.getsize(out_file) / 2**30:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--run-config", required=True)
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    g = sub.add_parser("gguf")
    g.add_argument("--run-config", required=True)
    g.add_argument("--merged", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--workdir", default="/tmp")
    a = ap.parse_args()
    merge(a) if a.cmd == "merge" else gguf(a)


if __name__ == "__main__":
    main()
