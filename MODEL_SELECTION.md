# Model selection

## Selected: `Qwen/Qwen2.5-1.5B-Instruct`

| | |
|---|---|
| Parameters | 1.54 B (3.1 GB in fp16 / bf16) |
| Licence | Apache-2.0 (not gated; redistribution of fine-tuned weights allowed) |
| Architecture | Decoder-only (Qwen2), 32k context, chat template |
| Fine-tuning | LoRA r=16 on all attention + MLP projections (~18 M trainable params, ~1.2%) |
| Training hardware | Kaggle free tier, 2× NVIDIA T4 16 GB (fp16 AMP over fp32 master weights, gradient checkpointing, DDP) |
| Inference hardware | Free HF CPU Space (2 vCPU / 16 GB RAM) in fp32 (~6 GB); 1 GPU ≥ 4 GB in fp16; GGUF Q8_0 (~1.6 GB) for llama.cpp / Ollama on a laptop |
| Local formats | Supported by llama.cpp `convert_hf_to_gguf.py` and Ollama (Qwen2 architecture) |

### Why
1. **Task fit.** FinQA inputs are long: median ~990 prompt tokens, p90 ~1,430, measured with this tokenizer on the
   real data. The model must read report text and tables, pick figures, and emit a short structured program.
   A decoder model with a long context and strong instruction-following/code-like output handles this directly.
2. **Size vs free compute.** 1.5B fits comfortably in a T4 for LoRA with ~2.3k-token sequences. Two epochs over 6,251
   examples are expected to finish within a single Kaggle session (12 h cap), leaving quota for evaluation.
3. **Licence.** Apache-2.0 allows publishing the merged weights on the Hub.
4. **Deployability.** It's small enough for a free CPU Space and for GGUF/Ollama on a laptop.

### Alternatives considered (licences and sizes checked on the Hub, Nov 2026)

| Model | Size | Licence | Verdict |
|---|---|---|---|
| `google/flan-t5-base` / `-large` | 0.25 B / 0.78 B | Apache-2.0 | Encoder-decoder suits short seq2seq, but it was pre-trained with 512-token inputs. FinQA contexts are 2–3× longer, so we'd have to truncate evidence or rely on a retriever. Weaker at copying numbers from tables. Rejected. |
| `Qwen/Qwen2.5-0.5B-Instruct` | 0.49 B | Apache-2.0 | Viable fallback (faster CPU demo), but noticeably weaker reasoning. Config-swappable. |
| `Qwen/Qwen3-1.7B` | 2.0 B | Apache-2.0 | Strong candidate. ~30% more compute per token and a "thinking" chat template that needs extra handling. Good next experiment (`base_model.id` in `config.yaml`). |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.54 B | Apache-2.0 | Good at DSL-style output but less general reading comprehension. Possible ablation. |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.7 B | Apache-2.0 | Viable, but weaker at maths and long context than Qwen2.5. |
| `Qwen/Qwen2.5-3B-Instruct` | 3.1 B | Qwen Research (non-Apache) | Redistribution restrictions. Rejected. |
| `meta-llama/Llama-3.2-1B-Instruct`, `google/gemma-3-1b-it` | 1.0–1.2 B | Custom, gated | Gated with custom licences. Rejected under the "permissive" requirement. |
| `microsoft/Phi-4-mini-instruct` | 3.8 B | MIT | Too slow on a free CPU Space and tight on T4 training time. |

## Output format: programs, not free-form explanations

FinQA annotates every question with a reasoning **program** in a 10-operation DSL. Our interpreter executes the
gold programs of **all 8,281 examples** to exactly the gold answers (100% agreement; see `tests/test_finqa.py`).
So the program is a complete, verifiable representation of the reasoning. Generating programs is more reliable than
free-form chain-of-thought for a 1.5B model:
- **Arithmetic is exact.** The interpreter does the maths; small LMs make arithmetic errors.
- **Reasoning stays honest.** The explanation is rendered from the executed steps, so it can't contradict the answer.
- **Errors are measurable.** Unparseable or unexecutable programs are detected and reported separately
  (*valid program rate*, *execution accuracy*) instead of producing a plausible-looking wrong answer.
- **Grounded in real annotations.** Training uses only the dataset's own programs; no explanations are fabricated.

The model **generates** the program and a separate, whitelisted interpreter **executes** it. Generated text is
never passed to `eval`/`exec`.
