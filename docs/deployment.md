# Deployment and local use

## Free-tier limits and how the pipeline handles them

| Service | Limit (free) | Handling |
|---|---|---|
| Kaggle GPU | ~30 GPU-h/week (shown under Settings → Quotas); sessions ≤ 12 h; needs a phone-verified account | Full run is expected to use roughly 4–7 GPU-h. A training time budget stops and saves at 7 h. If no GPU attaches, the notebook fails fast in `gpu_check` and the orchestrator stops, telling you to re-submit later. Pushes are never retried in a loop. |
| Kaggle output | 20 GB per notebook | We write ~5 GB (merged fp16 model, GGUF, adapter, checkpoints). |
| HF Hub | Free public repos | Model + GGUF ≈ 5 GB. |
| HF Spaces | Free `cpu-basic`: 2 vCPU, 16 GB RAM; sleeps after inactivity | The 1.5B model runs in fp32 (~6 GB). Expect ~10–60 s per answer depending on input length. The first request after sleep also loads the model. |

## Run everything

```powershell
cd finquery
python -m venv ..\.venv; ..\.venv\Scripts\activate          # once
pip install -r requirements.txt
python create_model.py --project finquery --smoke              # ~25 min GPU: validates the whole pipeline
python create_model.py --project finquery                      # full run: train, evaluate, publish, deploy
```

Useful variants:

```powershell
python create_model.py --project finquery --until prepare      # just build the notebook (artifacts/finquery/kaggle_kernel)
python create_model.py --project finquery --from retrieve      # re-attach to a running/finished Kaggle job
python create_model.py --project finquery --from submit --resubmit   # submit again (e.g. after quota reset)
python create_model.py --project finquery --resume-training    # continue from downloaded checkpoints
python create_model.py --project finquery --only deploy        # redeploy the Space
```

Manual Kaggle equivalent (what `submit` does):

```powershell
kaggle kernels push -p artifacts/finquery/kaggle_kernel --accelerator NvidiaTeslaT4
kaggle kernels status <user>/finquery-training
kaggle kernels output <user>/finquery-training -p artifacts/finquery/kaggle_output
```

## Local inference

### Python (transformers)
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.57.1 accelerate==1.10.1
python inference/predict.py --model <hf-user>/finquery `
  --context "Revenue in 2022: $100 million. Revenue in 2023: $125 million." `
  --question "What was the percentage increase in revenue from 2022 to 2023?"
```
Tables go in `--table` / `--table-file`, one row per line, cells separated by `|` or tabs.

### Ollama (GGUF)
```bash
ollama run hf.co/<hf-user>/finquery-GGUF:Q8_0          # quick try (raw program output)
# or, with the FinQuery system prompt baked in:
huggingface-cli download <hf-user>/finquery-GGUF --local-dir finquery-gguf
cd finquery-gguf && ollama create finquery -f Modelfile
python inference/predict.py --backend ollama --model finquery --context "..." --question "..."
```
`predict.py --backend ollama` sends the prompt to the local Ollama server and executes the returned program with
the safe interpreter.

### llama.cpp
```bash
llama-cli -m finquery-Q8_0.gguf -sys "$(sed -n 's/^SYSTEM \"\"\"\(.*\)/\1/p' Modelfile)" -p "Context: ...\n\nTable:\n(none)\n\nQuestion: ..." -n 128 --temp 0
```

### Gradio demo locally
```powershell
$env:FINQUERY_MODEL_ID="<hf-user>/finquery"; python inference/app.py
```
