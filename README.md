# slm-text2sql

Fine-tuning a small language model (**Qwen2.5-1.5B-Instruct**) to turn English questions into
SQL, then serving it with **vLLM** behind a **FastAPI** gateway. Everything runs on a single
free Colab T4 GPU, and every number below was measured.

## Results

**Accuracy** on a 500-question held-out test set. Each generated query is executed in SQLite
and its result compared with the gold query's result.

| Model | Execution accuracy | Valid SQL | Clean output | p95 latency (T4) |
|---|---|---|---|---|
| Base, zero-shot | 60.8% | 93.2% | 18.6% | 3.02 s |
| Base, 3-shot | 63.8% | 94.8% | 99.6% | 2.49 s |
| QLoRA fine-tuned (adapter) | 71.4% | 97.4% | 100% | 4.55 s |
| **QLoRA fine-tuned, merged** | **71.8%** | **97.6%** | **100%** | **2.13 s** |

**Serving**: 128 test questions per level, concurrent users on one T4.

| Concurrent users | In-process HF: req/s | In-process HF: p95 | vLLM: req/s | vLLM: p95 |
|---|---|---|---|---|
| 1 | 0.98 | 2.06 s | 2.09 | 0.93 s |
| 8 | 0.97 | 10.69 s | 12.96 | 1.05 s |
| 32 | 0.97 | 36.46 s | **29.34** | **1.73 s** |

At 32 users vLLM gives **30× the throughput and 21× lower p95**, with identical accuracy and
0 errors.

## What's inside

| Step | What it does | Code |
|---|---|---|
| Data | Load `gretelai/synthetic_text_to_sql` (100K rows), run every gold query in SQLite, keep the 58,184 that work, and make fixed 5,000 / 500 / 500 splits | `data/` |
| Prompts | One chat prompt builder shared by eval, training and serving (no train/serve skew) | `prompts.py` |
| Eval | Execution accuracy, valid SQL, exact match, clean output, p50/p95 latency, peak GPU memory | `eval/` |
| Training | QLoRA (4-bit NF4, LoRA r=16 on all 7 projections, 1.18% trainable), loss on the answer only, MLflow tracking, resumable checkpoints | `training/train.py` |
| Merge | Fold the LoRA adapter into the fp16 base weights, which halves latency | `training/merge.py` |
| Serving | FastAPI with pydantic validation, a read-only SQL guard, `/healthz`, and a 503 if the model server is down. The model runs in-process or in vLLM, picked by `VLLM_URL` | `serving/`, `inference/` |
| Load test | Concurrent users, throughput, p50/p95 including queue time, accuracy graded like the eval | `serving/loadtest.py` |

```
User → FastAPI (validate → prompt → safety check) → HTTP → vLLM (GPU, batching)
```

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra serve                           # install
uv run python -m slm_text2sql.data              # download, validate, split → data/
uv run python -m slm_text2sql.eval --mode fewshot --limit 20
uv run pytest                                   # tests, no GPU needed
```

Training, merging, vLLM and the load tests run on a GPU. The Colab notebook
[`notebooks/colab.ipynb`](notebooks/colab.ipynb) runs every step in order on a free T4:

```bash
python -m slm_text2sql.training --output-dir <dir>              # QLoRA fine-tune
python -m slm_text2sql.training.merge --adapter <dir>/final --output-dir merged
python -m slm_text2sql.eval --mode finetuned --model merged --name finetuned_merged
```

**Serve it:**

```bash
# model inside the API
SLM_MODEL=merged uv run uvicorn slm_text2sql.serving.app:app --port 8000

# or the API calling vLLM
vllm serve merged --served-model-name text2sql --dtype half --port 8001
VLLM_URL=http://localhost:8001 uv run uvicorn slm_text2sql.serving.app:app --port 8000
```

```bash
curl -s localhost:8000/generate -H 'content-type: application/json' -d '{
  "db_schema": "CREATE TABLE users (id INT, name TEXT, age INT);",
  "question": "Names of users older than 30"
}'
# {"sql":"SELECT name FROM users WHERE age > 30;","latency_s":0.43}
```

## Notes

Step-by-step write-ups of each stage (dataset, cleaning, splits, prompts, metrics,
baselines, fine-tuning, serving) are in [`docs/learnings/`](docs/learnings/).

## Roadmap

- [ ] Docker images and CI (ruff + pytest on every PR)
- [ ] Deploy on k3s (GPU node for vLLM)
- [ ] Tracing with Langfuse
- [ ] Bigger training set (more window-function examples, which are the weakest category at 27%)
