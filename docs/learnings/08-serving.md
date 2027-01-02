# 08 · Serving the model with an API

**Code:** `src/slm_text2sql/serving/` (`schemas.py`, `safety.py`, `app.py`)
**Tests:** `tests/test_serving.py` (fake model, no GPU)
**Run:** `SLM_MODEL=<merged folder> uvicorn slm_text2sql.serving.app:app --port 8000`
**Try it:** open `http://localhost:8000/docs` in a browser

## The words (restaurant version)

| Word | Simple meaning | Restaurant |
|---|---|---|
| **Training** | Teaching the model | Chef goes to cooking school |
| **Inference** | Using the model to answer one question | Chef cooks one dish |
| **Serving** | Running inference for many people, all day, at a web address | Running the restaurant |
| **API** | The "menu + waiter": what you can ask for, and how | Order at the counter, get your dish |
| **Inference engine** | Software that runs the model efficiently | The kitchen equipment |

### The engines

| Engine | What it is | Best for |
|---|---|---|
| Hugging Face `transformers` | What we use now (`model.generate`) | Learning, evals. One request at a time. |
| **vLLM** | Built for serving many users on an NVIDIA GPU | Production with a GPU |
| **llama.cpp** | Runs models on normal computers, even without a GPU | Laptops, cheap CPU servers |
| Ollama | Friendly app on top of llama.cpp | Running models on your own PC |

- **KV cache**: while writing word 50, remember the work for words 1–49 instead of redoing
  it. Already on by default. We don't write it; we know what it is.
- **Batching**: answer 10 users in one go instead of one after another (vLLM).
- **PagedAttention**: store that "remembered work" in small pages, so more users fit (vLLM).
- **GGUF**: llama.cpp's single-file, usually compressed model format.
- **Quantization**: compress the numbers (like a lower-quality photo): smaller, faster,
  slightly less accurate.

**We choose, configure and measure these. We don't write them ourselves.**

## What the API does

```
POST /generate   {"db_schema": "CREATE TABLE ...", "question": "..."}
             →   {"sql": "SELECT ...", "latency_s": 0.87}
GET  /healthz →  {"status": "ok", "model": "..."}
```

For each request:

1. **Check the request** (`schemas.py`): empty question, missing schema, or too long →
   error `422` before the model is touched.
2. **Build the prompt** with `build_messages`, the **same function as training and eval**,
   so the model sees exactly the format it learned.
3. **Ask the model** (`generator.py`, the same code the eval used). A lock lets one request
   use the GPU at a time; the others wait. This queue is what vLLM removes later.
4. **Clean the output** with `extract_sql` (removes ``` fences), same as eval.
5. **Safety check** (`safety.py`): only a single `SELECT`/`WITH` query is returned. `DROP`,
   `DELETE`, `UPDATE`, or a sneaky second statement (`SELECT 1; DROP TABLE x`) → `422`.
   Strict on purpose: better to refuse a harmless query than pass a harmful one.

## Design choices

| Choice | Why |
|---|---|
| Load the model **once** at startup (`lifespan`) | Loading takes seconds; per request would be far too slow |
| `create_app(generator=...)` | Tests pass a **fake model**: 27 tests in ~4 s, no GPU |
| Settings from environment variables (`SLM_MODEL`) | Easy to change in Docker and Kubernetes without editing code |
| `/healthz` | Kubernetes asks "are you alive and ready?" before sending traffic |
| Reuse eval's prompt + generator + cleaner | No drift between what was measured and what is served |

## Checked

- 27 tests pass (API, bad requests, harmful output blocked, safety rules).
- Real server on the Mac with the base model: `/healthz` → ok; "names of users older
  than 30" → `SELECT name FROM users WHERE age > 30;`; blank question → `422`.

## Two services: API + model server (the production way)

```
User → [FastAPI: checks, prompt, safety]  →HTTP→  [vLLM: only runs the model, on the GPU]
        cheap CPU machine                          expensive GPU machine
```

- `inference/vllm_client.py` calls vLLM's OpenAI-style endpoint (`/v1/chat/completions`)
  with the same messages, `temperature 0` (greedy, like the eval), and `max_tokens`.
- It has the **same `generate(messages)`** as the in-process generator, so the API code
  doesn't change. `VLLM_URL` set → vLLM; not set → model inside the API.
- With vLLM, the API **doesn't queue** requests (no lock). vLLM batches them itself.
- vLLM down or too slow → the API answers `503 model server unavailable` instead of
  crashing.
- `inference/types.py` holds `Generation` with no torch import, so an API that only calls
  vLLM can run on a small machine without torch.

**Why separate?** API machines are cheap and GPU machines are expensive. Each can be
scaled and updated on its own.

## Load test (`serving/loadtest.py`)

Sends test questions with 1, 8 and 32 "users" at once and measures **throughput**
(answers/second), **p50/p95 latency** (what a user waits, queue included), and **accuracy**
(graded like the eval, to prove speed didn't cost quality).

**First smoke test, Mac, model inside the API (8 questions):**

| Users at once | Answers/s | p50 wait |
|---|---|---|
| 1 | 0.78 | 1.1 s |
| 4 | 0.70 | 5.4 s |

More users = **no more answers per second, just a longer queue.** That's the lock doing
its job, and exactly what vLLM should fix.

**Real test: Colab T4, merged model, 128 test questions per level (2027-01-02).**

A = model inside the API (Hugging Face, one request at a time).
B = API calls vLLM (separate model server that batches requests).

| Users at once | A answers/s | A p50 | A p95 | B answers/s | B p50 | B p95 |
|---|---|---|---|---|---|---|
| 1 | 0.98 | 0.89 s | 2.06 s | 2.09 | 0.43 s | 0.93 s |
| 8 | 0.97 | 7.91 s | 10.69 s | 12.96 | 0.55 s | 1.05 s |
| 32 | 0.97 | 31.76 s | 36.46 s | **29.34** | 0.88 s | **1.73 s** |

Accuracy 68.0% in every row (same 128 questions), 0 errors.

What it means, in plain words:
- **A** = one cook, one dish at a time. More customers → same ~1 answer/s, longer line
  (32 users wait ~32 s).
- **B** = a cook who cooks many dishes together (batching). More customers → more answers/s,
  and the wait barely grows.
- At 32 users: **30× more throughput** (0.97 → 29.34/s) and **21× lower p95** (36.5 s → 1.7 s).
- Even with 1 user vLLM is ~2× faster (its engine is optimised for generation).
- Same accuracy → the speed-up cost nothing in quality.
- 68% (not 71.8%) because it's a 128-question subset of the 500-question test set.

Files: `results/loadtest_hf.json`, `results/loadtest_vllm.json` (kept local, not in git).

## Interview answer

> "The API is FastAPI. Requests are validated with pydantic, the model is loaded once at
> startup, and it reuses the exact prompt builder, generator and output cleaner from
> evaluation, so what I measured is what I serve. Every output goes through a read-only
> check, so it can only return a single SELECT. It has a health endpoint for Kubernetes,
> and it's tested with a fake model, so the tests run in seconds without a GPU.
> The model itself runs in vLLM as a separate service; the API calls it over its
> OpenAI-compatible endpoint. I load-tested both setups on a T4: with the model inside
> the API, throughput stayed flat at about 1 request per second and the queue grew to a
> 36-second p95 at 32 users. With vLLM it reached 29 requests per second with a 1.7-second
> p95, 30 times the throughput, at the same accuracy. That's continuous batching."
