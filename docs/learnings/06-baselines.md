# 06 · Baselines: testing the model before training

**Code:** `src/slm_text2sql/inference/generator.py`, `src/slm_text2sql/eval/runner.py`
**Settings:** `configs/eval.yaml`
**Run:** `uv run python -m slm_text2sql.eval --mode zeroshot` (or `fewshot`)


## Why a baseline?

Test the AI **before** teaching it anything. Otherwise you can't prove training helped.

- "After training it scores 70%" means nothing on its own.
- "It went from **40% → 70%**" proves you improved it.

Two baselines:

1. **Zero-shot:** just ask
2. **Few-shot:** show 3 solved examples first, then ask

If fine-tuning can't beat few-shot, examples alone would have been enough. That's
worth reporting too.

## What is "the model"?

The model is just **files**, downloaded from Hugging Face:

| File | Size | What it is |
|---|---|---|
| `model.safetensors` | ~3 GB | 🧠 The brain: ~1.5 billion numbers (weights) |
| `config.json` | tiny | Blueprint: number of layers, sizes |
| `generation_config.json` | tiny | Default answer settings |
| `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json` | ~11 MB | 📖 Dictionary: text ↔ numbers, plus the chat template |

- **Format: `.safetensors`, not pickle (`.pkl`).** Loading a pickle can run hidden code,
  so a malicious model file could take over your computer. Safetensors holds only
  numbers. It's safe and fast, and it's the industry standard.
- **Downloaded automatically** the first time `from_pretrained("Qwen/...")` runs, then
  saved in `~/.cache/huggingface/hub/`. After that it loads from disk, even offline.
- **Once per machine.** Colab is a fresh machine each session, so it downloads again there.
- **After fine-tuning** we get a small **adapter** file (~20–70 MB, also safetensors)
  that holds only the changes and loads on top of the base model.

## Who does what (restaurant analogy)

| File | Role | Job |
|---|---|---|
| `prompts.py` | 🧾 Waiter | Writes the order: builds the chat (**no gold SQL during testing**) |
| `generator.py` | 👨‍🍳 Chef | Takes any chat, makes Qwen answer, times it |
| `metrics.py` | ✅ Inspector | Grades the answer against the gold SQL |
| `runner.py` | 🧑‍💼 Manager | Does waiter → chef → inspector for all 500 questions, saves results |

The chef doesn't write orders. Later, the **API** sends orders from real users to the
**same chef**. What we measure is exactly what we serve.

## `generator.py` in plain words

**Setup (once):**

1. Pick the fastest hardware: NVIDIA GPU (`cuda`) → Apple chip (`mps`) → CPU
2. Load the tokenizer and the model in **float16** (half-size numbers: half the memory,
   faster, almost no quality loss)
3. Optionally load a fine-tuned adapter on top (used after training)
4. `.eval()`: answering mode, not learning mode

**For each question:**

1. Apply the chat template (adds Qwen's markers)
2. Start the timer → model writes its answer → stop the timer
3. `do_sample=False` (**greedy**): always pick the most likely next word. No randomness,
   so the same question gives the same answer and results are repeatable.
4. `max_new_tokens=256`: a limit so it can't ramble forever
5. The output contains prompt + answer; cut off the prompt and keep only the answer

Small details:

- `@torch.inference_mode()`: not training, so skip gradient tracking (faster, less memory)
- `torch.cuda.synchronize()`: the GPU works in the background, so wait for it before
  stopping the timer. Otherwise latency numbers are wrong.

## `runner.py` in plain words

1. Load the 500 test questions
2. Few-shot: pick 3 examples from **train** (seed 42, same 3 every time, never from test)
3. Load Qwen **once**
4. For each question: build chat → answer → grade → save a record
5. Final scores: the 4 metrics, plus
   - **p50 latency**: typical answer time (half are faster)
   - **p95 latency**: slow case (95% are faster)
   - **peak GPU memory**
6. Save to `results/<mode>.json`: the summary **and every single answer**, which is
   needed for error analysis later

`--limit 3` runs only 3 questions: a quick check that everything is connected.

## First test (3 questions on my Mac): a finding

- Q1 and Q3 were correct. Q3 had no trailing `;` and still counted as an exact match,
  because `normalize()` ignores it.
- Q2, "What is the most popular art category in 'New York'?":
  - The model wrapped its SQL in ```` ```sql ```` fences, so it was **not clean**. The
    grader still removed them and ran the SQL.
  - **The gold SQL is arguably wrong.** It returns *every* category with its max views
    (`GROUP BY category`). The model returned only the top category, which actually
    answers the question.
  - So some "failures" are **label noise**, and execution accuracy slightly
    *underestimates* the model. Count these during error analysis.

## Results

| Model | Execution acc. | Valid SQL | Exact match | Clean | p95 latency |
|---|---|---|---|---|---|
| Qwen2.5-1.5B zero-shot | 60.8% | 93.2% | 21.6% | 18.6% | 3.02 s |
| Qwen2.5-1.5B few-shot (3) | 63.8% | 94.8% | 26.6% | 99.6% | 2.49 s |

500 test questions, Colab T4, greedy decoding. p50 latency: 1.16 s zero-shot, 1.00 s
few-shot. Peak GPU memory: ~3.1–3.2 GB.

## What the numbers say

1. **Exact match is far below execution accuracy** (21.6% vs 60.8%). About two-thirds of
   correct answers were worded differently from the gold SQL, so exact match badly
   underestimates the model.
2. **Zero-shot ignored "output only SQL"**: 81% of answers had ``` fences or extra text.
   `extract_sql()` rescued them for grading, but real apps would break on that output.
3. **Valid SQL is high, accuracy much lower**: most mistakes are *logic* (wrong column,
   filter, grouping), not syntax.
4. **Few-shot fixed the format almost completely** (18.6% → 99.6% clean). The model
   copies the style of the examples it sees.
5. **Few-shot barely moved accuracy** (+3.0 points). With 500 questions that's close to
   the noise level (about ±4%), so examples mostly teach *format*, not *SQL skill*.
6. **Few-shot was faster, not slower**, despite a longer prompt. Time is mostly spent
   *generating* tokens, and few-shot answers are shorter (no fences or prose). Reading
   a long prompt on a GPU is cheap; writing each new token is the expensive part.

**Why one run each is enough:** decoding is greedy (`do_sample=False`), so the model has
no randomness and a re-run gives identical answers. With random sampling you'd need
several runs and an average.

**What fine-tuning has to do now:** few-shot already solves format, so fine-tuning must
beat **63.8% execution accuracy** to be worth it. A secondary win: the fine-tuned model
needs no examples in the prompt, so prompts are shorter and cheaper.

## Interview answer

> "Before training, I measured the base model zero-shot and with 3 fixed few-shot
> examples from the training split. One generator class is shared by evaluation and
> serving, using greedy decoding for reproducibility. It loads a LoRA adapter optionally,
> so the same code evaluates base and fine-tuned models. The runner saves every
> prediction for error analysis, plus accuracy, p50/p95 latency and peak GPU memory."
