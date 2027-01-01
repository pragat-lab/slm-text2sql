# 07 · Fine-tuning with QLoRA

**Code:** `src/slm_text2sql/training/encode.py`, `src/slm_text2sql/training/train.py`
**Settings:** `configs/train.yaml`
**Tests:** `tests/test_encode.py`
**Run (Colab GPU):** `python -m slm_text2sql.training`

> ✅ Trained and evaluated. **71.4% execution accuracy**, up from 63.8% few-shot.

## What is fine-tuning?

The model **studies the 5,000 homework problems, with their answers.** For each one:

1. It guesses the answer **one token at a time**
2. It compares each guess with the real answer
3. The size of its mistakes is the **loss** (high = many mistakes)
4. It adjusts its numbers slightly to make fewer mistakes next time

**2 epochs** = 2 passes through all 5,000. If the loss goes down, it's learning.

## Problem: 1.5 billion numbers is too many

Updating all of them needs far more memory than a free T4 GPU has.

## LoRA: "sticky notes"

- **Freeze** the original model. Don't change it at all.
- Attach small **adapter layers** and train **only those**, like adding sticky notes with
  corrections to a textbook you never edit.
- My setup: **18,464,768 trainable of 1,562,179,072 = 1.18%**
- The saved adapter is tens of MB, not 3 GB.

## QLoRA: also compress the frozen part

- Store the frozen model in **4-bit (NF4)**: ~3 GB → ~1 GB
- It still *calculates* in 16-bit (fp16) for accuracy
- The tiny precision loss barely matters because those numbers are frozen

> **QLoRA = 4-bit frozen model + small trainable LoRA adapters** → a 1.5B model trains on
> a free GPU.

## Loss masking: grade only the answer

```
system + question + <|im_start|>assistant   →  label -100 (ignored)
SELECT ... ;<|im_end|>                       →  graded
```

- `-100` is PyTorch's code for "don't grade this token"
- The model should learn to **write SQL**, not to repeat schemas and questions
- **`<|im_end|>` is graded too**, so the model learns **when to stop**. Without it,
  fine-tuned models can ramble.
- The answer is found by cutting the prompt off the full chat
  (`full[len(prompt):]`), so it works with any model's template
- Verified on all 5,000 examples: prompt tokens + answer tokens == the full chat template
- Lengths: median 166 tokens, longest 605, so a 1,024 limit cuts nothing off
- A test proves the graded tokens decode to exactly `SQL;<|im_end|>\n`

## The settings

| Setting | Value | Plain meaning |
|---|---|---|
| `lora_r` | 16 | Size of each sticky note |
| `lora_alpha` | 32 | How strongly the notes count (usually 2 × r) |
| `lora_dropout` | 0.05 | Randomly ignore 5% of notes, so it doesn't just memorize |
| target modules | all 7 per layer | `q/k/v/o` = attention (what to look at); `gate/up/down` = the "thinking" part |
| `epochs` | 2 | Two passes through the homework |
| `learning_rate` | 2e-4 | Size of each adjustment |
| batch × grad accum | 4 × 4 = 16 | Study 16 problems, then adjust once (4 fit in memory at a time) |
| steps | ~626 | 5,000 ÷ 16 ≈ 313 per epoch × 2 |
| scheduler | cosine + 20 warmup steps | Gentle start, big steps, then smaller and smaller |
| `fp16` | on | T4 doesn't support bf16 well |
| activation checkpointing | on | Recalculate instead of storing: slower, but fits in memory |
| eval / save | every 100 steps | Practice test on val (`eval_loss`), keep the last 2 checkpoints |
| `load_best_model_at_end` | on | Keep the checkpoint with the **best val loss**, not just the last |
| `report_to` | mlflow | Log loss, settings and results |

## How to tell it's working

- **Training loss goes down** ✅
- **Eval (val) loss goes down too** ✅
- Training loss down but eval loss **up** = **overfitting** (memorizing the homework).
  `load_best_model_at_end` keeps the checkpoint from before that.

## Practical details

- `--output-dir` points at Google Drive, so checkpoints survive a Colab disconnect
- `--resume` continues from the last checkpoint instead of starting over
- Padding is added per batch, and padding tokens also get label `-100`

## Results

| | Value |
|---|---|
| Training time | 51.7 min on a T4 (3,107 s, 626 steps, ~3.6 s/step) |
| Average train loss (whole run) | 0.1586 |
| Eval loss at the end (step 626) | 0.1737 |
| Best eval loss (step) | ? (in `trainer_state.json`) |
| Adapter size | 82 MB (vs ~3 GB full model) |

- `train_loss` in the last line is the **average over all steps**, not the last value.
  It includes the high loss from the start.
- Eval loss (0.174) is close to train loss (0.159), so there's **no big overfitting**.
  The model does about as well on unseen val questions as on the homework.

## Fine-tuned eval (500 test questions, T4, greedy)

| | Zero-shot | Few-shot (3) | **Fine-tuned (0 shots)** |
|---|---|---|---|
| Execution accuracy | 60.8% | 63.8% | **71.4%** |
| Valid SQL | 93.2% | 94.8% | **97.4%** |
| Exact match | 21.6% | 26.6% | **35.6%** |
| Clean output | 18.6% | 99.6% | **100%** |
| Latency p50 | 1.16 s | 1.00 s | 1.84 s |
| Latency p95 | 3.02 s | 2.49 s | 4.55 s |
| Peak GPU memory | 3.14 GB | 3.19 GB | 3.25 GB |

**What it means:**

1. **+7.6 points** of execution accuracy over the best baseline (63.8% → 71.4%), with
   **no examples in the prompt**. The model learned the task itself.
2. **100% clean output.** It learned the format, and when to stop (the graded `<|im_end|>`).
3. **Exact match jumped the most** (26.6% → 35.6%). It learned the *style* of the gold
   SQL too. That's a side effect, not the goal: execution accuracy is what counts.
4. **But it got slower** (p50 1.00 s → 1.84 s). Likely reason: the adapter is loaded
   **separately** (`PeftModel`), so every layer does extra small LoRA calculations on top of
   the base model, for every generated token. Fix to test next: **merge** the adapter into
   the base weights (`merge_and_unload`). Then it's a normal model again, with no extra cost.
   **Evidence:** the outputs are the **same length** (median 93 vs 94 characters), but each
   character takes **1.8× longer** (1.90 s vs 1.05 s per 100 characters). So it isn't
   writing more; each token costs more. That points at the adapter. **Confirmed by the
   merge below.**
5. Memory barely changed (+0.06 GB): the adapter is small.

## Merging the adapter (`training/merge.py`)

**Simple version:** copy the sticky notes into the book permanently, then throw the notes
away. You get one normal model, with nothing extra to check for every word.

Steps: load the base in **fp16** (not 4-bit, which would round the corrections away) →
attach the adapter → `merge_and_unload()` → save the model and tokenizer. The result is a
3.09 GB folder that works like any model, with no `peft` needed to run it.

| | Adapter separate | **Merged** |
|---|---|---|
| Execution accuracy | 71.4% | **71.8%** |
| Valid SQL | 97.4% | 97.6% |
| Clean output | 100% | 100% |
| Latency p50 | 1.84 s | **0.87 s** |
| Latency p95 | 4.55 s | **2.13 s** |
| Peak GPU memory | 3.25 GB | 3.14 GB |

- **About 2× faster**, and even faster than the original model with 3 examples (1.00 s),
  because there are no examples to read.
- **Accuracy unchanged.** +0.4 points = 2 questions, caused by tiny rounding differences
  when the numbers are combined. It is *not* an improvement; don't claim it as one.
- **Lesson:** measure, guess the cause, test the guess. The length-vs-time check pointed
  at the adapter, and merging proved it.

**Final model: 71.8% execution accuracy, p50 0.87 s, p95 2.13 s, 3.14 GB, on a free T4.**

### Where did it improve? (execution accuracy by question type)

| Type | n | Zero-shot | Few-shot | Fine-tuned |
|---|---|---|---|---|
| basic SQL | 256 | 74.2% | 76.6% | **81.6%** |
| aggregation | 109 | 40.4% | 46.8% | **62.4%** (+15.6) |
| single join | 73 | 58.9% | 63.0% | **67.1%** |
| subqueries | 23 | 52.2% | 52.2% | **65.2%** |
| window functions | 22 | 13.6% | 18.2% | 27.3% (still weak) |
| multiple joins | 15 | 73.3% | 60.0% | 60.0% |
| set operations | 2 | 50% | 50% | 50% |

- **Biggest gain: aggregation (+15.6 points).** `GROUP BY` questions were the largest
  weakness, and there were 1,103 of them in training.
- **Window functions are still the weakest** (27%), with only 157 training examples.
  The model often writes `GROUP BY` where the gold answer uses `OVER (PARTITION BY ...)`.
- Small groups (15, 2 questions) are too small to conclude anything: 1 question = 7–50%.

### Question by question vs few-shot

| | Count |
|---|---|
| Right in both | 296 |
| **Fixed** by fine-tuning | **61** |
| **Broken** by fine-tuning | **23** |
| Wrong in both | 120 |

The net gain is +38 questions (61 − 23 = 38 → +7.6 points). Fine-tuning isn't
strictly better: it broke 23 that few-shot got right. That's normal, and worth saying
in an interview.

### What's left (143 wrong)

- Only **13 are invalid SQL**. Almost all mistakes are *logic*, not syntax.
- **18 use `SELECT *`** where the gold answer names columns. Often the question is vague
  ("List all satellites with their launch dates…"), so the strict grading also counts.
- **Label noise** again: some gold answers are wrong or SQLite-only (e.g.
  `SELECT name, MAX(cost) FROM Cost`), and the model's better answer is graded wrong.
  The true accuracy is somewhat above 71.4%.

## Interview answer

> "I fine-tuned with QLoRA: the base model is frozen in 4-bit NF4 and only rank-16 LoRA
> adapters on all attention and MLP projections are trained, 18.5M parameters or 1.2%,
> so it fits on a free T4. I implemented loss masking myself: prompt tokens get label
> -100, so only the SQL and the end-of-turn token are graded, which teaches the model
> what to write and when to stop. Training uses an effective batch of 16, a cosine
> schedule with warmup, and evaluation every 100 steps, keeping the best checkpoint by
> validation loss. Everything is logged to MLflow."
