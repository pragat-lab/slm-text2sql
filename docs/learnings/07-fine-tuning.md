# 07 · Fine-tuning with QLoRA

**Code:** `src/slm_text2sql/training/encode.py`, `src/slm_text2sql/training/train.py`
**Settings:** `configs/train.yaml`
**Tests:** `tests/test_encode.py`
**Run (Colab GPU):** `python -m slm_text2sql.training`

> 🚧 In progress. Training results get filled in after the Colab run.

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
| Training time | ? |
| Final train loss | ? |
| Best eval loss (step) | ? |
| Adapter size | ? |

## Interview answer

> "I fine-tuned with QLoRA: the base model is frozen in 4-bit NF4 and only rank-16 LoRA
> adapters on all attention and MLP projections are trained, 18.5M parameters or 1.2%,
> so it fits on a free T4. I implemented loss masking myself: prompt tokens get label
> -100, so only the SQL and the end-of-turn token are graded, which teaches the model
> what to write and when to stop. Training uses an effective batch of 16, a cosine
> schedule with warmup, and evaluation every 100 steps, keeping the best checkpoint by
> validation loss. Everything is logged to MLflow."
