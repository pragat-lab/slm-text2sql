# Learnings

My notes from building this project, in plain words. One file per step.

| # | Topic | Status |
|---|---|---|
| 01 | [The dataset: what one row looks like](01-dataset.md) | ✅ Done |
| 02 | [Cleaning the data: dedupe + SQLite check](02-data-cleaning.md) | ✅ Done |
| 03 | [Splitting: train / validation / test](03-splits.md) | ✅ Done |
| 04 | Prompts and chat templates | ⏳ Next |
| 05 | Metrics: how answers are graded | ⏳ |
| 06 | Baselines: zero-shot and few-shot | ⏳ |
| 07 | Fine-tuning with QLoRA | ⏳ |
| 08 | Error analysis | ⏳ |
| 09 | Serving with FastAPI | ⏳ |

## The whole project in one sentence

Teach a small AI model (Qwen2.5-1.5B) to turn English questions into SQL, measure
honestly whether it improved, and serve it as an API.
