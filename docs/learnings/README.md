# Learnings

My notes from building this project, in plain words. One file per step.

| # | Topic | Status |
|---|---|---|
| 01 | [The dataset: what one row looks like](01-dataset.md) | ✅ Done |
| 02 | [Cleaning the data: dedupe + SQLite check](02-data-cleaning.md) | ✅ Done |
| 03 | [Splitting: train / validation / test](03-splits.md) | ✅ Done |
| 04 | [Prompts and chat templates](04-prompts.md) | ✅ Done |
| 05 | [Metrics: how answers are graded](05-metrics.md) | ✅ Done |
| 06 | [Baselines: zero-shot and few-shot](06-baselines.md) | ✅ Done |
| 07 | [Fine-tuning with QLoRA, error analysis, merging](07-fine-tuning.md) | ✅ Done |
| 08 | [Serving: API, inference engines, safety](08-serving.md) | 🚧 In progress (vLLM next) |

## The whole project in one sentence

Teach a small AI model (Qwen2.5-1.5B) to turn English questions into SQL, measure
honestly whether it improved, and serve it as an API.
