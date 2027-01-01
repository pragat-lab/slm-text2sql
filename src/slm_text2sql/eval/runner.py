import json
import logging
import random
from pathlib import Path

import torch

from slm_text2sql.config import EvalConfig
from slm_text2sql.eval.metrics import aggregate, score_one
from slm_text2sql.inference.generator import SQLGenerator
from slm_text2sql.prompts import build_messages

log = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))
    return ordered[index]


def run_eval(
    cfg: EvalConfig,
    mode: str,
    adapter_path: str | None = None,
    limit: int | None = None,
    name: str | None = None,
) -> dict:
    # 1. Load the exam questions
    test = read_jsonl(cfg.data_dir / "test.jsonl")[:limit]

    # 2. Few-shot: pick 3 solved examples from TRAIN (same 3 for every question)
    shots = []
    if mode == "fewshot":
        train = read_jsonl(cfg.data_dir / "train.jsonl")
        shots = random.Random(cfg.seed).sample(train, cfg.num_shots)

    # 3. Load the model once
    generator = SQLGenerator(cfg.model_id, adapter_path, cfg.max_new_tokens)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 4. Ask, answer, grade: for every question
    records = []
    for i, example in enumerate(test, start=1):
        chat = build_messages(example, shots=shots)
        answer = generator.generate(chat)
        grade = score_one(example, answer.text)
        records.append({
            "id": example["id"],
            "sql_complexity": example["sql_complexity"],
            "question": example["sql_prompt"],
            "gold_sql": example["sql"],
            "output": answer.text,
            "latency_s": answer.latency_s,
            **grade,
        })
        if i % 50 == 0:
            log.info("%d/%d done", i, len(test))

    # 5. Final scores
    latencies = [r["latency_s"] for r in records]
    summary = {
        "mode": mode,
        "model_id": cfg.model_id,
        "adapter_path": adapter_path,
        **aggregate(records),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
    }

    # 6. Save summary + every answer
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.results_dir / f"{name or mode}.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    log.info("saved %s", out_path)
    return summary
