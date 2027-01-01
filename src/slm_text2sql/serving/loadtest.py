"""Load test: send many questions to the API at the same time and measure it.

"Concurrency 8" = 8 users asking at the same moment; as soon as one gets an answer,
the next question goes out. For each level we measure:
  - throughput: answers per second (higher = serves more users)
  - p50 / p95 latency: how long a user waits (includes waiting in the queue)
  - accuracy: answers are graded like the eval, to prove speed didn't cost quality

Run (the API must already be running):
  python -m slm_text2sql.serving.loadtest --url http://localhost:8000 --name hf --concurrency 1 8 32
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from slm_text2sql.eval.metrics import percentile, score_one


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ask(client: httpx.Client, example: dict) -> dict:
    """Send one question, time it from the USER's side, grade the answer."""
    body = {"db_schema": example["sql_context"], "question": example["sql_prompt"]}
    start = time.perf_counter()
    try:
        resp = client.post("/generate", json=body)
    except httpx.HTTPError:
        return {"ok": False, "latency_s": time.perf_counter() - start, "correct": False}
    latency = time.perf_counter() - start

    if resp.status_code != 200:   # e.g. 422 (unsafe/empty) or 503 (model server down)
        return {"ok": False, "latency_s": latency, "correct": False}
    return {"ok": True, "latency_s": latency, "correct": score_one(example, resp.json()["sql"])["correct"]}


def run_level(url: str, examples: list[dict], concurrency: int) -> dict:
    """Send all examples with `concurrency` users at once."""
    with httpx.Client(base_url=url, timeout=600) as client:
        ask(client, examples[0])  # warm-up, so the first slow request doesn't skew results

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            start = time.perf_counter()
            results = list(pool.map(lambda ex: ask(client, ex), examples))
            wall = time.perf_counter() - start

    ok = [r for r in results if r["ok"]]
    latencies = [r["latency_s"] for r in ok] or [0.0]
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": len(results) - len(ok),
        "throughput_rps": len(ok) / wall,
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "accuracy": sum(r["correct"] for r in results) / len(results),
        "wall_s": wall,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--name", required=True, help="label for the results file, e.g. hf or vllm")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--requests", type=int, default=128, help="questions per level (from test set)")
    parser.add_argument("--data", default="data/test.jsonl")
    args = parser.parse_args()

    examples = read_jsonl(Path(args.data))[: args.requests]
    levels = []
    for c in args.concurrency:
        result = run_level(args.url, examples, c)
        levels.append(result)
        print(
            f"concurrency {c:>3}: {result['throughput_rps']:6.2f} req/s | "
            f"p50 {result['latency_p50_s']:6.2f}s | p95 {result['latency_p95_s']:6.2f}s | "
            f"accuracy {result['accuracy']:.1%} | errors {result['errors']}",
            flush=True,
        )

    out = Path("results") / f"loadtest_{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"name": args.name, "url": args.url, "levels": levels}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
