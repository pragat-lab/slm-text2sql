import re
import sqlite3
import time
from collections import Counter

FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(output: str) -> str:
    """Pull the SQL out of the model's output (remove ``` fences if present)."""
    match = FENCE_RE.search(output)
    sql = match.group(1) if match else output
    return sql.strip()


def is_clean(output: str) -> bool:
    """True if the model output only SQL: no fences, no chatter."""
    text = output.strip()
    return "```" not in text and text.upper().startswith(("SELECT", "WITH"))


def run_sql(schema_sql: str, query: str, timeout_s: float = 5.0) -> Counter | None:
    """Run a query on a fresh in-memory DB. Return its rows, or None if it fails."""
    con = sqlite3.connect(":memory:")
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        con.executescript(schema_sql)
        rows = con.execute(query).fetchall()
        return Counter(rows)
    except Exception:  # the grader must never crash, whatever the model writes
        return None
    finally:
        con.close()


def normalize(sql: str) -> str:
    """Lowercase, collapse whitespace, drop the trailing semicolon."""
    return " ".join(sql.lower().split()).rstrip(";").strip()


def score_one(example: dict, output: str) -> dict:
    """Grade one model output against one example."""
    pred_sql = extract_sql(output)
    pred_rows = run_sql(example["sql_context"], pred_sql)
    gold_rows = run_sql(example["sql_context"], example["sql"])
    return {
        "valid": pred_rows is not None,
        "correct": pred_rows is not None and pred_rows == gold_rows,
        "exact": normalize(pred_sql) == normalize(example["sql"]),
        "clean": is_clean(output),
    }


def aggregate(scores: list[dict]) -> dict:
    """Turn a list of per-example scores into percentages."""
    n = len(scores)
    return {
        "n": n,
        "execution_accuracy": sum(s["correct"] for s in scores) / n,
        "valid_sql_rate": sum(s["valid"] for s in scores) / n,
        "exact_match": sum(s["exact"] for s in scores) / n,
        "clean_output_rate": sum(s["clean"] for s in scores) / n,
    }


def percentile(values: list[float], p: float) -> float:
    """The value below which p% of the values fall (e.g. p=95 -> p95 latency)."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))
    return ordered[index]
