import logging
import sqlite3

from datasets import Dataset, load_dataset

log = logging.getLogger(__name__)

KEEP_COLUMNS = ["id", "sql_prompt", "sql_context", "sql", "sql_complexity"]


def load_raw(dataset_id: str) -> Dataset:
    ds = load_dataset(dataset_id, split="train")
    return ds.select_columns(KEEP_COLUMNS)


def dedupe(ds: Dataset) -> Dataset:
    """Keep the first occurrence of each question (case/whitespace-insensitive)."""
    seen: set[str] = set()
    keep: list[int] = []
    for i, prompt in enumerate(ds["sql_prompt"]):
        key = " ".join(prompt.lower().split())
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return ds.select(keep)


def gold_is_usable(schema_sql: str, query: str) -> bool:
    """True if the gold query runs in SQLite and returns at least one row."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(schema_sql)
        rows = con.execute(query).fetchall()
        return len(rows) > 0
    except sqlite3.Error:
        return False
    finally:
        con.close()


def count_unusable(ds: Dataset) -> int:
    """How many gold queries fail on THIS machine's SQLite (should be 0)."""
    return sum(not gold_is_usable(c, q) for c, q in zip(ds["sql_context"], ds["sql"]))


def clean(ds: Dataset) -> Dataset:
    n0 = len(ds)
    ds = dedupe(ds)
    n1 = len(ds)
    ds = ds.filter(lambda ex: gold_is_usable(ex["sql_context"], ex["sql"]))
    n2 = len(ds)
    log.info("raw=%d  after_dedupe=%d  after_sqlite_filter=%d", n0, n1, n2)
    return ds
