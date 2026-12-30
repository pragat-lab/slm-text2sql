import logging
from pathlib import Path

from datasets import Dataset

from slm_text2sql.config import DataConfig

log = logging.getLogger(__name__)


def make_splits(ds: Dataset, cfg: DataConfig) -> dict[str, Dataset]:
    needed = cfg.train_size + cfg.val_size + cfg.test_size
    if len(ds) < needed:
        raise ValueError(f"Need {needed} rows, only have {len(ds)}")

    ds = ds.shuffle(seed=cfg.seed)
    a = cfg.train_size
    b = a + cfg.val_size
    c = b + cfg.test_size
    return {
        "train": ds.select(range(0, a)),
        "val": ds.select(range(a, b)),
        "test": ds.select(range(b, c)),
    }


def save_splits(splits: dict[str, Dataset], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        path = out_dir / f"{name}.jsonl"
        split.to_json(path, lines=True)
        log.info("wrote %s (%d rows)", path, len(split))
