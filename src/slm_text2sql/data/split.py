import json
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


def save_manifest(splits: dict[str, Dataset], path: Path) -> None:
    """Save the IDs in each split, so every machine can rebuild the exact same piles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {name: list(split["id"]) for name, split in splits.items()}
    path.write_text(json.dumps(manifest) + "\n")
    log.info("wrote split manifest %s", path)


def load_manifest(path: Path) -> dict[str, list[int]]:
    return json.loads(path.read_text())


def splits_from_manifest(ds: Dataset, manifest: dict[str, list[int]]) -> dict[str, Dataset]:
    """Pick rows by ID, in the saved order. No shuffling, so no dependence on library versions."""
    row_of = {row_id: i for i, row_id in enumerate(ds["id"])}
    return {name: ds.select([row_of[row_id] for row_id in ids]) for name, ids in manifest.items()}
