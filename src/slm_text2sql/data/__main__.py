import logging
import sqlite3

from slm_text2sql.config import DataConfig, load_config
from slm_text2sql.data.load import clean, count_unusable, load_raw
from slm_text2sql.data.split import (
    load_manifest,
    make_splits,
    save_manifest,
    save_splits,
    splits_from_manifest,
)

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config("configs/data.yaml", DataConfig)
    raw = load_raw(cfg.dataset_id)

    if cfg.manifest_path.exists():
        # Normal case: rebuild the exact saved piles by ID.
        log.info("using saved split manifest %s", cfg.manifest_path)
        splits = splits_from_manifest(raw, load_manifest(cfg.manifest_path))
    else:
        # First time only: clean, shuffle, split, then save the IDs.
        log.info("no manifest found: building a new split")
        splits = make_splits(clean(raw), cfg)
        save_manifest(splits, cfg.manifest_path)

    # Gold SQL should run on every machine. Warn if this SQLite disagrees.
    for name, split in splits.items():
        bad = count_unusable(split)
        if bad:
            log.warning("%s: %d gold queries fail on SQLite %s", name, bad, sqlite3.sqlite_version)

    save_splits(splits, cfg.output_dir)


if __name__ == "__main__":
    main()
