import logging

from slm_text2sql.config import DataConfig, load_config
from slm_text2sql.data.load import clean, load_raw
from slm_text2sql.data.split import make_splits, save_splits


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config("configs/data.yaml", DataConfig)
    ds = clean(load_raw(cfg.dataset_id))
    save_splits(make_splits(ds, cfg), cfg.output_dir)


if __name__ == "__main__":
    main()
