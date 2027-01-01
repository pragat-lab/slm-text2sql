"""Copy the LoRA "sticky notes" into the base model, making one normal, faster model.

Run:  python -m slm_text2sql.training.merge --adapter <adapter folder> --output-dir <new folder>
"""

import argparse
import logging

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from slm_text2sql.config import TrainConfig, load_config

log = logging.getLogger(__name__)


def merge(model_id: str, adapter_path: str, output_dir: str) -> None:
    # 1. Open the original book (the base model).
    #    fp16, NOT 4-bit: merging into 4-bit would round the small corrections away.
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)

    # 2. Put the sticky notes (the adapter we trained) on top of it.
    model = PeftModel.from_pretrained(base, adapter_path)

    # 3. Copy the notes into the book, then throw the notes away.
    #    Each layer becomes "base numbers + correction", and the result is a plain model.
    merged = model.merge_and_unload()

    # 4. Save the new book, plus the tokenizer (the word <-> number dictionary),
    #    so the folder works on its own, like the original model.
    merged.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(adapter_path).save_pretrained(output_dir)
    log.info("saved merged model to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--adapter", required=True, help="folder with the trained adapter")
    parser.add_argument("--output-dir", required=True, help="where to save the merged model")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, TrainConfig)  # only used to know which base model
    merge(cfg.model_id, args.adapter, args.output_dir)


if __name__ == "__main__":
    main()
