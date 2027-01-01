import argparse
import json
import logging

from slm_text2sql.config import EvalConfig, load_config
from slm_text2sql.eval.runner import run_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["zeroshot", "fewshot", "finetuned"], required=True)
    parser.add_argument("--adapter", default=None, help="path to LoRA adapter (finetuned mode)")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    parser.add_argument("--model", default=None, help="model id or local folder (overrides the config)")
    parser.add_argument("--name", default=None, help="results file name (default: the mode)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config("configs/eval.yaml", EvalConfig)
    if args.model:
        cfg = cfg.model_copy(update={"model_id": args.model})
    summary = run_eval(cfg, args.mode, args.adapter, args.limit, args.name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
