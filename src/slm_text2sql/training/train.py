import argparse
import json
import logging
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from slm_text2sql.config import TrainConfig, load_config
from slm_text2sql.training.encode import IGNORE_INDEX, encode_example

log = logging.getLogger(__name__)

# Every big "matrix" layer in each transformer block gets a sticky note.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def load_split(path: Path, tokenizer, max_length: int) -> Dataset:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return Dataset.from_list([encode_example(r, tokenizer, max_length) for r in rows])

def load_model(model_id: str):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quant, device_map={"": 0}, dtype=torch.float16
    )
    return prepare_model_for_kbit_training(model)

def add_lora(model, cfg: TrainConfig):
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output-dir", default=None, help="override output_dir (e.g. Google Drive)")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config, TrainConfig)
    output_dir = Path(args.output_dir) if args.output_dir else cfg.output_dir
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "slm-text2sql")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    train_ds = load_split(cfg.data_dir / "train.jsonl", tokenizer, cfg.max_length)
    val_ds = load_split(cfg.data_dir / "val.jsonl", tokenizer, cfg.max_length)
    log.info("train=%d  val=%d examples", len(train_ds), len(val_ds))

    model = add_lora(load_model(cfg.model_id), cfg)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        fp16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=["mlflow"],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX),
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    log.info("saved adapter to %s", final_dir)


if __name__ == "__main__":
    main()
