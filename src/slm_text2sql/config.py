from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class DataConfig(BaseModel):
    dataset_id: str
    seed: int
    train_size: int
    val_size: int
    test_size: int
    output_dir: Path
    manifest_path: Path


def load_config(path: str | Path, schema: type[T]) -> T:
    """Read a YAML file and validate it against a pydantic model."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return schema.model_validate(raw)

class EvalConfig(BaseModel):
    model_id: str
    data_dir: Path
    results_dir: Path
    max_new_tokens: int
    num_shots: int
    seed: int
