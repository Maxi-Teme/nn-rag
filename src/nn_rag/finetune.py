"""Turning raw books into an MLX-LM LoRA training run.

The training data is plain continued pretraining: every line of
train.jsonl is {"text": "<book title>\\n\\n<passage>"} and the model learns
to predict the next token, exactly like its original pretraining. No
questions, no labels. The title prefix ties each passage to its book, so
the model can later say where something comes from.
"""

import json
import math
import random
from pathlib import Path

import yaml

from .corpus import Chunk, chunk_corpus

DEFAULT_MODEL = "mlx-community/Qwen3-8B-4bit"

# About 400 English words is about 520 Qwen tokens, well below the
# max_seq_length of 1024 set in the config below.
TRAIN_WORDS = 400


def to_record(chunk: Chunk) -> dict:
    return {"text": f"{chunk.title}\n\n{chunk.text}"}


def prepare(
    corpus: Path,
    out: Path,
    model: str = DEFAULT_MODEL,
    epochs: float = 2.0,
    valid_fraction: float = 0.05,
    seed: int = 0,
) -> Path:
    """Writes out/data/{train,valid}.jsonl and out/lora.yaml.

    Returns the path of the config, ready for `mlx_lm.lora -c <config>`.
    """
    chunks = chunk_corpus(corpus, TRAIN_WORDS)
    random.Random(seed).shuffle(chunks)
    n_valid = max(1, int(len(chunks) * valid_fraction))
    valid, train = chunks[:n_valid], chunks[n_valid:]
    if not train:
        raise SystemExit("corpus too small: no training chunks left")

    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid)):
        with open(data / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for chunk in part:
                f.write(json.dumps(to_record(chunk), ensure_ascii=False) + "\n")

    config = lora_config(model, data, out / "adapters", len(train), epochs)
    config_path = out / "lora.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    words = sum(len(c.text.split()) for c in chunks)
    print(f"{len(train)} train and {len(valid)} valid chunks, {words:,} words")
    print(f"{config['iters']} iterations = {epochs} epochs")
    print(f"wrote {data}/ and {config_path}")
    return config_path


def lora_config(
    model: str, data: Path, adapters: Path, n_train: int, epochs: float
) -> dict:
    """An mlx_lm.lora config. Starting points, not tuned values.

    Memory: an 8B 4-bit model with these settings needs roughly 10-14 GB of
    unified memory. On a 16 GB Mac use a 4B model or fewer layers.
    """
    batch_size = 1
    grad_accumulation = 8  # effective batch of 8 chunks, about 4k tokens
    iters = max(1, math.ceil(epochs * n_train / batch_size))
    # The learning-rate schedule counts optimizer updates, not batches.
    updates = max(1, iters // grad_accumulation)
    lr = 5e-5
    return {
        "model": model,
        "train": True,
        "data": str(data),
        "adapter_path": str(adapters),
        "fine_tune_type": "lora",
        # LoRA on the top 16 transformer blocks. -1 means all blocks: more
        # capacity to store facts, more memory.
        "num_layers": 16,
        "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.05},
        "batch_size": batch_size,
        "grad_accumulation_steps": grad_accumulation,
        "iters": iters,
        "learning_rate": lr,
        "lr_schedule": {
            "name": "cosine_decay",
            "arguments": [lr, updates, lr / 10],
            "warmup": min(50, updates // 10),
        },
        "max_seq_length": 1024,
        "grad_checkpoint": True,
        "steps_per_report": 20,
        "steps_per_eval": 200,
        "val_batches": 50,
        "save_every": 200,
        "seed": 0,
    }
