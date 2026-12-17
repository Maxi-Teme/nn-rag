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

from .corpus import Chunk, Length, chunk_document, load_documents

# Qwen3-8B with refusals removed ("abliterated") and further fine-tuned;
# same architecture, tokenizer and chat template as Qwen3-8B.
DEFAULT_MODEL = "mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit"

# Iterations of the quick config: enough to see the loss fall and to run
# the whole pipeline end to end, a small fraction of a full run.
QUICK_ITERS = 200
BATCH_SIZE = 1

# Tokens per training example, title and end-of-text token included.
# Shorter sequences need less memory; 512 tokens is about 350 words of
# plain prose and fewer of maths.
MAX_TOKENS = 512


def record_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n\n{chunk.text}"


def model_tokenizer(model: str) -> Length:
    """Token counter of the model's own tokenizer (downloads only the
    tokenizer files, a few MB)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def training_chunks(corpus: Path, max_tokens: int, length: Length) -> list[Chunk]:
    """Chunks whose full training record fits in `max_tokens` tokens."""
    chunks = []
    for doc in load_documents(corpus):
        # The title prefix and the end-of-text token mlx-lm appends count
        # too; 2 tokens of slack cover tokenization differences at joins.
        budget = max_tokens - length(f"{doc.title}\n\n") - 1 - 2
        chunks += chunk_document(doc, budget, length)
    return chunks


def prepare(
    corpus: Path,
    out: Path,
    model: str = DEFAULT_MODEL,
    epochs: float = 2.0,
    max_tokens: int = MAX_TOKENS,
    length: Length | None = None,
    valid_fraction: float = 0.05,
    seed: int = 0,
) -> Path:
    """Writes out/data/{train,valid}.jsonl, out/lora.yaml for the full run
    and out/lora-quick.yaml for a short pipeline check.

    Returns the path of the full config, for `nn-rag train -c <config>`.
    `length` counts tokens; by default with the model's tokenizer.
    """
    length = length or model_tokenizer(model)
    chunks = training_chunks(corpus, max_tokens, length)
    sizes = [length(record_text(c)) + 1 for c in chunks]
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
                record = {"text": record_text(chunk)}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    iters = max(1, math.ceil(epochs * len(train) / BATCH_SIZE))
    config = lora_config(model, data, out / "adapters", iters, len(valid), max_tokens)
    config_path = out / "lora.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    quick = lora_config(
        model,
        data,
        out / "adapters-quick",
        min(QUICK_ITERS, iters),
        len(valid),
        max_tokens,
    )
    quick_path = out / "lora-quick.yaml"
    quick_path.write_text(yaml.safe_dump(quick, sort_keys=False))

    over = sum(n > max_tokens for n in sizes)
    print(
        f"{len(train)} train and {len(valid)} valid chunks, {sum(sizes):,} tokens, "
        f"longest {max(sizes)} tokens ({over} over {max_tokens})"
    )
    train_tokens = epochs * sum(sizes) * len(train) / len(chunks)
    print(
        f"{config['iters']} iterations = {epochs} epochs = {train_tokens:,.0f} "
        "training tokens; divide by the tok/s of a test run for the time"
    )
    print(
        f"wrote {data}/, {config_path} and {quick_path} ({quick['iters']} iterations)"
    )
    return config_path


def lora_config(
    model: str,
    data: Path,
    adapters: Path,
    iters: int,
    n_valid: int,
    max_tokens: int,
) -> dict:
    """An mlx_lm.lora config. Starting points, not tuned values.

    Memory: `nn-rag train` prints the peak; lower `num_layers` or
    `max_tokens` (in `prepare`) if it is too close to your Mac's RAM.
    """
    grad_accumulation = 8  # effective batch of 8 chunks, about 4k tokens
    # The learning-rate schedule counts optimizer updates, not batches.
    updates = max(1, iters // grad_accumulation)
    lr = 5e-5
    # About 10 validation passes per run, each on at most 25 chunks: enough
    # to see the trend, cheap enough not to slow training down.
    eval_every = max(min(50, iters), iters // 10)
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
        "batch_size": BATCH_SIZE,
        "grad_accumulation_steps": grad_accumulation,
        "iters": iters,
        "learning_rate": lr,
        "lr_schedule": {
            "name": "cosine_decay",
            "arguments": [lr, updates, lr / 10],
            "warmup": min(50, updates // 10),
        },
        "max_seq_length": max_tokens,
        "grad_checkpoint": True,
        "steps_per_report": 20,
        "steps_per_eval": eval_every,
        "val_batches": min(25, n_valid),
        "save_every": eval_every,
        "seed": 0,
    }
