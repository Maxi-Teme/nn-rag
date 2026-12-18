import json

import yaml

from nn_rag.finetune import prepare, record_text, training_chunks


def char_length(text: str) -> int:
    """A stand-in tokenizer: one token per character."""
    return len(text)


def test_prepare_writes_mlx_data_and_config(corpus, tmp_path):
    out = tmp_path / "run"
    config_path = prepare(
        corpus, out, model="some/model", epochs=2, max_tokens=400, length=char_length
    )
    config = yaml.safe_load(config_path.read_text())
    assert config["model"] == "some/model"
    assert config["data"] == str(out / "data")
    assert config["max_seq_length"] == 400

    train = (out / "data" / "train.jsonl").read_text().splitlines()
    valid = (out / "data" / "valid.jsonl").read_text().splitlines()
    assert len(valid) == 1 and len(train) >= 1
    records = [json.loads(line) for line in train + valid]
    assert all(set(r) == {"text"} for r in records)
    assert all(len(r["text"]) + 1 <= 400 for r in records)
    assert config["iters"] == 2 * len(train)
    assert config["val_batches"] == 1

    quick = yaml.safe_load((out / "lora-quick.yaml").read_text())
    assert quick["iters"] == min(200, config["iters"])
    assert quick["adapter_path"] == str(out / "adapters-quick")


def test_training_chunks_fit_the_token_budget(tmp_path):
    # One long paragraph of "words" that cost 3 tokens each, like formulas.
    text = " ".join(f"x{i}." if i % 7 == 6 else f"x{i}" for i in range(300))
    (tmp_path / "book.txt").write_text(text)
    chunks = training_chunks(tmp_path, 64, lambda t: 3 * len(t.split()))
    assert len(chunks) > 1
    for c in chunks:
        assert 3 * len(record_text(c).split()) + 1 <= 64
    # Nothing lost, nothing duplicated.
    assert " ".join(c.text for c in chunks) == text


def test_sampling_stays_near_the_budget(tmp_path):
    docs = [f"Doc {i}\n\n" + " ".join(["word"] * 50) for i in range(400)]
    (tmp_path / "train.txt").write_text("\n<|endoftext|>\n".join(docs))
    out = tmp_path / "run"
    prepare(tmp_path, out, model="m", epochs=1, sample_tokens=2000, length=char_length)
    lines = []
    for name in ("train", "valid"):
        lines += (out / "data" / f"{name}.jsonl").read_text().splitlines()
    total = sum(len(json.loads(line)["text"]) + 1 for line in lines)
    assert 1500 < total <= 2000
    # A document's first chunk is not prefixed with its title twice.
    assert not json.loads(lines[0])["text"].startswith("Doc 1\n\nDoc")
