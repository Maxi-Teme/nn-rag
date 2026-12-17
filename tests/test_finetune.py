import json

import yaml

from nn_rag.finetune import prepare


def test_prepare_writes_mlx_data_and_config(corpus, tmp_path):
    out = tmp_path / "run"
    config_path = prepare(corpus, out, model="some/model", epochs=2)
    config = yaml.safe_load(config_path.read_text())
    assert config["model"] == "some/model"
    assert config["data"] == str(out / "data")

    train = (out / "data" / "train.jsonl").read_text().splitlines()
    valid = (out / "data" / "valid.jsonl").read_text().splitlines()
    assert len(valid) == 1 and len(train) == 1
    record = json.loads(train[0])
    assert set(record) == {"text"}
    assert config["iters"] == 2 * len(train)
