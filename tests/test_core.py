import json
from pathlib import Path

import numpy as np
import pytest
import torch

from class_gru.cli import main
from class_gru.data import PreparedData, fake_batch
from class_gru.model import IncrementalGRU
from class_gru.strategies import schedule


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "training.json"


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_model_resumes_the_same_prediction():
    torch.manual_seed(17)
    model = IncrementalGRU()
    assert sum(p.numel() for p in model.parameters()) == 863376
    with torch.no_grad():
        # Avoid the trivial equal-output case for zero-initialized heads.
        model.bp_head.weight.normal_(std=.01)
        model.fl_head.weight.normal_(std=.01)
        batch = fake_batch(steps=12, batch_size=2)
        h, u, hm, um = (batch[key] for key in ("history", "condition", "history_mask", "condition_mask"))
        full, _ = model.rollout(h, u, hm, um)
        first, state = model.rollout(h, u[:, :5], hm, um[:, :5])
        rest, _ = model.rollout(None, u[:, 5:], condition_mask=um[:, 5:], state=state)
    assert not torch.equal(full[:, 0], full[:, -1])
    torch.testing.assert_close(torch.cat([first, rest], dim=1), full, rtol=0, atol=0)


def test_strategy_progression():
    recipes = json.loads(CONFIG.read_text(encoding="utf-8"))["recipes"]
    rng = np.random.default_rng(17)

    def plan(name, elapsed=0, points=0, tapes=0):
        return schedule(name, recipes[name], elapsed_s=elapsed, points=points, tapes=tapes, rng=rng)

    assert [plan("long", elapsed=hour * 3600).steps for hour in (0, 4, 8, 12, 16, 20)] == [
        1, 16, 64, 256, 1024, 5000,
    ]
    assert plan("short", elapsed=20 * 3600).steps == 8
    assert plan("long").teacher_forcing == 1 and plan("long", elapsed=8 * 3600).teacher_forcing == 0
    assert plan("pe", tapes=0).segment_steps == 128
    assert plan("pe", tapes=1712).segment_steps is None
    assert plan("ss").sampling_probability == 0.2
    assert plan("ss", points=recipes["ss"]["point_quota"]).sampling_probability == 0
    assert plan("free").sampling_probability == 0


def test_prepared_data_train_and_predict(tmp_path):
    root = tmp_path / "prepared"
    record = root / "records" / "101"
    record.mkdir(parents=True)
    n = 508
    sample = fake_batch(steps=8, batch_size=1)
    h, u, y = (sample[key][0].numpy() for key in ("history", "condition", "target"))
    values = np.concatenate((h, np.concatenate((y, u), axis=1)), axis=0)
    mean = np.full(109, 3, dtype=np.float32)
    std = np.full(109, 2, dtype=np.float32)
    status = np.ones((n, 109), dtype=np.uint8)
    status[502, -1] = 0
    np.save(record / "values.npy", values * std + mean)
    np.save(record / "status.npy", status)
    np.save(record / "time.npy", np.arange(n, dtype=np.float64) * .001)
    for name, content in {
        "splits": {"train": ["101"], "validation": ["102"]},
        "effective_intervals": {"101": [[0, n]]},
        "normalization_active": {"mean": mean.tolist(), "std": std.tolist()},
    }.items():
        (root / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")

    def read_batch():
        data = PreparedData(root)
        assert not data.eligible(9)
        batch = data.sample(8, 1)
        assert batch["centers"] == [500]
        assert batch["condition"][0, 2, -1] == 0 and not batch["condition_mask"][0, 2, -1]
        torch.testing.assert_close(batch["target"], sample["target"], rtol=0, atol=2e-7)
        return batch

    batch = read_batch()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["model"]["width"] = 8
    config["training"]["batch_size"] = 2
    cfg = tmp_path / "train.json"
    cfg.write_text(json.dumps(config), encoding="utf-8")
    out = tmp_path / "run"
    main(["train", "--config", str(cfg), "--data", str(root), "--output", str(out),
          "--strategy", "short", "--device", "cpu", "--updates", "1"])
    log = json.loads((out / "history.jsonl").read_text(encoding="utf-8"))
    assert log["update"] == 1 and log["seen_points"] == 16 and log["loss"] > 0
    input_npz, output_npz = tmp_path / "input.npz", tmp_path / "pred.npz"
    np.savez(input_npz, **{k: batch[k].numpy() for k in ("history", "condition", "history_mask", "condition_mask")})
    main(["predict", "--checkpoint", str(out / "model.pt"), "--input", str(input_npz),
          "--output", str(output_npz), "--device", "cpu"])
    with np.load(output_npz) as file:
        assert file["prediction"].shape == (1, 8, 72)
        assert np.isfinite(file["prediction"]).all()
