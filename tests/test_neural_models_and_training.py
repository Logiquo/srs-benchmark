from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from algorithm.gru import GRUNet
from algorithm.lstm import LSTMNet
from algorithm.nn_17 import NN17Net
from algorithm.registry import create_scheduler, list_schedulers
from algorithm.transformer import TransformerNet
from benchmark.data import UserData
from training.config import load_training_config
from training.litdata_cache import compact_user_collate, gather_compact_slice, split_fingerprint
from training.registry import list_trainers


def _synthetic_user() -> UserData:
    df = pd.DataFrame(
        {
            "card_id": [1, 1, 1, 2, 2, 1],
            "day_offset": [0, 0, 2, 2, 5, 10],
            "elapsed_days": [-1, 0, 2, -1, 3, 8],
            "elapsed_seconds": [-1, 600, 172800, -1, 259200, 691200],
            "rating": [3, 3, 1, 4, 3, 3],
            "duration": [4000, 2500, 5000, 3000, 3500, 4200],
        }
    )
    return UserData(user_id=99999, revlogs=df)


def test_transformer_padding_invariance() -> None:
    torch.manual_seed(0)
    tf = TransformerNet("day").eval()
    short_seq = torch.tensor([[[0.0, 3.0]], [[2.0, 3.0]]], dtype=torch.float32)
    padded_seq = torch.cat([short_seq, torch.zeros((8, 1, 2), dtype=torch.float32)], dim=0)
    lens = torch.tensor([2], dtype=torch.long)
    dt = torch.tensor([4.0], dtype=torch.float32)

    with torch.no_grad():
        o1 = tf.batch_process(short_seq, dt, lens)["retentions"]
        o2 = tf.batch_process(padded_seq, dt, lens)["retentions"]
    assert float((o1 - o2).abs().max().item()) < 1e-6


def test_nn17_batch_independence() -> None:
    torch.manual_seed(0)
    nn17 = NN17Net("day").eval()
    card_again = torch.tensor([[0.0, 1.0, 0.0], [2.0, 3.0, 1.0]], dtype=torch.float32)
    card_good = torch.tensor([[0.0, 3.0, 0.0], [2.0, 3.0, 0.0]], dtype=torch.float32)
    solo = card_again.unsqueeze(1)
    paired = torch.stack([card_again, card_good], dim=1)
    with torch.no_grad():
        s_solo = nn17(solo)[1][0]
        s_pair = nn17(paired)[1][0]
    assert float((s_solo - s_pair).abs().max().item()) < 1e-6


def test_neural_models_forward_and_intervals() -> None:
    torch.manual_seed(0)
    seq2 = torch.tensor([[[0.0, 3.0]], [[2.0, 3.0]], [[5.0, 1.0]]], dtype=torch.float32)
    seq3 = torch.tensor([[[0.0, 3.0, 0.0]], [[2.0, 3.0, 0.0]], [[5.0, 1.0, 0.0]]], dtype=torch.float32)
    seq_dur = torch.tensor([[[0.0, 3000.0, 3.0]], [[2.0, 2500.0, 3.0]]], dtype=torch.float32)
    lens3 = torch.tensor([3], dtype=torch.long)
    lens2 = torch.tensor([2], dtype=torch.long)
    dt = torch.tensor([4.0], dtype=torch.float32)

    tf = TransformerNet("day").eval()
    tf_out = tf.batch_process(seq2, dt, lens3)
    assert 0.0 < float(tf_out["retentions"].item()) < 1.0
    ivl = tf.interval(tf_out["stabilities"], 0.90)
    assert abs(float(tf.forgetting_curve(ivl, tf_out["stabilities"]).item()) - 0.90) < 1e-6

    nn17 = NN17Net("day").eval()
    nn17_out = nn17.batch_process(seq3, dt, lens3)
    assert 0.0 < float(nn17_out["retentions"].item()) < 1.0
    ivl_n = nn17.interval(nn17_out["stabilities"], nn17_out["difficulties"], 0.90)
    assert float(ivl_n.item()) > 0.0

    gru = GRUNet().eval()
    gru_out = gru.batch_process(seq2, dt, lens3)
    assert 0.0 < float(gru_out["retentions"].item()) < 1.0
    ivl_g = gru.interval(gru_out["w"], gru_out["stabilities"], gru_out["d"], 0.90)
    p_g = gru.forgetting_curve(ivl_g.unsqueeze(-1).expand_as(gru_out["w"]), gru_out["w"], gru_out["stabilities"], gru_out["d"])
    assert abs(float(p_g.item()) - 0.90) < 1e-4

    lstm = LSTMNet(use_duration=True).eval()
    with pytest.raises(ValueError, match="Expected last dim 3"):
        lstm.batch_process(seq2, dt, lens3)
    lstm_out = lstm.batch_process(seq_dur, dt, lens2)
    assert 0.0 < float(lstm_out["retentions"].item()) < 1.0
    ivl_l = lstm.interval(lstm_out["w"], lstm_out["stabilities"], lstm_out["d"], 0.90)
    p_l = lstm.forgetting_curve(ivl_l.unsqueeze(-1).expand_as(lstm_out["w"]), lstm_out["w"], lstm_out["stabilities"], lstm_out["d"])
    assert abs(float(p_l.item()) - 0.90) < 1e-4


def test_scheduler_requires_weights_by_default() -> None:
    default_sched = create_scheduler("gru_sec(expertium)")
    assert default_sched.weights_path == Path("artifacts/trained/gru_sec/weights.pt").resolve()
    sched = create_scheduler("gru_sec(expertium)", weights_path=Path("/nonexistent/weights.pt"))
    with pytest.raises(FileNotFoundError):
        sched.predict_user(_synthetic_user(), [80, 90], "sec")


def test_compact_collate_and_gather_slice() -> None:
    # Synthetic compact user sample matching extract_*_user output
    import numpy as np

    sample_np = {
        "events": np.array([[0.0, 3.0], [2.0, 3.0], [5.0, 1.0], [0.0, 4.0]], dtype=np.float32),
        "ends": np.array([1, 2, 3, 4], dtype=np.int64),
        "lengths": np.array([1, 2, 3, 1], dtype=np.int64),
        "delta_t": np.array([2.0, 5.0, 8.0, 3.0], dtype=np.float32),
        "y": np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32),
    }
    batch = compact_user_collate([sample_np])
    assert len(batch) == 1
    seqs, dt, lens, y = gather_compact_slice(batch[0], torch.tensor([0, 2]), torch.device("cpu"))
    assert seqs.shape == (3, 2, 2)
    assert lens.tolist() == [1, 3]
    assert dt.tolist() == [2.0, 8.0]
    assert y.tolist() == [1.0, 1.0]
    assert split_fingerprint([3, 1, 2], mode="sec") == split_fingerprint([1, 2, 3, 2], mode="sec")
    assert split_fingerprint([1, 2], mode="day") != split_fingerprint([1, 2], mode="sec")


def test_symmetric_registries_and_toml_configs() -> None:
    expected_trainers = [
        "gru_day",
        "gru_sec",
        "lstm_day",
        "lstm_sec",
        "nn_17_day",
        "nn_17_sec",
        "transformer_day",
        "transformer_sec",
    ]
    assert list_trainers() == expected_trainers

    scheds = set(list_schedulers())
    for s in (
        "transformer_day(jarrett)",
        "transformer_sec(jarrett)",
        "nn_17_day(jarrett)",
        "nn_17_sec(jarrett)",
        "gru_day(expertium)",
        "gru_sec(expertium)",
        "lstm_day(jarrett)",
        "lstm_sec(jarrett)",
    ):
        assert s in scheds

    cfg_files = sorted(Path("configs/training").rglob("*.toml"))
    assert len(cfg_files) == 8
    for cfg_file in cfg_files:
        cfg = load_training_config(cfg_file)
        assert cfg.algo_name in expected_trainers
        assert len(cfg.train_user_ids) > 0
        assert len(cfg.val_user_ids) > 0
        assert set(cfg.train_user_ids).isdisjoint(cfg.val_user_ids)
        assert cfg.run_name == f"{cfg_file.parent.name}_{cfg_file.stem}"
