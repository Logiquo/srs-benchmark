from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from algorithm.base import PredictionOutput
from algorithm.lstm.model import LSTMNet
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

SECONDS_PER_DAY = 86400.0
REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _build_sequences(
    user: UserData, *, equalize_eval_to_day: bool, max_seq_len: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame = user.revlogs
    ed = frame["elapsed_days"].to_numpy(dtype=np.float64)
    es = frame["elapsed_seconds"].to_numpy(dtype=np.float64)
    ratings = frame["rating"].to_numpy(dtype=np.float32)
    durations = (
        frame["duration"].to_numpy(dtype=np.float32)
        if "duration" in frame.columns
        else np.zeros(len(frame), dtype=np.float32)
    )
    cids = frame["card_id"].to_numpy()

    order = np.argsort(cids, kind="stable")
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
    review_idx = np.flatnonzero(counts)

    retained = np.arange(len(frame) + 1, dtype=np.int64)
    ends = retained[positions]
    raw_lengths = ends - retained[positions - counts]

    elapsed = (np.maximum(es, 0.0) / SECONDS_PER_DAY).astype(np.float32)
    valid = (ed > 0.0) if equalize_eval_to_day else (es > 0.0)
    eligible = np.flatnonzero((counts > 0) & (raw_lengths > 0) & valid)
    lengths = raw_lengths.clip(max=max_seq_len)
    labels = (ratings > 1.0).astype(np.float32)

    step_dt = np.where(counts[order] == 0, 0.0, elapsed[order]).astype(np.float32)
    events = np.column_stack((step_dt, durations[order], ratings[order])).astype(np.float32)
    return review_idx, eligible, events, ends, lengths, elapsed, labels


def _gather(
    events: np.ndarray, ends: np.ndarray, lengths: np.ndarray, elapsed: np.ndarray, rows: np.ndarray, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    lens = lengths[rows]
    offsets = np.arange(int(lens.max()))[:, None]
    starts = ends[rows] - lens
    hist = events[starts + np.minimum(offsets, lens - 1)]
    hist[offsets >= lens] = 0.0
    return (
        torch.as_tensor(hist, device=device),
        torch.as_tensor(elapsed[rows], dtype=torch.float32, device=device),
        torch.as_tensor(lens, dtype=torch.long, device=device),
    )


class _LSTMScheduler:
    name: str
    default_weights_run: str
    supported_modes: tuple[Mode, ...]
    equalize_eval_to_day: bool
    lr: float = 2.5e-3
    steps: int = 8
    init_reg: float = 1e-4
    batch_size: int = 2048

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        weights_path: Path | str | None = None,
        opt_weights_path: Path | str | None = None,
        fine_tune: bool = True,
        allow_random_init: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.weights_path = (
            Path(weights_path)
            if weights_path is not None
            else _REPO_ROOT / "artifacts" / "trained" / self.default_weights_run / "weights.pt"
        )
        if opt_weights_path is not None:
            self.opt_weights_path: Path | None = Path(opt_weights_path)
        else:
            cand = self.weights_path.with_name("opt_weights.pt")
            self.opt_weights_path = cand if cand.exists() else None
        self.fine_tune = fine_tune
        self.allow_random_init = allow_random_init

    def _load_net(self) -> LSTMNet:
        net = LSTMNet(use_duration=True).to(self.device)
        if self.weights_path.exists():
            net.load_state_dict(torch.load(self.weights_path, map_location=self.device, weights_only=True), strict=True)
            return net
        if not self.allow_random_init:
            raise FileNotFoundError(f"Trained weights for {self.name!r} not found at {self.weights_path}")
        return net

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        review_idx, eligible, events, ends, lengths, elapsed, labels = _build_sequences(
            user, equalize_eval_to_day=self.equalize_eval_to_day
        )
        n = len(review_idx)
        p_out = np.empty(n, dtype=np.float64)
        ivl_out = {dr: np.empty(n, dtype=np.float64) for dr in target_drs}
        if n == 0:
            return PredictionOutput(review_idx, p_out, ivl_out)

        net = self._load_net()
        refit_pos: list[int] = []
        for c in REFIT_REVIEW_COUNTS:
            if c <= len(eligible):
                pos = int(np.searchsorted(review_idx, int(eligible[c - 1]), side="right"))
                if 0 < pos < n and (not refit_pos or pos > refit_pos[-1]):
                    refit_pos.append(pos)
        boundaries = [0, *refit_pos, n]

        for start, stop in pairwise(boundaries):
            if start > 0 and self.fine_tune:
                cutoff = int(review_idx[start])
                train_rows = eligible[eligible < cutoff]
                if len(train_rows) > 0:
                    net = self._load_net()
                    net.train()
                    init_p = [p.detach().clone() for p in net.parameters()]
                    opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
                    if self.opt_weights_path is not None and self.opt_weights_path.exists():
                        opt.load_state_dict(torch.load(self.opt_weights_path, map_location=self.device, weights_only=True))
                        for pg in opt.param_groups:
                            pg["lr"] = self.lr
                    for _ in range(self.steps):
                        opt.zero_grad(set_to_none=True)
                        for s_i in range(0, len(train_rows), self.batch_size):
                            chunk = train_rows[s_i : s_i + self.batch_size]
                            seqs, dt, lens = _gather(events, ends, lengths, elapsed, chunk, self.device)
                            p = net.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                            y = torch.as_tensor(labels[chunk], device=self.device)
                            (F.binary_cross_entropy(p, y, reduction="sum") / float(len(train_rows))).backward()
                        if self.init_reg > 0.0:
                            reg = sum(((p - p0) ** 2).sum() for p, p0 in zip(net.parameters(), init_p, strict=True))
                            (self.init_reg * reg).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()

            net.eval()
            with torch.no_grad():
                for b_s in range(start, stop, self.batch_size):
                    b_e = min(b_s + self.batch_size, stop)
                    seqs, dt, lens = _gather(events, ends, lengths, elapsed, review_idx[b_s:b_e], self.device)
                    out = net.batch_process(seqs, dt, lens)
                    p_out[b_s:b_e] = out["retentions"].cpu().numpy()
                    for dr in target_drs:
                        ivl_out[dr][b_s:b_e] = net.interval(
                            out["w"], out["stabilities"], out["d"], dr / 100.0
                        ).cpu().numpy()
        return PredictionOutput(review_idx, p_out, ivl_out)


@register_scheduler("lstm_day(jarrett)")
class LSTMDayScheduler(_LSTMScheduler):
    name = "lstm_day(jarrett)"
    default_weights_run = "lstm_day"
    supported_modes: tuple[Mode, ...] = ("day",)
    equalize_eval_to_day = True


@register_scheduler("lstm_sec(jarrett)")
class LSTMSecScheduler(_LSTMScheduler):
    name = "lstm_sec(jarrett)"
    default_weights_run = "lstm_sec"
    supported_modes: tuple[Mode, ...] = ("sec",)
    equalize_eval_to_day = False
