from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from algorithm.base import PredictionOutput
from algorithm.nn_17.model import NN17Net
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

SECONDS_PER_DAY = 86400.0
REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _build_sequences(
    user: UserData, mode: Mode, max_seq_len: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame = user.revlogs
    use_sec = mode == "sec"
    ed = frame["elapsed_days"].to_numpy(dtype=np.float64)
    es = frame["elapsed_seconds"].to_numpy(dtype=np.float64)
    ratings = frame["rating"].to_numpy(dtype=np.float32)
    cids = frame["card_id"].to_numpy()

    order = np.argsort(cids, kind="stable")
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
    review_idx = np.flatnonzero(counts)

    keep = np.ones(len(frame), dtype=bool) if use_sec else ((ed > 0.0) | (counts == 0))
    retained = np.concatenate(([0], keep[order].cumsum()))
    ends = retained[positions]
    raw_lengths = ends - retained[positions - counts]

    elapsed = (np.maximum(es, 0.0) / SECONDS_PER_DAY if use_sec else np.maximum(ed, 0.0)).astype(np.float32)
    valid = (es > 0.0) if use_sec else (ed > 0.0)
    eligible = np.flatnonzero((counts > 0) & (raw_lengths > 0) & valid)
    lengths = raw_lengths.clip(max=max_seq_len)
    labels = (ratings > 1.0).astype(np.float32)

    hist_idx = order[keep[order]]
    step_dt = np.where(counts[hist_idx] == 0, 0.0, elapsed[hist_idx]).astype(np.float32)
    card_sorted = cids[hist_idx]
    is_lapse = (ratings[hist_idx] == 1.0).astype(np.float32)
    lapses = np.zeros(len(hist_idx), dtype=np.float32)
    for i in range(1, len(hist_idx)):
        if card_sorted[i] == card_sorted[i - 1]:
            lapses[i] = lapses[i - 1] + is_lapse[i - 1]
    events = np.column_stack((step_dt, ratings[hist_idx], lapses)).astype(np.float32)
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


class _NN17Scheduler:
    name: str
    default_weights_run: str
    supported_modes: tuple[Mode, ...]
    internal_mode: Mode
    lr: float = 3e-3
    steps: int = 4
    batch_size: int = 2048

    def __init__(
        self,
        *,
        device: torch.device | str = "cpu",
        weights_path: Path | str | None = None,
        fine_tune: bool = True,
        allow_random_init: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.weights_path = (
            Path(weights_path)
            if weights_path is not None
            else _REPO_ROOT / "artifacts" / "trained" / self.default_weights_run / "weights.pt"
        )
        self.fine_tune = fine_tune
        self.allow_random_init = allow_random_init

    def _load_net(self) -> NN17Net:
        net = NN17Net(mode=self.internal_mode).to(self.device)
        if self.weights_path.exists():
            net.load_state_dict(torch.load(self.weights_path, map_location=self.device, weights_only=True), strict=True)
            return net
        if not self.allow_random_init:
            raise FileNotFoundError(f"Trained weights for {self.name!r} not found at {self.weights_path}")
        return net

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        review_idx, eligible, events, ends, lengths, elapsed, labels = _build_sequences(user, self.internal_mode)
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
                    opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
                    for _ in range(self.steps):
                        opt.zero_grad(set_to_none=True)
                        for s_i in range(0, len(train_rows), self.batch_size):
                            chunk = train_rows[s_i : s_i + self.batch_size]
                            seqs, dt, lens = _gather(events, ends, lengths, elapsed, chunk, self.device)
                            p = net.batch_process(seqs, dt, lens)["retentions"].clamp(1e-6, 1.0 - 1e-6)
                            y = torch.as_tensor(labels[chunk], device=self.device)
                            (F.binary_cross_entropy(p, y, reduction="sum") / float(len(train_rows))).backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                        net.clipper(net)

            net.eval()
            with torch.no_grad():
                for b_s in range(start, stop, self.batch_size):
                    b_e = min(b_s + self.batch_size, stop)
                    seqs, dt, lens = _gather(events, ends, lengths, elapsed, review_idx[b_s:b_e], self.device)
                    out = net.batch_process(seqs, dt, lens)
                    p_out[b_s:b_e] = out["retentions"].cpu().numpy()
                    for dr in target_drs:
                        ivl_out[dr][b_s:b_e] = net.interval(
                            out["stabilities"], out["difficulties"], dr / 100.0
                        ).cpu().numpy()
        return PredictionOutput(review_idx, p_out, ivl_out)


@register_scheduler("nn_17_day(jarrett)")
class NN17DayScheduler(_NN17Scheduler):
    name = "nn_17_day(jarrett)"
    default_weights_run = "nn_17_day"
    supported_modes: tuple[Mode, ...] = ("day",)
    internal_mode: Mode = "day"


@register_scheduler("nn_17_sec(jarrett)")
class NN17SecScheduler(_NN17Scheduler):
    name = "nn_17_sec(jarrett)"
    default_weights_run = "nn_17_sec"
    supported_modes: tuple[Mode, ...] = ("sec",)
    internal_mode: Mode = "sec"
