from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
LOG_S_MIN, LOG_S_MAX = -6.907755278982137, 10.505067539570582
ROOT_MIN, ROOT_MAX = 0.5, 20.0
L2_SIGMA = (1.754, 1.2339, 0.5003, 0.546, 0.0989, 1.1685, 0.7778)
FINE_TUNE_L2 = 1e-3
L2_REF_TARGETS = 2000
MAX_ITER = 200
BAD_LOSS = 1e6
FIT_BATCH_SIZE = 8192
MAX_SEQ_LEN = 64
SECONDS_PER_DAY = 86400
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0


def _safe_log(x: Tensor) -> Tensor:
    return torch.log(x.clamp(min=1e-9))


def _safe_exp(x: Tensor) -> Tensor:
    return torch.exp(x.clamp(-30.0, 30.0))


class SBDModel(nn.Module):
    """Seven-parameter Stability, Brittleness, Difficulty memory model."""

    init_w = (-2.803101, 1.386926, 1.739235, -1.819954, 0.529839, -0.886052, -1.393709)

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(self.init_w, dtype=torch.float32))

    def _ladder(self) -> tuple[Tensor, Tensor, Tensor]:
        endpoints = torch.cummax(self.w[0:2], dim=0)[0].clamp(LOG_S_MIN, LOG_S_MAX)
        return endpoints[0], endpoints[1], (endpoints[1] - endpoints[0]) / 3

    def _shape(self, n: Tensor) -> Tensor:
        delta = _safe_exp(self.w[6])
        return _safe_exp(self.w[3] + self.w[4].clamp(min=0.0) * torch.log(delta + n))

    def _retr(self, t: Tensor, log_s: Tensor, grade_index: Tensor, n: Tensor) -> Tensor:
        root = self.w[2].clamp(ROOT_MIN, ROOT_MAX)
        log_rho = self._ladder()[2]
        log_age = _safe_log(t.clamp(min=0.0)) / root
        log_b = 2 * self.w[5] / root - grade_index * log_rho
        log_a = torch.logaddexp(log_age, 0.5 * (log_b + log_s))
        log_base = F.softplus(log_a - log_s)
        return _safe_exp(-self._shape(n) * log_base).clamp(1e-6, 1 - 1e-6)

    def _step(self, state: Tensor, dt: Tensor, rating: Tensor) -> Tensor:
        log_s, grade_index, n = state.unbind(dim=-1)
        r = self._retr(dt.clamp(min=0.0), log_s, grade_index, n)
        s = _safe_exp(log_s)
        is_pass = (rating > 1.5).float()
        s_pass = s * _safe_exp(-_safe_log(r) / self._shape(n))
        s_fail = s * _safe_exp(self.w[4].clamp(min=0.0) * _safe_log(1.0 - r))
        s_n = is_pass * s_pass + (1.0 - is_pass) * s_fail
        log_s_n = torch.nan_to_num(_safe_log(s_n), nan=0.0).clamp(LOG_S_MIN, LOG_S_MAX)
        n_n = (n + ((3.0 - rating) / 2.0).clamp(min=0.0)).clamp(0.0, 50.0)
        return torch.stack((log_s_n, rating - 1, n_n), dim=-1)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return states for time-major histories of (elapsed days, rating)."""
        elapsed = inputs[..., 0].clamp(min=0.0)
        rating = inputs[..., 1].clamp(1.0, 4.0)
        low, high, _ = self._ladder()
        log_s0 = low + (high - low) * (rating[0] - 1) / 3
        n0 = ((3.0 - rating[0]) / 2.0).clamp(min=0.0)
        states = [torch.stack((log_s0, rating[0] - 1, n0), dim=-1)]
        for t in range(1, rating.shape[0]):
            states.append(self._step(states[-1], elapsed[t], rating[t]))
        return torch.stack(states)

    def memory_state(self, inputs: Tensor, lengths: Tensor) -> Tensor:
        states = self.forward(inputs)
        return states[lengths - 1, torch.arange(len(lengths), device=states.device)]

    def recall(self, elapsed: Tensor, state: Tensor) -> Tensor:
        p = self._retr(elapsed, *state.unbind(dim=-1))
        return torch.nan_to_num(p, nan=0.5).clamp(1e-6, 1 - 1e-6)

    @torch.no_grad()
    def interval(self, state: Tensor, target: float) -> Tensor:
        log_s, grade_index, n = state.unbind(dim=-1)
        root = self.w[2].clamp(ROOT_MIN, ROOT_MAX)
        log_b = 2 * self.w[5] / root - grade_index * self._ladder()[2]
        log_brittleness = 0.5 * (log_b + log_s)
        z = -state.new_tensor(target).log() / self._shape(n)
        # t**(1/root) = S * expm1(z) - brittleness. Evaluate in log space.
        log_a = log_s + z + (-torch.expm1(-z)).log()
        log_age = log_a + (-torch.expm1((log_brittleness - log_a).clamp(max=0.0))).log()
        return (root * log_age).exp().clamp(MIN_INTERVAL, MAX_INTERVAL)


class _ReviewSequences:
    def __init__(self, user: UserData) -> None:
        frame = user.revlogs
        # Official SBD uses fractional days from seconds even for day-level evaluation.
        elapsed = frame["elapsed_seconds"].to_numpy(dtype=np.float64)
        ratings = frame["rating"].to_numpy()
        order = np.argsort(frame["card_id"].to_numpy(), kind="stable")
        self.positions = np.empty_like(order)
        self.positions[order] = np.arange(len(order))

        counts = frame.groupby("card_id", sort=False).cumcount().to_numpy(dtype=np.int64)
        self.review_idx = np.flatnonzero(counts)
        self.eligible = np.flatnonzero((counts > 0) & (counts <= MAX_SEQ_LEN) & (elapsed > 0))
        self.lengths = counts.clip(max=MAX_SEQ_LEN)
        self.elapsed = elapsed.clip(min=0) / SECONDS_PER_DAY
        self.labels = (ratings > 1).astype(np.float32)
        self.events = np.column_stack((self.elapsed[order], ratings[order])).astype(np.float32)

    def batch(self, rows: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        lengths = self.lengths[rows]
        offsets = np.arange(lengths.max())[:, None]
        starts = self.positions[rows] - lengths
        history = self.events[starts + np.minimum(offsets, lengths - 1)]
        history[offsets >= lengths] = 0
        return (
            torch.as_tensor(history, device=device),
            torch.as_tensor(self.elapsed[rows], dtype=torch.float32, device=device),
            torch.as_tensor(lengths, device=device),
        )


def _fit(model: SBDModel, reviews: _ReviewSequences, rows: np.ndarray) -> None:
    device = model.w.device
    n = len(rows)
    weights = (0.0667 + 0.9333 * np.linspace(0, 1, n, endpoint=False) ** 11.25).astype(np.float32)
    order = np.argsort(reviews.lengths[rows], kind="stable")
    batches = []
    for start in range(0, n, FIT_BATCH_SIZE):
        batch = order[start : start + FIT_BATCH_SIZE]
        selected = rows[batch]
        batches.append((
            *reviews.batch(selected, device),
            torch.as_tensor(reviews.labels[selected], device=device),
            torch.as_tensor(weights[batch], device=device),
        ))

    anchor = model.w.detach().clone()
    sigma = anchor.new_tensor(L2_SIGMA)
    lam = FINE_TUNE_L2 * L2_REF_TARGETS / n
    denom = sum(float(weight.sum()) for *_, weight in batches)

    def objective() -> Tensor:
        total = anchor.new_zeros(())
        for inputs, elapsed, lengths, labels, weight in batches:
            p = model.recall(elapsed, model.memory_state(inputs, lengths))
            total = total + (F.binary_cross_entropy(p, labels, reduction="none") * weight).sum()
        return total / denom + lam * (((model.w - anchor) / sigma) ** 2).sum()

    optimizer = torch.optim.LBFGS(
        [model.w], lr=1.0, max_iter=MAX_ITER, history_size=20,
        line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-9,
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = objective()
        if torch.isfinite(loss):
            loss.backward()
        grad = model.w.grad
        if not torch.isfinite(loss) or (grad is not None and not torch.isfinite(grad).all()):
            optimizer.zero_grad()
            return loss.detach().new_tensor(BAD_LOSS)
        return loss

    with torch.no_grad():
        start_loss = objective().item()
    try:
        optimizer.step(closure)
    except RuntimeError:
        final_loss = math.nan
    else:
        with torch.no_grad():
            final_loss = objective().item()
    if not math.isfinite(final_loss) or final_loss > start_loss:
        with torch.no_grad():
            model.w.copy_(anchor)


@register_scheduler("sbd")
class SBDScheduler:
    name = "sbd"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        reviews = _ReviewSequences(user)
        review_idx = reviews.review_idx
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty_like(p_recall) for dr in target_drs}

        start = 0
        model = SBDModel().to(self.device)
        for count in REFIT_REVIEW_COUNTS:
            if count > len(reviews.eligible):
                break
            # The milestone review joins the fit only after its own prediction.
            stop = int(np.searchsorted(review_idx, reviews.eligible[count - 1], side="right"))
            if stop == len(review_idx):
                break
            self._predict(model, reviews, slice(start, stop), p_recall, intervals)
            model = SBDModel().to(self.device)
            _fit(model, reviews, reviews.eligible[:count])
            start = stop
        self._predict(model, reviews, slice(start, len(review_idx)), p_recall, intervals)
        return PredictionOutput(review_idx, p_recall, intervals)

    @torch.no_grad()
    def _predict(
        self,
        model: SBDModel,
        reviews: _ReviewSequences,
        segment: slice,
        p_recall: np.ndarray,
        intervals: dict[int, np.ndarray],
    ) -> None:
        rows = reviews.review_idx[segment]
        order = np.argsort(reviews.lengths[rows], kind="stable")
        for start in range(0, len(rows), FIT_BATCH_SIZE):
            batch = order[start : start + FIT_BATCH_SIZE]
            inputs, elapsed, lengths = reviews.batch(rows[batch], self.device)
            state = model.memory_state(inputs, lengths)
            p_recall[segment][batch] = model.recall(elapsed, state).cpu().numpy()
            for dr, values in intervals.items():
                values[segment][batch] = model.interval(state, dr / 100).cpu().numpy()
