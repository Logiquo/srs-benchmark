from __future__ import annotations

from typing import cast

import numpy as np
import torch
from pandas import Series
from scipy.special import expit, logit
from torch import Tensor, nn
from torch.nn import functional as F

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
SECONDS_PER_DAY = 86400
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0
TIME_EPS = 1e-5
LONG_DAY_COLUMNS = [7, 8, 21]
SAME_DAY_COLUMNS = [25, 28]


def transform_elapsed_days_real_np(x: np.ndarray) -> np.ndarray:
    return (np.log(x + TIME_EPS) + 1.3) / 5


def _feature_basis(user: UserData, elapsed: np.ndarray) -> np.ndarray:
    frame = user.revlogs
    cards = frame["card_id"]
    ratings = cast(Series, frame["rating"].groupby(cards, sort=False).shift(fill_value=0))
    elapsed_days = cast(Series, frame["elapsed_days"]).clip(lower=0)
    real_days = Series(elapsed, index=frame.index)
    positive = real_days > 0

    # The reference drops nonpositive labels after shifting the original ratings.
    # Treat those rows as queries without adding them to later feature histories.
    previous_real, previous_int = (
        col.where(positive)
        .groupby(cards, sort=False)
        .ffill()
        .groupby(cards, sort=False)
        .shift()
        .fillna(0)
        for col in (real_days, elapsed_days)
    )
    is_first = previous_real.eq(0)
    first_rating = (
        ratings.where(positive & is_first).groupby(cards, sort=False).ffill().fillna(ratings)
    )
    same_day = previous_int.eq(0)
    passed = ratings.gt(1)
    failed = ratings.eq(1)

    def cumulative(values: Series) -> Series:
        return values.groupby(cards, sort=False).cumsum()

    def count(mask: Series) -> Series:
        return cumulative((mask & positive).astype(np.float32)) + (mask & ~positive)

    sd_fail = np.log1p(count(same_day & ~is_first & failed))
    nsd_fail = np.log1p(count(~same_day & ~is_first & failed))
    sd_pass = np.log1p(count(same_day & ~is_first & passed))
    nsd_pass = np.log1p(count(~same_day & ~is_first & passed))
    times = cumulative(previous_real.where(positive, 0)) + previous_real.where(~positive, 0)
    times = times.astype(np.float32)
    lapse_time = times.where(is_first | ~passed, 0)
    last_lapse = lapse_time.where(positive, 0).groupby(cards, sort=False).cummax()
    time_since_lapse = times - np.maximum(last_lapse, lapse_time)

    hard, good, easy = (ratings.eq(r) for r in (2, 3, 4))
    first_hard, first_good, first_easy = (first_rating.eq(r) for r in (2, 3, 4))
    first_passed = first_rating.gt(1)
    ones = np.ones(len(frame), dtype=np.float32)
    return np.column_stack(
        (
            ones,
            hard,
            good,
            easy,
            hard & is_first,
            ratings.gt(2) & is_first,
            sd_fail,
            nsd_pass,
            nsd_fail,
            sd_pass,
            ones,
            hard,
            good,
            easy,
            first_hard,
            first_good,
            first_easy,
            first_hard & is_first,
            first_good & is_first,
            first_easy & is_first,
            sd_fail,
            nsd_pass,
            transform_elapsed_days_real_np(previous_real.to_numpy(np.float32)),
            nsd_fail,
            nsd_pass,
            sd_pass,
            count(passed) > 0,
            transform_elapsed_days_real_np(time_since_lapse.to_numpy()),
            ones,
            transform_elapsed_days_real_np(times.to_numpy()),
            first_passed * sd_fail,
            first_passed * nsd_fail,
            first_passed * np.log1p(count(same_day)),
            first_passed * np.log1p(count(~same_day)),
        )
    ).astype(np.float32, copy=False)


def _features_at(basis: np.ndarray, elapsed: np.ndarray, same_day: np.ndarray) -> np.ndarray:
    features = basis.copy()
    features[:, LONG_DAY_COLUMNS] *= ~same_day[:, None]
    features[:, SAME_DAY_COLUMNS] *= same_day[:, None]
    features[:, :10] *= transform_elapsed_days_real_np(elapsed)[:, None]
    return features


class LogisticRegression(nn.Module):
    n_epoch = 10
    batch_size = 2**11
    lr = 0.2
    betas = (0.0, 0.85)
    adam_eps = 1e-8
    wd = 0.3

    mean: Tensor
    std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "mean",
            torch.tensor(
                [
                    -0.9012,
                    -0.6941,
                    -0.6258,
                    -0.4678,
                    0.3926,
                    0.1316,
                    0.3508,
                    -0.3259,
                    -0.2125,
                    -0.1402,
                    1.2775,
                    0.0669,
                    0.3914,
                    0.5828,
                    0.9292,
                    1.1583,
                    1.4103,
                    0.9388,
                    0.9164,
                    0.9797,
                    -0.6411,
                    0.4951,
                    0.1038,
                    -0.1564,
                    0.4332,
                    0.3287,
                    0.3429,
                    0.4068,
                    -0.1779,
                    -0.0585,
                    -0.1062,
                    -0.3521,
                    -0.1613,
                    -0.1758,
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "std",
            torch.tensor(
                [
                    0.2869,
                    0.2811,
                    0.2910,
                    0.2166,
                    0.1740,
                    0.1612,
                    0.1428,
                    0.1352,
                    0.1284,
                    0.0331,
                    0.4013,
                    0.2065,
                    0.2022,
                    0.1670,
                    0.2454,
                    0.2954,
                    0.2896,
                    0.3473,
                    0.5685,
                    0.2795,
                    0.1298,
                    0.0467,
                    0.1200,
                    0.1317,
                    0.0785,
                    0.1190,
                    0.0854,
                    0.1634,
                    0.1892,
                    0.1052,
                    0.0750,
                    0.1913,
                    0.1372,
                    0.0783,
                ],
                dtype=torch.float32,
            ),
        )
        self.coef_res = nn.Parameter(torch.zeros_like(self.mean))

    @property
    def coefficients(self) -> Tensor:
        return self.coef_res * self.std + self.mean

    def forward(self, features: Tensor) -> Tensor:
        return torch.mv(features, self.coefficients)

    def fit(self, features: Tensor, labels: Tensor, generator: torch.Generator) -> None:
        n = len(labels)
        weights = features.new_tensor(0.1 + 0.9 * np.power(np.linspace(0, 1, n), 4))
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.wd,
            betas=self.betas,
            eps=self.adam_eps,
            fused=True,
        )
        steps = (n + self.batch_size - 1) // self.batch_size
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.n_epoch * steps)
        for _ in range(self.n_epoch):
            order = torch.randperm(n, generator=generator).to(features.device)
            for rows in order.split(self.batch_size):
                loss = F.binary_cross_entropy_with_logits(
                    self(features[rows]), labels[rows], reduction="none"
                )
                optimizer.zero_grad()
                (loss * weights[rows]).sum().backward()
                optimizer.step()
                scheduler.step()


def _intervals(basis: np.ndarray, coef: np.ndarray, target_drs: list[int]) -> dict[int, np.ndarray]:
    branches = []
    # Prediction artifacts store float32 intervals, so preserve the side of the boundary.
    same_day_max = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
    for lo, hi, masked in (
        (MIN_INTERVAL, same_day_max, LONG_DAY_COLUMNS),
        (1.0, MAX_INTERVAL, SAME_DAY_COLUMNS),
    ):
        weights = coef.copy()
        weights[masked] = 0
        slope = basis[:, :10] @ weights[:10]
        intercept = basis[:, 10:] @ weights[10:]
        u_lo, u_hi = transform_elapsed_days_real_np(np.array([lo, hi]))
        logits_lo = intercept + slope * u_lo
        logits_hi = intercept + slope * u_hi
        branches.append((lo, hi, u_lo, u_hi, slope, intercept, logits_lo, logits_hi))

    intervals = {}
    for dr in target_drs:
        target = dr / 100
        target_logit = logit(target)
        candidates, errors = [], []
        for lo, hi, u_lo, u_hi, slope, intercept, logits_lo, logits_hi in branches:
            # Project onto each branch's attainable logits, including flat or increasing curves.
            projected = np.clip(
                target_logit, np.minimum(logits_lo, logits_hi), np.maximum(logits_lo, logits_hi)
            )
            u = np.divide(
                projected - intercept, slope, out=np.full_like(slope, u_lo), where=slope != 0
            )
            t = np.exp(5 * u.clip(u_lo, u_hi) - 1.3) - TIME_EPS
            candidates.append(t.clip(lo, hi))
            errors.append(np.abs(expit(projected) - target))
        intervals[dr] = np.where(errors[0] <= errors[1], candidates[0], candidates[1])
    return intervals


@register_scheduler("logistic_regression")
class LogisticRegressionScheduler:
    name = "logistic_regression"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        frame = user.revlogs
        review_idx = np.flatnonzero(frame.groupby("card_id", sort=False).cumcount().to_numpy())
        # Both modes use the reference's fractional time and integer-day flag.
        elapsed = frame["elapsed_seconds"].to_numpy(dtype=np.float64).clip(min=0) / SECONDS_PER_DAY
        basis = _feature_basis(user, elapsed)[review_idx]
        same_day = frame["elapsed_days"].to_numpy()[review_idx] <= 0
        features = torch.from_numpy(
            _features_at(basis, elapsed[review_idx].astype(np.float32), same_day)
        )
        labels = torch.from_numpy((frame["rating"].to_numpy()[review_idx] > 1).astype(np.float32))
        eligible = np.flatnonzero(elapsed[review_idx] > 0)
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty(len(review_idx), dtype=np.float64) for dr in target_drs}
        generator = torch.Generator().manual_seed(42)

        def predict(model: LogisticRegression, segment: slice) -> None:
            with torch.no_grad():
                p_recall[segment] = model(features[segment].to(self.device)).sigmoid().cpu().numpy()
                if target_drs:
                    coef = model.coefficients.to(torch.float64).cpu().numpy()
                    for dr, values in _intervals(basis[segment], coef, target_drs).items():
                        intervals[dr][segment] = values

        start = 0
        model = LogisticRegression().to(self.device)
        for count in REFIT_REVIEW_COUNTS:
            if count > len(eligible):
                break
            stop = int(eligible[count - 1]) + 1
            if stop == len(review_idx):
                break
            predict(model, slice(start, stop))
            model = LogisticRegression().to(self.device)
            rows = torch.from_numpy(eligible[:count])
            model.fit(features[rows].to(self.device), labels[rows].to(self.device), generator)
            start = stop
        predict(model, slice(start, None))
        return PredictionOutput(review_idx, p_recall, intervals)
