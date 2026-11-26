from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from algorithm.base import PredictionOutput
from algorithm.registry import register_scheduler
from benchmark.config import Mode
from benchmark.data import UserData

REFIT_REVIEW_COUNTS: tuple[int, ...] = tuple(2**k for k in range(6, 25))
BATCH_SIZE = 512
N_EPOCHS = 5
LEARNING_RATE = 0.04
SECONDS_PER_DAY = 86400
MIN_INTERVAL, MAX_INTERVAL = 1 / SECONDS_PER_DAY, 36500.0


class HLRModel(nn.Module):
    """Half-life regression on square-root counts of prior successes and failures."""

    init_w = (2.5819, -0.8674, 2.7245)

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 1, dtype=torch.float32)
        self.fc.weight = nn.Parameter(torch.tensor([self.init_w[:2]], dtype=torch.float32))
        self.fc.bias = nn.Parameter(torch.tensor([self.init_w[2]], dtype=torch.float32))

    def forward(self, features: Tensor) -> Tensor:
        return 2 ** self.fc(features)

    @staticmethod
    def forgetting_curve(elapsed: Tensor, half_life: Tensor) -> Tensor:
        return 0.5 ** (elapsed / half_life)

    @staticmethod
    def interval(half_life: Tensor, target: float) -> Tensor:
        return (half_life * (math.log(target) / math.log(0.5))).clamp(MIN_INTERVAL, MAX_INTERVAL)


def _fit(model: HLRModel, features: Tensor, elapsed: Tensor, labels: Tensor) -> None:
    # HLR's feature vectors all have length two, so BatchDataset keeps chronological order.
    batches = list(
        zip(features.split(BATCH_SIZE), elapsed.split(BATCH_SIZE), labels.split(BATCH_SIZE))
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(batches) * N_EPOCHS)
    generator = torch.Generator().manual_seed(2023)

    def batch_loss(x: Tensor, t: Tensor, y: Tensor) -> Tensor:
        recall = model.forgetting_curve(t, model(x).squeeze(-1))
        return F.binary_cross_entropy(recall, y, reduction="none").sum()

    with torch.no_grad():
        best_loss = sum(batch_loss(*batch).item() for batch in batches)
        best_state = deepcopy(model.state_dict())

    for _ in range(N_EPOCHS):
        for i in torch.randperm(len(batches), generator=generator).tolist():
            optimizer.zero_grad()
            batch_loss(*batches[i]).backward()
            optimizer.step()
            scheduler.step()

        with torch.no_grad():
            loss = sum(batch_loss(*batch).item() for batch in batches)
            if loss < best_loss:
                best_loss = loss
                best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)


@register_scheduler("hlr")
class HLRScheduler:
    name = "hlr"
    supported_modes: tuple[Mode, ...] = ("day", "sec")

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)

    def predict_user(self, user: UserData, target_drs: list[int], mode: Mode) -> PredictionOutput:
        frame = user.revlogs
        passed = frame["rating"].gt(1)
        cards = frame["card_id"]
        counts_series = frame.groupby("card_id", sort=False).cumcount()
        counts = counts_series.to_numpy()
        column, scale = (
            ("elapsed_seconds", SECONDS_PER_DAY) if mode == "sec" else ("elapsed_days", 1)
        )
        raw_delta = frame[column].to_numpy(dtype=np.float64)
        if mode == "day":
            kept = frame["elapsed_days"].ne(0) | counts_series.eq(0)
            kept_passed = kept & passed
            prior_total = (kept.groupby(cards, sort=False).cumsum() - kept).to_numpy()
            prior_successes = (
                kept_passed.groupby(cards, sort=False).cumsum() - kept_passed
            ).to_numpy()
        else:
            prior_total = counts
            prior_successes = (passed.groupby(cards, sort=False).cumsum() - passed).to_numpy()
        review_idx = np.flatnonzero(counts)
        history = np.column_stack((prior_successes, prior_total - prior_successes))[review_idx]
        delta = raw_delta[review_idx] / scale
        eligible = np.flatnonzero(delta > 0)
        features = torch.as_tensor(np.sqrt(history), dtype=torch.float32, device=self.device)
        elapsed = torch.as_tensor(delta.clip(min=0), dtype=torch.float32, device=self.device)
        labels = torch.as_tensor(
            passed.to_numpy()[review_idx], dtype=torch.float32, device=self.device
        )
        p_recall = np.empty(len(review_idx), dtype=np.float32)
        intervals = {dr: np.empty_like(p_recall) for dr in target_drs}

        def predict(model: HLRModel, segment: slice) -> None:
            with torch.no_grad():
                half_life = model(features[segment]).squeeze(-1)
                p_recall[segment] = (
                    model.forgetting_curve(elapsed[segment], half_life).cpu().numpy()
                )
                for dr, values in intervals.items():
                    values[segment] = model.interval(half_life, dr / 100).cpu().numpy()

        start = 0
        model = HLRModel().to(self.device)
        for count in REFIT_REVIEW_COUNTS:
            if count > len(eligible):
                break
            # The milestone review is predicted before its outcome enters the fit.
            stop = int(eligible[count - 1]) + 1
            if stop == len(review_idx):
                break
            predict(model, slice(start, stop))
            model = HLRModel().to(self.device)
            rows = torch.as_tensor(eligible[:count], device=self.device)
            _fit(model, features[rows], elapsed[rows], labels[rows])
            start = stop
        predict(model, slice(start, None))
        return PredictionOutput(review_idx, p_recall, intervals)
