from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import Tensor, nn

from benchmark.config import Mode

_LOG_09 = -0.10536051565782628


class ExpActivation(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.exp(-x).clamp(0.0001, 0.9999)


class NN17ParameterClipper:
    def __init__(self, *, s_min: float, init_s_max: float = 100.0) -> None:
        self.s_min = s_min
        self.init_s_max = init_s_max

    def __call__(self, module: nn.Module) -> None:
        if hasattr(module, "S0"):
            w = module.S0.data
            for i in range(4):
                w[i] = w[i].clamp(self.s_min, self.init_s_max)
        if hasattr(module, "D0"):
            w = module.D0.data
            for i in range(4):
                w[i] = w[i].clamp(0.0, 1.0)
        if hasattr(module, "sinc_w"):
            w = module.sinc_w.data
            w[0] = w[0].clamp(-5.0, 5.0)
            w[1] = w[1].clamp(0.0, 1.0)
            w[2] = w[2].clamp(-5.0, 5.0)


class NN17Net(nn.Module):
    """39-parameter NN-17 memory model with batch-independent init and safe interval inversion."""

    init_s: ClassVar[list[float]] = [1.0, 2.5, 4.5, 10.0]
    init_d: ClassVar[list[float]] = [1.0, 0.72, 0.07, 0.05]
    w: ClassVar[list[float]] = [1.26, 0.0, 0.67]

    def __init__(self, mode: Mode = "day") -> None:
        super().__init__()
        self.mode = mode
        self.s_min = 0.0001 if mode == "sec" else 0.01
        self.s_max = 36500.0
        self.init_s_max = 100.0
        self.hidden_size = 1

        self.S0 = nn.Parameter(torch.tensor(self.init_s, dtype=torch.float32))
        self.D0 = nn.Parameter(torch.tensor(self.init_d, dtype=torch.float32))
        self.sinc_w = nn.Parameter(torch.tensor(self.w, dtype=torch.float32))

        self.rw = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, 1),
            nn.Softplus(),
            ExpActivation(),
        )
        self.next_d = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, 1),
            nn.Sigmoid(),
        )
        self.pls = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, 1),
            nn.Softplus(),
        )
        self.sinc = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, 1),
            nn.Softplus(),
        )
        self.best_sinc = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, 1),
            nn.Softplus(),
        )
        self.clipper = NN17ParameterClipper(s_min=self.s_min, init_s_max=self.init_s_max)

    def forgetting_curve(self, t: Tensor, s: Tensor) -> Tensor:
        return 0.9 ** (t / s)

    def inverse_forgetting_curve(self, r: Tensor, t: Tensor) -> Tensor:
        return _LOG_09 / torch.log(r) * t

    def step(self, x: Tensor, state: Tensor, *, is_first_step: bool) -> Tensor:
        """x: [B, 3] = (delta_t, rating, lapses), state: [B, 2] = (stability, difficulty)."""
        delta_t = x[:, 0].unsqueeze(1)
        rating = x[:, 1].unsqueeze(1)
        lapses = x[:, 2].unsqueeze(1)

        if is_first_step:
            r_idx = (x[:, 1].long() - 1).clamp(0, 3)
            new_s = self.S0[r_idx].unsqueeze(1)
            new_d = self.D0[r_idx].unsqueeze(1)
        else:
            last_s = state[:, 0].unsqueeze(1)
            last_d = state[:, 1].unsqueeze(1)

            rt = self.forgetting_curve(delta_t, last_s).clamp(0.0001, 0.9999)
            rw = self.rw(torch.cat([last_d, last_s, rt], dim=1)).clamp(0.0001, 0.9999)
            sr = self.inverse_forgetting_curve(rw, delta_t).clamp(self.s_min, self.s_max)

            new_d = self.next_d(torch.cat([last_d, rw, rating], dim=1))
            pls = self.pls(torch.cat([rw, lapses], dim=1)).clamp(self.s_min, self.s_max)

            sinc_t = (
                1.0
                + torch.exp(self.sinc_w[0])
                * (5.0 * (1.0 - new_d) + 1.0)
                * torch.pow(sr, -self.sinc_w[1])
                * torch.exp(-rw * self.sinc_w[2])
            )
            sinc_nn = 1.0 + self.sinc(torch.cat([new_d, sr, rw], dim=1))
            best_sinc = (1.0 + self.best_sinc(torch.cat([sinc_t, sinc_nn], dim=1))).clamp(1.0, 100.0)

            new_s = torch.where(rating > 1, sr * best_sinc, pls)

        new_s = new_s.clamp(self.s_min, self.s_max)
        return torch.cat([new_s, new_d], dim=1)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """inputs: [SeqLen, BatchSize, 3] -> (states [SeqLen, BatchSize, 2], last_state [BatchSize, 2])."""
        state = torch.ones((inputs.shape[1], 2), device=inputs.device, dtype=inputs.dtype)
        outputs = []
        for idx, x in enumerate(inputs):
            state = self.step(x, state, is_first_step=(idx == 0))
            outputs.append(state)
        return torch.stack(outputs), state

    def batch_process(
        self,
        sequences: Tensor,
        delta_ts: Tensor,
        seq_lens: Tensor,
    ) -> dict[str, Tensor]:
        outputs, _ = self.forward(sequences)
        batch_idx = torch.arange(sequences.shape[1], device=sequences.device)
        stabilities = outputs[seq_lens - 1, batch_idx, 0]
        difficulties = outputs[seq_lens - 1, batch_idx, 1]
        theoretical_r = self.forgetting_curve(delta_ts, stabilities)
        retentions = self.rw(torch.stack([difficulties, stabilities, theoretical_r], dim=1)).squeeze(1)
        return {"retentions": retentions, "stabilities": stabilities, "difficulties": difficulties}

    @torch.no_grad()
    def interval(
        self,
        stabilities: Tensor,
        difficulties: Tensor,
        dr: float,
        *,
        lo_days: float = 1.0 / 86400.0,
        hi_days: float = 36500.0,
        grid_points: int = 64,
        refine_steps: int = 16,
    ) -> Tensor:
        """Log-grid bracket search + local bisection robust to non-monotonic `rw` MLPs."""
        if not (0.0 < dr < 1.0):
            raise ValueError(f"Desired retention must be in (0, 1), got {dr}")
        if not (0.0 < lo_days < hi_days) or grid_points < 2 or refine_steps < 1:
            raise ValueError(f"Invalid interval search args: lo={lo_days}, hi={hi_days}, grid={grid_points}")
        n = stabilities.shape[0]
        if n == 0:
            return torch.empty_like(stabilities)

        log_grid = torch.linspace(
            math.log(lo_days),
            math.log(hi_days),
            grid_points,
            device=stabilities.device,
            dtype=stabilities.dtype,
        )  # [G]
        t_grid = torch.exp(log_grid).unsqueeze(0).expand(n, grid_points)  # [N, G]
        s_exp = stabilities.unsqueeze(1).expand(n, grid_points)
        d_exp = difficulties.unsqueeze(1).expand(n, grid_points)
        rt = self.forgetting_curve(t_grid, s_exp)
        rw_in = torch.stack([d_exp, s_exp, rt], dim=-1).reshape(-1, 3)
        p_grid = self.rw(rw_in).reshape(n, grid_points)  # [N, G]

        # Find earliest bracket [k, k+1] where p crosses dr (either down or up)
        diff = p_grid - dr
        sign_change = (diff[:, :-1] * diff[:, 1:]) <= 0.0  # [N, G-1]
        has_cross = sign_change.any(dim=1)
        first_idx = sign_change.float().argmax(dim=1)  # [N]

        # Refine inside the bracket [log_grid[k], log_grid[k+1]]
        lo = log_grid[first_idx]
        hi = log_grid[(first_idx + 1).clamp(max=grid_points - 1)]
        p_lo = p_grid[torch.arange(n, device=stabilities.device), first_idx]
        decreasing = p_lo >= dr

        for _ in range(refine_steps):
            mid = 0.5 * (lo + hi)
            t_mid = torch.exp(mid)
            rt_mid = self.forgetting_curve(t_mid, stabilities)
            p_mid = self.rw(torch.stack([difficulties, stabilities, rt_mid], dim=1)).squeeze(1)
            move_lo = torch.where(decreasing, p_mid > dr, p_mid < dr)
            lo = torch.where(move_lo, mid, lo)
            hi = torch.where(move_lo, hi, mid)

        t_cross = torch.exp(0.5 * (lo + hi))
        # Fallback if curve never crosses dr: pick grid point with retention closest to dr
        best_idx = diff.abs().argmin(dim=1)
        t_fallback = torch.exp(log_grid[best_idx])
        return torch.where(has_cross, t_cross, t_fallback)
