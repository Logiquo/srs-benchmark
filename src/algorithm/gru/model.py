from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RNNWrapper(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, inputs: Tensor) -> Tensor:
        outputs, _ = self.module(inputs)
        return outputs


class GRUNet(nn.Module):
    """Reference 505-parameter GRU memory model (matches srs-benchmark-ref)."""

    def __init__(
        self,
        input_mean: Tensor | None = None,
        input_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "input_mean",
            torch.zeros(1) if input_mean is None else input_mean.clone().detach(),
        )
        self.register_buffer(
            "input_std",
            torch.ones(1) if input_std is None else input_std.clone().detach(),
        )
        self.n_input = 5  # log(delay) + 4-dim one-hot rating
        self.n_hidden = 7
        self.n_curves = 2

        self.process = nn.Sequential(
            nn.Linear(self.n_input, self.n_hidden),
            nn.SiLU(),
            nn.LayerNorm(self.n_hidden, bias=False),
            RNNWrapper(nn.GRU(input_size=self.n_hidden, hidden_size=self.n_hidden, num_layers=1)),
            nn.LayerNorm(self.n_hidden, bias=False),
            nn.Linear(self.n_hidden, self.n_hidden),
            nn.SiLU(),
            nn.LayerNorm(self.n_hidden, bias=False),
        )

        for name, param in self.named_parameters():
            if "weight_ih" in name or "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias_ih" in name:
                param.data[self.n_hidden : 2 * self.n_hidden].fill_(1.0)

        self.w_fc = nn.Linear(self.n_hidden, self.n_curves)
        self.s_fc = nn.Linear(self.n_hidden, self.n_curves)
        self.d_fc = nn.Linear(self.n_hidden, self.n_curves)

    def set_normalization_params(self, mean_i: Tensor, std_i: Tensor) -> None:
        if mean_i.shape != (1,) or std_i.shape != (1,):
            raise ValueError(f"Expected normalization shape (1,), got {tuple(mean_i.shape)} and {tuple(std_i.shape)}")
        if not torch.isfinite(mean_i).all() or not torch.isfinite(std_i).all() or (std_i <= 0).any():
            raise ValueError("Normalization mean/std must be finite and std must be strictly positive.")
        dev = self.input_mean.device
        dtype = self.input_mean.dtype
        self.register_buffer("input_mean", mean_i.to(device=dev, dtype=dtype).clone().detach())
        self.register_buffer("input_std", std_i.to(device=dev, dtype=dtype).clone().detach())

    def forward(self, x_lni: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x_lni: [SeqLen, BatchSize, 2] = (delay, rating) -> (w, s, d) each [L, B, 2]."""
        x_rating = x_lni[..., -1:]
        x_features = x_lni[..., :-1]

        x_main = (torch.log(1e-5 + x_features[..., :1]) - self.input_mean) / self.input_std
        x_rating = torch.maximum(x_rating, torch.ones_like(x_rating))
        x_rating = F.one_hot(x_rating.squeeze(-1).long() - 1, num_classes=4).float()
        x = torch.cat([x_main, x_rating], dim=-1)
        x_lnh = self.process(x)

        w_lnh = F.softmax(self.w_fc(x_lnh), dim=-1)
        s_lnh = torch.exp(torch.clamp(self.s_fc(x_lnh), min=-25.0, max=25.0))
        d_lnh = torch.exp(torch.clamp(self.d_fc(x_lnh), min=-25.0, max=25.0))
        return w_lnh, s_lnh, d_lnh

    def forgetting_curve(self, t_nh: Tensor, w_nh: Tensor, s_nh: Tensor, d_nh: Tensor) -> Tensor:
        # Use log1p + exp for float32 numerical accuracy when t / s is very small.
        log_base = torch.log1p(t_nh / (1e-7 + s_nh))
        return (1.0 - 1e-7) * torch.sum(w_nh * torch.exp(-d_nh * log_base), dim=-1)

    @torch.no_grad()
    def interval(
        self,
        w_nh: Tensor,
        s_nh: Tensor,
        d_nh: Tensor,
        dr: float,
        *,
        lo_days: float = 1.0 / 86400.0,
        hi_days: float = 36500.0,
        steps: int = 30,
    ) -> Tensor:
        """Vectorized log-space bisection solving forgetting_curve(t, w, s, d) == dr."""
        if not (0.0 < dr < 1.0):
            raise ValueError(f"Desired retention must be in (0, 1), got {dr}")
        if not (0.0 < lo_days < hi_days) or steps < 1:
            raise ValueError(f"Invalid bisection bounds/steps: lo={lo_days}, hi={hi_days}, steps={steps}")
        lo = torch.full((w_nh.shape[0],), math.log(lo_days), device=w_nh.device, dtype=w_nh.dtype)
        hi = torch.full((w_nh.shape[0],), math.log(hi_days), device=w_nh.device, dtype=w_nh.dtype)
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            t_mid = torch.exp(mid).unsqueeze(-1).expand_as(w_nh)
            p_mid = self.forgetting_curve(t_mid, w_nh, s_nh, d_nh)
            lo = torch.where(p_mid > dr, mid, lo)
            hi = torch.where(p_mid <= dr, mid, hi)
        return torch.exp(0.5 * (lo + hi))

    def batch_process(
        self,
        sequences: Tensor,
        delta_ts: Tensor,
        seq_lens: Tensor,
    ) -> dict[str, Tensor]:
        w_lnh, s_lnh, d_lnh = self.forward(sequences)
        _, n, h = w_lnh.shape
        batch_idx = torch.arange(n, device=sequences.device)
        delta_nh = delta_ts.unsqueeze(-1).expand(n, h)
        w_nh = w_lnh[seq_lens - 1, batch_idx]
        s_nh = s_lnh[seq_lens - 1, batch_idx]
        d_nh = d_lnh[seq_lens - 1, batch_idx]
        retentions = self.forgetting_curve(delta_nh, w_nh, s_nh, d_nh)
        return {"retentions": retentions, "stabilities": s_nh, "w": w_nh, "d": d_nh}
