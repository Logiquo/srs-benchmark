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


class ResBlock(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, inputs: Tensor) -> Tensor:
        return self.module(inputs) + inputs


class LSTMNet(nn.Module):
    """Reference 8,851 / 8,873-parameter LSTM memory model (matches srs-benchmark-ref)."""

    def __init__(
        self,
        *,
        use_duration: bool = False,
        input_mean: Tensor | None = None,
        input_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.use_duration_feature = use_duration
        num_main_inputs = 1 + (1 if use_duration else 0)
        self.register_buffer(
            "input_mean",
            torch.zeros(num_main_inputs) if input_mean is None else input_mean.clone().detach(),
        )
        self.register_buffer(
            "input_std",
            torch.ones(num_main_inputs) if input_std is None else input_std.clone().detach(),
        )
        self.n_input = num_main_inputs + 4  # [log(delay), optional log(duration)] + 4-dim rating
        self.n_hidden = 20
        self.n_curves = 3

        self.process = nn.Sequential(
            nn.Linear(self.n_input, self.n_hidden),
            nn.SiLU(),
            nn.LayerNorm(self.n_hidden, bias=False),
            nn.Linear(self.n_hidden, self.n_hidden),
            nn.SiLU(),
            ResBlock(
                nn.Sequential(
                    nn.LayerNorm(self.n_hidden, bias=False),
                    RNNWrapper(nn.LSTM(input_size=self.n_hidden, hidden_size=self.n_hidden, num_layers=1)),
                )
            ),
            ResBlock(
                nn.Sequential(
                    nn.LayerNorm(self.n_hidden),
                    RNNWrapper(nn.LSTM(input_size=self.n_hidden, hidden_size=self.n_hidden, num_layers=1)),
                )
            ),
            ResBlock(
                nn.Sequential(
                    nn.LayerNorm(self.n_hidden, bias=False),
                    nn.Linear(self.n_hidden, self.n_hidden),
                    nn.SiLU(),
                    nn.LayerNorm(self.n_hidden, bias=False),
                    nn.Linear(self.n_hidden, self.n_hidden),
                    nn.SiLU(),
                )
            ),
            nn.LayerNorm(self.n_hidden, bias=False),
            nn.Linear(self.n_hidden, self.n_hidden),
            nn.SiLU(),
        )

        for name, param in self.named_parameters():
            if "weight_ih" in name or "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias_ih" in name:
                start_index = len(param.data) // 4
                end_index = len(param.data) // 2
                param.data[start_index:end_index].fill_(1.0)

        self.w_fc = nn.Linear(self.n_hidden, self.n_curves)
        self.s_fc = nn.Linear(self.n_hidden, self.n_curves)
        self.d_fc = nn.Linear(self.n_hidden, self.n_curves)

    def set_normalization_params(self, mean_i: Tensor, std_i: Tensor) -> None:
        expected = (2,) if self.use_duration_feature else (1,)
        if mean_i.shape != expected or std_i.shape != expected:
            raise ValueError(f"Expected normalization shape {expected}, got {tuple(mean_i.shape)} and {tuple(std_i.shape)}")
        if not torch.isfinite(mean_i).all() or not torch.isfinite(std_i).all() or (std_i <= 0).any():
            raise ValueError("Normalization mean/std must be finite and std must be strictly positive.")
        dev = self.input_mean.device
        dtype = self.input_mean.dtype
        self.register_buffer("input_mean", mean_i.to(device=dev, dtype=dtype).clone().detach())
        self.register_buffer("input_std", std_i.to(device=dev, dtype=dtype).clone().detach())

    def forward(self, x_lni: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x_lni: [SeqLen, BatchSize, 2 or 3] -> (w, s, d) each [L, B, 3]."""
        expected_dim = 3 if self.use_duration_feature else 2
        if x_lni.shape[-1] != expected_dim:
            raise ValueError(f"Expected last dim {expected_dim} (use_duration={self.use_duration_feature}), got {x_lni.shape[-1]}")
        x_rating = x_lni[..., -1:]
        x_features = x_lni[..., :-1]

        x_delay = torch.log(1e-5 + x_features[..., :1])
        if self.use_duration_feature:
            x_duration = torch.log(torch.clamp(x_features[..., 1:2], min=100.0, max=60000.0))
            x_main = torch.cat([x_delay, x_duration], dim=-1)
        else:
            x_main = x_delay

        x_main = (x_main - self.input_mean) / self.input_std
        x_rating = torch.maximum(x_rating, torch.ones_like(x_rating))
        x_rating = F.one_hot(x_rating.squeeze(-1).long() - 1, num_classes=4).float()
        x = torch.cat([x_main, x_rating], dim=-1)
        x_lnh = self.process(x)

        w_lnh = F.softmax(self.w_fc(x_lnh), dim=-1)
        s_lnh = torch.exp(torch.clamp(self.s_fc(x_lnh), min=-25.0, max=25.0))
        d_lnh = torch.exp(torch.clamp(self.d_fc(x_lnh), min=-25.0, max=25.0))
        return w_lnh, s_lnh, d_lnh

    def forgetting_curve(self, t_nh: Tensor, w_nh: Tensor, s_nh: Tensor, d_nh: Tensor) -> Tensor:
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
