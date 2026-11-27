from __future__ import annotations

import torch
from torch import Tensor, nn

from benchmark.config import Mode


class TransformerNet(nn.Module):
    """Padding-masked 127-parameter Transformer memory model (matches srs-benchmark-ref)."""

    decay: float = -0.5
    factor: float = 0.9 ** (1.0 / decay) - 1.0

    def __init__(self, mode: Mode = "day") -> None:
        super().__init__()
        self.mode = mode
        self.n_input = 2
        self.n_hidden = 2
        self.n_out = 1
        self.n_layers = 1
        self.transformer = nn.Transformer(
            d_model=self.n_input,
            nhead=self.n_input,
            num_encoder_layers=self.n_layers,
            num_decoder_layers=self.n_layers,
            dim_feedforward=self.n_hidden,
        )
        self.fc = nn.Linear(self.n_input, self.n_out)

    def forward(
        self,
        src: Tensor,
        seq_lens: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        """src: [SeqLen, BatchSize, 2] -> (stabilities [SeqLen, BatchSize, 1], None).

        When ``seq_lens`` is provided, padded positions ``>= seq_lens`` are masked in both
        encoder self-attention and decoder cross-attention so predictions are strictly
        invariant to batch padding.
        """
        seq_len, batch_size, _ = src.shape
        tgt = torch.zeros((1, batch_size, self.n_input), device=src.device, dtype=src.dtype)
        pad_mask: Tensor | None = None
        if seq_lens is not None:
            positions = torch.arange(seq_len, device=src.device).unsqueeze(0)  # [1, L]
            pad_mask = positions >= seq_lens.unsqueeze(1)  # [B, L], True = ignore
        output = self.transformer(
            src,
            tgt,
            src_key_padding_mask=pad_mask,
            memory_key_padding_mask=pad_mask,
        )
        output = self.fc(output)
        output = torch.exp(output).repeat(seq_len, 1, 1)
        return output, None

    def forgetting_curve(self, t: Tensor, s: Tensor) -> Tensor:
        return (1.0 + self.factor * t / s) ** self.decay

    def interval(self, s: Tensor, dr: float) -> Tensor:
        """Exact closed-form inverse of forgetting_curve(t, s) == dr for dr in (0, 1)."""
        if not (0.0 < dr < 1.0):
            raise ValueError(f"Desired retention must be in (0, 1), got {dr}")
        return s / self.factor * (dr ** (1.0 / self.decay) - 1.0)

    def batch_process(
        self,
        sequences: Tensor,
        delta_ts: Tensor,
        seq_lens: Tensor,
    ) -> dict[str, Tensor]:
        outputs, _ = self.forward(sequences, seq_lens=seq_lens)
        batch_idx = torch.arange(sequences.shape[1], device=sequences.device)
        stabilities = outputs[seq_lens - 1, batch_idx, 0]
        retentions = self.forgetting_curve(delta_ts, stabilities)
        return {"retentions": retentions, "stabilities": stabilities}
