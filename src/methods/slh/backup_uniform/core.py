from __future__ import annotations

import torch


class SeaFilter:
    """Mean-normalized, separable SEA Wiener filter for packed target-image tokens."""

    def __init__(self, height: int, width: int, device: torch.device, power_exp: float) -> None:
        self.shape = (height, width)
        self.row_power = torch.fft.fftfreq(height, device=device, dtype=torch.float32).abs().pow(power_exp)
        self.col_power = torch.fft.fftfreq(width, device=device, dtype=torch.float32).abs().pow(power_exp)

    def __call__(self, tokens: torch.Tensor, sigma: float) -> torch.Tensor:
        sigma = min(max(sigma, 1e-6), 1.0 - 1e-6)
        signal = 1.0 - sigma
        # The common numerator cancels under mean normalization. Compute the
        # mean on each full axis before taking the half-spectrum for rfft2.
        row_gain = (signal**2 + sigma**2 * self.row_power).reciprocal()
        col_gain = (signal**2 + sigma**2 * self.col_power).reciprocal()
        row_gain = row_gain / row_gain.mean()
        col_gain = col_gain / col_gain.mean()
        gain = row_gain[:, None] * col_gain[None, : self.shape[1] // 2 + 1]

        spatial = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[-1], *self.shape)
        spectrum = torch.fft.rfft2(spatial.float().contiguous())
        return torch.fft.irfft2(spectrum * gain, s=self.shape)


def relative_l1(current: torch.Tensor, previous: torch.Tensor) -> float:
    # One scalar synchronization per online decision; the benchmark timer
    # includes this cost. Keep the reduction in fp32.
    distance = (current - previous).abs().mean() / previous.abs().mean().clamp_min(1e-16)
    return float(distance.item())
