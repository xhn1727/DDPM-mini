from __future__ import annotations

import torch
from .schedules import Schedule

class ForwardDiffusion:
    def __init__(self, schedule: Schedule):
        self.schedule = schedule

    def __call__(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x0)
            
        bar_alphas = self.schedule.bar_alphas.to(x0.device)
        t = t.to(x0.device)
        bar_alpha = bar_alphas[t]

        bar_alpha = bar_alpha.reshape(-1, 1, 1, 1)

        x_t = (torch.sqrt(bar_alpha) * x0 + torch.sqrt(1 - bar_alpha) * noise)

        return x_t, noise
