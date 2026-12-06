import torch
import numpy as np

class Schedule:
    def __init__(self, alphas: torch.Tensor)->None:

        self.alphas = alphas
        self.betas = 1.0 - alphas
        self.Total_T = len(alphas)

        self.bar_alphas = torch.cumprod(self.alphas, dim=0)
        self.bar_alphas_prev = torch.cat([torch.ones_like(self.bar_alphas[:1]), self.bar_alphas[:-1]])


class LinearBetaSchedule(Schedule):
    def __init__(self, start_beta=1e-4, end_beta=0.02, Total_T=1000)->None:

        self.start_beta = start_beta
        self.end_beta = end_beta
        self.Total_T = Total_T

        alphas = 1.0 - torch.linspace(start_beta, end_beta, Total_T)

        super().__init__(alphas)