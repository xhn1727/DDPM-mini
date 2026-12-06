import torch
from .schedules import Schedule


class ReverseDiffusion:
    def __init__(self, schedule: Schedule):

        self.schedule = schedule

    @torch.no_grad()
    def step(self, model, xt, index):

        if not 0 <= index < self.schedule.Total_T:
            raise ValueError("index is outside the schedule")

        t = torch.full((xt.shape[0],), index, device=xt.device, dtype=torch.long)
        predicted_noise = model(xt, t)

        alpha = self.schedule.alphas[index].to(xt.device)
        beta = self.schedule.betas[index].to(xt.device)
        bar_alpha = self.schedule.bar_alphas[index].to(xt.device)
        bar_alpha_prev = self.schedule.bar_alphas_prev[index].to(xt.device)

        mean = (xt - beta / torch.sqrt(1 - bar_alpha) * predicted_noise) / torch.sqrt(alpha)

        # index=0 is corresponding to the final step, no noise is added.
        if index == 0:
            return mean

        variance = beta * (1 - bar_alpha_prev) / (1 - bar_alpha)
        noise = torch.randn_like(xt)

        return mean + torch.sqrt(variance.clamp(min=0)) * noise

    @torch.no_grad()
    def __call__(self, model, shape, save_interval=None):

        if len(shape) != 4 or any(size <= 0 for size in shape):
            raise ValueError("shape must contain positive B, C, H, W")
        if save_interval is not None and save_interval <= 0:
            raise ValueError("save_interval must be positive")

        parameter = next(model.parameters())
        xt = torch.randn(shape, device=parameter.device, dtype=parameter.dtype)

        snapshots = []
        timesteps = []
        if save_interval is not None:
            snapshots.append(xt.detach().cpu().clone())
            timesteps.append(self.schedule.Total_T)
        was_training = model.training
        model.eval()

        try:
            for index in reversed(range(self.schedule.Total_T)):
                xt = self.step(model, xt, index)
                completed_steps = self.schedule.Total_T - index
                if save_interval is not None and (completed_steps % save_interval == 0 or index == 0):
                    snapshots.append(xt.detach().cpu().clone())
                    timesteps.append(index)
        finally:
            model.train(was_training)

        if save_interval is not None:
            return xt, snapshots, timesteps

        return xt
