import math
import torch
from torch import nn

class TimeEmbedding(nn.Module):
    """let the model know the current time step for each image."""

    frequencies: torch.Tensor

    def __init__(self, dim=128):
        super().__init__()

        if dim < 4 or dim % 2 != 0:
            raise ValueError("dim must be an even integer >= 4")

        self.dim = dim
        half_dim = dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half_dim).float() / (half_dim - 1))
        
        self.register_buffer("frequencies", frequencies)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):

        angles = t.float()[:, None] * self.frequencies[None, :]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)

        return self.mlp(embedding)


class ResidualBlock(nn.Module):
    """Maintain image size, change feature channels, and incorporate time step information."""

    def __init__(self, in_channels, out_channels, time_dim=128):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.GroupNorm(1, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels),
        )

        self.conv2 = nn.Sequential(
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, time_embedding):

        h = self.conv1(x)

        time_feature = self.time_projection(time_embedding)
        # [B, C] → [B, C, 1, 1], each channel adds its own time information.
        h = h + time_feature[:, :, None, None]
        h = self.conv2(h)

        return h + self.shortcut(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, time_dim=128):
        super().__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.time_embedding = TimeEmbedding(time_dim)

        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Downsampling path: 32×32 → 16×16 → 8×8.
        self.encoder1 = ResidualBlock(base_channels, base_channels, time_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.encoder2 = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1)

        self.middle = ResidualBlock(base_channels * 4, base_channels * 4, time_dim)

        # Upsampling path: 8×8 → 16×16 → 32×32.
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
        )
        # After concatenating with encoder2, the input channels are 2C + 2C = 4C.
        self.decoder2 = ResidualBlock(base_channels * 4, base_channels * 2, time_dim)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
        )
        self.decoder1 = ResidualBlock(base_channels * 2, base_channels, time_dim)

        # Noise can be positive or negative, so the last layer does not use sigmoid or tanh.
        self.output = nn.Sequential(
            nn.GroupNorm(1, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, 3, padding=1),
        )

    def forward(self, xt, t):

        if xt.ndim != 4 or xt.shape[1] != self.in_channels:
            raise ValueError("xt must have shape [B, in_channels, H, W]")
        if xt.shape[2] % 4 != 0 or xt.shape[3] % 4 != 0:
            raise ValueError("Image height and width must be divisible by 4")
        if t.ndim != 1 or t.shape[0] != xt.shape[0]:
            raise ValueError("t must have shape [B], one timestep per image")

        time_embedding = self.time_embedding(t.to(xt.device))
        x = self.input_conv(xt)

        skip1 = self.encoder1(x, time_embedding)
        x = self.down1(skip1)
        skip2 = self.encoder2(x, time_embedding)
        x = self.down2(skip2)

        x = self.middle(x, time_embedding)

        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.decoder2(x, time_embedding)

        x = self.up1(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.decoder1(x, time_embedding)

        return self.output(x)
