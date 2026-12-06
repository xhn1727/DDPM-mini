import torch
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets
from torch.utils.data import DataLoader

from diffusion_lab.diffusion.dataset import DDPMImageDataset
from diffusion_lab.diffusion.schedules import LinearBetaSchedule
from diffusion_lab.diffusion.forward import ForwardDiffusion


def main():

    root = Path(__file__).resolve().parents[2] / "datasets"

    source = datasets.MNIST(
        root=str(root),
        train=True,
        download=True,
        transform=None,
    )

    dataset = DDPMImageDataset(
        source,
        image_size=32,
        channels=1,
        return_labels=False,
    )

    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    schedule = LinearBetaSchedule(Total_T=1000)
    forward = ForwardDiffusion(schedule)

    # take a single image and repeat it for each time step
    image = next(iter(loader))[:1]
    t = torch.tensor([0, 99, 299, 599, 999])
    x0 = image.repeat(len(t), 1, 1, 1)

    # using the same noise for all time steps
    noise = torch.randn_like(image).repeat(len(t), 1, 1, 1)
    x_t, _ = forward(x0, t, noise)


    images = torch.cat([image, x_t], dim=0)
    images = ((images + 1) / 2).clamp(0, 1)

    titles = ["Original"] + [f"Step {index + 1}" for index in t.tolist()]

    fig, axes = plt.subplots(1, len(images), figsize=(15, 3))

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img[0].numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()