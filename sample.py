from pathlib import Path
import argparse
import math

from PIL import Image, ImageDraw
import torch
from torchvision.utils import save_image, make_grid
from torchvision.transforms.functional import to_pil_image

from diffusion_lab.diffusion.model import UNet
from diffusion_lab.diffusion.sampling import ReverseDiffusion
from diffusion_lab.diffusion.schedules import Schedule


def save_trajectory(snapshots, timesteps, output):

    images = torch.stack(snapshots, dim=1)
    batch_size, columns, channels, height, width = images.shape
    images = ((images + 1) / 2).clamp(0, 1)
    images = images.reshape(batch_size * columns, channels, height, width)

    images = torch.nn.functional.interpolate(images, size=(96, 96), mode="nearest")
    grid = to_pil_image(make_grid(images, nrow=columns, padding=4)).convert("RGB")
    canvas = Image.new("RGB", (grid.width, grid.height + 24), "white")
    canvas.paste(grid, (0, 24))
    draw = ImageDraw.Draw(canvas)
    for column, timestep in enumerate(timesteps):
        draw.text((4 + column * 100, 6), f"t={timestep}", fill="black")
    canvas.save(output)

def main():

    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate images with a trained DDPM")
    parser.add_argument("--checkpoint", type=Path, default=project_root / "checkpoints/latest.pt")
    parser.add_argument("--output", type=Path, default=project_root / "samples/generated.png")
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-interval", type=int, default=100)
    args = parser.parse_args()

    if args.num_images <= 0:
        parser.error("num-images must be positive")
    if args.save_interval <= 0:
        parser.error("save-interval must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    schedule = Schedule(checkpoint["alphas"].to(device))
    sampler = ReverseDiffusion(schedule)
    image_size = checkpoint["image_size"]
    channels = checkpoint["model_config"]["in_channels"]

    print(f"Generating {args.num_images} images on {device}, {schedule.Total_T} reverse steps...", flush=True)
    images, snapshots, timesteps = sampler(
        model, (args.num_images, channels, image_size, image_size),
        save_interval=args.save_interval,
    )

    images = ((images + 1) / 2).clamp(0, 1).cpu()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(images, args.output, nrow=math.ceil(math.sqrt(args.num_images)))
    trajectory_output = args.output.with_name(args.output.stem + "_trajectory.png")
    save_trajectory(snapshots, timesteps, trajectory_output)
    print(f"Saved images: {args.output}")
    print(f"Saved sampling trajectory: {trajectory_output}")


if __name__ == "__main__":
    main()
