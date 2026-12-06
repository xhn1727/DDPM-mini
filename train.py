from pathlib import Path
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from diffusion_lab.diffusion.dataset import DDPMImageDataset
from diffusion_lab.diffusion.forward import ForwardDiffusion
from diffusion_lab.diffusion.model import UNet
from diffusion_lab.diffusion.schedules import LinearBetaSchedule, Schedule


def train_one_epoch(model: nn.Module, 
                    forward: ForwardDiffusion, 
                    loader: DataLoader, 
                    optimizer: torch.optim.Optimizer, 
                    device: torch.device
                )->float:

    model.train()
    total_loss = 0.0
    total_images = 0

    for step, x0 in enumerate(loader, start=1):
        
        x0 = x0.to(device)
        batch_size = x0.shape[0]

        t = torch.randint(0, forward.schedule.Total_T, (batch_size,), device=device)
        
        xt, noise = forward(x0, t)
        predicted_noise = model(xt, t)
        
        loss = nn.functional.mse_loss(predicted_noise, noise)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        total_images += batch_size

        if step == 1 or step % 100 == 0:
            print(f"  Batch {step}/{len(loader)} | loss: {loss.item():.4f}", flush=True)

    if total_images == 0:
        raise ValueError("The training dataset is empty")

    return total_loss / total_images


def main():

    parser = argparse.ArgumentParser(description="Train an unconditional DDPM on MNIST")
    parser.add_argument("--epochs", type=int, default=10, help="Total target epochs, including completed epochs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate; otherwise resume the saved rate")
    parser.add_argument("--resume", type=Path, help="Continue training from this checkpoint")
    parser.add_argument("--save-every", type=int, default=10, help="Keep a separate checkpoint every N epochs")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.save_every <= 0 or (args.lr is not None and args.lr <= 0):
        parser.error("epochs, batch-size, save-every, and lr must be positive")

    checkpoint = None
    start_epoch = 1
    loss_history = []
    if args.resume is not None:
        if not args.resume.is_file():
            parser.error(f"Checkpoint does not exist: {args.resume}")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > args.epochs:
            parser.error(f"Already completed {checkpoint['epoch']} epochs; --epochs must be larger")
        # Older checkpoints only contain the last epoch's loss.
        loss_history = checkpoint.get("loss_history", [
            {"epoch": checkpoint["epoch"], "loss": checkpoint["average_loss"]}
        ])

    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Training on: {device}", flush=True)

    project_root = Path(__file__).resolve().parent.parent
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    image_size = checkpoint["image_size"] if checkpoint is not None else 32
    model_config = checkpoint["model_config"] if checkpoint is not None else dict(
        in_channels=1, base_channels=32, time_dim=128
    )

    source = datasets.MNIST(
        root=str(project_root / "datasets"),
        train=True,
        download=True,
        transform=None,
    )
    dataset = DDPMImageDataset(source, image_size=image_size, channels=model_config["in_channels"], return_labels=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    schedule = Schedule(checkpoint["alphas"]) if checkpoint is not None else LinearBetaSchedule(Total_T=1000)

    schedule.bar_alphas = schedule.bar_alphas.to(device)
    forward = ForwardDiffusion(schedule)

    model = UNet(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr if args.lr is not None else 1e-4)

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if args.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        # Keep the starting checkpoint for later comparisons before latest.pt changes.
        previous_path = checkpoint_dir / f"epoch_{checkpoint['epoch']:04d}.pt"
        if not previous_path.exists():
            torch.save(checkpoint, previous_path)
        print(f"Resuming after epoch {checkpoint['epoch']} | lr: {optimizer.param_groups[0]['lr']}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        average_loss = train_one_epoch(model, forward, loader, optimizer, device)
        print(f"Epoch {epoch} | average loss: {average_loss:.4f}", flush=True)

        loss_history.append({"epoch": epoch, "loss": average_loss})
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "alphas": schedule.alphas.detach().cpu(),
            "image_size": image_size,
            "average_loss": average_loss,
            "loss_history": loss_history,
        }
        # Replace latest.pt only after the new checkpoint has been written.
        temporary_path = checkpoint_dir / "latest.tmp.pt"
        torch.save(state, temporary_path)
        temporary_path.replace(checkpoint_dir / "latest.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(state, checkpoint_dir / f"epoch_{epoch:04d}.pt")

    print(f"Saved checkpoint: {checkpoint_dir / 'latest.pt'}", flush=True)


if __name__ == "__main__":
    main()
