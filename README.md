# DDPM-mini

A small, from-scratch PyTorch implementation of a Denoising Diffusion Probabilistic Model (DDPM). The current project trains an unconditional model on MNIST and is intended as a learning implementation that can be run end to end.

This is a compact MNIST project, not a reproduction of the original paper's CIFAR-10 experiments or reported results.

## What is implemented

- Linear beta schedule and the derived alpha, cumulative alpha, and previous-step cumulative alpha tensors
- Forward diffusion using the closed-form distribution (q(x_t \mid x_0))
- MNIST preprocessing to 32 × 32 grayscale tensors normalized to [-1, 1]
- A small time-conditioned U-Net that predicts the noise added to an image
- Training with the noise-prediction mean squared error objective
- Reverse DDPM sampling, checkpoint saving, and checkpoint resuming
- A script to visualize forward noising at selected timesteps

## Requirements

- Python 3.10 or newer
- PyTorch 2.8.0
- Torchvision 0.23.0
- A CUDA GPU, Apple Silicon Mac with MPS, or CPU

The training and sampling scripts select CUDA, MPS, or CPU automatically. CPU works for small checks, while MPS is available on supported Apple Silicon setups.

## Install

Run these commands from the repository root, the directory containing `pyproject.toml`:

```bash
python -m pip install -e .
```

The forward-process visualization also requires Matplotlib:

```bash
python -m pip install matplotlib
```

## Train

For a small first run:

```bash
python train.py --epochs 1 --batch-size 16 --save-every 1
```

The first run downloads MNIST. The default configuration uses 1,000 diffusion timesteps, a 32 × 32 input image, and a small U-Net. Training saves `latest.pt` after each epoch. By default, datasets and checkpoints are stored in the parent directory of the repository, under `datasets/` and `checkpoints/`.

To continue training to a total of 10 epochs:

```bash
python train.py --epochs 10 --resume ../checkpoints/latest.pt
```

Here, `--epochs` is the target total number of epochs, including epochs already present in the checkpoint.

## Generate samples

After training has saved a checkpoint:

```bash
python sample.py --num-images 16
```

The script saves generated images and a reverse-process trajectory image. By default, these are written to the parent directory of the repository under `samples/`.

## Visualize forward diffusion

```bash
python examples/visualize_forward.py
```

This displays the same MNIST image at several diffusion timesteps, from the clean input to a nearly Gaussian-noise image.

## Project layout

```text
DDPM-mini/
├── examples/
│   └── visualize_forward.py
├── src/diffusion_lab/diffusion/
│   ├── dataset.py       # MNIST image preprocessing
│   ├── forward.py       # q(x_t | x_0)
│   ├── model.py         # Time-conditioned U-Net
│   ├── sampling.py      # Reverse DDPM process
│   └── schedules.py     # Noise schedule and derived coefficients
├── sample.py
├── train.py
└── pyproject.toml
```

## References

- Ho, Jain, and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), NeurIPS 2020.
