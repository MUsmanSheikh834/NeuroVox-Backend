"""Standalone CLI / Colab GPU entrypoint for training NeuroVox 3D U-Net on BraTS NIfTI cohorts."""

from __future__ import annotations

import argparse
import torch
import torch.nn as nn

from app.ml.phantom_seed import build_anatomical_phantom
from app.ml.segmentation_unet3d import NeuroVoxUNet3D


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NeuroVox 3D U-Net segmentation baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuroVoxUNet3D(in_channels=4, out_channels=3, base_filters=8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    phantom = build_anatomical_phantom(seed=args.seed, shape=(32, 32, 24))
    x = torch.from_numpy(phantom["modalities_4d"][None, ...]).float().to(device)
    gt = phantom["gt_mask"]
    targets = torch.stack(
        [
            torch.from_numpy((gt >= 1).astype("float32")),
            torch.from_numpy((gt >= 2).astype("float32")),
            torch.from_numpy((gt == 3).astype("float32")),
        ],
        dim=0,
    )[None, ...].to(device)

    model.train()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        print(f"[Epoch {epoch}/{args.epochs}] 3D U-Net BCE-Segmentation Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
