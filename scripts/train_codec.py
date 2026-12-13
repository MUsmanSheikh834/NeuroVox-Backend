"""Standalone CLI / Colab GPU entrypoint for Task-Aware 3D Volumetric MRI Compression training."""

from __future__ import annotations

import argparse
import torch

from app.ml.compression_codec3d import VolumetricAutoencoder3D, task_aware_codec_loss
from app.ml.phantom_seed import build_anatomical_phantom
from app.ml.segmentation_unet3d import NeuroVoxUNet3D


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Task-Aware 3D Volumetric Codec")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lambda-rate", type=float, default=0.045)
    parser.add_argument("--alpha-task", type=float, default=0.35)
    args = parser.parse_args()

    torch.manual_seed(108)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec = VolumetricAutoencoder3D(latent_channels=4).to(device)
    frozen_seg = NeuroVoxUNet3D(in_channels=4, out_channels=3, base_filters=8).to(device).eval()
    for p in frozen_seg.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(codec.parameters(), lr=3e-4)
    phantom = build_anatomical_phantom(seed=108, shape=(32, 32, 24))
    flair = torch.from_numpy(phantom["modalities_4d"][3:4][None, ...]).float().to(device)

    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        x_hat, z = codec(flair)
        with torch.no_grad():
            seg_orig = frozen_seg(flair.repeat(1, 4, 1, 1, 1))
        seg_recon = frozen_seg(x_hat.repeat(1, 4, 1, 1, 1))
        loss = task_aware_codec_loss(
            flair,
            x_hat,
            z,
            seg_orig,
            seg_recon,
            lambda_rate=args.lambda_rate,
            alpha_task=args.alpha_task,
        )
        loss.backward()
        opt.step()
        print(f"[Epoch {epoch}/{args.epochs}] Task-Aware Codec Loss (λR + D + αL_task): {loss.item():.4f}")


if __name__ == "__main__":
    main()
