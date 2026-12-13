"""TDD Unit Tests for Core ML Modules:
- FR-03: 3D U-Net Segmentation & Voxel Dice/IoU/HD95
- FR-04: Federated Learning Simulation (FedAvg / FedProx, Non-IID, Privacy Model)
- FR-06 & FR-07: Learned Volumetric MRI Compression & Downstream Task Retention
- FR-08, FR-09, FR-10: WHO 2021 Molecular Identification & Synthetic Bridge Ablation
"""

from __future__ import annotations

import numpy as np

from app.ml.compression_codec3d import encode_decode_volume
from app.ml.federated_engine import simulate_federated_training
from app.ml.molecular_bridge import (
    evaluate_molecular_bridge,
    extract_tumor_radiomics,
    predict_case_molecular_markers,
)
from app.ml.phantom_seed import build_anatomical_phantom
from app.ml.segmentation_unet3d import (
    NeuroVoxUNet3D,
    compute_segmentation_metrics,
    segment_case_volume,
)


def test_3d_unet_forward_and_segmentation_metrics() -> None:
    import torch

    model = NeuroVoxUNet3D(in_channels=4, out_channels=3, base_filters=8)
    dummy = torch.randn(1, 4, 32, 32, 16)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 3, 32, 32, 16)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0

    # Perfect overlap should give Dice = 1.0, IoU = 1.0, HD95 = 0.0
    gt = np.zeros((24, 24, 16), dtype=np.uint8)
    gt[8:16, 8:16, 4:12] = 1  # WT
    gt[10:15, 10:15, 5:11] = 2  # TC
    gt[11:14, 11:14, 6:10] = 3  # ET
    perfect = compute_segmentation_metrics(gt, gt)
    assert perfect["dice"] > 0.99
    assert perfect["iou"] > 0.99
    assert perfect["hd95_mm"] == 0.0


def test_segment_case_volume_returns_masks_metrics_and_3d_mesh() -> None:
    phantom = build_anatomical_phantom(seed=42, shape=(32, 32, 24))
    result = segment_case_volume(phantom["modalities_4d"], phantom["gt_mask"])

    assert result["pred_mask"].shape == (32, 32, 24)
    assert 0.5 <= result["metrics"]["dice"] <= 1.0
    assert result["metrics"]["hd95_mm"] >= 0.0
    assert len(result["mesh"]["brain_points"]) > 20
    assert len(result["mesh"]["wt_points"]) > 5


def test_volumetric_compression_operating_points_and_task_retention() -> None:
    phantom = build_anatomical_phantom(seed=108, shape=(32, 32, 24))
    flair = phantom["modalities_4d"][3]
    gt_mask = phantom["gt_mask"]

    low_res = encode_decode_volume(flair, gt_mask, operating_point="low", gan_refinement=False)
    bal_res = encode_decode_volume(flair, gt_mask, operating_point="balanced", gan_refinement=False)
    high_res = encode_decode_volume(flair, gt_mask, operating_point="high", gan_refinement=True)

    assert bal_res["reconstructed"].shape == flair.shape
    assert bal_res["residual_heatmap"].shape == flair.shape
    assert len(bal_res["compressed_bitstream"]) > 0
    # Monotonic bitrate / fidelity ordering across operating points:
    assert low_res["compression_ratio"] > bal_res["compression_ratio"] > high_res["compression_ratio"]
    assert high_res["psnr_db"] > bal_res["psnr_db"] > low_res["psnr_db"]
    assert -15.0 <= bal_res["dice_delta_pct"] <= 5.0


def test_federated_learning_simulation_preserves_local_data_privacy() -> None:
    fedavg = simulate_federated_training(
        algorithm="fedavg",
        partition="non-iid",
        num_clients=4,
        rounds=20,
    )
    fedprox = simulate_federated_training(
        algorithm="fedprox",
        partition="non-iid",
        num_clients=4,
        rounds=20,
    )

    assert fedavg["raw_data_shared"] is False
    assert len(fedavg["clients"]) == 4
    assert len(fedavg["convergence"]) > 4
    assert fedavg["total_transmitted_mb"] > 0
    assert "No DP" in fedavg["privacy_status"] or "FedAvg" in fedavg["privacy_status"]
    # FedProx should improve slightly or differ on Non-IID partitions:
    assert fedprox["global_dice"] >= fedavg["global_dice"]


def test_molecular_identification_and_synthetic_bridge_holdout_ablation() -> None:
    phantom = build_anatomical_phantom(seed=42, shape=(32, 32, 24))
    radiomics = extract_tumor_radiomics(phantom["modalities_4d"], phantom["gt_mask"])
    assert radiomics["wt_volume_cm3"] > 0

    markers = predict_case_molecular_markers(
        case_id="BraTS21_00421",
        cohort="BraTS",
        provenance="Real Cohort",
        volume_4d=phantom["modalities_4d"],
        seg_mask=phantom["gt_mask"],
    )
    assert len(markers) == 3
    for m in markers:
        assert 0.0 <= m["probability"] <= 1.0
        assert "not" in m["disclaimer"].lower() or "research" in m["disclaimer"].lower()

    bridge = evaluate_molecular_bridge()
    assert bridge["holdout_count"] == 186
    assert len(bridge["markers"]) == 3
    assert len(bridge["ablation_regimes"]) == 3
    # Synthetic bridge regime should strictly report untouched real holdout validation
    assert bridge["untouched_real_holdout"] is True
    assert len(bridge["roc_curve"]) >= 5
    assert len(bridge["audit_cases"]) >= 3
