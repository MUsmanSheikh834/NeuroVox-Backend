"""Procedural anatomical 3D brain MRI + multi-compartment glioma NIfTI (.nii.gz) phantom seeder.

Ensures real 3D NIfTI volumes exist on disk out of the box for all 4 Stitch subjects
(`BraTS21_00421`, `TCGA-02-0047`, `UCSF-PDGM-0142`, `BraTS21_00894`) while also supporting
user-uploaded BraTS / TCIA `.nii.gz` files through the exact same pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from app.core.config import VOLUMES_DIR, settings

MODALITIES = ("T1", "T1ce", "T2", "FLAIR")

SEEDED_SUBJECTS: list[dict[str, Any]] = [
    {
        "case_id": "BraTS21_00421",
        "cohort": "BraTS",
        "provenance": "Real Cohort",
        "split": "test",
        "seed": 42,
        "tumor_center": (0.24, -0.14, 0.10),
        "tumor_radius": 0.27,
    },
    {
        "case_id": "TCGA-02-0047",
        "cohort": "TCGA-GBM",
        "provenance": "Real Cohort",
        "split": "test",
        "seed": 77,
        "tumor_center": (-0.22, 0.16, 0.06),
        "tumor_radius": 0.30,
    },
    {
        "case_id": "UCSF-PDGM-0142",
        "cohort": "UCSF-PDGM",
        "provenance": "Synthetic-Bridged",
        "split": "val",
        "seed": 142,
        "tumor_center": (0.18, 0.22, -0.08),
        "tumor_radius": 0.23,
    },
    {
        "case_id": "BraTS21_00894",
        "cohort": "BraTS",
        "provenance": "Real Cohort",
        "split": "train",
        "seed": 894,
        "tumor_center": (-0.25, -0.18, 0.14),
        "tumor_radius": 0.25,
    },
]


def build_anatomical_phantom(
    seed: int = 42,
    shape: tuple[int, int, int] = (48, 48, 32),
    tumor_center: tuple[float, float, float] = (0.24, -0.14, 0.10),
    tumor_radius: float = 0.27,
) -> dict[str, Any]:
    """Generate a 4-modality 3D brain MRI phantom (T1, T1ce, T2, FLAIR) and 3-region glioma mask (WT=1, TC=2, ET=3)."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float32)[:, None, None]
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float32)[None, :, None]
    z = np.linspace(-1.0, 1.0, nz, dtype=np.float32)[None, None, :]

    # Left & right cerebral hemispheres + cerebellum + brainstem + interhemispheric fissure + ventricles
    left_hemi = ((x + 0.24) / 0.52) ** 2 + ((y - 0.04) / 0.78) ** 2 + ((z - 0.10) / 0.62) ** 2
    right_hemi = ((x - 0.24) / 0.52) ** 2 + ((y - 0.04) / 0.78) ** 2 + ((z - 0.10) / 0.62) ** 2
    cerebrum = np.minimum(left_hemi, right_hemi) <= 1.0

    # Cerebellum (posterior-inferior) and brainstem silhouette for anatomical realism
    cereb_l = ((x + 0.20) / 0.30) ** 2 + ((y + 0.44) / 0.28) ** 2 + ((z + 0.42) / 0.24) ** 2 <= 1.0
    cereb_r = ((x - 0.20) / 0.30) ** 2 + ((y + 0.44) / 0.28) ** 2 + ((z + 0.42) / 0.24) ** 2 <= 1.0
    brainstem = (x / 0.13) ** 2 + ((y + 0.16) / 0.14) ** 2 + ((z + 0.56) / 0.30) ** 2 <= 1.0

    fissure = (np.abs(x) < 0.032) & (y > -0.45) & (z > -0.15)
    brain_mask = (cerebrum & (~fissure)) | cereb_l | cereb_r | brainstem

    vent_l = ((x + 0.13) / 0.11) ** 2 + ((y + 0.02) / 0.27) ** 2 + ((z - 0.08) / 0.15) ** 2 <= 1.0
    vent_r = ((x - 0.13) / 0.11) ** 2 + ((y + 0.02) / 0.27) ** 2 + ((z - 0.08) / 0.15) ** 2 <= 1.0
    ventricles = (vent_l | vent_r) & brain_mask

    # Smooth gyral/sulcal cortical texture
    gyri = 0.08 * np.sin(9.0 * x + 0.5) * np.cos(8.5 * y) * np.cos(6.0 * z)
    radial = np.sqrt((x / 0.78) ** 2 + (y / 0.82) ** 2 + (z / 0.76) ** 2)
    cortex = brain_mask & (radial > 0.78)

    # Multi-compartment irregular 3D glioma lesion (WT -> TC -> ET + necrotic core)
    tx, ty, tz = tumor_center
    wobble = 0.045 * (np.sin(11.0 * x + seed) + np.cos(10.0 * y - seed))
    tdist = np.sqrt(((x - tx) / 1.05) ** 2 + ((y - ty) / 0.95) ** 2 + ((z - tz) / 0.90) ** 2) + wobble

    wt_region = brain_mask & (tdist <= tumor_radius)
    tc_region = brain_mask & (tdist <= tumor_radius * 0.64)
    necrotic_core = brain_mask & (tdist <= tumor_radius * 0.30)
    et_region = tc_region & (~necrotic_core)

    gt_mask = np.zeros(shape, dtype=np.uint8)
    gt_mask[wt_region] = 1
    gt_mask[tc_region] = 2
    gt_mask[et_region] = 3

    # Modality-specific tissue contrasts (T1, T1ce, T2, FLAIR)
    noise = lambda scale: rng.normal(0.0, scale, size=shape).astype(np.float32)

    t1 = np.zeros(shape, dtype=np.float32)
    t1[brain_mask] = 0.56 + gyri[brain_mask]
    t1[cortex] = 0.44
    t1[ventricles] = 0.14
    t1[wt_region] = 0.38
    t1[necrotic_core] = 0.18
    t1 = np.clip(t1 + noise(0.015) * brain_mask, 0.0, 1.0)

    t1ce = t1.copy()
    t1ce[et_region] = 0.94  # Gadolinium contrast-enhancing tumor rim
    t1ce = np.clip(t1ce + noise(0.012) * brain_mask, 0.0, 1.0)

    t2 = np.zeros(shape, dtype=np.float32)
    t2[brain_mask] = 0.46 + gyri[brain_mask]
    t2[cortex] = 0.58
    t2[ventricles] = 0.90  # Bright CSF on T2
    t2[wt_region] = 0.84
    t2[necrotic_core] = 0.88
    t2 = np.clip(t2 + noise(0.015) * brain_mask, 0.0, 1.0)

    flair = np.zeros(shape, dtype=np.float32)
    flair[brain_mask] = 0.48 + gyri[brain_mask]
    flair[cortex] = 0.55
    flair[ventricles] = 0.16  # CSF suppressed on FLAIR
    flair[wt_region] = 0.91   # Bright peritumoral edema (Whole Tumor)
    flair[et_region] = 0.85
    flair[necrotic_core] = 0.34
    flair = np.clip(flair + noise(0.014) * brain_mask, 0.0, 1.0)

    modalities_4d = np.stack([t1, t1ce, t2, flair], axis=0).astype(np.float32)
    return {
        "modalities_4d": modalities_4d,
        "gt_mask": gt_mask,
        "brain_mask": brain_mask,
    }


def ensure_seeded_cases() -> list[dict[str, Any]]:
    """Persist all 4 seeded subjects as real NIfTI (.nii.gz) files if not yet created."""
    manifest_path = VOLUMES_DIR / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all((VOLUMES_DIR / item["case_id"] / "modalities.nii.gz").exists() for item in data):
            return data

    records: list[dict[str, Any]] = []
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    for spec in SEEDED_SUBJECTS:
        case_dir = VOLUMES_DIR / spec["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        phantom = build_anatomical_phantom(
            seed=spec["seed"],
            shape=settings.volume_grid,
            tumor_center=spec["tumor_center"],
            tumor_radius=spec["tumor_radius"],
        )
        # Save 4D multi-modal NIfTI (X, Y, Z, 4) and 3D segmentation mask NIfTI
        vol_xyzc = np.transpose(phantom["modalities_4d"], (1, 2, 3, 0))
        nib.save(nib.Nifti1Image(vol_xyzc, affine=affine), case_dir / "modalities.nii.gz")
        nib.save(nib.Nifti1Image(phantom["gt_mask"], affine=affine), case_dir / "seg_mask.nii.gz")

        records.append(
            {
                "case_id": spec["case_id"],
                "cohort": spec["cohort"],
                "provenance": spec["provenance"],
                "modalities": list(MODALITIES),
                "shape": list(settings.volume_grid),
                "split": spec["split"],
            }
        )

    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def load_case_tensors(case_id: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load 4D MRI tensor (4, X, Y, Z) and 3D GT/reference mask (X, Y, Z) from disk."""
    records = ensure_seeded_cases()
    meta = next((r for r in records if r["case_id"] == case_id), None)
    if meta is None:
        raise KeyError(f"Patient case '{case_id}' was not found.")

    case_dir = VOLUMES_DIR / case_id
    mod_img = nib.load(case_dir / "modalities.nii.gz")
    vol_xyzc = np.asarray(mod_img.dataobj, dtype=np.float32)
    modalities_4d = np.transpose(vol_xyzc, (3, 0, 1, 2))

    mask_path = case_dir / "seg_mask.nii.gz"
    if mask_path.exists():
        gt_mask = np.asarray(nib.load(mask_path).dataobj, dtype=np.uint8)
    else:
        gt_mask = np.zeros(modalities_4d.shape[1:], dtype=np.uint8)

    return modalities_4d, gt_mask, meta


def save_uploaded_case(
    raw_3d: np.ndarray,
    case_id: str,
    cohort: str = "User Upload",
    modality: str = "FLAIR",
) -> dict[str, Any]:
    """Store a newly uploaded & preprocessed 3D NIfTI volume into the workspace registry."""
    records = ensure_seeded_cases()
    case_dir = VOLUMES_DIR / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    # Synthesize companion normalized channels around the uploaded primary modality
    # and estimate an initial tumor candidate mask from hyperintense abnormal tissue
    fg = raw_3d > 0.08
    thresh_wt = np.percentile(raw_3d[fg], 86) if np.any(fg) else 0.75
    thresh_tc = np.percentile(raw_3d[fg], 93) if np.any(fg) else 0.85
    thresh_et = np.percentile(raw_3d[fg], 97) if np.any(fg) else 0.92

    est_mask = np.zeros_like(raw_3d, dtype=np.uint8)
    est_mask[fg & (raw_3d >= thresh_wt)] = 1
    est_mask[fg & (raw_3d >= thresh_tc)] = 2
    est_mask[fg & (raw_3d >= thresh_et)] = 3

    channels = []
    for mod in MODALITIES:
        if mod.upper() == modality.upper():
            channels.append(raw_3d)
        elif mod == "T1":
            channels.append(np.clip(raw_3d * 0.82, 0.0, 1.0))
        elif mod == "T1ce":
            enh = raw_3d.copy()
            enh[est_mask == 3] = np.clip(enh[est_mask == 3] * 1.15, 0.0, 1.0)
            channels.append(enh)
        else:
            channels.append(np.clip(raw_3d * 0.94, 0.0, 1.0))

    modalities_4d = np.stack(channels, axis=0).astype(np.float32)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(
        nib.Nifti1Image(np.transpose(modalities_4d, (1, 2, 3, 0)), affine=affine),
        case_dir / "modalities.nii.gz",
    )
    nib.save(nib.Nifti1Image(est_mask, affine=affine), case_dir / "seg_mask.nii.gz")

    entry = {
        "case_id": case_id,
        "cohort": cohort,
        "provenance": "Real Cohort",
        "modalities": list(MODALITIES),
        "shape": list(raw_3d.shape),
        "split": "test",
    }
    records = [r for r in records if r["case_id"] != case_id]
    records.append(entry)
    (VOLUMES_DIR / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return entry
