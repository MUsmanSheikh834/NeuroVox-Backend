"""TDD Unit Tests for FR-01 (NIfTI Ingestion) & FR-02 (Preprocessing & Patient-Level Splits)."""

from __future__ import annotations

import gzip
import io

import nibabel as nib
import numpy as np
import pytest

from app.ml.preprocessing import (
    audit_patient_splits,
    preprocess_mri_volume,
    validate_nifti_bytes,
)


def _make_nifti_gz_bytes(shape: tuple[int, ...] = (32, 32, 24)) -> bytes:
    rng = np.random.default_rng(42)
    data = rng.normal(loc=120.0, scale=35.0, size=shape).astype(np.float32)
    data[data < 0] = 0.0
    # Zero out corner background so foreground Z-score normalization is tested properly
    data[:4, :4, :4] = 0.0
    img = nib.Nifti1Image(data, affine=np.diag([1.0, 1.0, 1.0, 1.0]))
    bio = io.BytesIO()
    file_map = nib.FileHolder(fileobj=gzip.GzipFile(fileobj=bio, mode="wb"))
    img.to_file_map({"image": file_map, "header": file_map})
    # Simpler reliable bytes serialization via nibabel to_bytes + gzip:
    raw_nii = img.to_bytes()
    return gzip.compress(raw_nii)


def test_validate_nifti_bytes_accepts_valid_3d_nifti_gz() -> None:
    payload = _make_nifti_gz_bytes((24, 24, 16))
    volume, meta = validate_nifti_bytes(payload, filename="sample_flair.nii.gz")

    assert volume.ndim == 3
    assert volume.shape == (24, 24, 16)
    assert np.isfinite(volume).all()
    assert meta["ndim"] == 3
    assert len(meta["voxel_spacing_mm"]) == 3


def test_validate_nifti_bytes_rejects_corrupted_or_invalid_input() -> None:
    with pytest.raises(ValueError, match="Invalid"):
        validate_nifti_bytes(b"not-a-valid-nifti-binary", filename="bad.nii.gz")

    with pytest.raises(ValueError, match="empty"):
        validate_nifti_bytes(b"", filename="empty.nii.gz")


def test_validate_nifti_bytes_rejects_2d_image_as_non_volumetric() -> None:
    img_2d = nib.Nifti1Image(np.ones((16, 16), dtype=np.float32), affine=np.eye(4))
    raw_gz = gzip.compress(img_2d.to_bytes())
    with pytest.raises(ValueError, match="3D"):
        validate_nifti_bytes(raw_gz, filename="slice_2d.nii.gz")


def test_preprocess_mri_volume_applies_four_documented_steps() -> None:
    rng = np.random.default_rng(7)
    raw_vol = rng.uniform(10.0, 500.0, size=(40, 36, 20)).astype(np.float32)
    raw_vol[:5, :5, :] = 0.0

    result = preprocess_mri_volume(
        raw_vol,
        target_shape=(32, 32, 24),
        provenance="real_cohort",
    )

    norm_vol = result["volume"]
    assert norm_vol.shape == (32, 32, 24)
    assert norm_vol.dtype == np.float32
    assert float(norm_vol.min()) >= 0.0
    assert float(norm_vol.max()) <= 1.0 + 1e-6
    assert result["provenance"] == "real_cohort"
    assert len(result["steps_applied"]) == 4


def test_audit_patient_splits_detects_zero_leakage_and_flags_overlap() -> None:
    clean_records = [
        {"patient_id": "PT_001", "cohort": "BraTS", "split": "train"},
        {"patient_id": "PT_002", "cohort": "BraTS", "split": "val"},
        {"patient_id": "PT_003", "cohort": "TCGA-GBM", "split": "test"},
    ]
    clean_audit = audit_patient_splits(clean_records)
    assert clean_audit["has_leakage"] is False
    assert clean_audit["overlap_ids"] == []
    assert clean_audit["total_subjects"] == 3

    leaked_records = [
        {"patient_id": "PT_001", "cohort": "BraTS", "split": "train"},
        {"patient_id": "PT_001", "cohort": "TCGA-GBM", "split": "test"},
    ]
    leak_audit = audit_patient_splits(leaked_records)
    assert leak_audit["has_leakage"] is True
    assert "PT_001" in leak_audit["overlap_ids"]
