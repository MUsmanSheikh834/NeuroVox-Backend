"""TDD API Integration & Contract Tests covering all FastAPI endpoints for the 6 Stitch screens."""

from __future__ import annotations

import base64
import gzip

import nibabel as nib
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_health_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "Research Prototype Only" in body["disclaimer"]


@pytest.mark.asyncio
async def test_cases_list_and_volume_pack_and_run_pipeline() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        cases_res = await client.get("/api/cases")
        assert cases_res.status_code == 200
        cases_body = cases_res.json()
        assert cases_body["total"] >= 4
        first_id = cases_body["items"][0]["case_id"]

        pack_res = await client.get(
            f"/api/cases/{first_id}/volume-pack",
            params={"modality": "T1ce", "operating_point": "balanced"},
        )
        assert pack_res.status_code == 200
        pack = pack_res.json()
        nx, ny, nz = pack["dimensions"]
        raw_orig = base64.b64decode(pack["original_b64"])
        raw_mask = base64.b64decode(pack["mask_b64"])
        assert len(raw_orig) == nx * ny * nz
        assert len(raw_mask) == nx * ny * nz
        assert pack["segmentation_metrics"]["dice"] > 0.5
        assert len(pack["molecular_snapshot"]) == 3

        run_res = await client.post(f"/api/cases/{first_id}/run-pipeline")
        assert run_res.status_code == 200
        run_body = run_res.json()
        assert run_body["case_id"] == first_id
        assert run_body["inference_ms"] > 0


@pytest.mark.asyncio
async def test_upload_valid_and_invalid_nifti() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Invalid upload must fail cleanly with 400
        bad_res = await client.post(
            "/api/cases/upload",
            files={"file": ("corrupt.nii.gz", b"not-a-nifti", "application/gzip")},
        )
        assert bad_res.status_code == 400
        assert "message" in bad_res.json()

        # Valid 3D NIfTI upload must succeed and become queryable
        vol = np.random.default_rng(99).uniform(0, 200, size=(24, 24, 16)).astype(np.float32)
        nii = nib.Nifti1Image(vol, affine=np.eye(4))
        gz_bytes = gzip.compress(nii.to_bytes())
        good_res = await client.post(
            "/api/cases/upload",
            data={"cohort": "BraTS", "modality": "FLAIR"},
            files={"file": ("CustomSubject_01.nii.gz", gz_bytes, "application/gzip")},
        )
        assert good_res.status_code == 201
        created = good_res.json()
        assert "CustomSubject_01" in created["case_id"]


@pytest.mark.asyncio
async def test_compression_federated_molecular_and_datasets_endpoints() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        comp_res = await client.get(
            "/api/compression/lab",
            params={
                "case_id": "BraTS21_00421",
                "modality": "FLAIR",
                "operating_point": "balanced",
                "gan_refinement": "false",
            },
        )
        assert comp_res.status_code == 200
        comp = comp_res.json()
        assert comp["compression_ratio"] > 1.0
        assert len(comp["rate_distortion_curve"]) >= 4
        assert len(comp["codec_breakdown"]) == 3

        enc_res = await client.post(
            "/api/compression/encode-decode",
            json={
                "case_id": "BraTS21_00421",
                "modality": "FLAIR",
                "operating_point": "high",
                "gan_refinement": True,
            },
        )
        assert enc_res.status_code == 200
        assert enc_res.json()["psnr_db"] > comp["psnr_db"]

        fl_res = await client.get(
            "/api/federated/monitor",
            params={"algorithm": "fedavg", "partition": "non-iid", "num_clients": 4},
        )
        assert fl_res.status_code == 200
        assert len(fl_res.json()["clients"]) == 4

        mol_res = await client.get("/api/molecular/bridge")
        assert mol_res.status_code == 200
        assert mol_res.json()["holdout_count"] == 186

        ds_res = await client.get("/api/datasets/overview")
        assert ds_res.status_code == 200
        assert len(ds_res.json()["cohorts"]) == 5
        assert ds_res.json()["split_audit"]["has_leakage"] is False

        exp_res = await client.post(
            "/api/datasets/export",
            json={
                "format": "json",
                "artifacts": ["segmentation", "federated", "compression"],
            },
        )
        assert exp_res.status_code == 200
        assert exp_res.json()["artifact_count"] == 3
