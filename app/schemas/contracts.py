"""Pydantic v2 API contracts matching the Frontend Zod schemas 1-to-1."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    pytorch_version: str
    monai_available: bool
    flower_available: bool
    seeded_cases: int
    disclaimer: str


class CaseSummary(BaseModel):
    case_id: str
    cohort: str
    provenance: str
    modalities: list[str]
    shape: list[int]
    split: str


class CaseListResponse(BaseModel):
    total: int
    items: list[CaseSummary]


class SurfaceMesh(BaseModel):
    vertices: list[float]
    indices: list[int]


class MeshSurfaces(BaseModel):
    brain: SurfaceMesh
    wt: SurfaceMesh
    tc: SurfaceMesh
    et: SurfaceMesh


class MeshGeometry(BaseModel):
    brain_points: list[list[float]]
    wt_points: list[list[float]]
    tc_points: list[list[float]]
    et_points: list[list[float]]
    surfaces: MeshSurfaces | None = None


class SegmentationMetrics(BaseModel):
    dice: float
    iou: float
    hd95_mm: float
    wt_dice: float
    tc_dice: float
    et_dice: float
    model_version: str


class CompressionSummary(BaseModel):
    compression_ratio: float
    psnr_db: float
    ssim: float
    latent_mb: float
    dice_delta_pct: float


class MolecularMarkerPrediction(BaseModel):
    marker: str
    probability: float
    provenance_tag: str
    model_version: str
    disclaimer: str


class VolumePackResponse(BaseModel):
    case_id: str
    cohort: str
    provenance: str
    modality: str
    dimensions: list[int]
    voxel_spacing_mm: list[float]
    original_b64: str
    reconstructed_b64: str
    residual_b64: str
    mask_b64: str
    mesh: MeshGeometry
    segmentation_metrics: SegmentationMetrics
    compression_summary: CompressionSummary
    molecular_snapshot: list[MolecularMarkerPrediction]
    inference_ms: int
    disclaimer: str


class PipelineRunResponse(BaseModel):
    case_id: str
    status: str
    inference_ms: int
    dice: float
    compression_ratio: float


class RateDistortionPoint(BaseModel):
    label: str
    ratio: float
    bpp: float
    psnr_db: float
    task_dice: float
    std_dice: float


class CodecTaskRow(BaseModel):
    task: str
    bitrate: str
    ratio: str
    recon_ms: int
    retention_summary: str


class EncodeDecodeRequest(BaseModel):
    case_id: str = "BraTS21_00421"
    modality: str = "FLAIR"
    operating_point: Literal["low", "balanced", "high"] = "balanced"
    gan_refinement: bool = False


class CompressionLabResponse(BaseModel):
    case_id: str
    modality: str
    operating_point: Literal["low", "balanced", "high"]
    gan_refinement: bool
    original_mb: float
    compressed_mb: float
    compression_ratio: float
    bpp: float
    psnr_db: float
    ssim: float
    dice_before: float
    dice_after: float
    dice_delta_pct: float
    retention_status: str
    recon_ms: int
    rate_distortion_curve: list[RateDistortionPoint]
    codec_breakdown: list[CodecTaskRow]


class FederatedClientNode(BaseModel):
    client_id: str
    name: str
    split_label: str
    samples: int
    skew_note: str
    distribution: list[int]
    local_epochs: int
    participation_pct: int
    local_dice: float
    hd95_mm: float
    bytes_sent_mb: float


class ConvergencePoint(BaseModel):
    round: int
    centralized: float
    federated: float
    local_only: float
    comm_mb: float


class FederatedMonitorResponse(BaseModel):
    algorithm: Literal["fedavg", "fedprox"]
    partition: Literal["non-iid", "iid"]
    num_clients: int
    global_dice: float
    centralized_dice: float
    dice_delta: float
    current_round: int
    total_rounds: int
    local_epochs: int
    total_transmitted_mb: float
    privacy_status: str
    privacy_detail: str
    threat_model: str
    raw_data_shared: bool
    clients: list[FederatedClientNode]
    convergence: list[ConvergencePoint]


class MolecularMarkerCard(BaseModel):
    name: str
    badge: str
    auroc: float
    f1: float
    ece: float
    sensitivity_pct: float
    specificity_pct: float


class AblationRegimeRow(BaseModel):
    regime: str
    auroc: float
    sensitivity: float
    specificity: float
    f1: float
    ece: float
    delta_auroc: float


class RocPoint(BaseModel):
    fpr: float
    tpr_bridge: float
    tpr_baseline: float


class MolecularAuditCase(BaseModel):
    patient_id: str
    cohort: str
    provenance_tag: str
    predicted_summary: str
    biopsy_reference: str
    model_version: str
    status: str


class MolecularBridgeResponse(BaseModel):
    holdout_count: int
    untouched_real_holdout: bool
    markers: list[MolecularMarkerCard]
    ablation_regimes: list[AblationRegimeRow]
    roc_curve: list[RocPoint]
    audit_cases: list[MolecularAuditCase]


class CohortRegistryRow(BaseModel):
    cohort: str
    role: str
    modalities: str
    seg_labels: str
    molecular_labels: str
    audit_status: str


class SplitAuditSummary(BaseModel):
    total_subjects: int
    train_pct: int
    val_pct: int
    test_pct: int
    has_leakage: bool
    overlap_ids: list[str]


class ExperimentRunRow(BaseModel):
    run_id: str
    module: str
    seed: int
    config_file: str
    timestamp: str


class DatasetsOverviewResponse(BaseModel):
    cohorts: list[CohortRegistryRow]
    split_audit: SplitAuditSummary
    preprocessing_steps: list[str]
    experiment_runs: list[ExperimentRunRow]
    software_stack: str


class ExportRequest(BaseModel):
    format: Literal["json", "csv", "summary"] = "json"
    artifacts: list[str] = Field(default_factory=lambda: ["segmentation", "federated", "compression", "molecular", "splits"])
    case_id: str | None = None


class ExportResponse(BaseModel):
    filename: str
    content_type: str
    payload: str
    generated_at: str
    artifact_count: int
