# NeuroVox Backend & AI Research Engine

Python 3.11 FastAPI + PyTorch + MONAI + Flower backend powering the **NeuroVox** 6-screen Radiology Workstation (`FR-01`–`FR-12`, `NFR-01`–`NFR-10`).

## Quick Start

```bash
cd Backend
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`
- **Healthcheck:** `http://localhost:8000/api/health`

## Running Backend Unit & API Tests

```bash
.venv/bin/pytest -v
```

## Standalone CLI / Colab GPU Scripts

```bash
.venv/bin/python -m scripts.train_segmentation --epochs 5
.venv/bin/python -m scripts.train_codec --epochs 5 --lambda-rate 0.045 --alpha-task 0.35
.venv/bin/python -m scripts.run_flower_sim --algorithm fedprox --partition non-iid --clients 4
```
