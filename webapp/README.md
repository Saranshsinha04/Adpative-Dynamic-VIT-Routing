# SKDR-ViT Live GPU Comparison Web App

Interactive full-stack web application comparing **Standard ViT (12 blocks)**, **Dynamic ViT (sequential early-exit)**, and **SKDR-ViT (Speculative Kinematic Depth Routing)** live on CUDA GPU across **PathMNIST-224**, **DermaMNIST-224**, and **CIFAR-100**.

## Architecture
- **Backend (`webapp/backend/`):** Python + FastAPI + Uvicorn + CUDA PyTorch + `timm`, loading the real trained self-distilled `vit_tiny_patch16_224` checkpoints and Depth-2 Survival Router bundles directly from the repository.
- **Frontend (`webapp/frontend/`):** JavaScript + React + Vite + Tailwind CSS v4 + Recharts + Lucide icons.
- **Single-Port Serving:** When `webapp/frontend/dist` is built (`npm run build`), FastAPI automatically serves the compiled SPA at `http://127.0.0.1:8000/`. During development, Vite proxies `/api` to port `8000`.

## GPU Enforcement Policy
- On startup, the backend checks `torch.cuda.is_available()` and **refuses to start without a CUDA GPU** so all three models and the Depth-2 survival router always run on GPU with exact `torch.cuda.Event` latency measurements.
- To override for CPU-only debugging, set `SKDR_ALLOW_CPU=1` before starting Uvicorn.

## Setup

### 1. Backend CUDA Environment
```powershell
cd webapp/backend
python -m venv .venv
.\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python build_cifar100_router_bundle.py
.\.venv\Scripts\python -m pytest -v
```

### 2. Frontend Setup & Production Build
```powershell
cd webapp/frontend
npm install
npm run build
```

## Running the App
Launch both backend and frontend dev server with one command:
```powershell
.\webapp\start_app.ps1
```
- **API + Built SPA:** `http://127.0.0.1:8000/`
- **Vite Dev Server:** `http://127.0.0.1:5173/`

## Optional Quick-Test Sample Images
To enable one-click sample buttons on the `/predict` page, drop `.png`, `.jpg`, `.webp`, or `.bmp` images into:
- `webapp/backend/samples/pathmnist224/`
- `webapp/backend/samples/dermamnist224/`
- `webapp/backend/samples/cifar100/`

When a domain folder is empty or absent, the UI cleanly hides the sample picker.

## Anti-Abuse Reprocessing Cap
Clicking **"No — Reprocess"** on any prediction card runs progressively stronger GPU Test-Time Augmentation (2 → 4 → 6 → 8 views) and escalated depth verification thresholds, strictly capped at **5 total attempts per image session** (enforced on both frontend UI and backend session store with HTTP `429`).
