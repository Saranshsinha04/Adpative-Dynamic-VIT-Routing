"""
FastAPI Backend for the SKDR-ViT Live GPU Comparison Web App.
Exposes:
  - GET  /api/health
  - GET  /api/domains
  - GET  /api/research-metrics
  - GET  /api/samples/{domain}
  - GET  /api/samples/{domain}/{filename}
  - POST /api/predict
  - POST /api/reprocess
Also serves built React SPA from webapp/frontend/dist when present.
"""

from contextlib import asynccontextmanager
import io
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import torch

from app.inference import run_comparison, run_skdr, run_standard
from app.models import DomainBundle, get_inference_device, load_all_domains
from app.research_data import load_research_metrics
from app.session_guard import MAX_REPROCESS_ATTEMPTS, SessionGuard

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("skdr.api")

BACKEND_DIR = Path(__file__).resolve().parents[1]
SAMPLES_DIR = BACKEND_DIR / "samples"
FRONTEND_DIST_DIR = BACKEND_DIR.parent / "frontend" / "dist"

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
ALLOWED_SAMPLE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class AppState:
    device: torch.device = torch.device("cpu")
    domains: Dict[str, DomainBundle] = {}
    gpu_lock: threading.Lock = threading.Lock()
    guard: SessionGuard = SessionGuard()


state = AppState()


def _warmup_domains(device: torch.device, domains: Dict[str, DomainBundle]) -> None:
    dummy = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float32)
    for key, bundle in domains.items():
        cfg = bundle.presets[bundle.default_preset]
        for _ in range(3):
            run_standard(bundle, dummy)
            run_skdr(bundle, dummy, tau=cfg["tau"], gamma=cfg["gamma"], mode=cfg["mode"])
        logger.info("GPU warmup completed for domain '%s'", key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_inference_device()
    state.device = device
    state.domains = load_all_domains(device)
    _warmup_domains(device, state.domains)
    # Preload & validate research CSVs on startup
    load_research_metrics()

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        alloc_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)
        total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        logger.info(
            "SKDR-ViT Backend Ready | GPU=%s | CUDA=%s | VRAM=%.1f / %.1f MB | Domains=%s",
            gpu_name,
            torch.version.cuda,
            alloc_mb,
            total_mb,
            list(state.domains.keys()),
        )
    else:
        logger.info("SKDR-ViT Backend Ready (CPU override) | Domains=%s", list(state.domains.keys()))
    yield


app = FastAPI(
    title="SKDR-ViT Live GPU Comparison API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReprocessRequest(BaseModel):
    session_id: str = Field(..., min_length=8)
    domain: Optional[str] = None
    preset: Optional[str] = None
    models: Optional[List[str]] = None


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available() and state.device.type == "cuda"
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        vram_alloc = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
    else:
        gpu_name = "CPU"
        vram_alloc = 0.0
        vram_total = 0.0

    return {
        "status": "ok",
        "device": str(state.device),
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "vram_allocated_mb": vram_alloc,
        "vram_total_mb": vram_total,
        "loaded_domains": list(state.domains.keys()),
    }


@app.get("/api/domains")
def get_domains() -> Dict[str, Any]:
    items = []
    for key, bundle in state.domains.items():
        items.append(
            {
                "key": key,
                "display_name": bundle.display_name,
                "description": bundle.description,
                "is_medical": bundle.is_medical,
                "num_classes": len(bundle.class_names),
                "class_names": bundle.class_names,
                "malignant_classes": sorted(list(bundle.malignant)),
                "default_preset": bundle.default_preset,
                "dynamic_threshold": bundle.dynamic_threshold,
                "presets": bundle.presets,
                "flops_map": {str(k): v for k, v in bundle.flops_map.items()},
                "router_mflops": bundle.router_mflops,
                "head_mflops": bundle.head_mflops,
            }
        )
    return {"domains": items}


@app.get("/api/research-metrics")
def get_research_metrics() -> Dict[str, Any]:
    return load_research_metrics()


@app.get("/api/samples/{domain}")
def list_samples(domain: str) -> Dict[str, Any]:
    if domain not in state.domains:
        raise HTTPException(status_code=404, detail=f"Unknown domain: {domain}")
    dom_dir = SAMPLES_DIR / domain
    if not dom_dir.exists() or not dom_dir.is_dir():
        return {"domain": domain, "samples": []}
    samples = []
    for path in sorted(dom_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in ALLOWED_SAMPLE_EXTS:
            samples.append(
                {
                    "filename": path.name,
                    "label": path.stem.replace("_", " ").replace("-", " "),
                    "url": f"/api/samples/{domain}/{path.name}",
                }
            )
    return {"domain": domain, "samples": samples}


@app.get("/api/samples/{domain}/{filename}")
def serve_sample(domain: str, filename: str):
    if domain not in state.domains:
        raise HTTPException(status_code=404, detail=f"Unknown domain: {domain}")
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() not in ALLOWED_SAMPLE_EXTS:
        raise HTTPException(status_code=400, detail="Invalid sample filename")
    target = SAMPLES_DIR / domain / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(target)


def _decode_pil_image(raw_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc


def _run_gpu_inference_locked(
    bundle: DomainBundle,
    pil_img: Image.Image,
    preset: Optional[str],
    attempt: int,
    models: Optional[List[str]],
):
    with state.gpu_lock:
        return run_comparison(
            bundle=bundle,
            pil_img=pil_img,
            preset_name=preset,
            attempt=attempt,
            models=models,
            device=state.device,
        )


@app.post("/api/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    domain: str = Form("general_in21k"),
    preset: Optional[str] = Form(None),
):
    allowed, retry_after = state.guard.check_ip_rate_limit(_client_ip(request))
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={
                "detail": f"Rate limit exceeded. Please wait {retry_after}s before retrying.",
                "rate_limited": True,
                "retry_after_seconds": retry_after,
            },
        )

    if domain not in state.domains:
        raise HTTPException(status_code=400, detail=f"Unknown domain '{domain}'. Available: {list(state.domains.keys())}")

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image MIME type: {content_type}")

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds maximum allowed size of 10 MB")

    pil_img = _decode_pil_image(raw_bytes)
    width, height = pil_img.size

    bundle = state.domains[domain]
    results, resolved_preset, refinement_mode = await run_in_threadpool(
        _run_gpu_inference_locked, bundle, pil_img, preset, 0, None
    )

    session_id = state.guard.create_session(raw_bytes, domain)
    cumulative_mflops = state.guard.record_mflops(session_id, results)

    return {
        "session_id": session_id,
        "domain": domain,
        "preset": resolved_preset,
        "attempt": 0,
        "max_attempts": MAX_REPROCESS_ATTEMPTS,
        "attempts_remaining": MAX_REPROCESS_ATTEMPTS,
        "refinement_mode": refinement_mode,
        "image_info": {"width": width, "height": height, "filename": file.filename or "upload.png"},
        "cumulative_mflops": cumulative_mflops,
        "results": results,
    }


@app.post("/api/reprocess")
async def reprocess(request: Request, body: ReprocessRequest):
    allowed, retry_after = state.guard.check_ip_rate_limit(_client_ip(request))
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={
                "detail": f"Rate limit exceeded. Please wait {retry_after}s before retrying.",
                "rate_limited": True,
                "retry_after_seconds": retry_after,
            },
        )

    valid_models = {"standard", "dynamic", "skdr"}
    if body.models is not None:
        if not body.models or any(m not in valid_models for m in body.models):
            raise HTTPException(status_code=400, detail=f"Invalid models list: {body.models}")

    status, info = state.guard.try_increment(body.session_id)
    if status == "not_found":
        raise HTTPException(status_code=404, detail="Image session not found or expired. Please re-upload the image.")
    if status == "capped":
        return JSONResponse(status_code=429, content=info)

    assert info is not None
    domain = body.domain or info["domain"]
    if domain not in state.domains:
        raise HTTPException(status_code=400, detail=f"Unknown domain '{domain}'")

    pil_img = _decode_pil_image(info["image_bytes"])
    bundle = state.domains[domain]

    results, resolved_preset, refinement_mode = await run_in_threadpool(
        _run_gpu_inference_locked,
        bundle,
        pil_img,
        body.preset,
        info["attempt"],
        body.models,
    )
    cumulative_mflops = state.guard.record_mflops(body.session_id, results)

    return {
        "session_id": body.session_id,
        "domain": domain,
        "preset": resolved_preset,
        "attempt": info["attempt"],
        "max_attempts": info["max_attempts"],
        "attempts_remaining": info["attempts_remaining"],
        "refinement_mode": refinement_mode,
        "cumulative_mflops": cumulative_mflops,
        "results": results,
    }


# Serve built React frontend SPA when webapp/frontend/dist exists
if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "index.html").exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
