# Master Prompt: End-to-End Live GPU Comparison Web App for Adaptive Dynamic ViT (`SKDR-ViT`)

> **Role:** You are a Senior Full-Stack ML Systems Engineer and UI/UX Architect. Build, wire, verify, and launch a complete, production-quality **live GPU-accelerated web application** inside `c:\Users\saransh sinha\Documents\major project\dynamic_vit_project\webapp\` for the research project **Difficulty-Aware Dynamic Computation in Vision Transformers (`SKDR-ViT`)**.
>
> **Strict Grounding Rule:** Use **only** the real trained model checkpoints, real router bundles, real analytical FLOP formulas, and real verified research CSVs/JSONs already present in `c:\Users\saransh sinha\Documents\major project\dynamic_vit_project\`. Do **not** fabricate mock predictions, fake latencies, or invented benchmark statistics.

---

## 1. Repository Context & Real Artifacts on Disk

Workspace root: `c:\Users\saransh sinha\Documents\major project\dynamic_vit_project\`

### Available Real Model Checkpoints & Router Bundles
1. **PathMNIST-224 (Colon Cancer Histopathology — 9 Classes, Default Medical Mode)**
   - Backbone checkpoint: `pathmnist224/skdr_distilled_vit_pathmnist224.pt`
     - Keys: `model_state_dict`, `depths=[2,4,6,8,10,12]`, `flops_map={2: 467.46, 4: 877.11, 6: 1286.76, 8: 1696.41, 10: 2106.06, 12: 2515.72}`, `class_names` (9 classes: `0: adipose`, `1: background`, `2: debris`, `3: lymphocytes`, `4: mucus`, `5: smooth muscle`, `6: normal colon mucosa`, `7: cancer-associated stroma`, `8: colorectal adenocarcinoma epithelium`; Malignant classes: `7, 8`).
   - Router bundle: `pathmnist224/skdr_router_bundle_pathmnist224.pt`
     - Keys: `surv_net_state_dict` (`in_dim=211 -> 256 -> 128 -> 6`), `scaler_mean (211,)`, `scaler_scale (211,)`, `calibrators` (list of 5 per-depth logistic calibrators `{depth, mean, scale, coef, intercept}` for depths `2,4,6,8,10`), `tuned_configs` (5 clinical presets: Zero-Drop, Ultra-Safe, Strict, Balanced, Fast), `router_mflops=0.1789`, `head_mflops=0.0038`, `depths`, `flops_map`, `class_names`.
   - Verified benchmark CSVs: `pathmnist224/pathmnist_skdr_benchmark_results.csv`, `pathmnist224/pathmnist_per_tissue_routing.csv`.

2. **DermaMNIST-224 (HAM10000 Skin Cancer Dermoscopy — 7 Classes)**
   - Backbone checkpoint: `DermaMNIST-224/skdr_distilled_vit_dermamnist224.pt`
     - Keys: `model_state_dict`, `depths=[2,4,6,8,10,12]`, `flops_map={2: 467.46, ..., 12: 2515.72}`, `class_names` (7 classes: `0: actinic keratoses and intraepithelial carcinoma`, `1: basal cell carcinoma`, `2: benign keratosis-like lesions`, `3: dermatofibroma`, `4: melanoma`, `5: melanocytic nevi`, `6: vascular lesions`; Malignant classes: `0, 1, 4`).
   - Router bundle: `DermaMNIST-224/skdr_router_bundle_dermamnist224.pt`
     - Keys: `surv_net_state_dict` (`in_dim=209 -> 256 -> 128 -> 6`), `scaler_mean (209,)`, `scaler_scale (209,)`, `calibrators`, `tuned_configs`, `router_mflops=0.1772`, `head_mflops=0.0031`, `depths`, `flops_map`, `class_names`.
     - Also expose the verified paper oncology operating presets: **Oncology Safe (`tau=0.85, gamma=0.93, mode='adaptive_stride'`)** and **High-Safety (`tau=0.75, gamma=0.85, mode='adaptive_stride'`)**.
   - Verified benchmark CSVs: `DermaMNIST-224/dermamnist_skdr_benchmark_results.csv`, `DermaMNIST-224/dermamnist_per_lesion_routing.csv`.

3. **CIFAR-100 (Natural Images — 100 Fine-Grained Classes)**
   - Backbone checkpoint: `cifar 100_sdkr/skdr_distilled_vit_cifar100.pt` (note: contains `center_mask` buffer in `model_state_dict` — load with `strict=False` or register matching buffer so loading never fails; `flops_map={2: 467.49, 4: 877.14, 6: 1286.80, 8: 1696.45, 10: 2106.10, 12: 2515.75}`).
   - Router bundle: Auto-generate and cache `cifar 100_sdkr/skdr_router_bundle_cifar100.pt` via a one-time helper script `webapp/backend/build_cifar100_router_bundle.py` using `cifar 100_sdkr/skdr_kinematic_features_depth2.pt` + `cifar 100_sdkr/skdr_computational_profiles.parquet` + `src/estimators/skdr.py` with the winning **302D** feature vector (`192D CLS + 100D D2 logits + 10D unc_10d`), `router_mflops=0.2605`, `head_mflops=0.0388`, and official 100 CIFAR-100 fine class names.
   - Verified benchmark CSVs: `results/skdr_full_cifar100/skdr_master_comparison.csv`, `results/skdr_full_cifar100/backbone_distillation_comparison.csv`, `results/cifar100_comparison/cifar100_estimator_benchmark_results.csv`, `audit/recomputed_metrics_10k.csv`.

---

## 2. Tech Stack & GPU Environment Requirements

### Hardware & GPU Mandate (CRITICAL)
- Target local machine has an **NVIDIA GeForce GTX 1650 (4096 MiB VRAM)** and Node.js v22+ / npm 11+.
- The global Python currently has CPU-only PyTorch (`+cpu`) and lacks `timm`.
- **Mandatory Backend Environment Setup:**
  1. Create an isolated Python virtual environment at `webapp/backend/.venv`.
  2. Install **CUDA-enabled PyTorch & Torchvision** (e.g., `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`, falling back to `cu121` if needed) plus `timm`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `pillow`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`.
  3. Verify `torch.cuda.is_available() == True` and log the active GPU name, CUDA version, and VRAM allocation on startup.
  4. **All three models (Standard ViT, Dynamic ViT, and SKDR-ViT + Depth-2 Survival MLP Router)** MUST execute on `cuda` (`torch.device("cuda")`).
  5. Use `torch.inference_mode()` for all inference calls, run a GPU warmup dummy forward pass `(1, 3, 224, 224)` on startup so initial requests have no CUDA kernel-compilation latency spike, and measure exact GPU execution time per model using `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()`.
  6. Because each `vit_tiny_patch16_224` checkpoint is only ~22 MB, all domain models fit effortlessly inside <250 MB of the 4 GB GTX 1650 VRAM (still include clean GPU memory reporting via `/api/health`).

### Stack Architecture
- **Backend (`webapp/backend/`):** Python + FastAPI + Uvicorn (REST API, CORS enabled for Vite dev server, strict file validation, per-session abuse-cap enforcement).
- **Frontend (`webapp/frontend/`):** JavaScript (Vite + React 18 + React Router DOM v6 + Tailwind CSS + Recharts + Lucide React). Clean `.jsx` / `.js` codebase (no TypeScript boilerplate required unless desired — keep it crisp modern JavaScript).

---

## 3. Exact Model Architecture, Feature Pipeline & 3-Model Inference Specification

### A. Backbone Architecture (`SKDRMultiExitViT`)
Must match the trained `model_state_dict` keys identically:
```python
class SKDRMultiExitViT(nn.Module):
    def __init__(self, num_classes: int, exit_depths=(2, 4, 6, 8, 10)):
        super().__init__()
        self.backbone = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=num_classes)
        self.embed_dim = self.backbone.embed_dim  # 192
        self.exit_depths = tuple(exit_depths)
        self.exit_heads = nn.ModuleDict({
            str(d): nn.Sequential(nn.LayerNorm(self.embed_dim), nn.Linear(self.embed_dim, num_classes))
            for d in self.exit_depths
        })
```
- **Image Preprocessing (exact match to training/eval notebooks):**
  - Convert uploaded image to RGB (`PIL.Image.open(...).convert("RGB")`).
  - `Resize((224, 224), interpolation=InterpolationMode.BICUBIC)`
  - `ToTensor()`
  - `Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`
- **Forward Mechanics (True Early-Exit Execution on GPU):**
  - Implement block-by-block token propagation starting from `patch_embed -> _pos_embed -> patch_drop -> norm_pre` through `backbone.blocks[0..11]`, so **Dynamic ViT** and **SKDR-ViT** genuinely stop executing Transformer blocks early on the GPU (measuring real wall-clock GPU latency savings, NOT just slicing a full 12-block pass!).

### B. Exact Depth-2 Router Feature Vector (`unc_10d` + Concatenation)
After executing blocks `0` and `1` (Depth 2):
- `cls_d2 = x[:, 0]` (`shape: (192,)`)
- `logits_d2 = exit_heads["2"](cls_d2)` (`shape: (C,)`)
- `probs_d2 = softmax(logits_d2)`
- `sp = sort(probs_d2)` (ascending), `sl = sort(logits_d2)` (ascending)
- `top1_conf = sp[-1]`, `top2_conf = sp[-2]`, `margin = top1_conf - top2_conf`, `entropy = -sum(p * log(p + 1e-12))`
- `unc_10d` in **exact column order**:
  1. `top1_conf`
  2. `entropy`
  3. `margin`
  4. `top2_conf`
  5. `sum(sp[-5:])` (top-5 probability sum)
  6. `sl[-1]` (top-1 logit)
  7. `sl[-1] - sl[-2]` (logit margin)
  8. `logsumexp(logits_d2)` (energy)
  9. `||cls_d2||_2`
  10. `||logits_d2||_2`
- Final feature vector: `x_feat = concat([cls_d2, logits_d2, unc_10d])` → `211D` (PathMNIST), `209D` (DermaMNIST), `302D` (CIFAR-100).
- Standardize using the bundle's `scaler_mean` and `scaler_scale` on GPU: `x_scaled = (x_feat - mean) / scale`.
- Pass through `_SurvivalNet` (`Linear(in_dim, 256) -> LayerNorm -> GELU -> Dropout -> Linear(256, 128) -> LayerNorm -> GELU -> Dropout -> Linear(128, 6)`) on GPU and apply `sigmoid` → 6-point survival curve `S(d | x_2)` for `d ∈ [2, 4, 6, 8, 10, 12]`.
- Per-depth calibrated reliability at depth index `j ∈ {0..4}`:
  - `z = ([top1_conf_j, margin_j, entropy_j] - cal_mean_j) / cal_scale_j`
  - `R_j = sigmoid(z @ coef_j.T + intercept_j)`

### C. The Three Side-by-Side Models Executed on Every Image
Each uploaded image is processed independently on the GPU by all three models (with fresh CUDA event timers for each):

1. **`Standard` (Standard ViT — Fixed Full Depth)**
   - Runs all **12 Transformer blocks** + `backbone.norm` + `backbone.forward_head`.
   - Executed FLOPs = `flops_map[12]` (`2515.72` MFLOPs for medical / `2515.75` for CIFAR-100).
   - FLOPs Saved = `0.00%` (`0.00` MFLOPs saved).

2. **`Dynamic` (Conventional Dynamic ViT — Sequential Confidence Early-Exit Baseline)**
   - Runs Transformer blocks sequentially and evaluates the intermediate exit head at **every** checkpoint depth `d ∈ [2, 4, 6, 8, 10]` until `top1_confidence >= dynamic_threshold` (default domain-calibrated threshold, e.g., `0.85` for medical / `0.80` for CIFAR-100); if none pass, finishes at Depth 12.
   - **Honest FLOP Accounting:** `flops_map[exit_depth] + (num_checked_intermediate_heads_before_exit * head_mflops)`.
   - FLOPs Saved (%) = `(1 - executed_flops / flops_map[12]) * 100`.
   - Returns: `exit_depth`, `checked_depths`, `confidence_trace`, `executed_flops`, `flops_saved_pct`, `flops_saved_mflops`, `gpu_latency_ms`.

3. **`SKDR-ViT` (Our Model — Speculative Kinematic Depth Routing ViT)**
   - Runs Blocks 1–2 → computes `x_feat` & Depth-2 survival curve `S(d | x_2)` on GPU → selects speculative jump target `d1_idx = earliest j where S[j] >= tau` (default `K-1`).
   - **Speculative Jump:** Propagates tokens directly from Block 2 to Block `d1` **without evaluating any intermediate exit heads in between**.
   - **Calibrated Verification:** At `d1`, evaluates `exit_heads[d1]` (or full head if `d1 == 12`) and checks `R(d1) >= gamma`.
   - **Zero-Waste Course Correction:** If `R(d1) < gamma`, continues forwarding the **already-computed tokens** (zero discarded blocks!) to `d2` using the preset's fallback mode (`adaptive_stride`: `min(d1_idx + 2, K-1)`, `penultimate`: `min(max(d1_idx + 1, K-2), K-1)`). If `R(d2) < gamma`, finishes at Depth 12.
   - **Honest FLOP Accounting:** `flops_map[final_depth] + router_mflops + (failed_checks * head_mflops)`.
   - Returns: `final_depth`, `speculated_depth`, `speculative_hit (bool)`, `course_corrected (bool)`, `survival_curve (6 floats)`, `calibrated_reliability`, `tau`, `gamma`, `executed_flops`, `flops_saved_pct`, `flops_saved_mflops`, `gpu_latency_ms`.

---

## 4. "Is This Correct?" Verification & Anti-Abuse Reprocessing Loop (Hard Cap = 5)

Implement the exact interactive feedback and reprocessing flow requested:

1. **Initial Result State (After Image Upload & Processing):**
   - Display 3 clean, scannable info cards side-by-side titled:
     - **`Standard`** (Standard 12-Block ViT)
     - **`Dynamic`** (Conventional Dynamic ViT)
     - **`SKDR-ViT (Our Model)`**
   - Initially, each card shows:
     - **Final Prediction** (Predicted class label prominently, confidence badge, top-3 class probabilities toggle/bar, and clinical risk pill such as `Benign` / `Malignant` for medical datasets).
     - **Action Prompt:** `"Is this correct?"` with two clear buttons:
       - **`Yes ✓`** (Confirm prediction)
       - **`No — Reprocess ↻`** (Reject & reprocess, showing remaining attempts e.g. `Attempt 1/5`)
   - **IMPORTANT:** Per-image efficiency metrics (`FLOPs Saved`, `Executed MFLOPs`, `Blocks Executed`, `GPU Latency`, `Survival Curve`, etc.) remain **collapsed/hidden until the user ticks "Yes"** on that card!

2. **When `"No — Reprocess"` Is Clicked (Capped at 5 Reprocesses Total per Image):**
   - **Strict Abuse Prevention Cap (`MAX_REPROCESS_ATTEMPTS = 5`):**
     - Enforced on **both** the FastAPI backend (in-memory TTL session store keyed by `image_session_id` + IP rate limiting; returns HTTP `429 Too Many Requests` with `{capped: true, attempts_used: 5, max_attempts: 5}` if exceeded) **and** the React frontend (disables reprocess buttons at `5/5`).
   - **Real GPU Inference-Time Refinement Strategy (Not a No-Op Repeat!):**
     - Because a deterministic ViT in `eval()` mode returns identical outputs on an identical tensor, each reprocess attempt (`attempt = 1..5`) applies progressively stronger, scientifically grounded inference refinement on GPU:
       - **Attempt 1:** 2-View Test-Time Augmentation (Original + Horizontal Flip) + slightly stricter safety thresholds (`Dynamic θ + 0.04`, `SKDR γ + 0.03`).
       - **Attempt 2:** 4-View Dihedral TTA (Original, H-Flip, V-Flip, 90° Rotate) + stricter safety thresholds (`Dynamic θ + 0.08`, `SKDR τ + 0.05, γ + 0.06`).
       - **Attempt 3:** 4-View Multi-Scale Center-Crop + Flip TTA + high-safety escalation (pushes Dynamic & SKDR to deeper verification depths).
       - **Attempt 4:** 6-View TTA + Conservative Deep Routing (`min_depth = 8` for Dynamic/SKDR).
       - **Attempt 5 (Final Attempt):** 8-View Full Dihedral TTA + Full-Depth Verification Fallback (`depth = 12`).
     - Reprocessing updates all three cards (or the targeted card + keeps attempt counter synchronized across the uploaded image session to prevent abusive loops), displays a crisp refinement badge (e.g., `Reprocessed (2/5) — 4-View TTA + Escalated Depth Verification`), and records both single-pass and cumulative FLOPs.
   - **When Cap (5/5) Is Reached:**
     - Disable `"No — Reprocess"` across all cards.
     - Display a friendly warning banner: *"Reprocessing limit reached (5/5 attempts) to prevent abuse. You may confirm the current prediction or upload a new image."*

3. **When `"Yes ✓"` Is Ticked:**
   - Smoothly reveal the **Per-Image Metrics & FLOPs Saved Panel** inside the confirmed card:
     - **FLOPs Saved (%)** (large highlighted KPI) & **MFLOPs Saved** vs Standard ViT (`2515.72` MFLOPs)
     - **Executed Compute (MFLOPs)** (including exact router & exit-head overhead)
     - **Blocks Executed (`d / 12`)** with an animated 12-block depth visualizer showing active vs skipped blocks
     - **GPU Latency (ms)** & **Speedup Factor (`×`)** vs Standard ViT
     - **Uncertainty Telemetry:** Top-1 Confidence, Prediction Margin, Predictive Entropy
     - **SKDR-ViT Exclusive Breakdown:** Mini Recharts plot of the **Depth-2 6-Point Survival Curve $\hat{S}(d \mid \mathbf{x}_2)$** with the $\tau$ threshold line, Speculative Jump Target ($\hat{d}_1 \to d_{\text{final}}$), Calibrated Reliability $R(\hat{d}_1)$ vs $\gamma$, and Hit/Course-Correction status badge.
   - Once **all three cards** are ticked `"Yes"`, automatically reveal a **Head-to-Head Image Comparison Strip** at the bottom comparing Standard vs Dynamic vs SKDR-ViT side-by-side (bar chart of MFLOPs, FLOPs Saved %, Blocks Used, and GPU Latency ms for this exact image).

---

## 5. Page-by-Page Frontend UX & Visual Design Specification

Design with a refined, modern scientific-research aesthetic (crisp typography, dark/slate-indigo or clean laboratory-light theme with high-contrast emerald/cyan/violet accents for Standard vs Dynamic vs SKDR-ViT, responsive grid, subtle glassmorphism, zero clutter):

### Page 1: Hero & Research Overview (`/`)
1. **Top Navigation Bar:** Project brand mark (`SKDR-ViT`), nav links (`Overview`, `How It Works`, `Benchmarks`, `Live Demo`), live GPU pill (`CUDA: GTX 1650 Ready` fetched from `/api/health`).
2. **Hero Section (Above the Fold):**
   - Eyebrow badge: `Adaptive Early-Exit Vision Transformers • GPU-Accelerated Research Demo`
   - Bold Main Title: **Difficulty-Aware Dynamic Computation in Vision Transformers**
   - Concise subtitle explaining how **SKDR-ViT** predicts image difficulty after just 2 blocks, speculatively skips unnecessary Transformer layers, and verifies reliability with zero wasted computation.
   - Primary CTA Button: **`Try It Out →`** (navigates to `/predict`) + Secondary anchor button: `Explore Research ↓`.
   - Compact headline stat strip pulled from verified results: `61.38% FLOPs Saved (PathMNIST-224)` • `+0.91% Higher Accuracy than Full ViT` • `77.13% Melanoma Recall @ 40.5% Saved (DermaMNIST-224)` • `4 Datasets Benchmarked`.
3. **Scroll Section 1 — How It Works:**
   - Interactive 3-track architecture comparison diagram contrasting:
     - **Standard ViT:** Every image forced through all 12 blocks (`2515.7` MFLOPs).
     - **Dynamic ViT:** Checks intermediate heads step-by-step or exits blindly at Depth 2 (suffers up to 40% underestimation or wasted head checks).
     - **SKDR-ViT (Our Model):** 4-step pipeline cards:
       1. *Anti-Procrastination Self-Distillation* (teaches shallow blocks to form accurate representations early).
       2. *Depth-2 Hybrid Survival Router* (`[CLS] + Logits + 10D Uncertainty` predicts 6-point survival curve $\hat{S}(d \mid \mathbf{x}_2)$ for `<0.18` MFLOPs).
       3. *Speculative Depth Jump* (jumps straight to $\hat{d}_1$ without evaluating intermediate heads).
       4. *Calibrated Verification & Zero-Waste Course Correction* (verifies $R(\hat{d}_1) \ge \gamma$; if uncertain, keeps existing tokens and continues deeper with zero recomputation).
4. **Scroll Section 2 — Research Progress Across Datasets (Data-Driven via `/api/research-metrics`):**
   - Interactive dataset selector tabs displaying verified tables + Recharts interactive Pareto/Bar charts for all 4 research milestones:
     - **PathMNIST-224 (Colon Cancer Histopathology — 107,180 patches, 50-Patient External Hospital Test `N=7,180`):** Accuracy vs FLOPs Saved Pareto chart + Per-Tissue Adaptive Depth chart (`Background: 2.00 blocks` → `Cancer-Associated Stroma: 5.81 blocks`) + highlight of defeating cross-hospital overthinking (`95.72%` vs `94.82%` Full D12).
     - **DermaMNIST-224 (HAM10000 Skin Cancer — `N=2,005` Official Test):** Melanoma Recall vs FLOPs Saved chart + Benign Moles (`3.54` blocks) vs Malignant Melanoma (`6.56` blocks) compute allocation.
     - **CIFAR-100 (100 Fine-Grained Classes — 120,000 Profile Rows, `N=3,000` Test):** Anti-procrastination before/after distillation chart (`+23.49%` at Depth 4) + Single vs Combined Estimators vs Full SKDR-ViT comparison.
     - **CIFAR-10 (Proof-of-Concept — 50,000 Profile Rows, Forensically Audited):** 5-estimator benchmark showing Learned MLP (`47.55%` exact depth acc, `60.10%` FLOPs saved, $p = 5.40 \times 10^{-10}$).
5. **Scroll Section 3 — Project Timeline, Team & Footer CTA:**
   - Clean Stage 1 → Stage 6 progress stepper, UPES team credits (Saransh Sinha, Krishna Kumar Maurya, Charanjeet Singh, Saurabh Chauhan; Mentor: Dr. Vidyanand Mishra), and a bottom **`Try It Out →`** CTA button.

### Page 2: Live Inference Workspace (`/predict`)
1. **Control Header:**
   - Back to Overview link + **Dataset / Domain Selector** (`PathMNIST-224 Histopathology`, `DermaMNIST-224 Dermoscopy`, `CIFAR-100 Natural Images`) + optional SKDR Safety Preset dropdown (e.g., `Clinical Ultra-Safe`, `Clinical Strict`, `Balanced`, `Fast`).
2. **Image Upload & Sample Panel:**
   - Drag-and-drop / click upload zone (`JPG`, `PNG`, `WEBP`, `BMP`, max 10 MB) with instant image preview and dimensions.
   - Optional **"Load Sample Image"** quick buttons (extract 3–4 real test thumbnails per domain from local datasets/results if available, or provide clean sample loader endpoint `/api/samples/{domain}`) so anyone can test immediately.
   - Primary **"Run GPU Comparison"** button (auto-triggers on upload or click) with clean loading shimmer/skeleton while GPU executes.
3. **Three Info Cards (`Standard`, `Dynamic`, `SKDR-ViT (Our Model)`):**
   - Implement the exact prediction + `"Is this correct?"` + `Yes` reveal + `No — Reprocess (cap 5/5)` workflow described in Section 4.
4. **Head-to-Head Comparison Summary (Revealed Once Confirmed):**
   - Visual comparison of FLOPs Saved, Executed MFLOPs, Executed Blocks, and GPU Latency (ms) across all 3 models for the uploaded image.

---

## 6. FastAPI Backend Endpoints Specification

Create cleanly modularized Python files under `webapp/backend/`:
- `app/main.py` — FastAPI app, lifespan startup (GPU check, model loading, CUDA warmup), CORS middleware.
- `app/models.py` — `SKDRMultiExitViT`, `_SurvivalNet`, checkpoint & router bundle loader, CIFAR-100 bundle auto-builder hook.
- `app/inference.py` — True block-by-block GPU executors for **Standard ViT**, **Dynamic ViT**, and **SKDR-ViT**, exact `unc_10d` builder, `torch.cuda.Event` latency measurement, and 5-level TTA + threshold-escalation refinement engine.
- `app/session_guard.py` — Anti-abuse reprocessing tracker (`MAX_REPROCESS_ATTEMPTS = 5` per image session, TTL cleanup, returns remaining attempts and enforces hard cap server-side).
- `app/research_data.py` — Reads and serializes the verified CSV/JSON research artifacts from `dynamic_vit_project/` for the Hero page charts.

### REST API Contract
- `GET /api/health` — Returns `{ status, device, cuda_available, gpu_name, vram_allocated_mb, vram_total_mb, loaded_domains }`.
- `GET /api/domains` — Lists available domains (`pathmnist224`, `dermamnist224`, `cifar100`), class counts, class names, malignant class indices, and SKDR operating presets.
- `GET /api/research-metrics` — Returns structured verified benchmark datasets (PathMNIST-224, DermaMNIST-224, CIFAR-100, CIFAR-10) parsed directly from the repo's CSV/JSON files.
- `POST /api/predict` — Accepts `multipart/form-data` (`file`, `domain`, `preset`). Creates a new `session_id`, caches preprocessed PIL image bytes in the session store (with TTL), executes Standard ViT, Dynamic ViT, and SKDR-ViT on GPU (`attempt = 0`), and returns:
  - `session_id`, `domain`, `attempt: 0`, `max_attempts: 5`, `attempts_remaining: 5`, `refinement_mode: "Initial Single-Pass GPU Inference"`
  - `results`: `{ standard: {...}, dynamic: {...}, skdr: {...} }` (each containing `prediction`, `class_id`, `confidence`, `is_malignant`, `top_k`, and full `metrics` object including `executed_mflops`, `standard_mflops`, `flops_saved_mflops`, `flops_saved_pct`, `blocks_executed`, `total_blocks`, `gpu_latency_ms`, `margin`, `entropy`, plus SKDR-specific `survival_curve`, `speculated_depth`, `speculative_hit`, `course_corrected`, `calibrated_reliability`, `tau`, `gamma`).
- `POST /api/reprocess` — Accepts JSON `{ session_id, domain, preset }`. Atomically increments attempt counter; if `attempt >= 5`, immediately rejects with HTTP `429` (`{ detail: "Maximum reprocessing cap (5/5) reached", capped: true }`). Otherwise runs progressive refinement level `attempt` (1..5) on GPU for all three models and returns updated predictions, metrics, cumulative FLOPs, and `attempts_remaining`.

---

## 7. Implementation Plan & End-to-End Verification Checklist

Execute in strict order:
1. **Setup Backend GPU Environment:** Create `webapp/backend/.venv`, install CUDA PyTorch + `timm` + FastAPI deps, run verification script confirming `torch.cuda.is_available() == True` on the NVIDIA GTX 1650.
2. **Generate CIFAR-100 Router Bundle (if absent):** Run `build_cifar100_router_bundle.py` to export `cifar 100_sdkr/skdr_router_bundle_cifar100.pt` from existing Depth-2 features + profiles using `src/estimators/skdr.py`.
3. **Build FastAPI Backend:** Implement all modules in `webapp/backend/app/`, verify all 3 domains load cleanly onto CUDA with zero missing/unexpected critical weight keys, and run automated Pytest / smoke tests verifying:
   - GPU inference parity (`Standard` vs `Dynamic` vs `SKDR-ViT` produce valid logits, realistic latencies, exact FLOP accounting).
   - Server-side abuse cap strictly allows exactly 5 reprocesses and returns HTTP `429` on the 6th attempt.
   - `/api/research-metrics` returns exact verified numbers matching `PROJECT_PROGRESS_LOG.md`.
4. **Build JavaScript Frontend (`webapp/frontend/`):** Scaffold with Vite (`react` JS template), configure Tailwind CSS, Recharts, React Router, and Vite proxy (`/api` → `http://127.0.0.1:8000`). Build Hero Page (`/`) and Live Comparison Page (`/predict`).
5. **Production Build & Live End-to-End Verification:**
   - Run `npm run build` to verify zero bundler or JSX errors.
   - Start both FastAPI backend (`uvicorn app.main:app --port 8000`) and Vite frontend (`npm run dev --port 5173`), plus create a convenient root start script (`webapp/start_app.ps1`) so the user can launch both servers with one command.
   - Verify end-to-end in a live test: Hero page scroll & charts render real metrics → click **"Try It Out"** → upload image → 3 cards (`Standard`, `Dynamic`, `SKDR-ViT`) show predictions → test **"No — Reprocess"** up to cap 5/5 (confirming cap enforcement) → test **"Yes ✓"** revealing exact FLOPs saved & per-image metrics for all 3 cards.
