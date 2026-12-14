# Adaptive Dynamic Computation in Vision Transformers (`SKDR-ViT`)

**Difficulty-Aware Early-Exit Depth Routing & Speculative Kinematic Depth Routing for Vision Transformers across Natural & Medical Imaging**

- **Institution:** University of Petroleum and Energy Studies (UPES)
- **Team Members:** Saransh Sinha (`500126090`), Krishna Kumar Maurya (`500119008`), Charanjeet Singh (`500125049`), Saurabh Chauhan (`500125711`)
- **Mentor:** Dr. Vidyanand Mishra

---

## 1. Project Overview & Core Research Question

Standard Vision Transformers (ViTs) allocate **uniform computational depth** (e.g., all 10 or 12 Transformer blocks) to every input image—spending the exact same FLOPs on an empty microscope slide or a clear dog photo as on an ambiguous malignant tumor patch.

This project investigates and solves two progressive research questions:
1. **Can we predict an image's required Transformer depth cheaply at Block 2 (`~18.6%` of full compute)?**
2. **How do we turn early depth prediction into a safe, high-accuracy, real-world dynamic inference engine without catastrophic underestimation?**

Across **7 structured engineering & research stages**, the project evolved from a **CIFAR-10 proof-of-concept** to **CIFAR-100 fine-grained scaling**, invented our original **SKDR-ViT (Speculative Kinematic Depth Routing)** architecture, validated it on two real-world **medical imaging benchmarks (`PathMNIST-224` colon cancer histopathology & `DermaMNIST-224` HAM10000 skin cancer dermoscopy)**, deployed all three domains in a **live CUDA-accelerated comparison web application**, and produced **validated final academic deliverables (Technical Report, IEEE SRS, UML/architecture diagrams, and Viva Prep Guide)**.

### Project Progress Summary (All Stages Completed)

| Stage | Milestone | Status | Key Verified Outcome |
| :---: | :--- | :---: | :--- |
| **1** | CIFAR-10 Proof-of-Concept & Forensic Audit | ✅ Completed | 50k profile rows (`80.27%` D10); Learned MLP (`47.55%` exact $d^*$, `60.10%` FLOPs saved, $p = 5.4 \times 10^{-10}$ vs Margin) |
| **2** | Post-Mid-Sem Mentor Feedback Roadmap | ✅ Completed | Defined CIFAR-100 $224\times 224$ scaling, 2× sample expansion, underestimation mitigation & Medical AI validation |
| **3** | CIFAR-100 Multi-Exit Profiling | ✅ Completed | `vit_tiny_patch16_224` (`88.06%` D12); `20,000` unseen images $\times 6$ depths = `120,000` profile rows |
| **4** | CIFAR-100 9-Estimator Benchmark | ✅ Completed | 5 Single vs 4 Combined; Stacked Meta-Ensemble (`30.02%` exact $d^*$); Safety-Conservative (`25.93%` underest., $p = 4.97 \times 10^{-37}$) |
| **4B–4C** | `SKDR-ViT` Invention & Kinematic Ablation | ✅ Completed | Stop-gradient self-distillation (`+23.49%` at D4); `SKDR-ViT` cuts underest. `40.49% → 1.62%` (`85.47%` acc @ `28.99%` saved); lean `302D` router wins ablation ($p = 3.48 \times 10^{-16}$) |
| **5** | Medical Imaging (`PathMNIST-224` & `DermaMNIST-224`) | ✅ Completed | **PathMNIST:** `95.72%` (`+0.91%` > Full D12) @ `61.38%` FLOPs saved on 50-patient hospital test; **DermaMNIST:** `58.70%` saved, malignant lesions routed ~2× deeper |
| **6** | Live CUDA GPU Comparison Web App | ✅ Completed | FastAPI + CUDA PyTorch + React/Vite/Tailwind comparing Standard ViT, Dynamic ViT & `SKDR-ViT` live across 3 domains + 5-step TTA cap (`HTTP 429`) |
| **7** | Final Academic Report, IEEE SRS & Verification | ✅ Completed | Publication-ready `.docx`/`.pdf` Technical Report & IEEE SRS, 6 UML/architecture figures, automated XML/metric integrity validator & `VIVA_PREP_GUIDE.md` |

---

## 2. End-to-End Architecture (`SKDR-ViT`)

```text
                       Input Image (224 × 224 RGB)
                                   │
                                   ▼
                 Patch Embedding + ViT Blocks 1 & 2
            (Early Information Boundary: 467.49 MFLOPs = 18.58%)
                                   │
          Extract: 192D [CLS] + Early Logits + 10D Uncertainty/Norms
                                   │
                                   ▼
            ┌──────────────────────────────────────────────┐
            │   Pillar 1: Anti-Procrastination Backbone    │
            │   Stop-Gradient Self-Distillation (D2..D10   │
            │   learn from detached D12 teacher logits)    │
            └──────────────────────┬───────────────────────┘
                                   │
                                   ▼
            ┌──────────────────────────────────────────────┐
            │   Pillar 2: Depth-2 Survival Router (MLP)    │
            │   Predicts 6-point survival curve S(d | x₂)  │
            │   → proposes speculative jump depth d̂₁       │
            └──────────────────────┬───────────────────────┘
                                   │
               Jump directly to Block d̂₁ (zero intermediate checks)
                                   │
                                   ▼
            ┌──────────────────────────────────────────────┐
            │   Pillar 3: Calibrated Speculative Check     │
            │   Per-depth Logistic Calibrator at Block d̂₁  │
            │   • If reliability ≥ γ  ──► EARLY EXIT ✓     │
            │   • If reliability < γ  ──► Forward existing │
            │     tokens to next depth (zero wasted blocks)│
            └──────────────────────────────────────────────┘
```

### Strict Methodological Principles
1. **Stabilized Operational Target (`reference_required_depth`, $d^*$):**
   The earliest evaluated depth $d$ at which the model's prediction is correct relative to the true label, agrees with the full-depth prediction, and **remains identical at every deeper evaluated block** (eliminating transient "lucky" early flips). Images where the full model fails are marked `full_model_correct = 0` (`d* = NaN`) during target analysis, and **never filtered out** during end-to-end `SKDR-ViT` evaluation (zero oracle filtering).
2. **Strict Early Information Boundary (`EARLY_DEPTH = 2`):**
   Every upfront difficulty estimator and survival router receives **only Block-2 outputs**—zero leakage from Blocks 3–12.
3. **Strict Zero-Leakage Splits & Honest FLOP Accounting:**
   - All router weights, thresholds, and calibrators are fitted strictly on unseen validation/profiling splits and evaluated once on held-out test sets (including an independent 50-patient hospital cohort for `PathMNIST-224`).
   - Every `SKDR-ViT` FLOP figure **explicitly charges** exact analytical router overhead (`0.1753–0.4487` MFLOPs) and per-check exit-head overhead (`0.0038–0.0388` MFLOPs).

---

## 3. Complete Step-by-Step Project Journey (Stages 1 → 7)

### Stage 1 — Mid-Sem Foundation: CIFAR-10 Proof-of-Concept & Forensic Audit
- **Backbone:** Custom 10-block `ReferenceViT` ($32 \times 32$ input, $4 \times 4$ patches $\rightarrow 65$ tokens, $D = 192$, 3 heads, full cost $= 610.36$ MFLOPs) trained from scratch on CIFAR-10 (`80.27%` full-model accuracy).
- **Evaluated Depths:** `d ∈ {2, 4, 6, 8, 10}` with Early Boundary at Depth 2 (`122.07` MFLOPs = `20.0%`).
- **Pilot vs. Scaled Profiling:**
  - *Pilot:* 100 unique images $\times$ 5 depths = 500 rows (only 13 valid test images — statistically underpowered, McNemar $p = 1.000$).
  - *Scaled 50k Dataset:* 10,000 unique CIFAR-10 test images $\times$ 5 depths = **50,000 profile rows** (`8,027` valid stabilized targets; stratified 70/15/15 split = `5,618` Train / `1,204` Val / `1,205` Test).
- **5 Single Estimators Benchmark (`N = 1,205` Test):**

| Estimator | Type | Exact Depth Acc | MAE (blocks) | Underest. % | Overest. % | Avg MFLOPs | FLOPs Saved | Acc Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Confidence** | 1D Scalar | 39.09% | 2.08 | 40.91% | 20.00% | 256.27 | 58.01% | 65.73% |
| **Entropy** | 1D Scalar | 38.59% | 2.12 | 41.33% | 20.08% | 256.37 | 58.00% | 65.31% |
| **Prediction Margin** | 1D Scalar | 40.17% | 2.05 | 40.17% | 19.67% | 257.28 | 57.85% | 66.47% |
| **Feature-Based (LogReg)** | 192D Latent | 44.81% | 1.91 | 40.41% | 14.77% | 248.99 | 59.20% | 65.73% |
| **Learned MLP** | 192D Latent | **47.55%** | **1.91** | **40.25%** | **12.20%** | **243.53** | **60.10%** | **66.47%** |

- **Forensic Audit (`audit/FINAL_AUDIT_REPORT.md`):** Verified 0 target mismatches across 10,000 images; proved Learned MLP statistically dominates Margin ($\chi^2 = 38.53, p = 5.40 \times 10^{-10}$) and Feature-Based ($\chi^2 = 7.82, p = 0.0052$).

---

### Stage 2 — Post-Mid-Sem Mentor Feedback & Roadmap
Following Mid-Sem evaluation, Dr. Vidyanand Mishra identified three key gaps that shaped Stages 3–6:
1. Scale from toy CIFAR-10 ($32 \times 32$, 10 classes) to **CIFAR-100** (100 fine-grained classes) at standard **$224 \times 224$** ViT resolution.
2. Expand the unseen profiling dataset beyond 10,000 images for tighter confidence intervals.
3. Solve the **~40% underestimation bottleneck** and apply the system to **high-stakes Medical Imaging** benchmarks.

---

### Stage 3 — CIFAR-100 Multi-Exit Profiling (`120,000` Observations)
- **Backbone:** `MultiExitViT` wrapping ImageNet-pretrained `timm` `vit_tiny_patch16_224` (**12 blocks**, $224 \times 224$, $16 \times 16$ patches $\rightarrow 197$ tokens, $D = 192$, full cost $= 2515.75$ MFLOPs) with dedicated `LayerNorm(192) -> Linear(192, 100)` exit probes at `[2, 4, 6, 8, 10]`.
- **Zero-Leakage 2× Scaling:** `40,000` stratified train images for ViT/exit-head training; **`20,000` strictly unseen images** (`10,000` held-out val + `10,000` official test) profiled across 6 depths `[2, 4, 6, 8, 10, 12]` = **120,000 rows**.
- **Full-Model Accuracy:** **88.06%** (`17,612` valid stabilized targets, far more balanced across depths than CIFAR-10).

---

### Stage 4 — CIFAR-100 Single vs. Combined Early Estimators Benchmark (`9` Estimators)
Evaluated **5 Single** vs. **4 Combined** Depth-2 estimators on `N = 2,642` held-out valid test images (`12,328` Train / `2,642` Val / `2,642` Test):

| Estimator | Category | Exact Acc [95% CI] | Gain vs Mode | MAE | Underest. % | FLOPs Saved | Acc Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Confidence** | Single | 20.40% [18.9%, 22.0%] | -2.54% | 2.65 | 41.86% | 46.30% | 62.45% |
| **Entropy** | Single | 20.02% [18.5%, 21.6%] | -2.91% | 2.72 | 43.75% | **47.75%** | 61.77% |
| **Prediction Margin** | Single | 19.30% [17.8%, 20.9%] | -3.63% | 2.68 | 41.64% | 45.61% | 62.79% |
| **Feature-Based (LogReg)** | Single | 27.37% [25.7%, 29.1%] | +4.43% | 3.09 | 39.48% | 46.55% | 64.19% |
| **Learned MLP (192D CLS)** | Single | 29.11% [27.4%, 30.9%] | +6.17% | 2.93 | 37.43% | 45.71% | 66.24% |
| **Multi-Scalar Fusion** | **Combined** | 27.21% [25.6%, 28.9%] | +4.28% | 3.20 | 35.35% | 43.73% | 68.13% |
| **Hybrid Feature+Unc MLP** | **Combined** | 29.79% [28.1%, 31.6%] | +6.85% | 3.01 | 38.00% | 46.94% | 65.78% |
| **Stacked Meta-Ensemble** | **Combined** | **30.02%** [28.3%, 31.8%] | **+7.08%** | 3.00 | 37.81% | 46.63% | 65.56% |
| **Safety-Conservative (Max)** | **Combined** | 23.05% [21.5%, 24.7%] | +0.11% | 2.86 | **25.93%** | 35.06% | **76.65%** |

- **Key Discovery:** Single 1D scalars collapse below trivial modal guessing (`22.94%`) on 100 fine-grained classes. Combining scalars (`27.21%`, $p = 7.54 \times 10^{-11}$) and latent+uncertainty signals (`30.02%`, $p = 5.56 \times 10^{-18}$) wins exact depth prediction, while `Safety-Conservative` slashes underestimation to `25.93%` ($p = 4.97 \times 10^{-37}$).

---

### Stage 4B & 4C — Original Breakthrough: `SKDR-ViT` (Speculative Kinematic Depth Routing)
**Critical Diagnosis:** Honest unfiltered evaluation across **all `N = 3,000` unseen CIFAR-100 test images** showed that *all* blind open-loop Depth-2 routers dropped Top-1 accuracy severely (`55.9%–70.0%` vs `88.23%` Full D12) due to: (1) symmetric CE ignoring underestimation risk, (2) open-loop commitment with no verification, and (3) backbone "feature procrastination" (`D4 = 39.5%`).

**Our 3-Pillar `SKDR-ViT` Solution:**
1. **Anti-Procrastination Stop-Gradient Self-Distillation:** Shallow exits `[2, 4, 6, 8, 10]` train jointly via CE + KL distillation from detached Depth-12 teacher logits. On CIFAR-100, **D2 jumped `+14.74%` (`20.4% → 35.1%`)**, **D4 jumped `+23.49%` (`39.5% → 63.0%`)**, and **D6 jumped `+19.96%` (`55.5% → 75.5%`)**, raising Oracle max savings from `44.8% → 60.0%`.
2. **Depth-2 Survival Curve Router (`BCEWithLogitsLoss`):** Predicts the 6-point probability of correctness at every depth $\hat{S}(d \mid \mathbf{x}_2)$ instead of naive 6-class argmax.
3. **Calibrated Speculative Jump & Verification:** Jumps straight from Depth 2 to predicted depth $\hat{d}_1$, checks a per-depth logistic reliability calibrator, and on any miss continues forwarding existing tokens with zero wasted blocks.

**Feature Ablation Verdict (`N = 3,000` Test):** Comparing Static CLS (`192D`), CLS+Kinematics (`412D`), Hybrid CLS+Logits+Uncertainty (`302D`), and Full SKDR (`522D`) proved that the **lean `302D` Hybrid Router** (`Test BCE = 0.4977`, `D2 ROC-AUC = 0.7429`, `Exact d* = 45.97%`, `Within ±1 Step = 77.42%`) drives the statistically overwhelming gain ($p = 3.48 \times 10^{-16}$) while raw 220D token velocity/attention kinematics did not add statistically significant lift—making the lean Hybrid Survival Router our winning design for Stage 5 Medical AI.

**CIFAR-100 Master End-to-End Results (All `N = 3,000` Unseen Test Images, Zero Oracle Filtering):**

| Method | Top-1 Acc (%) | Δ vs Own D12 | Underest. (Valid) | Avg MFLOPs | Real FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Distilled D12 (Full)** | 86.37% | 0.00% | 0.00% | 2515.75 | 0.00% |
| **Static Distilled D10** | 85.33% | -1.03% | 2.74% | 2106.10 | 16.28% |
| **Static Distilled D08** | 80.80% | -5.57% | 9.84% | 1696.45 | 32.57% |
| **Blind Distilled: Full MLP** | 58.27% | -28.10% | 40.49% | 734.48 | 70.80% |
| **Full SKDR-ViT (Zero-Drop)** | **86.27%** | **-0.10%** | **0.12%** | 2301.00 | **8.54%** |
| **Full SKDR-ViT (Strict)** | **85.77%** | **-0.60%** | **0.93%** | 1913.37 | **23.94%** |
| **Full SKDR-ViT (Balanced)** | **85.47%** | **-0.90%** | **1.62%** | 1786.50 | **28.99%** |
| **Full SKDR-ViT (Fast)** | **84.57%** | **-1.80%** | **3.16%** | 1655.27 | **34.20%** |
| **Full SKDR-ViT (Ultra-Fast)** | **83.37%** | **-3.00%** | **4.79%** | 1576.35 | **37.34%** |

*(The leaner 302D deployed CIFAR-100 router bundle achieves `85.67%` at `25.14%` saved in Strict mode and `85.47%` at `29.94%` saved in Balanced mode.)*

---

### Stage 5 — Real-World Medical Imaging Validation

#### 5A/5B. `PathMNIST-224` (Colon Cancer Histopathology — External 50-Patient Hospital Cohort)
- **Dataset:** `107,180` real $224 \times 224$ H&E biopsy patches across **9 tissue classes** (`89,996` Train / `10,004` Val for router training & tuning / **`7,180` Independent External Hospital Test Cohort `CRC-VAL-HE-7K`**).
- **Router:** Lean `211D` Depth-2 Hybrid Survival Router (`192D [CLS] + 9D Logits + 10D Uncertainty/Norm`, exact cost `0.1774` MFLOPs).
- **Verified External Hospital Results (`N = 7,180`, Zero Oracle Filtering):**

| Method | Top-1 Acc (%) | Δ vs D12 | Tumor-8 Recall | Malignant Sens (7+8) | Malignant FNR ↓ | Avg Blocks | Real FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Distilled D12 (Full)** | 94.82% | 0.00% | 94.73% | 92.81% | 7.19% | 12.00 | 0.00% |
| **Static Distilled D06** | 94.78% | -0.04% | 94.16% | 91.90% | 8.10% | 6.00 | 48.85% |
| **Static Distilled D02** | 89.47% | -5.35% | 95.86% | 87.61% | 12.39% | 2.00 | 81.42% |
| **Blind Depth-2: Hybrid MLP** | 91.25% | -3.57% | 96.51% | 88.51% | 11.49% | 2.13 | 80.33% |
| **SKDR-ViT Clinical Zero-Drop** | **95.65%** | **+0.84%** | 94.81% | 92.87% | 7.13% | 6.86 | **41.82%** |
| **SKDR-ViT Clinical Ultra-Safe** | **95.72%** | **+0.91%** | **95.13%** | **93.11%** | **6.89%** | **4.46** | **61.38%** |
| **SKDR-ViT Clinical Strict** | **95.14%** | **+0.32%** | **95.86%** | 92.38% | 7.62% | **3.25** | **71.27%** |
| **SKDR-ViT Clinical Balanced** | 94.76% | -0.06% | **96.43%** | 92.14% | 7.86% | 2.87 | **74.31%** |

- **Clinical Breakthroughs:**
  - **Beats Full 12-Block ViT in both Accuracy & Safety:** `Ultra-Safe` hits **`95.72%` (`+0.91%` over D12)** while cutting **`61.38%` FLOPs** and lowering Malignant FNR (`7.19% → 6.89%`) by preventing cross-hospital "overthinking" on shifted H&E stains (e.g., Smooth Muscle jumped from `76.18%` at D12 to `89.86%` at `3.58` blocks).
  - **Interpretable Clinical Routing:** Empty slide `Background` exits at **`2.00` blocks (`100%` acc, `81.4%` saved)**, while complex `Cancer-Associated Stroma` automatically routes **`2.9×` deeper (`5.81` blocks)**.

#### 5C. `DermaMNIST-224` (HAM10000 Skin Cancer Dermoscopy — Hard Imbalanced Stress Test)
- **Dataset:** `10,015` dermoscopy images across **7 skin lesion classes** (`7,007` Train / `1,003` Val with 5-fold OOF calibration / **`2,005` Official Untouched Test**).
- **Why It Matters:** Unlike PathMNIST, shallow static models fail badly on Melanoma (`Static D02 = 45.74%`, `Static D04 = 61.43%`, `Static D08 = 69.51%` vs `Full D12 = 77.13%`).
- **Verified Official Test Results (`N = 2,005`, Exact `0.1753` MFLOPs Overhead Charged):**

| Method | Top-1 Acc (%) | Balanced Acc (%) | Melanoma Recall | Malignant Sens (0,1,4) | Avg Blocks | Real FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Distilled D12 (Full)** | 87.98% | 83.82% | 77.13% | 84.18% | 12.00 | 0.00% |
| **Static Distilled D08** | 87.33% | 82.59% | 69.51% | 80.87% | 8.00 | 32.57% |
| **Static Distilled D04** | 82.04% | 70.24% | 61.43% | 78.57% | 4.00 | 65.13% |
| **Static Distilled D02** | 73.77% | 49.02% | 45.74% | 61.99% | 2.00 | 81.42% |
| **Blind Depth-2: Hybrid MLP (209D)** | 78.40% | 62.76% | 53.81% | 70.41% | 2.63 | 76.25% |
| **SKDR-ViT Zero-Drop (CSV Val-Tuned)** | **86.28%** | **79.65%** | **70.85%** | **81.12%** | **4.79** | **58.70%** |
| **SKDR-ViT Strict (CSV Val-Tuned)** | 86.08% | 79.57% | 70.85% | 81.38% | 4.67 | **59.65%** |
| **SKDR-ViT Balanced (CSV Val-Tuned)** | 85.79% | 78.55% | 70.40% | 80.87% | 4.55 | **60.65%** |
| *SKDR-ViT High-Safety Sweep (`τ=0.75, γ=0.85`)\** | *87.43%* | *81.84%* | *76.23%* | *83.93%* | *5.88* | *49.83%* |
| *SKDR-ViT Oncology Safe Sweep (`τ=0.85, γ=0.93`)\** | *87.83%* | *83.12%* | *77.13%* | *83.93%* | *7.02* | *40.50%* |

*\*CSV-backed Val-Tuned rows are stored in `DermaMNIST-224/dermamnist_skdr_benchmark_results.csv` and displayed in the live web app; high-threshold oncology sweeps from the Colab threshold analysis demonstrate matching Full D12's `77.13%` Melanoma Recall at `40.50%` FLOPs saved.*

- **Per-Lesion Interpretability:** Benign moles (`Melanocytic Nevi`) exit early at **`3.54` blocks (`68.87%` FLOPs saved)**, while malignant cancers automatically route **~2× deeper** (`Melanoma`: `6.56` blocks, `Actinic Keratoses`: `6.97` blocks, `Basal Cell Carcinoma`: `7.05` blocks).

---

### Stage 6 — Live CUDA GPU Comparison Web Application (`webapp/`)
Full-stack interactive demo comparing **Standard ViT (12 blocks)**, **Dynamic ViT (sequential early-exit)**, and **SKDR-ViT (Our Model)** live on GPU across **PathMNIST-224**, **DermaMNIST-224**, and **CIFAR-100**:
- **Backend (`webapp/backend/`):** FastAPI + Uvicorn + CUDA PyTorch + `timm`, enforcing CUDA GPU execution with exact `torch.cuda.Event` latency timers.
- **Frontend (`webapp/frontend/`):** React + Vite + Tailwind CSS v4 + Recharts.
- **Interactive Verification & Anti-Abuse TTA Escalation:** Users can click **"Yes ✓"** to reveal deferred FLOP savings and the Depth-2 survival curve, or **"No — Reprocess"** to trigger progressively stronger GPU Test-Time Augmentation (`2 → 4 → 6 → 8` views) and stricter exit thresholds, capped server-side at `5/5` attempts (`HTTP 429`).

---

### Stage 7 — Final Academic Deliverables, Architecture Diagrams & Automated Validation
- **Final Technical Report:** `Technical_Report_Adaptive_Dynamic_ViT.docx` & `Technical_Report_Adaptive_Dynamic_ViT.pdf` (programmatically generated via `scripts/build_final_technical_report.py` and `scripts/doc_engine.py`).
- **Final Software Requirements Specification (IEEE SRS):** `SRS_Adaptive_Dynamic_ViT.docx` & `SRS_Adaptive_Dynamic_ViT.pdf` (generated via `scripts/build_final_srs.py`, specifying `FR-01`–`FR-30`, `NFR-01`–`NFR-16`, `UC-01`–`UC-06`, and `PFR-01`).
- **Publication-Grade Architecture & UML Diagrams (`results/report_diagrams/`, via `scripts/generate_final_diagrams.py`):**
  1. `fig1_research_progression_arch.png` — End-to-end research progression across Stages 1–5
  2. `fig2_skdr_architecture.png` — 3-Pillar `SKDR-ViT` internal architecture
  3. `fig3_srs_context_dfd.png` — System Context & Data Flow Diagram (DFD)
  4. `fig4_srs_use_case.png` — Use Case Diagram (`UC-01`–`UC-06`)
  5. `fig5_srs_class_diagram.png` — UML Class Diagram of core `src/` & `SKDR` modules
  6. `fig6_srs_sequence_state.png` — Inference Sequence & State Transition Diagram
- **Automated Integrity Validator (`scripts/validate_deliverables.py`):** Verifies OpenXML `.docx` ZIP/XML integrity, embedded media links, PDF existence/page counts, strict scope hygiene, and 100% presence of all verified CSV metrics.
- **Viva Preparation Guide (`VIVA_PREP_GUIDE.md`):** Complete team study guide with 60-second pitch, math cheat sheet, Colab notebook priorities, and examiner Q&A bank.

---

## 4. Google Colab Notebooks Guide (Importance & Execution Order)

All 7 Google Colab notebooks live in the repository root. The **4 Core Final-Evaluation Notebooks** are marked with ★:

| Priority | Notebook | Stage | Purpose & Key Output |
| :---: | :--- | :---: | :--- |
| ★ **Core 1** | `Google_Colab_SKDR_ViT_PathMNIST224.ipynb` | **5A/5B** | **Flagship Medical AI Run:** Trains Self-Distilled `SKDRMedicalViT` on 89,996 PathMNIST-224 patches, profiles 17,184 unseen patches, trains the 211D Survival Router, evaluates on external 50-patient hospital cohort `CRC-VAL-HE-7K`, and exports weights + router bundle. |
| ★ **Core 2** | `Google_Colab_SKDR_ViT_DermaMNIST224.ipynb` | **5C** | **Hard Medical Stress Test:** Trains & evaluates `SKDR-ViT` on HAM10000 skin cancer (`DermaMNIST-224`), proves ~2× deeper routing for malignant lesions vs benign moles, and exports weights + router bundle. |
| ★ **Core 3** | `Google_Colab_SKDR_ViT_CIFAR100.ipynb` | **4C** | **Architecture Invention & Ablation:** Proves all 3 pillars of `SKDR-ViT` on CIFAR-100 (`120k` profiles), runs the 4-way kinematic feature ablation (`192D` vs `412D` vs `302D` vs `522D`), and exports distilled weights. |
| ★ **Core 4** | `Google_Colab_CIFAR100_Estimators_Benchmark.ipynb` | **4** | **9-Estimator Benchmark:** Compares 5 Single vs 4 Combined early estimators on CIFAR-100 + cross-dataset comparison vs CIFAR-10 + McNemar significance tests. |
| Supporting | `Google_Colab_Dynamic_ViT_CIFAR100.ipynb` | **3** | Non-distilled `MultiExitViT` baseline training & 120,000-row profiling on CIFAR-100 (`20,000` unseen images). |
| Supporting | `Google_Colab_Difficulty_Estimators_50k.ipynb` | **1** | Mid-Sem 50,000-row CIFAR-10 benchmark proving Learned MLP (`47.55%`) beats 1D scalars (`p = 5.4e-10`). |
| Supporting | `Google_Colab_Dynamic_ViT_CIFAR10.ipynb` | **1** | Mid-Sem custom 10-block CIFAR-10 `ReferenceViT` training & 50,000-row profile generation. |

---

## 5. Repository Structure

```text
dynamic_vit_project/
├── README.md                                        # Master project documentation (this file)
├── PROJECT_PROGRESS_LOG.md                          # Chronological research & engineering log (Stages 1–6)
├── VIVA_PREP_GUIDE.md                               # Team viva preparation guide & Q&A bank
├── Technical_Report_Adaptive_Dynamic_ViT.{docx,pdf} # Final Major Project Technical Report
├── SRS_Adaptive_Dynamic_ViT.{docx,pdf}              # Final IEEE Software Requirements Specification
├── Major_Project_Report_Adaptive_Dynamic_ViT.pdf    # Mid-Sem Major Project Report (archive)
├── SRS_Adaptive_Dynamic_ViT_Routing.pdf             # Mid-Sem SRS (archive)
├── requirements.txt                                 # Core Python dependencies
├── configs/default_config.yaml                      # Experiment hyperparameters
│
├── Google_Colab_*.ipynb                             # 7 Google Colab notebooks (see Section 4)
│
├── src/                                             # Core modular Python package
│   ├── model.py, train.py, dataset.py, metrics.py   # Reference ViT, training, data, metrics
│   ├── profile_generator.py, utils.py               # Depth profiling & analytical FLOP counter
│   ├── targets/reference_depth.py                   # Stabilized required-depth (d*) computation
│   └── estimators/                                  # All estimators & SKDR-ViT modules
│       ├── base.py, confidence.py, entropy.py       # Single scalar heuristics
│       ├── margin.py, feature_based.py, learned.py  # Margin, LogReg, DepthMLP
│       ├── combined.py                              # Multi-Scalar, Hybrid MLP, Stacked, Safety-Conservative
│       └── skdr.py                                  # SurvivalDepthEstimator, Calibrator, SpeculativeDepthRouter
│
├── scripts/                                         # Training, profiling, evaluation & document builders
│   ├── train_reference.py, generate_profiles.py, generate_targets.py
│   ├── compare_estimators.py, compare_cifar100_estimators.py
│   ├── evaluate_skdr_local_cifar100.py, evaluate_skdr_full_cifar100.py
│   ├── generate_final_diagrams.py, doc_engine.py    # Diagram generator & OpenXML/PDF engine
│   ├── build_final_technical_report.py, build_final_srs.py
│   └── validate_deliverables.py                     # Automated DOCX/PDF & metric integrity validator
│
├── cifar 100/                                       # Stage 3 non-distilled CIFAR-100 artifacts (120k profiles)
├── cifar 100_sdkr/                                  # Stage 4C self-distilled CIFAR-100 weights, bundle & CSVs
├── pathmnist224/                                    # Stage 5B PathMNIST-224 weights, bundle, CSVs & dashboard
├── DermaMNIST-224/                                  # Stage 5C DermaMNIST-224 weights, bundle, CSVs & dashboard
├── results/                                         # Evaluation reports, CSVs, plots & report_diagrams/
├── audit/                                           # Stage 1 forensic audit report, provenance CSVs & diagrams
├── tests/                                           # Automated 27-check validation suite
└── webapp/                                          # Stage 6 Live CUDA GPU Comparison Web App
    ├── backend/                                     # FastAPI + CUDA PyTorch + router bundle builder + pytest
    ├── frontend/                                    # React + Vite + Tailwind v4 + Recharts
    └── start_app.ps1                                # One-click launcher
```

---

## 6. Quick Start & Reproduction Commands

### A. Run the Live CUDA GPU Comparison Web App (Recommended Demo)
```powershell
# 1. Backend setup (first time)
cd webapp/backend
python -m venv .venv
.\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python build_cifar100_router_bundle.py

# 2. Frontend setup (first time)
cd ..\frontend
npm install
npm run build

# 3. Launch both backend + frontend from repo root
cd ..\..
.\webapp\start_app.ps1
```
Open **`http://127.0.0.1:8000/`** (or `http://127.0.0.1:5173/` in dev mode). *(Set `$env:SKDR_ALLOW_CPU="1"` only if debugging without a CUDA GPU.)*

### B. Reproduce Local Python Benchmarks & Audits
```bash
# Stage 1 (CIFAR-10)
python scripts/generate_targets.py --profiles-path data/profiles/computational_profiles.csv --output-dir results/targets
python scripts/compare_estimators.py --estimators all

# Stage 4 (CIFAR-100 9-Estimator Benchmark)
python scripts/compare_cifar100_estimators.py

# Stage 4B & 4C (SKDR-Local & Full SKDR-ViT Audit on CIFAR-100)
python scripts/evaluate_skdr_local_cifar100.py
python scripts/evaluate_skdr_full_cifar100.py

# Run automated validation suite
python tests/run_full_validation.py
```

### C. Rebuild & Validate Final Academic Deliverables
```bash
# Regenerate all 6 architecture & UML diagrams
python scripts/generate_final_diagrams.py

# Build Final Technical Report & IEEE SRS (.docx and .pdf)
python scripts/build_final_technical_report.py
python scripts/build_final_srs.py

# Verify OpenXML integrity, embedded images, and all verified metrics
python scripts/validate_deliverables.py
```
