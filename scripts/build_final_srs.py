"""
Build Deliverable 2: Software Requirements Specification (SRS) in BOTH .docx and .pdf formats.
Follows IEEE Std 29148 / IEEE Std 830 conventions with UPES cover page formatting.

Strictly bounded to the 7 Google Colab notebooks (NB-1..NB-7) and companion research codebase
(src/, scripts/, configs/, audit/). Zero mention of any out-of-scope application features.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doc_engine import DocSpec, build_dual_documents

ROOT = "dynamic_vit_project"
DIAG = os.path.join(ROOT, "results", "report_diagrams")
LOGO = os.path.join(ROOT, "Minor_Major Project_template_UPES", "UPES_logo.png")

STUDENTS = [
    ["Saransh Sinha", "500126090"],
    ["Krishna Kumar Maurya", "500119008"],
    ["Charanjeet Singh", "500125049"],
    ["Saurabh Chauhan", "500125711"],
]


def build_srs_spec() -> DocSpec:
    cover = {
        "kicker": "SOFTWARE REQUIREMENTS SPECIFICATION (IEEE Std 29148 / IEEE 830)",
        "title": "Difficulty-Aware Dynamic Computation and Speculative Survival Depth Routing in Vision Transformers (SKDR-ViT)",
        "subtitle_bold": "Formal Research System Requirements Specification",
        "subtitle_lines": [
            "Version 3.0 — Final Comprehensive Release (Colab Notebooks & Research Codebase)",
            "submitted in partial fulfillment of the requirements for the award of the degree of",
        ],
        "degree_lines": [
            "BACHELOR OF TECHNOLOGY",
            "in",
            "COMPUTER SCIENCE & ENGINEERING (AI & ML)",
        ],
        "student_headers": ["Name", "Roll No. (SAP ID)"],
        "students": STUDENTS,
        "guide": "Dr. Vidyanand Mishra",
        "guide_dept": "Department of Computer Science, School of Computer Science, UPES",
        "logo_path": LOGO,
        "school": "School of Computer Science, UPES",
        "address": "Bidholi, Via Prem Nagar, Dehradun – 248007, Uttarakhand",
        "date": "December – 2026",
    }

    front_pages = [
        {
            "type": "revision_history",
            "headers": ["Version", "Date", "Author(s)", "Summary of Changes"],
            "col_fracs": [0.11, 0.16, 0.25, 0.48],
            "rows": [
                ["1.0", "August 2026", "S. Sinha, K. K. Maurya, C. Singh, S. Chauhan", "Initial specification covering Stage 1 CIFAR-10 `ReferenceViT` profiling (`NB-1`), Monotonic Stabilization target rule (`d*`), and 5 single Depth-2 difficulty estimators (`NB-2`, `audit/`)."],
                ["2.0", "October 2026", "S. Sinha, K. K. Maurya, C. Singh, S. Chauhan", "Expanded to Stage 2 fine-grained CIFAR-100 (`224 x 224`, `MultiExitViT`, `NB-3`), 4 combined Depth-2 estimators (`NB-4`), and Stage 3 3-pillar `SKDR-ViT` (`NB-5`)."],
                ["3.0", "December 2026", "S. Sinha, K. K. Maurya, C. Singh, S. Chauhan", "Final consolidated IEEE 29148 specification incorporating Stage 4 clinical medical imaging validation (`PathMNIST-224` `NB-6` and `DermaMNIST-224` `NB-7`), pickle-free router bundles, full 30-FR / 16-NFR traceability matrix, UML architecture models, and explicitly separated proposed future requirements."],
            ],
        },
        {"type": "toc"},
        {"type": "lof"},
        {"type": "lot"},
    ]

    body = [
        # =====================================================================
        # SECTION 1: INTRODUCTION
        # =====================================================================
        {"type": "h1", "title": "1. Introduction", "toc_title": "1. Introduction", "page_break": False},

        {"type": "h2", "title": "1.1 Purpose"},
        {"type": "p", "text": "This Software Requirements Specification (SRS) defines the complete functional, non-functional, interface, data, safety, and operational requirements for the **Difficulty-Aware Dynamic Vision Transformer and Speculative Survival Depth Routing (`SKDR-ViT`) Research System**. The specification reverse-engineers and formalizes the verified software system implemented across **seven Google Colaboratory research notebooks (`NB-1` through `NB-7`)** and their companion Python research library (`src/`), benchmark and audit scripts (`scripts/`, `audit/`), and YAML configuration (`configs/default_config.yaml`)."},
        {"type": "p", "text": "This document serves as the authoritative technical contract companion to the *Major Project Technical Report* (`Technical_Report_Adaptive_Dynamic_ViT`), establishing verifiable acceptance criteria, exact data schemas, zero-leakage protocols, analytical FLOP accounting formulas, and requirement-to-code traceability."},

        {"type": "h2", "title": "1.2 Document Conventions"},
        {"type": "p", "text": "This SRS follows IEEE Std 29148-2018 and IEEE Std 830-1998 conventions with strict provenance separation between implemented research functionality and explicitly proposed future extensions:"},
        {"type": "bullets", "items": [
            "**Normative Verbs:** **SHALL** denotes a mandatory requirement that is **implemented and verified** in the existing Google Colab notebooks and/or companion `src/` and `scripts/` research codebase. **PROPOSED** (prefixed `PFR-XX` in Appendix B) denotes a future research capability that is **not** yet implemented and is strictly separated from implemented requirements.",
            "**Requirement Identifiers:** Every requirement carries a unique traceable identifier: `FR-01` through `FR-30` (Functional Requirements), `NFR-01` through `NFR-16` (Non-Functional Requirements), `UC-01` through `UC-06` (Use Cases), and `PFR-01` through `PFR-04` (Proposed Future Requirements).",
            "**Notebook Identifiers:** The seven Colab notebooks are referenced consistently as `NB-1` (`Google_Colab_Dynamic_ViT_CIFAR10.ipynb`), `NB-2` (`Google_Colab_Difficulty_Estimators_50k.ipynb`), `NB-3` (`Google_Colab_Dynamic_ViT_CIFAR100.ipynb`), `NB-4` (`Google_Colab_CIFAR100_Estimators_Benchmark.ipynb`), `NB-5` (`Google_Colab_SKDR_ViT_CIFAR100.ipynb`), `NB-6` (`Google_Colab_SKDR_ViT_PathMNIST224.ipynb` plus its executed output-preserved copy in `pathmnist224/`), and `NB-7` (`Google_Colab_SKDR_ViT_DermaMNIST224.ipynb`).",
            "**Mathematical & FLOP Conventions:** `D` denotes candidate Transformer exit depths; `d*` denotes ground-truth stabilized required depth; `d_hat` denotes predicted discrete depth; `S_hat(d | x_2)` denotes predicted survival probability; `R_hat(d)` denotes calibrated exit reliability; and `1 MAC = 2 FLOPs` governs all analytical MFLOP computations.",
        ]},

        {"type": "h2", "title": "1.3 Intended Audience and Reading Suggestions"},
        {"type": "bullets", "items": [
            "**Project Mentor & Academic Evaluators (UPES School of Computer Science):** Review Sections 1, 2, 4, 8, and 9 to verify requirement completeness, methodological rigor, statistical auditability, and traceability to executed research artifacts.",
            "**Machine Learning Researchers & Collaborators:** Focus on Sections 3, 5, 6, and 7 to reproduce multi-exit training, self-distillation, kinematic/hybrid feature extraction, survival routing, and clinical safety evaluations.",
            "**Clinical AI Safety Auditors:** Focus on `FR-14`–`FR-16`, `FR-23`–`FR-30`, `NFR-05`–`NFR-08`, and `NFR-16` to inspect patient-cohort isolation, malignant false-negative rate tracking, and overthinking mitigation.",
        ]},

        {"type": "h2", "title": "1.4 Project Scope"},
        {"type": "p", "text": "**In-Scope System:** The research software system encompasses: (1) multi-exit Vision Transformer backbone construction and numerical equivalence verification (`ReferenceViT`, `MultiExitViT`, `SKDRMultiExitViT`, `SKDRMedicalViT`, `SKDRDermaViT`); (2) standard, two-phase, stop-gradient self-distilled, and inverse-power class-weighted GPU training pipelines; (3) single-pass multi-depth profiling across four datasets (`CIFAR-10`, `CIFAR-100`, `PathMNIST-224`, `DermaMNIST-224`, totaling **291,152 observations**); (4) Monotonic Stabilization target extraction (`d*`) and zero-leakage split management; (5) five single and four combined open-loop Depth-2 difficulty estimators; (6) the three-pillar `SKDR-ViT` survival estimation, reliability calibration, and zero-waste speculative routing engine with pickle-free `.pt` router bundles; and (7) statistical hypothesis testing (`McNemar`, `Wilson 95% CI`, `Paired t-test`), forensic auditing, and automated chart generation."},
        {"type": "p", "text": "**Out-of-Scope Exclusions:** Real-time interactive consumer applications, network API servers, clinical PACS/EHR hospital deployment, regulatory medical device certification (FDA/CE), and custom Triton/CUDA dynamic batch-compaction kernels are outside the implemented scope of the Colab research system (algorithmic/kernel extensions are documented strictly as `PROPOSED` in Appendix B)."},

        {"type": "h2", "title": "1.5 References"},
        {"type": "references", "items": [
            "IEEE Std 29148-2018, *ISO/IEC/IEEE International Standard — Systems and Software Engineering — Life Cycle Processes — Requirements Engineering*, IEEE, 2018.",
            "IEEE Std 830-1998, *IEEE Recommended Practice for Software Requirements Specifications*, IEEE, 1998.",
            "S. Sinha, K. K. Maurya, C. Singh, and S. Chauhan, *Technical Report: Difficulty-Aware Dynamic Computation and Speculative Survival Depth Routing in Vision Transformers*, School of Computer Science, UPES, Dec. 2026 (`Technical_Report_Adaptive_Dynamic_ViT`).",
            "A. Dosovitskiy et al., \"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,\" *ICLR*, 2021.",
            "Y. Kaya, S. Hong, and T. Dumitras, \"Shallow-Deep Networks: Understanding and Mitigating Network Overthinking,\" *ICML*, PMLR vol. 97, pp. 3301–3310, 2019.",
            "L. Zhang et al., \"Be Your Own Teacher: Improve the Performance of Convolutional Neural Networks via Self Distillation,\" *ICCV*, pp. 3713–3722, 2019.",
            "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On Calibration of Modern Neural Networks,\" *ICML*, PMLR vol. 70, pp. 1321–1330, 2017.",
            "J. N. Kather et al., \"Predicting survival from colorectal cancer histology slides using deep learning,\" *PLOS Medicine*, vol. 16, no. 1, e1002730, 2019.",
            "P. Tschandl, C. Rosendahl, and H. Kittler, \"The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions,\" *Scientific Data*, vol. 5, 180161, 2018.",
            "J. Yang et al., \"MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification,\" *Scientific Data*, vol. 10, no. 1, 41, 2023.",
            "A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" *NeurIPS*, vol. 32, 2019; R. Wightman, *PyTorch Image Models (timm)*, 2019.",
            "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" *JMLR*, vol. 12, pp. 2825–2830, 2011; Q. McNemar, *Psychometrika*, 1947; E. B. Wilson, *JASA*, 1927.",
        ]},

        # =====================================================================
        # SECTION 2: OVERALL DESCRIPTION
        # =====================================================================
        {"type": "h1", "title": "2. Overall Description", "toc_title": "2. Overall Description", "page_break": True},

        {"type": "h2", "title": "2.1 Product Perspective"},
        {"type": "p", "text": "The Adaptive Dynamic ViT (`SKDR-ViT`) Research System is a self-contained, multi-stage scientific computing software pipeline executed primarily in Google Colaboratory GPU notebooks (`NB-1`–`NB-7`) and verified locally via a modular Python library (`src/`) and reproducible audit scripts (`scripts/`, `audit/`). It replaces uniform-depth Vision Transformer evaluation with a strictly bounded Depth-2 difficulty estimation and closed-loop speculative routing architecture. Figure 2.1 illustrates the Level-0/Level-1 Context and Data Flow Diagram (DFD) across external dataset providers, Google Drive artifact storage, training/profiling processes, router calibration, and statistical verification."},
        {
            "type": "figure",
            "number": "Figure 2.1",
            "caption": "System Context and Level-1 Data Flow Diagram (DFD) for the Colab-based Dynamic ViT and SKDR-ViT research pipeline.",
            "path": os.path.join(DIAG, "fig3_srs_context_dfd.png"),
            "width_frac": 0.98,
            "max_height_in": 3.55,
        },

        {"type": "h2", "title": "2.2 Product Functions Summary"},
        {"type": "p", "text": "The implemented system provides seven cohesive functional capability groups:"},
        {"type": "bullets", "items": [
            "**F1 — Multi-Exit ViT Construction & FLOP Verification:** Builds deterministic 10-block (`32 x 32`) and 12-block (`224 x 224`) multi-exit ViT backbones, verifies Depth-12 numerical equivalence (`atol=1e-5`), and computes exact analytical MFLOPs (`1 MAC = 2 FLOPs`).",
            "**F2 — Multi-Stage Backbone Training & Self-Distillation:** Executes scratch training (`NB-1`), 2-phase backbone+exit training (`NB-3`), stop-gradient self-distillation (`NB-5/6/7`), and inverse-power class-weighted clinical training (`NB-7`).",
            "**F3 — Single-Pass Multi-Depth Profiling & Early Feature Capture:** Profiles unseen image splits across all candidate depths in a single GPU pass, exporting columnar `.parquet` logs and Depth-2 `[CLS]`, logit, uncertainty, and Block `0->1->2` kinematic `.pt` tensors.",
            "**F4 — Target Stabilization & Zero-Leakage Partitioning:** Computes ground-truth stabilized depth `d*` with `NaN` isolation for full-model failures and enforces `SEED=42` stratified, patient-cohort, and 5-fold OOF validation splits.",
            "**F5 — Open-Loop Single & Combined Estimator Benchmarking:** Fits and compares five single estimators (`Confidence`, `Entropy`, `Margin`, `Feature-Based LogReg`, `Learned MLP`) and four combined estimators (`Multi-Scalar Fusion`, `Hybrid 302D MLP`, `Stacked Meta-Ensemble`, `Safety-Conservative`).",
            "**F6 — SKDR-ViT Survival Routing, Calibration & Bundle Export:** Trains unfiltered multi-label `SurvivalDepthEstimator`, fits per-depth logistic `DepthReliabilityCalibrator`, executes zero-waste speculative course correction (`SpeculativeDepthRouter`), tunes operating budgets on validation, and serializes pickle-free `skdr_router_bundle_*.pt` checkpoints (Figure 2.2).",
            "**F7 — Forensic Statistical Auditing & Clinical Safety Reporting:** Runs four-way feature ablations (`A1–A4`), paired McNemar/t-tests, 95% Wilson CIs, clinical oncology sensitivity/FNR breakdowns, and publication-grade PNG/CSV exports.",
        ]},
        {
            "type": "figure",
            "number": "Figure 2.2",
            "caption": "SKDR-ViT runtime inference pipeline detailing Depth-2 survival estimation, speculative jump, calibrated verification, and zero-waste fallback.",
            "path": os.path.join(DIAG, "fig2_skdr_architecture.png"),
            "width_frac": 0.96,
            "max_height_in": 3.55,
        },

        {"type": "h2", "title": "2.3 User Classes and Characteristics"},
        {
            "type": "table",
            "number": "Table 2.1",
            "caption": "User Classes, Technical Profiles, and Primary System Interactions.",
            "headers": ["User Class", "Technical Expertise", "Primary System Interactions", "Key Requirements"],
            "col_fracs": [0.20, 0.22, 0.34, 0.24],
            "aligns": ["L", "L", "L", "L"],
            "font_size": 7.6,
            "rows": [
                ["**ML / DL Researcher (Primary Operator)**", "Proficient in PyTorch, ViTs, Google Colab, and Python data science.", "Executes `NB-1`–`NB-7` on Colab GPUs; runs local ablation and comparison scripts (`scripts/`).", "`FR-01`–`FR-26`, `NFR-09`, `NFR-11`, `NFR-15`"],
                ["**Clinical AI Safety Auditor**", "Familiar with oncology sensitivity, FNR, patient-cohort splits, and calibration.", "Inspects `NB-6` / `NB-7` benchmarks, malignant FNR tables, per-tissue/per-lesion compute logs, and OOF bounds.", "`FR-16`, `FR-25`, `FR-29`, `NFR-05`–`NFR-08`, `NFR-16`"],
                ["**Academic Reviewer / Reproducibility Verifier**", "Evaluates statistical validity, zero-leakage proofs, and artifact provenance.", "Runs `audit/run_audit_computations.py`, inspects `.parquet`/`.csv`/`.pt` files and McNemar p-values.", "`FR-14`, `FR-27`–`FR-30`, `NFR-03`, `NFR-10`, `NFR-13`"],
            ],
        },

        {"type": "h2", "title": "2.4 Operating Environment"},
        {"type": "bullets", "items": [
            "**Cloud GPU Runtime (Primary Training & Profiling):** Google Colaboratory Linux container with NVIDIA CUDA GPU (verified on **NVIDIA Tesla T4 15 GB VRAM** in `pathmnist224/Google_Colab_SKDR_ViT_PathMNIST224.ipynb`; compatible with V100/L4/A100), Python 3.10–3.13, `PyTorch 2.x` (`2.14.1+cu130` verified in executed Colab log), `timm` (`1.0.31`), `medmnist` (`3.0.2`), `datasets` (Arrow memory-mapping), and Google Drive persistent filesystem mounted at `/content/drive/MyDrive/dynamic_vit_project/`.",
            "**Local CPU/GPU Verification Environment:** Windows or Linux workstation running Python 3.13.4 with `PyTorch`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `pyyaml`, and `tqdm` for executing `src/`, `scripts/`, and `audit/` offline from cached `.parquet` and `.pt` artifacts.",
        ]},

        {"type": "h2", "title": "2.5 Design and Implementation Constraints"},
        {"type": "bullets", "items": [
            "**C-1 (Strict Early Information Boundary):** Every upfront difficulty estimator and survival router MUST read exclusively tensors, logits, and scalars available at or before Transformer Depth `d_early = 2` (`<= 20.15%` of full FLOPs). Future-block leakage is forbidden.",
            "**C-2 (Deterministic Analytical FLOP Accounting):** All efficiency claims MUST be computed deterministically under `1 MAC = 2 FLOPs`, charging patch embedding, executed blocks, final head, Depth-2 router MLP + mandatory Depth-2 exit head, attention extraction (if used), and every rejected speculative verification check.",
            "**C-3 (Python 3.13 Colab Multiprocessing Constraint):** `DataLoader` workers MUST default to `num_workers = 0` on Arrow/MedMNIST datasets (`NB-6`, `NB-7`) to prevent Python 3.13 `_MultiProcessingDataLoaderIter.__del__` `AssertionError: can only test a child process` crashes during epoch teardown.",
            "**C-4 (Discrete Even-Block Exit Grid):** Candidate exit depths are structurally constrained to even Transformer blocks (`[2, 4, 6, 8, 10]` for 10-block CIFAR-10; `[2, 4, 6, 8, 10, 12]` for 12-block `224 x 224` ViTs).",
            "**C-5 (FP32 Probability Precision):** Softmax probabilities, top-1 confidence, prediction margin, Shannon entropy, and KL divergence MUST be evaluated in `float32` even when forward passes run under `FP16` AMP.",
            "**C-6 (Zero-Oracle Unfiltered Evaluation in SKDR):** Stages 3–4 (`NB-5`, `NB-6`, `NB-7`, `scripts/evaluate_skdr_*.py`) MUST evaluate end-to-end Top-1 accuracy and clinical sensitivity on **100% of unseen test images** without excluding full-model failures.",
        ]},

        {"type": "h2", "title": "2.6 Assumptions and Dependencies"},
        {"type": "bullets", "items": [
            "**A-1:** Pretrained ImageNet weights for `vit_tiny_patch16_224` remain accessible via `timm` / HuggingFace Hub during initial Stage 2–4 backbone instantiation.",
            "**A-2:** Public dataset mirrors (`torchvision.datasets`, HuggingFace `danjacobellis/pathmnist_224`, Zenodo/MedMNIST v2) remain reachable with HTTPS access during initial download, after which cached files support offline execution.",
            "**A-3:** Google Drive provides at least `2.5 GB` of persistent storage for checkpoints, `.parquet` profiles, `.pt` feature caches, and CSV/PNG results across all seven notebooks.",
            "**A-4:** Analytical FLOP reductions represent hardware-agnostic compute savings directly realized in single-sample (`batch_size = 1`) inference; batched GPU latency speedups depend on external ragged-batching kernels outside current scope.",
        ]},

        # =====================================================================
        # SECTION 3: FUNCTIONAL REQUIREMENTS
        # =====================================================================
        {"type": "h1", "title": "3. Functional Requirements", "toc_title": "3. Functional Requirements", "page_break": True},
        {"type": "p", "text": "Every functional requirement below (`FR-01` through `FR-30`) is **implemented and verified** in the inspected Google Colab notebooks (`NB-1`–`NB-7`) and/or companion research modules (`src/`, `scripts/`, `audit/`). Requirements are grouped into seven architectural subsystems and specify exact inputs, processing logic, outputs, error/edge-case handling, and source traceability."},

        {"type": "h2", "title": "3.1 Backbone & Multi-Exit Architecture Subsystem (FR-01 to FR-05)"},
        {
            "type": "table",
            "number": "Table 3.1",
            "caption": "Functional Requirements for Backbone Construction, Verification, and FLOP Accounting (FR-01 to FR-05).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-01**", "The system **SHALL** construct a custom 10-block `ReferenceViT` for `32 x 32` RGB images (`4 x 4` patch conv -> `65` tokens, `D=192`, `3` heads, `MLP=768`) probing depths `[2, 4, 6, 8, 10]` via a shared final `LayerNorm(192) -> Linear(192, 10)` head.", "**In:** Image tensor `(B, 3, 32, 32)`. **Out:** Logits `(B, 10)` and intermediate `[CLS]` states `(B, 192)` at requested depths.", "Validates requested depth in `[1..10]`; raises `ValueError` for invalid depth. *Impl:* `NB-1`, `src/model.py`."],
                ["**FR-02**", "The system **SHALL** construct 12-block ImageNet-pretrained `vit_tiny_patch16_224` wrappers (`MultiExitViT`, `SKDRMultiExitViT`, `SKDRMedicalViT`, `SKDRDermaViT`; `197` tokens) attaching dedicated `LayerNorm(192) -> Linear(192, C)` heads at `[2, 4, 6, 8, 10]` via `nn.ModuleDict` and retaining native Depth-12 `backbone.norm` + `backbone.forward_head`.", "**In:** Image tensor `(B, 3, 224, 224)`, `num_classes` `C in {100, 9, 7}`. **Out:** Dict `{d: logits_(B,C)}` for `d in [2..12]`.", "Sets `drop_path_rate=0.05` (or `0.1` in `NB-7`); verifies `backbone.blocks` length `== 12`. *Impl:* `NB-3`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-03**", "The system **SHALL** execute a pre-training numerical equivalence assertion verifying that the multi-exit wrapper's Depth-12 output matches a native `timm` backbone forward pass within `atol=1e-5` on deterministic dummy inputs.", "**In:** Random tensor `(2, 3, 224, 224)` in `eval()` mode. **Out:** Boolean pass log (`max_abs_diff < 1e-5`).", "Aborts notebook execution immediately via `assert torch.allclose(..., atol=1e-5)` if wrapper indexing diverges. *Impl:* `NB-3`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-04**", "The system **SHALL** execute a single sequential forward pass (`forward_depths` / `forward_all_exits` / `forward_all_exits_and_kinematics`) across Blocks `1..L` to capture all intermediate exit logits and Depth-2 features without redundant re-execution.", "**In:** Batch tensor `(B, 3, H, W)`. **Out:** All exit logits `{d: (B, C)}` plus Depth-2 `[CLS]` (and Block `0..2` kinematics in `NB-5`).", "Runs under `torch.no_grad()` during profiling; casts logits to `.float()` before softmax. *Impl:* `NB-1`, `NB-3`, `NB-5`, `NB-6`, `NB-7`, `src/model.py`."],
                ["**FR-05**", "The system **SHALL** deterministically compute analytical MFLOPs (`1 MAC = 2 FLOPs`) for patch embedding, each Transformer block, classification heads (`C in {10, 100, 9, 7}`), Depth-2 neural routers, attention hooks, and rejected verification heads.", "**In:** `(img_size, patch_size, embed_dim, num_heads, mlp_ratio, num_classes, depths, d_in)`. **Out:** Exact `flops_map` (`467.49–2515.75` MF for C=100; `467.46–2515.72` MF for C=7/9; `123.01–610.34` MF for C=10).", "Documents `0.12%` linear-map vs. exact-map delta on CIFAR-10 (`NB-1/2` vs. `src/utils.py`); enforces exact accounting in `NB-3`–`NB-7`. *Impl:* `src/utils.py`, `NB-3`–`NB-7`."],
            ],
        },

        {"type": "h2", "title": "3.2 Training & Anti-Procrastination Self-Distillation Subsystem (FR-06 to FR-09)"},
        {
            "type": "table",
            "number": "Table 3.2",
            "caption": "Functional Requirements for Backbone Training, Self-Distillation, and Class Weighting (FR-06 to FR-09).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-06**", "The system **SHALL** train the CIFAR-10 `ReferenceViT` from scratch for 50 epochs (`AdamW lr=1e-3, wd=0.05`, `CosineAnnealingLR`, batch `128`) on 50,000 augmented training images and persist `reference_vit.pt`.", "**In:** Augmented CIFAR-10 train loader (`50,000` imgs). **Out:** Trained checkpoint achieving `80.27%` D10 test accuracy.", "Applies gradient clipping (`max_norm=1.0`); saves best validation/test state dict. *Impl:* `NB-1`, `scripts/train_reference.py`."],
                ["**FR-07**", "The system **SHALL** support two-phase non-distilled training on CIFAR-100 (`40,000` stratified train): Phase A fine-tunes backbone + D12 (`6` epochs, `lr=3e-4`, `label_smoothing=0.1`); Phase B freezes the backbone and trains dedicated intermediate heads `[2..10]` (`5` epochs, `lr=1e-3`).", "**In:** `40,000` CIFAR-100 train images (`224 x 224`). **Out:** `reference_vit_cifar100.pt` achieving `88.06%` D12 accuracy across 20,000 unseen images.", "Explicitly sets `p.requires_grad = False` on backbone during Phase B to preserve exact D12 weights. *Impl:* `NB-3`."],
                ["**FR-08**", "The system **SHALL** implement **Anti-Procrastination Stop-Gradient Self-Distillation (`L_SKDR`)** jointly training Depth 12 and exits `[2, 4, 6, 8, 10]` using `T=3.0`, `alpha=0.5`, detached teacher probabilities `softmax(z_12.detach() / T)`, and progressive exit weights (`{0.15..0.55}` in `NB-5`; gentler `{0.10..0.35}` in `NB-6/7`).", "**In:** Pretrained `224 x 224` ViT + labeled train split. **Out:** Self-distilled checkpoints (`skdr_distilled_vit_*.pt`) boosting CIFAR-100 D4 accuracy from `39.47%` to `62.96%`.", "Computes KL divergence in `FP32` with `T^2` gradient scaling; applies `clip_grad_norm_(1.0)` and `FP16` AMP wrappers (`autocast_ctx`, `make_grad_scaler`). *Impl:* `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-09**", "The system **SHALL** compute inverse-power class weights `w_c = (N_train / max(N_c, 1))^0.35` (mean-normalized) for imbalanced dermoscopy training (`NB-7`), apply clinical stain/rotation augmentations, save per-epoch checkpoints, and select the best model by **Validation 7-Class Balanced Accuracy**.", "**In:** `7,007` HAM10000 train + `1,003` val images. **Out:** `skdr_distilled_vit_dermamnist224.pt` (`87.98%` Top-1, `83.82%` BAcc, `77.13%` Melanoma Recall).", "Guards against zero-count classes via `max(N_c, 1)`; skips training when valid checkpoint exists unless retrain flag enabled; rescues epoch state on interruption (`NB-6`). *Impl:* `NB-6`, `NB-7`."],
            ],
        },

        {"type": "h2", "title": "3.3 Multi-Depth Profiling & Kinematic Feature Extraction Subsystem (FR-10 to FR-13)"},
        {
            "type": "table",
            "number": "Table 3.3",
            "caption": "Functional Requirements for Profiling, Kinematic Trajectory, and Hybrid Feature Extraction (FR-10 to FR-13).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-10**", "The system **SHALL** profile unseen evaluation datasets across every candidate depth in a single pass, logging `image_id`, `true_label`, `depth`, `predicted_class`, `is_correct`, `top1_confidence`, `prediction_margin`, `entropy`, `flops`, and `split` into columnar `.parquet` files.", "**In:** Trained multi-exit ViT + unseen deterministic loader. **Out:** `50k` (`NB-1`), `120k` (`NB-3/5`), `103,104` (`NB-6`), and `18,048` (`NB-7`) Parquet rows.", "Clamps softmax probabilities `clamp(min=1e-12)` in `FP32` before `log()` to prevent `NaN` entropy; asserts zero `NaN`s on export. *Impl:* `NB-1`, `NB-3`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-11**", "The system **SHALL** extract and serialize Depth-2 `[CLS]` embeddings `(N, 192)`, raw Depth-2 logits `(N, C)`, and aligned `image_ids` strictly inside the Depth-2 boundary (`early_features_depth2.pt`).", "**In:** Profiling pass at `d=2`. **Out:** `.pt` dictionary containing `cls_embeddings`, `depth2_logits`, `image_ids`, `true_labels`.", "Verifies 1-to-1 `image_id` alignment between `.pt` tensors and `.parquet` rows before router training. *Impl:* `NB-1`, `NB-3`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-12**", "The system **SHALL** extract the **522D Block `0->1->2` Kinematic & Attention Focus Descriptor** (`NB-5`), including 192D `cls_2`, 192D `[CLS]` velocity `cls_2 - cls_1`, 100D logits, 10D uncertainty/norm scalars, 10D patch-motion/center-border scalars, and 18D exact 3-head `[CLS]` attention entropy/max/top-5 statistics computed via SDPA-compatible `(q_cls @ k_all^T) * scale`.", "**In:** Token states `z_0, z_1, z_2` and Block 1–2 QKV projections. **Out:** `skdr_kinematic_features_depth2.pt` (`20,000 x 522`, `+0.075` MF attention cost).", "Asserts `np.isfinite(features).all()`; preserves native fused SDPA execution for backbone blocks. *Impl:* `NB-5`."],
                ["**FR-13**", "The system **SHALL** construct the ablation-validated **lean `(192 + C + 10)D` Hybrid Depth-2 Descriptor** (`302D` CIFAR-100, `211D` PathMNIST-224, `209D` DermaMNIST-224) concatenating 192D `[CLS]`, `C`-D Depth-2 logits, and the 10D uncertainty/norm vector `[C_2, H_2, M_2, p_(2), sum(top5), max(z), z_(1)-z_(2), logsumexp(z), ||h_2||_2, ||z||_2]`.", "**In:** Depth-2 `[CLS]` `(N, 192)` + Depth-2 logits `(N, C)`. **Out:** `float32` matrix `(N, 192+C+10)` (`0.1772–0.2605` MF router cost).", "Handles `C < 5` safely via `min(5, C)` for top-k probability mass; guards logit overflow using numerically stable `logsumexp`. *Impl:* `NB-4`, `NB-5`, `NB-6`, `NB-7`, `src/estimators/combined.py`."],
            ],
        },

        {"type": "h2", "title": "3.4 Target Stabilization & Zero-Leakage Partitioning Subsystem (FR-14 to FR-16)"},
        {
            "type": "table",
            "number": "Table 3.4",
            "caption": "Functional Requirements for Stabilization Target Rule and Data Partitioning (FR-14 to FR-16).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-14**", "The system **SHALL** apply the **Monotonic Stabilization Target Rule** assigning `d*(x) = min{ d in D : for all d' >= d, y_hat_{d'}(x) = y_hat_{d_max}(x) = y }` whenever `full_model_correct == 1`, and `d*(x) = NaN` otherwise.", "**In:** Multi-depth profile table (`N x |D|` rows). **Out:** `reference_targets.csv` with `reference_depth` (`d*`), `full_model_correct`, `is_valid`.", "Verifies vectorized suffix computation against reference loop implementation (`0` mismatches across `30,000+` images). *Impl:* `src/targets/reference_depth.py`, `NB-2`, `NB-3`, `NB-6`, `NB-7`."],
                ["**FR-15**", "The system **SHALL** enforce deterministic (`SEED=42`) zero-leakage stratified splitting separating backbone training, router fitting, hyperparameter/meta-ensemble tuning, and final test evaluation (`5,618/1,204/1,205` CIFAR-10; `40k` train + `12,328/2,642/2,642` valid or `14k/3k/3k` unfiltered CIFAR-100).", "**In:** Dataset indices + labels/targets. **Out:** Disjoint `train`, `val`, `test` index sets with zero overlap.", "Instantiates a separate `full_train_eval` dataset object in `NB-3`/`NB-5` to prevent training data augmentation from leaking into held-out `10k` profiling images. *Impl:* `NB-2`, `NB-3`, `NB-4`, `NB-5`."],
                ["**FR-16**", "The system **SHALL** enforce strict patient-cohort isolation on `PathMNIST-224` (`7,002` router train / `3,002` val tuning from `val`; untouched `7,180` external 50-patient `CRC-VAL-HE-7K` test) and **5-Fold Stratified Out-of-Fold (OOF) CV** on `DermaMNIST-224` (`1,003` val split) before scoring the `2,005` official test set once.", "**In:** Official clinical splits (`train`, `val`, `test`). **Out:** Zero-leakage OOF survival/reliability validation predictions + single-pass test evaluation.", "Prevents test-set snooping by locking `(tau, gamma, fallback_mode)` strictly on `val` (or OOF `val`) prior to test inference. *Impl:* `NB-6`, `NB-7`."],
            ],
        },

        {"type": "h2", "title": "3.5 Single & Combined Difficulty Estimator Subsystem (FR-17 to FR-22)"},
        {
            "type": "table",
            "number": "Table 3.5",
            "caption": "Functional Requirements for Single and Combined Open-Loop Depth-2 Estimators (FR-17 to FR-22).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-17**", "The system **SHALL** implement 1D Depth-2 scalar estimators for **Top-1 Confidence (`C_2`)**, **Predictive Shannon Entropy (`H_2`, inverted)**, and **Prediction Margin (`M_2`)** initialized from empirical target quantiles and optionally refined via 3-pass monotonic coordinate descent over 30 percentiles minimizing MADE.", "**In:** Scalar array `(N,)` at `d=2` + training `d*`. **Out:** Predicted discrete depths `d_hat in D`.", "Maintains monotonic threshold ordering during coordinate descent; handles ties deterministically via `np.digitize`. *Impl:* `NB-2`, `NB-4`, `src/estimators/{confidence,entropy,margin}.py`."],
                ["**FR-18**", "The system **SHALL** implement `FeatureBasedEstimator` fitting L2-regularized multinomial Logistic Regression (`C=1.0`, `lbfgs`, `max_iter=500–1000`, standardized) directly on 192D Depth-2 `[CLS]` tokens.", "**In:** Standardized `h_2` `(N, 192)`. **Out:** Predicted `d_hat` and class probability matrix `(N, |D|)`.", "Fits `StandardScaler` exclusively on router `train` split to prevent mean/variance leakage. *Impl:* `NB-2`, `NB-4`, `src/estimators/feature_based.py`."],
                ["**FR-19**", "The system **SHALL** implement `LearnedMLPEstimator` (`DepthMLP`: `192 -> 128 -> 64 -> |D|`, `LayerNorm`, `GELU`, `Dropout`, `AdamW`, `CrossEntropyLoss`) selecting the best checkpoint strictly on the validation split.", "**In:** Standardized `h_2` `(N, 192)` + `train`/`val` `d*`. **Out:** Best-val MLP weights, `d_hat`, and probabilities (`47.55%` CIFAR-10; `29.11%` CIFAR-100).", "Logs validation loss/accuracy; falls back cleanly to CPU when CUDA unavailable. *Impl:* `NB-2`, `NB-4`, `src/estimators/learned.py`."],
                ["**FR-20**", "The system **SHALL** implement `MultiScalarFusionEstimator` fitting a `StandardScaler` + `HistGradientBoostingClassifier` (`max_iter=200`, `max_depth=4`, `lr=0.05`, `min_samples_leaf=30`, `l2_regularization=1.0`) on `[C_2, H_2, M_2]`.", "**In:** 3D scalar matrix `(N, 3)` at Depth 2. **Out:** Non-linear fused `d_hat` and probabilities (`27.21%` exact, `68.13%` retained on CIFAR-100).", "Enables internal early stopping (`n_iter_no_change=15`) with fixed `random_state=42`. *Impl:* `NB-4`, `src/estimators/combined.py`."],
                ["**FR-21**", "The system **SHALL** implement `HybridFeatureScalarMLP` (`302 -> 256 -> 128 -> 6`, `LayerNorm`, `GELU`, `Dropout(0.25/0.20)`, `AdamW wd=2e-2`, CosineAnnealingLR 60 epochs) over the 302D `[CLS] + Logits + 10D Unc` vector.", "**In:** 302D Depth-2 matrix. **Out:** Predicted `d_hat` and probabilities (`29.79%` exact on CIFAR-100).", "Standardizes all 302 dimensions strictly on `train`; retains lowest-val-loss checkpoint. *Impl:* `NB-4`, `src/estimators/combined.py`."],
                ["**FR-22**", "The system **SHALL** implement `StackedMetaEnsembleEstimator` (5-fold CV on Validation selecting between SLSQP convex simplex soft-voting and meta-LR across 4 base models) and `SafetyConservativeEnsembleEstimator` (`max(d_hat_Hybrid, d_hat_Margin)`).", "**In:** Base model validation/test probability matrices `(N, 6)` and `d_hat`. **Out:** Optimal meta `d_hat` (`30.02%` exact) and safety-conservative `d_hat` (`25.93%` underest, `76.65%` retained).", "Constraints `w_k >= 0, sum(w_k) == 1` enforced via `scipy.optimize.minimize(..., method='SLSQP')`; zero test data touched during meta-fitting. *Impl:* `NB-4`, `src/estimators/combined.py`."],
            ],
        },

        {"type": "h2", "title": "3.6 SKDR-ViT Survival Estimation, Calibration & Speculative Routing Subsystem (FR-23 to FR-26)"},
        {
            "type": "table",
            "number": "Table 3.6",
            "caption": "Functional Requirements for SKDR-ViT Survival Modeling, Calibration, Speculative Jump, and Bundle Export (FR-23 to FR-26).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-23**", "The system **SHALL** train a multi-label `SurvivalDepthEstimator` (`d_in -> 256 -> 128 -> 6`, `LayerNorm`, `GELU`, `Dropout`, `BCEWithLogitsLoss`, `AdamW`, CosineAnnealingLR 40–45 epochs) on **100% unfiltered training samples** predicting `S_hat(d | x_2) = sigmoid(f_theta(x_2))_d`.", "**In:** Standardized Depth-2 features `(N, d_in)` (`522D`, `302D`, `211D`, or `209D`) + binary correctness matrix `C in {0,1}^(N x 6)`. **Out:** Survival probability matrix `(N, 6)` in `[0, 1]`.", "Selects best checkpoint by lowest validation mean BCE loss; never drops `full_model_correct == 0` samples. *Impl:* `src/estimators/skdr.py`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-24**", "The system **SHALL** fit `DepthReliabilityCalibrator` training one standardized binary `LogisticRegression` per intermediate depth `d in {2, 4, 6, 8, 10}` on `[top1_confidence, prediction_margin, entropy]` to predict calibrated `R_hat(d) = P(correct at d | u_d)`.", "**In:** Unfiltered router-train uncertainty tuples `(N, 3)` and binary correctness at each depth `d`. **Out:** Calibrated reliability scores `R_hat(d) in [0, 1]`.", "Handles degenerate single-class depth edge cases gracefully without crash; keeps Depth-12 as uncalibrated terminal exit (`R_hat(12) = 1.0`). *Impl:* `src/estimators/skdr.py`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-25**", "The system **SHALL** execute `SpeculativeDepthRouter`: select earliest `d_1 = min{d : S_hat(d|x_2) >= tau}` (else `D12`); verify `R_hat(d_1) >= gamma`; on speculation miss (`R_hat(d_1) < gamma`), continue existing tokens with **zero discarded blocks** to fallback `d_2` (`penultimate` or `adaptive_stride`), verify `R_hat(d_2) >= gamma`, else finish at `D12`, charging exact `FLOPs_SKDR`.", "**In:** `surv_probs (N,6)`, `rel_scores (N,6)`, `(tau, gamma, fallback_mode)`, `flops_arr`, `router_mflops`, `head_mflops`. **Out:** `d1`, `d_final`, `hit1`, `n_misses`, exact `cost_mflops`, final predictions.", "Vectorized NumPy execution; guarantees `d_1 <= d_2 <= d_final <= 12` and exact miss-count billing (`fails in {0, 1, 2}`). *Impl:* `src/estimators/skdr.py`, `NB-5`, `NB-6`, `NB-7`."],
                ["**FR-26**", "The system **SHALL** grid-search `(tau, gamma, fallback_mode)` on Validation (or 5-fold OOF Validation in `NB-7`) to maximize real FLOPs saved under accuracy-drop budgets (`Delta_Val <= beta`), and serialize a **pickle-free `skdr_router_bundle_*.pt`** containing pure PyTorch weights, NumPy `float32` scaler/calibrator parameters, `tuned_configs`, `flops_map`, overhead constants, and `class_names`.", "**In:** Validation survival/reliability matrices, budget list `beta`. **Out:** Optimal operating points + portable `skdr_router_bundle_*.pt`.", "Falls back to highest-accuracy feasible `(tau, gamma)` if no grid point satisfies tight `beta`; avoids `sklearn` object pickling for cross-version safety. *Impl:* `NB-5`, `NB-6`, `NB-7`, `src/estimators/skdr.py`."],
            ],
        },

        {"type": "h2", "title": "3.7 Statistical Audit, Visualization & Clinical Safety Evaluation Subsystem (FR-27 to FR-30)"},
        {
            "type": "table",
            "number": "Table 3.7",
            "caption": "Functional Requirements for Ablation, Statistical Auditing, Clinical Safety, and Reporting (FR-27 to FR-30).",
            "headers": ["ID", "Requirement Description (SHALL)", "Inputs & Outputs", "Error / Edge-Case Handling & Source"],
            "col_fracs": [0.08, 0.37, 0.27, 0.28],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**FR-27**", "The system **SHALL** execute the four-way Depth-2 feature ablation (`A1: 192D CLS`, `A2: 412D CLS+Kin/Attn`, `A3: 302D Hybrid`, `A4: 522D Full`) comparing test survival BCE, per-depth ROC-AUC, D2 Pearson `r`, exact `d*` match, and MAE with paired two-sided t-tests.", "**In:** `skdr_kinematic_features_depth2.pt` + `skdr_computational_profiles.parquet`. **Out:** `kinematic_feature_ablation.csv` proving `A3` wins BCE (`0.4977` vs. `0.5008`, `p=9.82e-5`).", "Uses identical train/val/test indices and seeds across all four feature subsets. *Impl:* `scripts/evaluate_skdr_full_cifar100.py`, `NB-5`."],
                ["**FR-28**", "The system **SHALL** compute paired statistical hypothesis tests—**McNemar's Chi-Squared test with Edwards continuity correction**, **95% Wilson Score Confidence Intervals**, and **Paired Two-Sided Student's t-tests** (`alpha = 0.01`)—for estimator comparisons.", "**In:** Paired test predictions `y_pred_A`, `y_pred_B`, and ground truth. **Out:** `cifar100_statistical_tests.csv`, `audit/FINAL_AUDIT_REPORT.md`.", "Uses exact binomial test when discordant pairs `b + c < 25` (e.g., 100-image pilot audit); guards against `b + c == 0`. *Impl:* `audit/run_audit_computations.py`, `NB-2`, `NB-4`, `scripts/compare_cifar100_estimators.py`."],
                ["**FR-29**", "The system **SHALL** compute clinical oncology safety metrics across 100% unfiltered medical test cohorts: 7-class Balanced Accuracy, Macro-F1, Tumor-8 Recall (`PathMNIST-224`), Melanoma-4 Recall (`DermaMNIST-224`), Combined Malignant Sensitivity (`[7,8]` / `[0,1,4]`), Malignant FNR (`100% - Sens`), and per-class executed blocks & FLOPs saved.", "**In:** Unfiltered test predictions, ground-truth diagnoses, malignant class indices, executed depths. **Out:** `pathmnist_*` and `dermamnist_*` benchmark & per-class CSVs.", "Uses `zero_division=0` in `f1_score`; verifies every class has non-zero support in per-class summary tables. *Impl:* `NB-6`, `NB-7`."],
                ["**FR-30**", "The system **SHALL** automatically generate and persist reproducible evaluation tables (`.csv`, `.json`) and multi-panel diagnostic figures (`.png` at `150–300 DPI`): depth progressions, confusion matrices, Pareto frontiers, safety bars, ablation comparisons, and clinical 4-panel dashboards.", "**In:** Aggregated evaluation DataFrames and routing histories. **Out:** Verified CSVs, JSON summaries, and PNG plots in Google Drive / `results/`.", "Uses headless `matplotlib` backend (`Agg` where required) and `plt.close()` after save to prevent memory leaks. *Impl:* `NB-1`–`NB-7`, `scripts/`."],
            ],
        },

        # =====================================================================
        # SECTION 4: NON-FUNCTIONAL REQUIREMENTS
        # =====================================================================
        {"type": "h1", "title": "4. Non-Functional Requirements", "toc_title": "4. Non-Functional Requirements", "page_break": True},
        {"type": "p", "text": "Table 4.1 specifies all sixteen measurable Non-Functional Requirements (`NFR-01` through `NFR-16`) governing performance, clinical reliability, reproducibility, maintainability, portability, scalability, and data integrity, paired with verified measurements from the codebase."},
        {
            "type": "table",
            "number": "Table 4.1",
            "caption": "Non-Functional Requirements (NFR-01 to NFR-16) and Verified System Compliance.",
            "headers": ["ID", "Category", "Requirement Specification (SHALL)", "Verified System Evidence"],
            "col_fracs": [0.09, 0.14, 0.44, 0.33],
            "aligns": ["C", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**NFR-01**", "Performance", "The upfront difficulty router **SHALL** operate strictly at or before Depth 2 (`<= 20.15%` of full ViT FLOPs) to preserve high theoretical compute savings.", "Verified: Depth 2 costs `18.58%` (`467.49 / 2515.75` MF) on `224 x 224` ViTs and `20.15%` (`123.01 / 610.34` MF) on `32 x 32` ViT."],
                ["**NFR-02**", "Performance", "The lean `SKDR-ViT` Depth-2 survival router **SHALL** incur auxiliary compute overhead strictly below `0.02%` of full 12-block ViT FLOPs.", "Verified: `0.1789` MF (`0.0071%`, PathMNIST 211D), `0.1772` MF (`0.0070%`, DermaMNIST 209D), `0.2605` MF (`0.0104%`, CIFAR-100 302D)."],
                ["**NFR-03**", "Performance", "End-to-end `SKDR-ViT` routing **SHALL** strictly dominate static truncated ViTs on the unfiltered accuracy-vs-FLOPs Pareto frontier.", "Verified: CIFAR-100 Strict `85.77%` @ `23.94%` saved vs. Static D10 `85.33%` @ `16.28%`; PathMNIST Ultra-Safe `95.72%` @ `61.38%` saved vs. D12 `94.82%`."],
                ["**NFR-04**", "Performance", "Multi-depth profiling **SHALL** execute in a single batched pass per image rather than `|D|` separate passes, keeping `20,000`-image `224 x 224` profiling within standard Colab T4 runtime windows.", "Verified: `forward_all_exits()` executes Blocks 1–12 once per batch across `50k`–`120k` observation runs."],
                ["**NFR-05**", "Reliability & Safety", "Closed-loop speculative verification **SHALL** suppress valid-sample underestimation from `37%–46%` (open-loop Depth 2) to `<= 5.5%` across all datasets (`<= 1.0%` under Strict/Ultra-Safe budgets on CIFAR-100 and PathMNIST-224).", "Verified: Underestimation dropped to `0.93%` (CIFAR-100 Strict), `0.81%` (PathMNIST Ultra-Safe), and `4.71%` (DermaMNIST Zero-Drop)."],
                ["**NFR-06**", "Reliability & Safety", "On external hospital pathology evaluation (`CRC-VAL-HE-7K`, `N=7,180`), `SKDR-ViT Ultra-Safe` **SHALL** maintain or reduce Malignant False-Negative Rate relative to Full D12.", "Verified: Malignant FNR improved from `7.19%` (Full D12) to `6.89%` (`SKDR Ultra-Safe`, Malignant Sensitivity `93.11%` vs. `92.81%`)."],
                ["**NFR-07**", "Reliability & Safety", "Adaptive depth routing **SHALL** allocate meaningfully deeper compute to morphologically complex/malignant clinical classes than to visually simple benign classes.", "Verified: PathMNIST background `2.00` blks vs. cancer-associated stroma `5.81` blks; DermaMNIST benign nevi `3.54` blks vs. malignant cancers `6.56–7.05` blks."],
                ["**NFR-08**", "Reliability & Safety", "All probability, entropy, KL-divergence, and survival computations **SHALL** execute in `FP32` with epsilon clamping (`1e-12`) producing **zero `NaN` or `Inf`** values.", "Verified across all saved `.parquet` tables and `.pt` feature caches (`assert np.isfinite(...).all()`)."],
                ["**NFR-09**", "Reproducibility", "All notebooks and local scripts **SHALL** fix `SEED = 42` across `random`, `numpy`, and `torch` so dataset splits, model initialization, and target labels are deterministic.", "Verified: Identical `17,612` valid CIFAR-100 targets and `0` stabilization mismatches across independent notebook/script runs."],
                ["**NFR-10**", "Usability", "Each Google Colab notebook (`NB-1`–`NB-7`) **SHALL** execute top-to-bottom as a self-contained workflow with automatic package installation, Google Drive mount, progress printing, and checkpoint resume support.", "Verified across all 7 notebooks; executed logs confirmed in `pathmnist224/Google_Colab_SKDR_ViT_PathMNIST224.ipynb`."],
                ["**NFR-11**", "Maintainability", "All difficulty estimators in `src/estimators/` **SHALL** conform to a uniform `BaseDifficultyEstimator` interface exposing `fit()`, `predict()`, `predict_proba()`, and `get_complexity()`.", "Verified across `confidence.py`, `entropy.py`, `margin.py`, `feature_based.py`, `learned.py`, and `combined.py`."],
                ["**NFR-12**", "Maintainability", "Experiment hyperparameters for local benchmarks **SHALL** be externalized in YAML (`configs/default_config.yaml`) and verified outputs organized by stage in dedicated result folders.", "Verified in `configs/default_config.yaml` and `results/{comparison,cifar100_comparison,skdr_local_cifar100,skdr_full_cifar100}/`."],
                ["**NFR-13**", "Portability", "Serialized SKDR router bundles (`skdr_router_bundle_*.pt`) **SHALL** be pickle-free (storing only PyTorch `state_dict` and pure NumPy `float32` arrays/primitives) so they load cleanly across differing `scikit-learn` and Python versions.", "Verified in `NB-6` (`skdr_router_bundle_pathmnist224.pt`) and `NB-7` (`skdr_router_bundle_dermamnist224.pt`)."],
                ["**NFR-14**", "Portability", "AMP utilities (`autocast_ctx()`, `make_grad_scaler()`) **SHALL** transparently adapt across `torch.amp` (PyTorch 2.x) and legacy `torch.cuda.amp` (PyTorch 1.x) and fall back cleanly to CPU when CUDA is absent.", "Verified in `NB-3`, `NB-5`, `NB-6`, and `NB-7`."],
                ["**NFR-15**", "Scalability", "Large-scale `224 x 224` medical dataset loaders **SHALL** use Arrow memory-mapping or `mmap_mode='r'` with `num_workers=0` so `107,180`-patch datasets train inside Colab's ~12 GB host RAM limit without OOM.", "Verified in `NB-6` (`danjacobellis/pathmnist_224` Arrow mmap + `medmnist size=128` fallback) and `NB-7` (`DermaMNIST mmap_mode='r'`)."],
                ["**NFR-16**", "Data Integrity", "The system **SHALL** strictly isolate training, router calibration, and test cohorts—never fitting scalers, thresholds, or meta-weights on test data—and explicitly flag any documentation metrics absent from saved CSV/bundle artifacts.", "Verified: Zero split overlap across all 4 benchmarks; manual DermaMNIST rows in progress log explicitly separated from CSV-backed OOF results."],
            ],
        },

        # =====================================================================
        # SECTION 5: EXTERNAL INTERFACE REQUIREMENTS
        # =====================================================================
        {"type": "h1", "title": "5. External Interface Requirements", "toc_title": "5. External Interface Requirements", "page_break": True},

        {"type": "h2", "title": "5.1 Software Interfaces"},
        {
            "type": "table",
            "number": "Table 5.1",
            "caption": "External Software Libraries, Verified Versions, and System Roles.",
            "headers": ["Library / Package", "Verified Version / API", "Functional Role in Research System", "Notebooks / Modules"],
            "col_fracs": [0.18, 0.22, 0.38, 0.22],
            "aligns": ["L", "C", "L", "L"],
            "font_size": 7.4,
            "rows": [
                ["**PyTorch (`torch`, `torchvision`)**", "`2.14.1+cu130` (Colab T4) / `2.x` local", "ViT backbones, `FP16` AMP training, `BCEWithLogitsLoss`, `KLDivLoss`, `AdamW`, `CosineAnnealingLR`, `.pt` serialization.", "All (`NB-1`–`NB-7`, `src/`, `scripts/`)"],
                ["**`timm`**", "`1.0.31`", "Supplies ImageNet-pretrained `vit_tiny_patch16_224` backbone architecture and weights.", "`NB-3`, `NB-5`, `NB-6`, `NB-7`"],
                ["**`medmnist`**", "`3.0.2`", "Provides standardized `PathMNIST` (fallback) and `DermaMNIST` (`size=224`, `mmap_mode='r'`) clinical splits.", "`NB-6`, `NB-7`"],
                ["**HuggingFace `datasets`**", "Arrow memory-mapped loader", "Zero-copy loading of native `224 x 224` `danjacobellis/pathmnist_224` (`107,180` patches).", "`NB-6`"],
                ["**`scikit-learn`**", "`StandardScaler`, `LogisticRegression`, `HistGradientBoostingClassifier`, `StratifiedKFold`, metrics", "Feature normalization, Feature-Based LogReg, Multi-Scalar Fusion, Per-Depth Reliability Calibrator, 5-fold OOF CV, Balanced Acc, Macro-F1, ROC-AUC.", "`NB-2`, `NB-4`–`NB-7`, `src/estimators/`"],
                ["**`scipy`**", "`scipy.optimize.minimize` (SLSQP), `scipy.stats` (`ttest_rel`, `chi2`, `binomtest`)", "Convex simplex soft-voting meta-ensemble optimization and paired statistical significance testing.", "`NB-2`, `NB-4`, `NB-5`, `audit/`, `scripts/`"],
                ["**`pandas` & `pyarrow`**", "Parquet columnar I/O", "Reading/writing `50k`–`120k`-row multi-depth computational profiles and benchmark CSVs.", "All (`NB-1`–`NB-7`, `src/`, `scripts/`)"],
                ["**`matplotlib` / `seaborn`**", "Publication plotting", "Generates Pareto curves, confusion matrices, ablation bar charts, and 4-panel clinical dashboards.", "All (`NB-1`–`NB-7`, `scripts/`)"],
            ],
        },

        {"type": "h2", "title": "5.2 Hardware Interfaces"},
        {"type": "bullets", "items": [
            "**GPU Accelerator Interface:** CUDA-capable GPU (`torch.cuda.is_available()`) with FP16 Tensor Core support (verified on **NVIDIA Tesla T4 15 GB VRAM**; peak VRAM usage ~3–5 GB at `batch_size = 64–128` for `224 x 224` ViT-Tiny). All tensors and models bind dynamically via `DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`.",
            "**CPU & Host Memory Interface:** Minimum 12 GB system RAM for `224 x 224` Arrow/mmap medical profiling (`NB-6`). Local router ablation, calibration, and audit scripts execute entirely on standard multi-core x86_64 CPUs in under 2 minutes using cached `.parquet` and `.pt` artifacts.",
        ]},

        {"type": "h2", "title": "5.3 Data and File-System Interfaces"},
        {"type": "bullets", "items": [
            "**Google Drive Persistent Storage Interface:** Colab notebooks mount Google Drive via `google.colab.drive.mount('/content/drive')` and read/write under `/content/drive/MyDrive/dynamic_vit_project/` (with stage subdirectories `data/profiles/`, `checkpoints/`, `cifar 100/`, `cifar 100_sdkr/`, `pathmnist224/`, `DermaMNIST-224/`).",
            "**Artifact Formats:** Columnar Apache Parquet (`.parquet`), UTF-8 Comma-Separated Values (`.csv`), JSON summaries (`.json`), YAML config (`configs/default_config.yaml`), PyTorch checkpoints and pickle-free bundles (`.pt`), and raster plots (`.png`).",
        ]},

        {"type": "h2", "title": "5.4 Communication Interfaces"},
        {"type": "p", "text": "Network communication is restricted strictly to outbound HTTPS downloads during notebook initialization: (1) `pip install` of required Python libraries on ephemeral Colab VMs; (2) downloading ImageNet-pretrained `vit_tiny_patch16_224` weights via HuggingFace Hub (`timm`); and (3) downloading benchmark datasets from `torchvision` mirrors (CIFAR-10/100), HuggingFace CDN (`danjacobellis/pathmnist_224`), and Zenodo/MedMNIST v2 (`PathMNIST`/`DermaMNIST`, protected with retry loops and automatic fallback in `NB-6`/`NB-7`). Once datasets and checkpoints are cached on disk/Drive, all profiling, router training, ablation, and audit workflows execute 100% offline."},

        # =====================================================================
        # SECTION 6: DATA REQUIREMENTS
        # =====================================================================
        {"type": "h1", "title": "6. Data Requirements", "toc_title": "6. Data Requirements", "page_break": True},

        {"type": "h2", "title": "6.1 Benchmark Datasets Overview"},
        {"type": "p", "text": "The research system ingests four public visual recognition datasets spanning natural objects and clinical oncology imaging (`291,152` primary multi-depth profile rows plus `120,000` self-distilled CIFAR-100 rows): **CIFAR-10** (`60,000` `32 x 32` RGB, 10 classes), **CIFAR-100** (`60,000` bicubic `224 x 224` RGB, 100 classes), **PathMNIST-224** (`107,180` `224 x 224` H&E colorectal histopathology patches, 9 classes, malignant=`[7, 8]`, independent 50-patient hospital test `CRC-VAL-HE-7K`), and **DermaMNIST-224** (`10,015` `224 x 224` HAM10000 dermoscopy images, 7 imbalanced classes, malignant=`[0, 1, 4]`). Detailed preprocessing transforms and inverse-power class weights are specified in Chapter 4 of the companion Technical Report."},

        {"type": "h2", "title": "6.2 Primary Data Structure and File Schemas"},
        {
            "type": "table",
            "number": "Table 6.1",
            "caption": "Exact Data Schemas for Core Persistent Artifacts Across All Seven Colab Notebooks.",
            "headers": ["Artifact File Pattern", "Format", "Required Fields / Tensor Keys & Dtypes", "Cardinality & Integrity Rules"],
            "col_fracs": [0.23, 0.10, 0.43, 0.24],
            "aligns": ["L", "C", "L", "L"],
            "font_size": 7.2,
            "rows": [
                ["`*computational_profiles.parquet`", "Apache Parquet", "`image_id` (`int64`), `true_label` (`int64`), `depth` (`int64` in `D`), `predicted_class` (`int64`), `is_correct` (`int64`/`bool`), `top1_confidence` (`float32`), `prediction_margin` (`float32`), `entropy` (`float32`), `flops` (`float64`), optional `split` (`str`: `val`/`test`).", "`N_imgs x |D|` rows (`50k`, `120k`, `103,104`, `18,048`); 0 `NaN`s; `entropy >= 0`; `0 <= margin <= conf <= 1`."],
                ["`reference_targets.csv`", "CSV", "`image_id` (`int64`), `true_label` (`int64`), `full_model_correct` (`int64` in `{0,1}`), `reference_depth` (`float64`: `d* in D` or `NaN`), `is_valid` (`bool`).", "1 row per profiled image; `is_valid == (full_model_correct == 1)`; verified `0` stabilization mismatches."],
                ["`*early_features_depth2.pt`", "PyTorch Dict", "`cls_embeddings`: `FloatTensor(N, 192)`, `depth2_logits`: `FloatTensor(N, C)`, `image_ids`: `LongTensor(N)` (aligned to profile order), `true_labels`: `LongTensor(N)`.", "`N` strictly matches unique `image_id`s in companion Parquet; all entries finite."],
                ["`skdr_kinematic_features_depth2.pt` (`NB-5`)", "PyTorch Dict", "`cls_2` `(20000, 192)`, `cls_vel` `(20000, 192)`, `kin_attn_28` `(20000, 28)`, `depth2_logits` `(20000, 100)`, `unc_10` `(20000, 10)`, `image_ids` `(20000,)`, `feature_names` (`list[str]`).", "Full `522D` concatenation finite (`0` NaNs); supports slicing into `A1 (192D)`, `A2 (412D)`, `A3 (302D)`, `A4 (522D)`."],
                ["`skdr_router_bundle_*.pt` (`NB-6`, `NB-7`)", "Pickle-Free PyTorch Dict", "`dataset`, `num_classes`, `class_names`, `malignant_classes`, `depths`, `d_in` (`211`/`209`), `survival_mlp_state_dict`, `scaler_mean` (`np.float32`), `scaler_scale` (`np.float32`), `calibrators` (`dict[depth -> {mean, scale, coef, intercept}]`), `tuned_configs` (`dict[budget -> {tau, gamma, fallback_mode}]`), `flops_map`, `router_mflops`, `head_mflops`.", "Zero `sklearn` object references; loads cleanly via `torch.load(..., weights_only=False)` across Python/sklearn versions."],
                ["`*_benchmark_results.csv` & `*_per_*_routing.csv`", "CSV", "Method name, Top-1 Acc, Delta vs D12, Balanced Acc / Macro-F1 / Tumor Recall / Malignant Sens & FNR (Stage 4), Underestimation %, Speculation Hit %, Avg Blocks, Avg MFLOPs, Real FLOPs Saved %.", "Primary source of truth for all reported quantitative findings in Technical Report & SRS."],
            ],
        },

        {"type": "h2", "title": "6.3 Data Quality, Missing-Value Handling, and Persistence Rules"},
        {"type": "bullets", "items": [
            "**Full-Model Failure Handling:** In Stages 1–2 (`NB-2`, `NB-4`), images with `full_model_correct == 0` receive `reference_depth = NaN` and are explicitly excluded from supervised discrete depth classification so invalid inputs do not distort `d*` labels. In Stages 3–4 (`NB-5`, `NB-6`, `NB-7`), **zero rows are dropped**: `SurvivalDepthEstimator` trains directly on binary correctness targets `c(x) in {0, 1}^6` across 100% of samples, and test accuracy is measured on 100% of unseen test images.",
            "**Provenance Consistency Rule:** Every reported quantitative metric MUST trace to a stored `.parquet`, `.csv`, `.json`, or `.pt` file or executed notebook log. Where secondary progress logs mention unpersisted exploratory runs (specifically two manual higher-threshold DermaMNIST rows in `PROJECT_PROGRESS_LOG.md` Section 5C absent from `dermamnist_skdr_benchmark_results.csv` and `skdr_router_bundle_dermamnist224.pt`), the system treats the CSV-backed 5-fold OOF rows as primary verified evidence and documents the gap explicitly.",
        ]},

        # =====================================================================
        # SECTION 7: SYSTEM CONSTRAINTS AND DEPENDENCIES
        # =====================================================================
        {"type": "h1", "title": "7. System Constraints and Dependencies", "toc_title": "7. System Constraints and Dependencies", "page_break": True},
        {"type": "p", "text": "Table 7.1 summarizes the key technical constraints, operational dependencies, and known limitations verified during codebase reverse-engineering."},
        {
            "type": "table",
            "number": "Table 7.1",
            "caption": "Verified System Constraints, External Dependencies, and Mitigation Measures.",
            "headers": ["Constraint / Dependency", "Technical Root Cause", "Operational Impact", "Implemented Mitigation"],
            "col_fracs": [0.22, 0.28, 0.24, 0.26],
            "aligns": ["L", "L", "L", "L"],
            "font_size": 7.3,
            "rows": [
                ["**Colab Ephemeral VM & Timeout Limits**", "Google Colab sessions reclaim GPU VMs after idle/runtime limits.", "Multi-epoch `224 x 224` training (`~13 min/epoch` on PathMNIST-224 T4) risks progress loss.", "Per-epoch checkpoint saving to Google Drive (`NB-6`, `NB-7`) and skip-if-exists checkpoint loading."],
                ["**Python 3.13 `DataLoader` Shutdown Bug**", "PyTorch `_MultiProcessingDataLoaderIter.__del__` raises `AssertionError` on worker cleanup in Python 3.13.", "Observed after Epoch 2 (`98.5%` train acc) in executed `pathmnist224/` Colab log.", "Cell 11 rescue saved trained weights; root `NB-6` and `NB-7` permanently enforce `num_workers = 0`."],
                ["**Joint Distillation Capacity Contention**", "Backpropagating 5 auxiliary exits alongside Depth 12 inside 5.5M-parameter ViT-Tiny.", "Reduced CIFAR-100 D12 peak accuracy by `-1.55%` (`88.06% -> 86.51%`).", "Applied gentler exit weights `{0.10..0.35}` and `label_smoothing=0.05` in clinical `NB-6`/`NB-7`."],
                ["**Small-Val Imbalanced Threshold Drift**", "Tuning `(tau, gamma)` for overall accuracy on `N_val=1,003` with 67% benign nevi (`DermaMNIST-224`).", "Selected aggressive `tau=0.45`, leaving `-1.70%` Top-1 and `-6.28%` melanoma recall test gaps.", "5-fold Stratified OOF CV (`NB-7`); minority-recall-constrained optimization specified as `PFR-01`."],
                ["**Analytical FLOPs vs. Batched GPU Wall-Clock**", "Standard PyTorch batches wait for the deepest image in a mini-batch.", "FLOP reduction maps 1:1 to `batch_size=1` latency, not naive large-batch GPU latency.", "Explicitly scoped to exact analytical FLOPs (`1 MAC = 2 FLOPs`); dynamic batch compaction listed as `PFR-04`."],
                ["**Cleaned Root Notebook Storage**", "6 of 7 root `.ipynb` files were saved without embedded cell stdout/images.", "Direct execution traces live in saved `.parquet`/`.csv`/`.pt` files + executed `pathmnist224/` notebook.", "Full provenance mapped in Technical Report Appendix A and Section 9 RTM."],
            ],
        },

        # =====================================================================
        # SECTION 8: USE CASES AND SYSTEM WORKFLOWS
        # =====================================================================
        {"type": "h1", "title": "8. Use Cases and System Workflows", "toc_title": "8. Use Cases and System Workflows", "page_break": True},
        {"type": "p", "text": "Figures 8.1, 8.2, and 8.3 present the behavioral and structural UML models reverse-engineered directly from the Colab notebooks and `src/` modules: the System Use Case Diagram, the Python Class Architecture Diagram, and the Combined Runtime Sequence & Depth-Routing State Diagram. Table 8.1 provides formal specifications for all six core use cases (`UC-01` through `UC-06`)."},
        {
            "type": "figure",
            "number": "Figure 8.1",
            "caption": "UML Use Case Diagram depicting interactions among ML Researcher, Clinical AI Auditor, Academic Reviewer, and external data/storage systems.",
            "path": os.path.join(DIAG, "fig4_srs_use_case.png"),
            "width_frac": 0.96,
            "max_height_in": 3.25,
        },
        {
            "type": "figure",
            "number": "Figure 8.2",
            "caption": "UML Class Diagram of the reverse-engineered Python research codebase (backbones, difficulty estimators, SKDR-ViT router, and analytical utilities).",
            "path": os.path.join(DIAG, "fig5_srs_class_diagram.png"),
            "width_frac": 0.98,
            "max_height_in": 3.45,
        },
        {
            "type": "figure",
            "number": "Figure 8.3",
            "caption": "Combined UML Sequence Diagram (single-image SKDR-ViT speculative inference) and State Machine Diagram (Depth-2 to Depth-12 routing transitions).",
            "path": os.path.join(DIAG, "fig6_srs_sequence_state.png"),
            "width_frac": 0.98,
            "max_height_in": 3.40,
        },
        {
            "type": "table",
            "number": "Table 8.1",
            "caption": "Formal Use Case Specifications (UC-01 through UC-06).",
            "headers": ["ID & Use Case", "Actor(s) & Preconditions", "Main Success Flow", "Alternative / Error Flows & Postconditions"],
            "col_fracs": [0.17, 0.21, 0.36, 0.26],
            "aligns": ["L", "L", "L", "L"],
            "font_size": 7.2,
            "rows": [
                ["**UC-01: Train Multi-Exit / Self-Distilled ViT Backbone** (`FR-01`–`FR-03`, `FR-06`–`FR-09`)", "**Actor:** ML Researcher. **Pre:** Colab GPU active; Drive mounted; dataset reachable.", "1. Instantiate `ReferenceViT` or `MultiExitViT`/`SKDR*ViT`. 2. Pass `atol=1e-5` D12 equivalence check. 3. Run scratch, 2-phase, or stop-gradient self-distilled AMP training (`T=3.0, alpha=0.5`). 4. Save best checkpoint to Drive.", "**Alt:** Existing checkpoint detected -> skip training. **Err:** Python 3.13 worker shutdown -> rescue epoch weights & enforce `num_workers=0`. **Post:** Verified `.pt` backbone saved."],
                ["**UC-02: Profile Multi-Depth Performance & Extract Early Features** (`FR-04`, `FR-05`, `FR-10`–`FR-13`)", "**Actor:** ML Researcher. **Pre:** Trained multi-exit checkpoint; deterministic unseen eval loader.", "1. Execute single-pass `forward_all_exits()` in `eval()`/`no_grad()`. 2. Compute FP32 softmax, confidence, margin, entropy, and analytical FLOPs. 3. Export `.parquet` profile and Depth-2 `[CLS]`/logits/kinematic `.pt` cache.", "**Err:** Non-finite tensor or `image_id` misalignment -> assertion failure halts pipeline before corrupted router training. **Post:** Verified `50k`–`120k` row Parquet + `.pt` cache."],
                ["**UC-03: Derive Stabilized Targets & Benchmark Open-Loop Estimators** (`FR-14`, `FR-15`, `FR-17`–`FR-22`, `FR-28`)", "**Actor:** ML Researcher / Reviewer. **Pre:** Profile Parquet + Depth-2 `.pt` cache available.", "1. Compute Monotonic Stabilization `d*` (`NaN` for D_max failures). 2. Split valid targets stratified `70/15/15` (`SEED=42`). 3. Train/evaluate 5 single (CIFAR-10) or 9 single+combined (CIFAR-100) estimators. 4. Run paired McNemar tests and Wilson 95% CIs.", "**Alt:** Low `N` pilot (`N=13`) -> exact binomial McNemar + wide CI warning (`audit/`). **Post:** Leaderboard CSV, statistical test CSV, and Pareto/safety PNGs saved."],
                ["**UC-04: Train SKDR Survival Router & Calibrate Speculative Thresholds** (`FR-16`, `FR-23`–`FR-26`)", "**Actor:** ML Researcher. **Pre:** Self-distilled profile + Depth-2 hybrid/kinematic features.", "1. Train `SurvivalDepthEstimator` on 100% unfiltered train split (`BCEWithLogitsLoss`). 2. Fit per-depth `DepthReliabilityCalibrator`. 3. Grid-search `(tau, gamma, fallback_mode)` on Validation (or 5-fold OOF Val in `NB-7`). 4. Export pickle-free `skdr_router_bundle_*.pt`.", "**Alt:** No grid point meets tight `beta` -> select highest-accuracy feasible point. **Post:** Tuned operating budgets and portable `.pt` bundle persisted."],
                ["**UC-05: Execute Zero-Waste Speculative Inference & Ablation Audit** (`FR-05`, `FR-25`, `FR-27`)", "**Actor:** ML Researcher / Reviewer. **Pre:** Trained survival router, calibrators, and unseen test split.", "1. Execute Blocks 1–2 and compute `S_hat(d|x_2)`. 2. Jump directly to earliest `d_1 >= tau`. 3. Check `R_hat(d_1) >= gamma`; exit immediately on Hit. 4. On Miss, continue tokens seamlessly to `d_2` (`penultimate`/`adaptive_stride`) or `D12`. 5. Charge exact `FLOPs_SKDR` and run `A1–A4` paired t-test ablation.", "**Post:** Verified unfiltered Top-1 Acc, Speculation Hit %, Underestimation %, Real FLOPs Saved %, and `A3` ablation winner CSV."],
                ["**UC-06: Evaluate Clinical Oncology Safety & Patient-Cohort Generalization** (`FR-16`, `FR-29`, `FR-30`)", "**Actor:** Clinical AI Auditor. **Pre:** `NB-6` (`CRC-VAL-HE-7K`, `N=7,180`) or `NB-7` (`HAM10000`, `N=2,005`) test profiles + calibrated router.", "1. Score 100% of external/official test images once with locked validation thresholds. 2. Compute 7-class Balanced Accuracy, Tumor-8 / Melanoma-4 recall, combined Malignant Sensitivity & FNR. 3. Stratify avg executed blocks by tissue/lesion class. 4. Export 4-panel clinical dashboard.", "**Alt:** Imbalanced validation drift (`NB-7`) -> flag minority-recall gap explicitly in report and audit CSV. **Post:** Clinical benchmark CSVs and PNG dashboards persisted."],
            ],
        },

        # =====================================================================
        # SECTION 9: REQUIREMENT TRACEABILITY MATRIX (RTM)
        # =====================================================================
        {"type": "h1", "title": "9. Requirement Traceability Matrix (RTM)", "toc_title": "9. Requirement Traceability Matrix (RTM)", "page_break": True},
        {"type": "p", "text": "Table 9.1 provides end-to-end forward and backward traceability linking every implemented Functional Requirement (`FR-01`–`FR-30`) and Non-Functional Requirement (`NFR-01`–`NFR-16`) to its implementing Google Colab notebook(s), Python module/script, use case, and verified output artifact."},
        {
            "type": "table",
            "number": "Table 9.1",
            "caption": "Master Requirement Traceability Matrix (FR-01..FR-30 and NFR-01..NFR-16 to Notebooks, Code Modules, and Verified Artifacts).",
            "headers": ["Req ID", "Notebook(s)", "Code Module / Script", "Use Case(s)", "Verified Artifact / Test Evidence"],
            "col_fracs": [0.10, 0.16, 0.25, 0.12, 0.37],
            "aligns": ["C", "C", "L", "C", "L"],
            "font_size": 7.0,
            "rows": [
                ["**FR-01**", "NB-1", "`src/model.py` (`ReferenceViT`)", "UC-01", "`checkpoints/reference_vit.pt` (`80.27%` D10 acc)"],
                ["**FR-02**", "NB-3, 5, 6, 7", "`MultiExitViT`, `SKDR*ViT`", "UC-01", "`reference_vit_cifar100.pt`, `skdr_distilled_vit_*.pt`"],
                ["**FR-03**", "NB-3, 5, 6, 7", "`torch.allclose(..., atol=1e-5)`", "UC-01", "Pre-training assertion pass in all `224 x 224` notebooks"],
                ["**FR-04**", "NB-1, 3, 5, 6, 7", "`forward_depths`, `forward_all_exits`", "UC-02", "Single-pass extraction across `291,152` profile rows"],
                ["**FR-05**", "NB-1..7", "`src/utils.py` (`compute_analytical_flops`)", "UC-02, UC-05", "Exact `467.49/2515.75` (C=100), `467.46/2515.72` (C=7/9)"],
                ["**FR-06**", "NB-1", "`scripts/train_reference.py`", "UC-01", "50-epoch CIFAR-10 backbone (`80.27%` test acc)"],
                ["**FR-07**", "NB-3", "Phase A + Phase B training cells", "UC-01", "`cifar 100/cifar100_computational_profiles.parquet` (`88.06%` D12)"],
                ["**FR-08**", "NB-5, 6, 7", "Stop-gradient `L_SKDR` (`T=3, a=0.5`)", "UC-01", "CIFAR-100 D4 `+23.49%` (`39.47% -> 62.96%`), Oracle `60.00%`"],
                ["**FR-09**", "NB-6, 7", "Inverse-power `w_c`, Val BAcc saver", "UC-01", "`skdr_distilled_vit_dermamnist224.pt` (`83.82%` BAcc)"],
                ["**FR-10**", "NB-1, 3, 5, 6, 7", "Single-pass Parquet profiler", "UC-02", "4 Parquet files (`50k`, `120k`, `103,104`, `18,048` rows; 0 NaNs)"],
                ["**FR-11**", "NB-1, 3, 5, 6, 7", "Depth-2 `[CLS]`/logits exporter", "UC-02", "`*early_features_depth2.pt` aligned to Parquet `image_id`s"],
                ["**FR-12**", "NB-5", "`_cls_attention_focus_stats()`", "UC-02", "`skdr_kinematic_features_depth2.pt` (`20k x 522`, `+0.075` MF)"],
                ["**FR-13**", "NB-4, 5, 6, 7", "`src/estimators/combined.py`", "UC-02, UC-04", "`302D` (`0.2605` MF), `211D` (`0.1789` MF), `209D` (`0.1772` MF)"],
                ["**FR-14**", "NB-2, 3, 6, 7", "`src/targets/reference_depth.py`", "UC-03", "`8,027` CIFAR-10 / `17,612` CIFAR-100 valid targets (`0` mismatches)"],
                ["**FR-15**", "NB-2, 3, 4, 5", "`StratifiedShuffleSplit` (`SEED=42`)", "UC-03", "Separate `full_train_eval` instance; zero train/val/test overlap"],
                ["**FR-16**", "NB-6, 7", "External cohort & 5-fold OOF CV", "UC-04, UC-06", "`CRC-VAL-HE-7K` (`N=7,180`) & `HAM10000` (`N=2,005`) isolation"],
                ["**FR-17**", "NB-2, 4", "`src/estimators/{confidence,entropy,margin}.py`", "UC-03", "CIFAR-10 Margin `40.17%`; CIFAR-100 scalars `19.30%–20.40%`"],
                ["**FR-18**", "NB-2, 4", "`src/estimators/feature_based.py`", "UC-03", "CIFAR-10 `44.81%`; CIFAR-100 `27.37%`"],
                ["**FR-19**", "NB-2, 4", "`src/estimators/learned.py` (`DepthMLP`)", "UC-03", "CIFAR-10 `47.55%` (`60.10%` saved); CIFAR-100 `29.11%`"],
                ["**FR-20**", "NB-4", "`MultiScalarFusionEstimator`", "UC-03", "CIFAR-100 `27.21%` exact (`p=7.54e-11` vs Margin), `68.13%` ret."],
                ["**FR-21**", "NB-4", "`HybridFeatureScalarMLP` (302D)", "UC-03", "CIFAR-100 `29.79%` exact (`46.94%` FLOPs saved)"],
                ["**FR-22**", "NB-4", "`StackedMetaEnsemble` & `SafetyConservative`", "UC-03", "Stacked `30.02%` (`p=5.56e-18`); Safety `25.93%` underest (`p=4.97e-37`)"],
                ["**FR-23**", "NB-5, 6, 7", "`src/estimators/skdr.py` (`SurvivalDepthEstimator`)", "UC-04", "Unfiltered survival BCE `0.4977` (CIFAR-100 A3 winner)"],
                ["**FR-24**", "NB-5, 6, 7", "`DepthReliabilityCalibrator`", "UC-04", "Per-depth logistic calibrators `[2..10]` saved in router bundles"],
                ["**FR-25**", "NB-5, 6, 7", "`SpeculativeDepthRouter`", "UC-04, UC-05", "CIFAR-100 `85.77%` @ `23.94%` saved; PathMNIST `95.72%` @ `61.38%`"],
                ["**FR-26**", "NB-5, 6, 7", "`tune_for_accuracy_budget()`, bundle export", "UC-04", "`skdr_router_bundle_pathmnist224.pt`, `skdr_router_bundle_dermamnist224.pt`"],
                ["**FR-27**", "NB-5", "`scripts/evaluate_skdr_full_cifar100.py`", "UC-05", "`results/skdr_full_cifar100/kinematic_feature_ablation.csv`"],
                ["**FR-28**", "NB-2, 4", "`audit/run_audit_computations.py`, `compare_cifar100`", "UC-03", "`audit/FINAL_AUDIT_REPORT.md`, `cifar100_statistical_tests.csv`"],
                ["**FR-29**", "NB-6, 7", "Clinical safety evaluation cells", "UC-06", "`pathmnist_skdr_benchmark_results.csv`, `dermamnist_skdr_benchmark_results.csv`"],
                ["**FR-30**", "NB-1..7", "Plotting cells & `scripts/`", "UC-03, UC-06", "13 verified experimental PNG figures + dashboards"],
                ["**NFR-01–04**", "NB-1..7", "`src/utils.py`, `skdr.py`", "UC-02, UC-05", "D2 `<=20.15%`, router `<=0.0104%` of D12, Pareto dominance"],
                ["**NFR-05–08**", "NB-5, 6, 7", "`skdr.py`, FP32 probability casts", "UC-05, UC-06", "Underest `0.81%–4.71%`, PathMNIST FNR `6.89%`, 0 NaNs"],
                ["**NFR-09–12**", "NB-1..7", "`configs/default_config.yaml`, `src/estimators/`", "UC-01–UC-06", "`SEED=42` parity, unified `BaseDifficultyEstimator` API"],
                ["**NFR-13–16**", "NB-3..7", "Pickle-free bundles, AMP wrappers, mmap loaders", "UC-01, UC-04, UC-06", "Portable `.pt` bundles, `num_workers=0`, strict cohort isolation"],
            ],
        },

        # =====================================================================
        # SECTION 10: APPENDICES AND GLOSSARY
        # =====================================================================
        {"type": "h1", "title": "10. Appendices and Glossary", "toc_title": "10. Appendices and Glossary", "page_break": True},

        {"type": "h2", "title": "Appendix A: Technical Glossary"},
        {
            "type": "table",
            "number": "Table 10.1",
            "caption": "Technical Glossary of Key Domain, Algorithmic, and Evaluation Terms.",
            "headers": ["Term", "Definition within the Adaptive Dynamic ViT (SKDR-ViT) Research System"],
            "col_fracs": [0.28, 0.72],
            "aligns": ["L", "L"],
            "font_size": 7.4,
            "rows": [
                ["**`[CLS]` Token (`h_d`)**", "Learnable global classification token prepended to patch tokens in a ViT; its 192D state at Depth 2 (`h_2`) captures early global image geometry."],
                ["**Early Information Boundary (`d_early = 2`)**", "Architectural constraint permitting upfront difficulty/survival routers to inspect only tensors, logits, and scalars produced within Transformer Blocks 1–2."],
                ["**Monotonic Stabilization Target (`d*`)**", "Minimum depth `d in D` at which the ViT predicts the true class `y` and remains monotonically correct for every deeper block `d' >= d`; set to `NaN` when the full model is wrong."],
                ["**MADE / MAE**", "Mean Absolute Depth Error (`mean(|d_hat - d*|)`), measured in Transformer blocks across valid test samples."],
                ["**Underestimation (`d_hat < d*`)**", "Safety-critical routing error where an image exits shallower than its required depth, risking misclassification or missed malignancy."],
                ["**Overthinking**", "Phenomenon where intermediate Transformer layers predict the correct class but deeper layers overfit (e.g., cross-hospital stain shift on `smooth muscle` in `PathMNIST-224`) and flip to an error."],
                ["**Backbone Procrastination**", "Tendency of ViTs trained solely with final-layer loss to defer discriminative feature formation until Blocks 10–12, depressing shallow-exit accuracy."],
                ["**Stop-Gradient Self-Distillation (`L_SKDR`)**", "Joint training objective supervising exits `[2..10]` with ground truth plus temperature-scaled KL divergence toward detached Depth-12 teacher logits (`T=3.0, alpha=0.5`)."],
                ["**Correctness Survival Curve (`S_hat(d | x_2)`)**", "Six-dimensional output of `SurvivalDepthEstimator` estimating `P(ViT correct at depth d | Depth-2 state)` across `[2, 4, 6, 8, 10, 12]`."],
                ["**Logistic Reliability Calibrator (`R_hat(d)`)**", "Per-depth standardized logistic regression mapping `[confidence, margin, entropy]` at exit `d` onto a unified `[0, 1]` correctness probability."],
                ["**Speculation Hit / Miss**", "Hit: `R_hat(d_1) >= gamma` (immediate exit at speculative target `d_1`). Miss: `R_hat(d_1) < gamma`, triggering zero-waste continuation to fallback depth `d_2` or `D12`."],
                ["**Zero-Waste Course Correction**", "Runtime continuation mechanism forwarding already-computed token representations `z(d_1)` to deeper blocks so zero Transformer block compute is ever discarded."],
                ["**Analytical MFLOPs (`1 MAC = 2 FLOPs`)**", "Hardware-independent deterministic floating-point operation count encompassing patch embedding, executed blocks, exit heads, Depth-2 router, and rejected check heads."],
                ["**5-Fold Stratified OOF CV**", "Out-of-fold cross-validation (`NB-7`) where each validation fold's survival/reliability scores are predicted strictly by models trained on the other 4 folds to tune `(tau, gamma)` with zero leakage."],
                ["**Paired McNemar's Test**", "Non-parametric statistical test on discordant paired test outcomes `(b, c)` with Edwards continuity correction (`alpha = 0.01`)."],
                ["**Wilson 95% Confidence Interval**", "Asymmetric binomial proportion confidence interval robust for small sample sizes (used to diagnose the `N=13` pilot vs. `N=1,205` audit)."],
            ],
        },

        {"type": "h2", "title": "Appendix B: Explicitly Marked Proposed Future Requirements (Not Implemented)"},
        {"type": "p", "text": "In strict compliance with source-integrity requirements, the following four capabilities (`PFR-01` through `PFR-04`) are **NOT implemented** in the current Google Colab notebooks (`NB-1`–`NB-7`) or `src/` codebase. They are documented strictly as **PROPOSED** future research requirements motivated directly by empirical limitations observed in Sections 7–8 of the Technical Report."},
        {
            "type": "table",
            "number": "Table 10.2",
            "caption": "Proposed Future Requirements (Status: PROPOSED — Not Implemented in Current Colab Codebase).",
            "headers": ["ID", "Status", "Proposed Capability Description", "Empirical Motivation from Current Research"],
            "col_fracs": [0.10, 0.14, 0.42, 0.34],
            "aligns": ["C", "C", "L", "L"],
            "font_size": 7.4,
            "rows": [
                ["**PFR-01**", "**PROPOSED**", "**Minority-Recall-Constrained Clinical Calibration:** Extend `tune_for_accuracy_budget()` to accept class-specific recall floors (e.g., `Melanoma Recall >= Full D12 Recall - 1.0%`) in addition to overall accuracy budgets.", "Directly motivated by `NB-7` (`DermaMNIST-224`), where optimizing overall accuracy on `N_val=1,003` (67% benign nevi) selected `tau=0.45` and incurred a `-6.28%` melanoma recall gap."],
                ["**PFR-02**", "**PROPOSED**", "**Adapter / LoRA Decoupled Self-Distillation:** Insert lightweight per-depth LoRA or residual adapter layers before exits `[2..10]` during `L_SKDR` training to decouple shallow gradient pressure from Depth-12 weights.", "Directly motivated by `NB-5` (`CIFAR-100`), where joint 6-exit backpropagation reduced Depth-12 peak accuracy by `-1.55%` (`88.06% -> 86.51%`)."],
                ["**PFR-03**", "**PROPOSED**", "**Joint Depth-and-Token Co-Adaptation:** Combine `SKDR-ViT`'s depth-axis speculative jumps with spatial token sparsification/pruning inside deep blocks for high-resolution (`512 x 512`+) histopathology tiles.", "Extends depth-only adaptivity (`81.4%` max Depth-2 cap) to achieve multiplicative FLOP savings on gigapixel whole-slide scans."],
                ["**PFR-04**", "**PROPOSED**", "**Dynamic GPU Batch Compaction Kernels:** Implement PyTorch/Triton sample-eviction batching that physically compacts active tensors when samples hit early exits at `d_1` or `d_2`.", "Bridges the verified analytical FLOP savings (`24%–71%`) to real wall-clock throughput speedups at `batch_size > 1` on server GPUs."],
            ],
        },
    ]

    return DocSpec(
        doc_type="srs",
        running_header="Software Requirements Specification (IEEE 29148) — Adaptive Dynamic Vision Transformer (SKDR-ViT)",
        running_footer_left="School of Computer Science, UPES Dehradun | SRS v3.0",
        cover=cover,
        front_pages=front_pages,
        body=body,
    )


def main():
    spec = build_srs_spec()
    pdf_out = os.path.join(ROOT, "SRS_Adaptive_Dynamic_ViT.pdf")
    docx_out = os.path.join(ROOT, "SRS_Adaptive_Dynamic_ViT.docx")
    info = build_dual_documents(spec, pdf_out, docx_out)
    print("SRS generated successfully:")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
