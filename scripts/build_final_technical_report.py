"""
Phase 2 Deliverable Generator: Comprehensive Academic Technical Report (DOCX + PDF).

Adapts the UPES Major Project Report template (Minor_Major Project_template_UPES/main.tex)
and documents strictly the 7 Google Colab notebooks, supporting Python research modules,
datasets, experimental procedures, statistical audits, and verified results across
CIFAR-10, CIFAR-100, PathMNIST-224, and DermaMNIST-224.
"""

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from doc_engine import DocSpec, build_dual_documents

ROOT = "dynamic_vit_project"
LOGO = os.path.join(ROOT, "Minor_Major Project_template_UPES", "UPES_logo.png")
DIAG = os.path.join(ROOT, "results", "report_diagrams")

STUDENTS = [
    ["Saransh Sinha", "500126090"],
    ["Krishna Kumar Maurya", "500119008"],
    ["Charanjeet Singh", "500125049"],
    ["Saurabh Chauhan", "500125711"],
]


def build_technical_report_spec() -> DocSpec:
    cover = {
        "title": "Difficulty-Aware Dynamic Computation and Speculative Survival Depth Routing in Vision Transformers",
        "subtitle_bold": "Major Project Report",
        "subtitle_lines": [
            "submitted in partial fulfillment of the",
            "requirements for the award of the degree of",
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
            "type": "declaration",
            "title": "CANDIDATE'S DECLARATION",
            "paragraphs": [
                "We hereby certify that the project work entitled **\"Difficulty-Aware Dynamic Computation and Speculative Survival Depth Routing in Vision Transformers\"** in partial fulfillment of the requirements for the award of the Degree of **BACHELOR OF TECHNOLOGY** in COMPUTER SCIENCE AND ENGINEERING with specialization in Artificial Intelligence and Machine Learning, submitted to the School of Computer Science, UPES, Dehradun, is an authentic record of our research work carried out during the period from **August, 2026** to **December, 2026** under the supervision of **Dr. Vidyanand Mishra, Department of Computer Science, School of Computer Science, UPES**.",
                "The matter presented in this report has not been submitted by us for the award of any other degree or diploma of this or any other University. All experimental metrics, statistical hypothesis tests, and computational analyses reported herein are strictly grounded in the executed Google Colab research notebooks and verified experimental artifacts contained in the project repository.",
            ],
            "students": STUDENTS,
            "cert_line": "This is to certify that the above statement made by the candidates is correct to the best of my knowledge.",
            "year": "2026",
            "guide": "Dr. Vidyanand Mishra",
        },
        {
            "type": "acknowledgement",
            "title": "Acknowledgement",
            "paragraphs": [
                "We wish to express our deep gratitude to our project mentor, **Dr. Vidyanand Mishra**, for his continuous guidance, critical methodological feedback, and constant encouragement throughout this research project. His insistence on scaling beyond coarse low-resolution datasets, enforcing zero-leakage experimental splits, validating claims through paired statistical testing, and evaluating safety in clinical medical imaging shaped every architectural iteration reported in this work.",
                "We sincerely thank the Cluster Head and faculty members of the School of Computer Science, UPES, Dehradun, for their academic support and constructive reviews during mid-semester and final evaluations. We are also grateful to the Dean, School of Computer Science, UPES, and our Course and Activity Coordinators for providing the academic environment and structured milestones necessary to complete this project.",
                "Finally, we thank our peers for their constructive discussions and our parents for their unwavering encouragement and support throughout our undergraduate studies.",
            ],
            "students": STUDENTS,
        },
        {
            "type": "abstract",
            "paragraphs": [
                "Standard Vision Transformers (ViTs) execute a fixed sequence of self-attention and feed-forward blocks for every input image, expending identical floating-point operations (FLOPs) on visually simple, canonical inputs and on cluttered, ambiguous, or fine-grained inputs. This uniform-depth execution wastes substantial compute and can even degrade generalization on domain-shifted data through deep-layer overthinking. This technical report presents an end-to-end empirical and algorithmic investigation of **Difficulty-Aware Dynamic Computation and Speculative Survival Depth Routing (SKDR-ViT)** implemented across seven Google Colab research notebooks and supporting Python verification modules spanning four benchmarks: **CIFAR-10**, **CIFAR-100**, **PathMNIST-224** (colorectal cancer histopathology), and **DermaMNIST-224** (HAM10000 pigmented skin lesion dermoscopy), totaling **291,152 multi-depth profiling observations**.",
                "We enforce a strict **Early Information Boundary** at Transformer Depth 2 (18.58%–20.15% of full backbone FLOPs) and define ground-truth required depth (`d*`) via a **Monotonic Stabilization Target Rule** that isolates full-model misclassifications and eliminates transient non-monotonic oscillations. On CIFAR-10 (10-block `ReferenceViT`, 10,000 test images, 80.27% full accuracy), a 2-layer **Learned MLP** on 192-dimensional Depth-2 `[CLS]` tokens achieves **47.55% exact depth accuracy** and **60.10% FLOP savings**, decisively outperforming scalar Prediction Margin (40.17%; McNemar chi2 = 38.53, p = 5.40e-10). Scaling to fine-grained CIFAR-100 (12-block `MultiExitViT`, 20,000 unseen images, 88.06% full accuracy), single scalar heuristics collapse below the 22.94% modal prior, whereas combined Depth-2 estimators (**Stacked Meta-Ensemble**: 30.02% exact accuracy; **Safety-Conservative consensus**: 25.93% underestimation, 76.65% accuracy retained) improve routing quality.",
                "Crucially, honest unfiltered evaluation across all 3,000 unseen CIFAR-100 test images reveals that all open-loop Depth-2 discrete-depth routers suffer severe end-to-end Top-1 accuracy drops (55.93%–70.03% vs. 88.23% Full D12) due to irreversible early underestimation and backbone feature procrastination. To overcome this, we design **SKDR-ViT**, integrating: (1) **Anti-Procrastination Stop-Gradient Self-Distillation** (raising CIFAR-100 Depth-4 accuracy from 39.47% to 62.96% and Oracle FLOP savings from 44.76% to 60.00%), (2) a **four-way Depth-2 feature ablation** proving that a lean `(192 + C + 10)D` Hybrid CLS+Logits+Uncertainty representation (test survival BCE 0.4977, exact `d*` 45.97%) outperforms raw 220D token kinematics (BCE 0.5008), and (3) a **Multi-Label Survival Curve Estimator** paired with **Per-Depth Logistic Reliability Calibration** and **Zero-Waste Speculative Course Correction**. On the independent 50-patient external hospital cohort of PathMNIST-224 (`N = 7,180`), `SKDR-ViT Clinical Ultra-Safe` achieves **95.72% accuracy** (+0.91% above Full D12's 94.82%), lowers malignant false-negative rate from 7.19% to 6.89%, and cuts **61.38% real FLOPs** while mitigating cross-hospital overthinking on smooth muscle (+13.68%). On the imbalanced DermaMNIST-224 skin cancer benchmark (`N = 2,005`), validation-OOF-tuned `SKDR-ViT` achieves **86.28% accuracy** and **70.85% melanoma recall** while saving **58.70% real FLOPs**, automatically allocating ~2x deeper computation to malignant lesions (6.56–7.05 blocks) than benign melanocytic nevi (3.54 blocks).",
            ],
            "keywords": "Vision Transformer, Adaptive Computation, Early Exit, Self-Distillation, Survival Analysis, Speculative Routing, Computational Pathology, Dermoscopy, FLOPs Reduction.",
        },
        {"type": "toc"},
        {"type": "lof"},
        {"type": "lot"},
    ]

    body = [
        # =====================================================================
        # CHAPTER 1: INTRODUCTION
        # =====================================================================
        {"type": "chapter", "label": "Chapter 1", "title": "Introduction", "toc_title": "Chapter 1: Introduction"},

        {"type": "h2", "title": "1.1 Background and Evolution of Vision Transformers"},
        {"type": "p", "text": "Vision Transformers (ViTs) have transformed visual recognition by replacing the local inductive biases of Convolutional Neural Networks (CNNs) with global Multi-Head Self-Attention (MHSA) across non-overlapping image patch tokens [1]. Following Dosovitskiy et al. [1], a standard ViT partitions an input RGB image into fixed-size patches, linearly projects each patch into an embedding space of dimension `D`, prepends a learnable classification token (`[CLS]`), adds positional encodings, and passes the resulting token sequence through `L` stacked Pre-LayerNorm Transformer blocks. Because every attention layer computes pairwise interactions across all `N` tokens, a ViT's representational power scales reliably with dataset size and pretraining depth."},
        {"type": "p", "text": "Despite strong accuracy on natural and medical imaging benchmarks, standard ViTs operate as **static-depth computation graphs**: every input image traverses all `L` blocks (e.g., `L = 10` or `L = 12`) regardless of visual complexity. In real-world image streams, however, sample difficulty is highly non-uniform. An uncluttered, high-contrast object—or an empty glass background tile in a digital pathology whole-slide scan—contains clear discriminative cues within the earliest 2 to 4 Transformer blocks. Conversely, occluded natural scenes, fine-grained categories with subtle inter-class boundaries, or malignant tumor-stroma microenvironments require deep hierarchical attention across 8 to 12 blocks. Executing identical depth on every sample wastes floating-point operations (FLOPs), inflates energy consumption, and exposes simpler samples to deep-layer overfitting, a phenomenon known in the dynamic-network literature as **overthinking** [3]."},

        {"type": "h2", "title": "1.2 Problem Statement"},
        {"type": "p", "text": "Designing a scientifically sound adaptive-depth Vision Transformer raises four coupled technical challenges that this research systematically investigates and resolves across seven Google Colab notebooks:"},
        {"type": "bullets", "items": [
            "**Ill-Defined Early-Exit Targets (Non-Monotonicity):** Intermediate classifier predictions do not always progress monotonically with depth; a shallow exit can guess the correct class by chance and later flip to an incorrect class before recovering. Naive first-correct-depth targets corrupt router supervision.",
            "**The Early Information Boundary & Scalar Bottleneck:** To save computation upfront, a difficulty router must estimate required depth early (strictly at Depth 2, <=20% of full cost). Simple 1D heuristics (Confidence, Entropy, Prediction Margin) compress rich latent geometry into a single scalar and fail as class granularity increases from 10 to 100 classes.",
            "**Open-Loop Underestimation Hazard:** Even high-capacity neural routers trained with symmetric multi-class Cross-Entropy on discrete required depths underestimate true depth on 37%–43% of images. In an open-loop system with no runtime verification, premature exit permanently degrades end-to-end Top-1 accuracy and increases critical false-negative rates in oncology screening.",
            "**Backbone Feature Procrastination:** Standard ViTs trained solely with final-block supervision delay semantic abstraction until blocks 10–12 (for example, non-distilled ViT-Tiny reaches only 39.47% at Depth 4 and 55.49% at Depth 6 on CIFAR-100), capping theoretical FLOP savings regardless of router quality.",
        ]},

        {"type": "h2", "title": "1.3 Research Objectives"},
        {"type": "p", "text": "The main objective of this project is to design, implement, and rigorously validate an adaptive-depth Vision Transformer framework capable of predicting and executing instance-dependent Transformer depth with verified FLOP savings and high clinical safety. This main objective decomposes into six concrete sub-objectives realized across the codebase:"},
        {"type": "bullets", "items": [
            "**SO-1 (Multi-Depth Profiling & Stabilization):** Construct deterministic multi-exit ViT backbones (`ReferenceViT`, `MultiExitViT`, `SKDRMultiExitViT`) and derive zero-leakage multi-depth computational profiles with ground-truth stabilized required depth (`d*`).",
            "**SO-2 (Single vs. Combined Depth-2 Estimator Benchmarking):** Evaluate five single estimators (Confidence, Entropy, Margin, Feature-Based Logistic Regression, Learned MLP) on CIFAR-10 and benchmark them against four combined early estimators on 100-class CIFAR-100.",
            "**SO-3 (Forensic Statistical Validation):** Eliminate small-sample artifacts by scaling profiling sets to 10,000–20,000 unseen images and applying paired McNemar tests, Wilson 95% confidence intervals, and paired t-tests.",
            "**SO-4 (Anti-Procrastination Self-Distillation):** Implement stop-gradient knowledge distillation from Depth 12 into intermediate exits `[2, 4, 6, 8, 10]` to unlock shallow-depth accuracy without destabilizing training.",
            "**SO-5 (Speculative Survival Depth Routing & Ablation):** Replace open-loop discrete depth classification with a multi-label correctness survival curve estimator, per-depth logistic reliability calibrators, and zero-waste speculative course correction (`SKDR-ViT`), while empirically ablating Block `0->1->2` kinematic features against lean hybrid descriptors.",
            "**SO-6 (Clinical Medical Imaging Validation):** Validate `SKDR-ViT` under strict patient-cohort isolation on two real-world medical imaging datasets—`PathMNIST-224` (107,180 colon histopathology patches with an external 50-patient hospital test cohort) and `DermaMNIST-224` (10,015 imbalanced skin cancer dermoscopy images)—measuring malignant sensitivity, false-negative rate, and per-class adaptive depth.",
        ]},

        {"type": "h2", "title": "1.4 Scope of the Research"},
        {"type": "p", "text": "The scope of this technical report is strictly bounded to the seven Google Colab research notebooks (`Google_Colab_*.ipynb`), their companion Python research library (`src/`), experimental benchmark and audit scripts (`scripts/`, `audit/`), YAML configuration (`configs/default_config.yaml`), and saved experimental data artifacts (`dynamic_vit_results/`, `cifar 100/`, `cifar 100_sdkr/`, `pathmnist224/`, `DermaMNIST-224/`, and `results/`). All computational cost evaluations follow exact deterministic analytical FLOP accounting (`1 MAC = 2 FLOPs`), explicitly charging patch embedding, executed Transformer blocks, classification heads, neural router forward passes, and any rejected speculative verification checks. Hardware-specific wall-clock CUDA kernel batching for heterogeneous exit depths is analyzed as a limitation and future research direction rather than claimed as implemented."},

        {"type": "h2", "title": "1.5 Organization of the Report"},
        {"type": "p", "text": "Chapter 2 reviews Vision Transformers, dynamic early-exit networks, knowledge distillation, and system analysis contrasting open-loop routers against `SKDR-ViT`. Chapter 3 presents the four-stage cross-notebook architecture, analytical FLOP equations, and zero-leakage methodology. Chapter 4 details all four datasets and preprocessing pipelines. Chapter 5 formalizes the nine Depth-2 estimators and the three architectural pillars of `SKDR-ViT`. Chapter 6 describes the Colab experimental environment, code-level implementation details, and statistical test methodology. Chapter 7 presents complete quantitative results, comparative analyses, and discussion across all four stages. Chapter 8 summarizes limitations, conclusions, and future research directions, followed by References and Appendices A–B."},

        # =====================================================================
        # CHAPTER 2: LITERATURE REVIEW & SYSTEM ANALYSIS
        # =====================================================================
        {"type": "chapter", "label": "Chapter 2", "title": "Literature Review and System Analysis", "toc_title": "Chapter 2: Literature Review and System Analysis"},

        {"type": "h2", "title": "2.1 Vision Transformers and Self-Attention Scaling"},
        {"type": "p", "text": "Introduced by Dosovitskiy et al. [1], the Vision Transformer (ViT) treats an image of spatial size `H x W` as a sequence of `P = (H/p) * (W/p)` flattened patches plus one learnable `[CLS]` token (`N = P + 1`). Each Transformer block applies Pre-LayerNorm, Multi-Head Self-Attention (MHSA), residual skip addition, a second LayerNorm, and a two-layer GELU Feed-Forward Network (MLP) with expansion ratio 4. Unlike convolutional layers whose FLOPs scale linearly with spatial area under small receptive fields, MHSA incurs `O(N^2 * D + N * D^2)` complexity per block. For `vit_tiny_patch16_224` (`H = W = 224`, `p = 16`, `N = 197`, `D = 192`, `h = 3`, `MLP = 768`) [15, 20], each Transformer block executes approximately **204.83 MFLOPs**, bringing a 12-block forward pass to **2,515.75 MFLOPs** (100 classes). Touvron et al. [20] (DeiT) demonstrated that compact ViT-Tiny backbones pretrained on ImageNet transfer effectively to downstream fine-grained domains, making `vit_tiny_patch16_224` an ideal backbone for studying compute-elastic inference."},

        {"type": "h2", "title": "2.2 Dynamic Neural Networks and Multi-Exit Architectures"},
        {"type": "p", "text": "Adaptive computation methods reduce inference cost by tailoring network execution to each input instance. Early CNN work such as **BranchyNet** [2] attached auxiliary exit classifiers to intermediate feature maps and exited whenever predictive entropy fell below a fixed threshold. **Shallow-Deep Networks (SDN)** [3] systematically documented the **overthinking** problem—showing that deep networks frequently reach the correct prediction at intermediate layers only to flip to an incorrect prediction at the final layer—and demonstrated that intermediate exits can simultaneously save FLOPs and improve accuracy."},
        {"type": "p", "text": "In Transformer architectures, dynamic computation has evolved along two orthogonal axes: (1) **token-axis pruning**, exemplified by **DynamicViT** [6], which progressively drops uninformative spatial patch tokens using lightweight prediction modules while executing all 12 blocks; and (2) **depth-axis early exiting**, exemplified by **DeeBERT** [5], **PABEE** (Patience-Based Early Exiting) [4], and multi-exit ViTs [7]. Depth-axis early exiting is particularly attractive for hardware portability because every executed block retains standard dense tensor shapes `(B, N, D)`. However, conventional sequential early-exit methods evaluate an auxiliary classification head at every block, accumulate uncalibrated confidence heuristics across layers, or suffer from backbone procrastination when shallow layers are trained only on frozen backbones."},

        {"type": "h2", "title": "2.3 Knowledge Distillation, Calibration, and Survival Modeling"},
        {"type": "p", "text": "Hinton et al. [8] established Knowledge Distillation (KD), showing that training a student classifier to match a teacher's temperature-scaled softmax distribution transfers dark knowledge regarding inter-class similarities. **Self-Distillation** (*Be Your Own Teacher*, Zhang et al. [9]) adapts KD internally within a single multi-exit network, using the deepest layer as a teacher for shallow exit branches. Applying a **stop-gradient (`detach()`)** to the Depth-12 teacher logits prevents noisy shallow-layer gradients from corrupting the teacher probability target while forcing early Transformer blocks to build discriminative representations much sooner."},
        {"type": "p", "text": "A second foundational pillar is probability calibration. Guo et al. [10] showed that modern neural networks produce systematically miscalibrated raw softmax confidences, especially under label smoothing or cross-depth architectural differences. Because Depth-2 and Depth-10 heads exhibit completely different confidence distributions, comparing raw confidence against a single global threshold leads to inconsistent risk across depths. Fitting per-depth logistic reliability calibrators (`Platt-style` multivariate calibration over `[Confidence, Margin, Entropy]`) maps heterogeneous exit scores onto a unified probability-of-correctness scale. Finally, casting early-exit depth selection as **multi-label correctness survival curve prediction**—estimating `S(d | x_2) = P(ViT correct at depth d | Depth-2 state)` across all candidate depths simultaneously—respects the cumulative ordinal structure of depth rather than treating depths as independent nominal classes."},

        {"type": "h2", "title": "2.4 System Analysis: Existing Approaches vs. Proposed SKDR-ViT"},
        {"type": "p", "text": "Table 2.1 contrasts the four architectural paradigms evaluated during this research: static full-depth ViTs, sequential threshold early-exit networks, open-loop Depth-2 discrete routers (Stages 1–2 of our project), and our proposed **SKDR-ViT** architecture (Stages 3–4)."},
        {
            "type": "table",
            "number": "Table 2.1",
            "caption": "System Analysis Comparing Static ViT, Sequential Early Exit, Open-Loop Depth-2 Routing, and Proposed SKDR-ViT.",
            "headers": ["Dimension", "Static Full ViT", "Sequential Early Exit", "Open-Loop Depth-2 Router (Stages 1–2)", "Proposed SKDR-ViT (Stages 3–4)"],
            "col_fracs": [0.16, 0.19, 0.21, 0.22, 0.22],
            "aligns": ["L", "L", "L", "L", "L"],
            "font_size": 7.4,
            "rows": [
                ["**Execution Depth**", "Fixed `L = 10` or `12` blocks for every image", "Evaluates exit head sequentially at every depth", "Predicts single depth `d_hat` at Depth 2; jumps blindly", "Speculates `d1` at Depth 2; verifies calibrated `R(d1)`"],
                ["**Backbone Training**", "Final-block CE only (causes procrastination)", "Often frozen backbone or unweighted multi-exit", "Frozen backbone + Phase B exit calibration", "Stop-gradient self-distillation (`T=3, alpha=0.5`)"],
                ["**Underestimation Recovery**", "None needed (0% underest, 0% FLOP saved)", "Partial (depends on uncalibrated raw entropy)", "None (37%–43% underest; severe Top-1 loss)", "Real-time catch via zero-waste token continuation to `d2`/D12"],
                ["**Router Supervision**", "N/A", "Manual heuristic threshold tuning", "Multi-class CE on valid `d*` only (excludes failures)", "Multi-label BCE survival curve on ALL unfiltered images"],
                ["**FLOP Accounting**", "100% static cost", "All blocks + every intermediate exit head", "Executed blocks + Depth-2 router overhead", "Executed blocks + D2 router + rejected check heads (`0.003–0.039` MF)"],
            ],
        },

        # =====================================================================
        # CHAPTER 3: SYSTEM ARCHITECTURE & RESEARCH METHODOLOGY
        # =====================================================================
        {"type": "chapter", "label": "Chapter 3", "title": "System Architecture and Research Methodology", "toc_title": "Chapter 3: System Architecture and Research Methodology"},

        {"type": "h2", "title": "3.1 Multi-Stage Cross-Notebook Research Methodology"},
        {"type": "p", "text": "The research codebase is structured as an iterative, hypothesis-driven experimental pipeline spanning **seven self-contained Google Colab notebooks** (plus two byte-identical archived copies under `notebooks/` and one output-preserved executed copy under `pathmnist224/`) backed by a modular Python library (`src/`) and local forensic audit scripts (`scripts/`, `audit/`). Rather than jumping immediately to complex routing heuristics, each stage diagnosed empirical bottlenecks in the preceding stage and verified improvements under strict zero-leakage protocols. Figure 3.1 illustrates the complete four-stage architectural progression, and Table 3.1 catalogs all seven Colab notebooks and their inter-dependencies."},
        {
            "type": "figure",
            "number": "Figure 3.1",
            "caption": "Four-stage cross-notebook research architecture showing the progression from CIFAR-10 proof-of-concept to fine-grained CIFAR-100, 3-pillar SKDR-ViT, and clinical medical imaging validation.",
            "path": os.path.join(DIAG, "fig1_research_progression_arch.png"),
            "width_frac": 0.98,
            "max_height_in": 3.8,
        },
        {
            "type": "table",
            "number": "Table 3.1",
            "caption": "Cross-Notebook Technical Inventory of All Seven Google Colab Notebooks Inspected in the Codebase.",
            "headers": ["ID", "Colab Notebook File", "Stage & Dataset", "Core Architecture & Objective", "Primary Saved Artifacts"],
            "col_fracs": [0.06, 0.28, 0.16, 0.28, 0.22],
            "aligns": ["C", "L", "L", "L", "L"],
            "font_size": 7.2,
            "rows": [
                ["**NB-1**", "`Google_Colab_Dynamic_ViT_CIFAR10.ipynb`", "Stage 1A: CIFAR-10 (32x32, 10 cls)", "10-block `ReferenceViT` from scratch; single-pass profiling `[2,4,6,8,10]` on 10k test images (50k rows).", "`reference_vit.pt`, `computational_profiles.parquet`, `early_features_depth2.pt`"],
                ["**NB-2**", "`Google_Colab_Difficulty_Estimators_50k.ipynb`", "Stage 1B: CIFAR-10 (50k obs)", "Stabilization target rule `d*`; benchmarks 5 single Depth-2 estimators on 8,027 valid targets (`N=1,205` test) + McNemar test.", "`estimator_benchmark_results.csv`, `audit/recomputed_metrics_10k.csv`"],
                ["**NB-3**", "`Google_Colab_Dynamic_ViT_CIFAR100.ipynb`", "Stage 2A: CIFAR-100 (224x224, 100 cls)", "12-block pretrained `MultiExitViT` (`vit_tiny_patch16_224`); 2-phase training (40k) + 20k unseen profiling (120k rows).", "`reference_vit_cifar100.pt`, `cifar100_computational_profiles.parquet`, `cifar100_early_features_depth2.pt`"],
                ["**NB-4**", "`Google_Colab_CIFAR100_Estimators_Benchmark.ipynb`", "Stage 2B: CIFAR-100 (120k obs)", "Benchmarks 5 single vs. 4 combined Depth-2 estimators (`N=2,642` test) + SLSQP stacking + cross-dataset CIFAR-10 comparison.", "`cifar100_estimator_benchmark_results.csv`, `cifar100_statistical_tests.csv`"],
                ["**NB-5**", "`Google_Colab_SKDR_ViT_CIFAR100.ipynb`", "Stage 3: CIFAR-100 SKDR-ViT", "Full 3-pillar `SKDRMultiExitViT`: stop-gradient self-distillation, Block `0->1->2` kinematics (`522D`), survival router + speculative catch (`N=3,000` unfiltered).", "`skdr_distilled_vit_cifar100.pt`, `skdr_computational_profiles.parquet`, `skdr_kinematic_features_depth2.pt`, `skdr_vit_full_results.csv`"],
                ["**NB-6**", "`Google_Colab_SKDR_ViT_PathMNIST224.ipynb` (+ executed copy in `pathmnist224/`)", "Stage 4A: PathMNIST-224 (107k patches)", "`SKDRMedicalViT` + lean `211D` survival router on 89,996 train / 10,004 val / 7,180 external 50-patient hospital test (`CRC-VAL-HE-7K`).", "`skdr_distilled_vit_pathmnist224.pt`, `skdr_router_bundle_pathmnist224.pt`, `pathmnist_skdr_benchmark_results.csv`, `pathmnist_per_tissue_routing.csv`"],
                ["**NB-7**", "`Google_Colab_SKDR_ViT_DermaMNIST224.ipynb`", "Stage 4B: DermaMNIST-224 (10k images)", "Class-weighted `SKDRDermaViT` + 5-fold OOF val calibration of `209D` survival router on 7,007 train / 1,003 val / 2,005 official test.", "`skdr_distilled_vit_dermamnist224.pt`, `skdr_router_bundle_dermamnist224.pt`, `dermamnist_skdr_benchmark_results.csv`, `dermamnist_per_lesion_routing.csv`"],
            ],
        },

        {"type": "h2", "title": "3.2 Vision Transformer Backbone Architectures"},
        {"type": "p", "text": "Two distinct Vision Transformer backbone families are implemented across the notebooks, sharing the same embedding width (`D = 192`), attention head count (`h = 3`, head dimension `D_h = 64`), and MLP expansion factor (`4x`, hidden width `768`):"},
        {"type": "bullets", "items": [
            "**Custom 10-Block `ReferenceViT` (NB-1 & `src/model.py`):** Designed for native `32 x 32` CIFAR-10 images with `4 x 4` patch convolutions (`8 x 8 = 64` patches + 1 `[CLS]` = `65` tokens). Evaluated at depths `D = {2, 4, 6, 8, 10}`. Importantly, `ReferenceViT` probes intermediate depths through the **shared final** `LayerNorm(192) -> Linear(192, 10)` classification head without dedicated per-depth linear adapters.",
            "**Pretrained 12-Block `MultiExitViT` / `SKDRMultiExitViT` / `SKDRMedicalViT` / `SKDRDermaViT` (NB-3, NB-5, NB-6, NB-7):** Wraps ImageNet-pretrained `timm` `vit_tiny_patch16_224` (`224 x 224` input, `16 x 16` patches -> `14 x 14 = 196` patches + 1 `[CLS]` = `197` tokens, 12 blocks). Dedicated lightweight exit probes (`LayerNorm(192) -> Linear(192, C)`) are attached to intermediate depths `[2, 4, 6, 8, 10]` via `nn.ModuleDict`, while Depth 12 uses the backbone's native `backbone.norm` and `backbone.forward_head`. Every `224 x 224` notebook enforces an explicit numerical equivalence assertion (`torch.allclose(backbone(dummy), forward_depths(dummy)[12], atol=1e-5)`) before training begins.",
        ]},

        {"type": "h2", "title": "3.3 Exact Deterministic Analytical FLOP Accounting"},
        {"type": "p", "text": "To ensure hardware-independent, reproducible compute accounting across CPU and GPU runtimes, all notebooks and `src/utils.py` compute analytical FLOPs using the standard convention **`1 Multiply-Accumulate (MAC) = 2 FLOPs`**. For an image of size `H x H`, patch size `p`, `C_in = 3` channels, `P = (H/p)^2` patches, sequence length `N = P + 1`, embedding dimension `D`, `h` heads (`D_h = D/h`), MLP hidden dimension `M = 4D`, and `C` output classes, total FLOPs at executed depth `d` are formulated as:"},
        {"type": "equation", "text": "FLOPs_patch = 2 * (C_in * p^2) * D * P", "number": "3.1"},
        {"type": "equation", "text": "FLOPs_block = 6*N*D + 8*N*D^2 + 4*h*N^2*D_h + 3*h*N^2 + 4*N*D*M + N*M", "number": "3.2"},
        {"type": "equation", "text": "FLOPs_head(C) = 2*D + 2*D*C,      FLOPs_ViT(d) = FLOPs_patch + d * FLOPs_block + FLOPs_head(C)", "number": "3.3"},
        {"type": "p", "text": "For `SKDR-ViT`, honest end-to-end accounting strictly charges every auxiliary operation executed at inference time—never reporting free routing:"},
        {"type": "equation", "text": "FLOPs_SKDR(x) = FLOPs_ViT(d_final) + FLOPs_router + N_miss(x) * FLOPs_head(C)", "number": "3.4"},
        {"type": "p", "text": "where `FLOPs_router` accounts for the Depth-2 neural survival MLP (`2 * (d_in * 256 + 256 * 128 + 128 * 6)` FLOPs) plus the mandatory Depth-2 exit head evaluation (and `+0.075` MFLOPs for exact 3-head `[CLS]` attention extraction in NB-5's 522D variant), and `N_miss(x) in {0, 1, 2}` counts the number of rejected speculative verification checks. Note one subtle implementation nuance discovered during codebase inspection: `src/utils.py` computes exact `FLOPs_ViT` for CIFAR-10 (`123.01` to `610.34` MFLOPs, yielding 60.10% MLP savings), whereas the simplified NB-1/NB-2 notebook table uses a linear proportional map (`122.07` to `610.36` MFLOPs, yielding 60.22% MLP savings—a 0.12% accounting difference due to amortizing the 1.18 MFLOP patch embedding). All `224 x 224` notebooks (NB-3 through NB-7) call `compute_analytical_flops()` directly so `467.49` MFLOPs (100 classes) / `467.46` MFLOPs (7–9 classes) at Depth 2 and `2,515.75` / `2,515.72` MFLOPs at Depth 12 match `src/utils.py` identically."},

        {"type": "h2", "title": "3.4 Early Information Boundary and Monotonic Stabilization Target Rule"},
        {"type": "p", "text": "All difficulty estimators and survival routers obey the **Early Information Boundary (`d_early = 2`)**: decisions are permitted to read only tensors, logits, and uncertainty signals produced within Blocks 1–2 (`18.58%` of full 12-block cost at `224 x 224`; `20.15%` of full 10-block cost at `32 x 32`). No information from Blocks 3 through 12 may enter the upfront router."},
        {"type": "p", "text": "To assign an unambiguous ground-truth required depth `d*` from an image's multi-depth profile `{y_hat_d}_{d in D}` with true class `y` and maximum depth `d_max`, `src/targets/reference_depth.py` and NB-2/NB-3/NB-6/NB-7 enforce the **Monotonic Stabilization Target Rule**:"},
        {"type": "equation", "text": "d*(x) = min { d in D : for all d' in D with d' >= d,  y_hat_{d'}(x) = y_hat_{d_max}(x) = y }   if y_hat_{d_max}(x) = y,  else NaN", "number": "3.5"},
        {"type": "p", "text": "Images where the full-depth model is incorrect (`full_model_correct = 0`) have no valid stabilization depth and receive `d* = NaN`. In Stages 1–2 (supervised discrete depth classification), `NaN` samples are excluded from depth-classifier training to avoid forcing arbitrary depth labels on unsolvable inputs. Critically, in Stages 3–4 (`SKDR-ViT`), **zero oracle filtering is applied during end-to-end router training or test evaluation**: both `SurvivalDepthEstimator` training and final Top-1 accuracy / clinical sensitivity benchmarks include **100% of unseen test images**, including full-model failures."},

        {"type": "h2", "title": "3.5 Zero-Leakage Data Partitioning Protocols"},
        {"type": "p", "text": "Every notebook fixes `SEED = 42` across Python, NumPy, and PyTorch and strictly separates backbone training, router training, threshold/meta-ensemble tuning, and final test evaluation:"},
        {"type": "bullets", "items": [
            "**CIFAR-10 (NB-1/NB-2):** Backbone trained on 50,000 official train images; 10,000 official test images profiled; 8,027 valid targets split stratified 70/15/15 (`5,618` Train / `1,204` Val / `1,205` Test).",
            "**CIFAR-100 (NB-3/NB-4/NB-5):** 50,000 official train split stratified into `40,000` backbone train (`400`/class) and `10,000` held-out clean evaluation images (`full_train_eval`, separate dataset instance with zero train augmentation leakage), concatenated with `10,000` official test = **`20,000` strictly unseen images**. Stage 2B splits the 17,612 valid targets 70/15/15 (`12,328 / 2,642 / 2,642`); Stage 3 splits ALL 20,000 unfiltered images 70/15/15 (`14,000 / 3,000 / 3,000`).",
            "**PathMNIST-224 (NB-6):** Strict patient-cohort isolation: `89,996` train patches train the backbone; `10,004` unseen `val` patches split 70/30 into `7,002` router train and `3,002` budget tuning; final evaluation occurs strictly once on the **`7,180` independent 50-patient external hospital cohort (`CRC-VAL-HE-7K`)**.",
            "**DermaMNIST-224 (NB-7):** Official HAM10000 splits: `7,007` train images train the backbone; `1,003` unseen `val` images use **5-Fold Stratified Out-of-Fold (OOF) Cross-Validation** to tune `(tau, gamma)` with zero leakage before refitting the router on all 1,003 `val` images and scoring the **`2,005` official untouched test images** once.",
        ]},

        # =====================================================================
        # CHAPTER 4: DATASETS AND DATA PREPROCESSING
        # =====================================================================
        {"type": "chapter", "label": "Chapter 4", "title": "Datasets and Data Preprocessing", "toc_title": "Chapter 4: Datasets and Data Preprocessing"},

        {"type": "h2", "title": "4.1 CIFAR-10 (Stage 1 Proof-of-Concept & Pilot Audit)"},
        {"type": "p", "text": "CIFAR-10 [11] comprises 60,000 `32 x 32` RGB natural images evenly distributed across 10 coarse object categories (50,000 train, 10,000 test). Training preprocessing applies `RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`, tensor conversion, and channel normalization (`mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)`). Evaluation uses deterministic normalization only. During the project's early prototype phase (`configs/default_config.yaml`), a 100-image balanced subset (`10` images/class x 5 depths = `500` rows) was profiled; forensic auditing (`audit/FINAL_AUDIT_REPORT.md`) proved this pilot had only `13` valid test images and catastrophic statistical variance, motivating the full 10,000-image (`50,000`-row) Colab profiling benchmark in NB-1 and NB-2."},

        {"type": "h2", "title": "4.2 CIFAR-100 at 224 x 224 Resolution (Stages 2 & 3)"},
        {"type": "p", "text": "To address the low visual complexity of 10-class `32 x 32` imagery, NB-3 and NB-5 scale to **CIFAR-100** [11] (100 fine-grained object categories, 600 images per class). Images are upsampled via bicubic interpolation (`InterpolationMode.BICUBIC`) to `224 x 224` to match ImageNet-pretrained `vit_tiny_patch16_224` patch geometry (`16 x 16` patches) and normalized with ImageNet statistics (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). Backbone training (40,000 images) adds `RandomCrop(224, padding=16)` and `RandomHorizontalFlip()`; profiling (20,000 strictly unseen images x 6 depths = **120,000 rows**) applies purely deterministic bicubic resize and normalization. Both non-distilled (NB-3) and self-distilled (NB-5) runs share the exact same `SEED = 42` train/unseen split for controlled comparison."},

        {"type": "h2", "title": "4.3 PathMNIST-224: Colorectal Cancer Histopathology (Stage 4A)"},
        {"type": "p", "text": "**PathMNIST-224** [12, 14] is derived from the NCT-CRC-HE-100K (86-patient training cohort) and CRC-VAL-HE-7K (50-patient independent external hospital validation cohort) datasets introduced by Kather et al. (*PLOS Medicine*, 2019) [12], distributed via MedMNIST v2 [14]. It contains **107,180 real `224 x 224` RGB Hematoxylin & Eosin (H&E) stained colorectal biopsy patches** across **9 tissue classes**: `0: adipose`, `1: background` (empty slide glass), `2: debris`, `3: lymphocytes`, `4: mucus`, `5: smooth muscle`, `6: normal colon mucosa`, `7: cancer-associated stroma` **[Malignant / Critical]**, and `8: colorectal adenocarcinoma epithelium` **[Malignant / Critical]**."},
        {"type": "p", "text": "NB-6 loads native `224 x 224` splits via Arrow memory-mapped HuggingFace CDN (`danjacobellis/pathmnist_224`) with an automatic fallback to `medmnist` `size=128` (`mmap_mode='r'`) + bicubic resize to prevent Colab RAM OOM. Training preprocessing applies histopathology-specific orientation and stain invariance augmentations: `RandomHorizontalFlip()`, `RandomVerticalFlip()`, and `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04)` to improve cross-hospital generalization across differing H&E staining protocols. Profiling covers `10,004` unseen `val` + `7,180` external hospital test patches = **17,184 patches x 6 depths = 103,104 clinical observations**."},

        {"type": "h2", "title": "4.4 DermaMNIST-224: HAM10000 Skin Cancer Dermoscopy (Stage 4B)"},
        {"type": "p", "text": "**DermaMNIST-224** [13, 14] is derived from the HAM10000 multi-source dermatoscopic skin lesion dataset (Tschandl et al., *Scientific Data*, 2018) [13], comprising **10,015 real `224 x 224` RGB dermatoscope images** across **7 severely imbalanced diagnostic classes** (`7,007` train / `1,003` val / `2,005` official test): `0: actinic keratoses and intraepithelial carcinoma` **[Malignant]**, `1: basal cell carcinoma` **[Malignant]**, `2: benign keratosis-like lesions`, `3: dermatofibroma`, `4: melanoma` **[Malignant — Highest Clinical Risk]**, `5: melanocytic nevi` (benign moles, ~67% majority class), and `6: vascular lesions`."},
        {"type": "p", "text": "Loaded via `medmnist.DermaMNIST(size=224, mmap_mode='r')` with retry logic, training applies `RandomHorizontalFlip()`, `RandomVerticalFlip()`, `RandomRotation(20)`, and `ColorJitter(0.15, 0.15, 0.15, 0.03)`. Because benign melanocytic nevi dominate the dataset, NB-7 computes mild **inverse-power class weights** to elevate rare melanoma recall without destroying calibration:"},
        {"type": "equation", "text": "w_c_raw = (N_train / max(N_c, 1))^0.35,      w_c = w_c_raw / mean(w_raw)", "number": "4.1"},
        {"type": "p", "text": "Profiling encompasses `1,003` val + `2,005` test = `3,008` unseen dermoscopy images x 6 depths = **18,048 observations**."},

        {"type": "h2", "title": "4.5 Consolidated Dataset and Profiling Summary"},
        {
            "type": "table",
            "number": "Table 4.1",
            "caption": "Consolidated Dataset Characteristics, Partitioning, Augmentation Pipelines, and Profiling Volumes Across All Four Benchmarks.",
            "headers": ["Dataset", "Domain & Resolution", "Classes (Malignant)", "Backbone Train", "Unseen Profiled", "Depths", "Total Profile Rows", "Test Split Size (Eval Protocol)"],
            "col_fracs": [0.13, 0.17, 0.12, 0.10, 0.11, 0.10, 0.11, 0.16],
            "aligns": ["L", "L", "C", "C", "C", "C", "C", "L"],
            "font_size": 7.2,
            "rows": [
                ["**CIFAR-10** (NB-1/2)", "Natural Objects (`32x32`)", "10 (N/A)", "50,000", "10,000", "5 `[2..10]`", "50,000", "`1,205` valid (70/15/15 of 8,027)"],
                ["**CIFAR-100** (NB-3/4/5)", "Fine-Grained Natural (`224x224`)", "100 (N/A)", "40,000", "20,000", "6 `[2..12]`", "120,000 (x2 runs)", "`2,642` valid (Stage 2B) / `3,000` unfiltered (Stage 3)"],
                ["**PathMNIST-224** (NB-6)", "Colon H&E Pathology (`224x224`)", "9 (`7, 8`)", "89,996", "17,184", "6 `[2..12]`", "103,104", "`7,180` external 50-patient hospital (unfiltered)"],
                ["**DermaMNIST-224** (NB-7)", "Skin Dermoscopy (`224x224`)", "7 (`0, 1, 4`)", "7,007", "3,008", "6 `[2..12]`", "18,048", "`2,005` official untouched test (unfiltered)"],
                ["**Total**", "4 Visual Domains", "126 total", "187,003", "50,192", "5–6", "**291,152** (+120k SKDR)", "Zero train/test or patient leakage"],
            ],
        },

        # =====================================================================
        # CHAPTER 5: ALGORITHMS, DIFFICULTY ESTIMATORS & SKDR-ViT DESIGN
        # =====================================================================
        {"type": "chapter", "label": "Chapter 5", "title": "Algorithms, Difficulty Estimators, and SKDR-ViT Design", "toc_title": "Chapter 5: Algorithms, Difficulty Estimators, and SKDR-ViT Design"},

        {"type": "h2", "title": "5.1 Single Depth-2 Difficulty Estimators (Stages 1 & 2)"},
        {"type": "p", "text": "Given the Depth-2 softmax probability distribution `p^(2) = softmax(z^(2))` over `C` classes and the 192-dimensional Depth-2 `[CLS]` embedding `h_2 in R^192`, five single estimators map early state to predicted depth `d_hat in D`:"},
        {"type": "bullets", "items": [
            "**Estimator 1 — Top-1 Confidence (`C_2 = max_k p_k^(2)`):** Higher early confidence implies lower required depth (`d_hat`).",
            "**Estimator 2 — Predictive Shannon Entropy (`H_2 = -sum_k p_k^(2) log(max(p_k^(2), 1e-12))`):** Inverted monotonic signal; lower entropy implies higher certainty and lower required depth.",
            "**Estimator 3 — Prediction Margin (`M_2 = p_(1)^(2) - p_(2)^(2)`):** Difference between the top-1 and top-2 class probabilities, directly measuring class-boundary separation.",
            "**Threshold Fitting Mechanics:** For the three 1D scalars, empirical cumulative target proportions `P(d* <= d)` initialize `|D| - 1` monotonic quantile cutoffs. In NB-2 (`QuantileEstimator`), these quantiles are applied directly. In `src/estimators/{confidence,entropy,margin}.py` and NB-4 (`ScalarThresholdEstimator`), three passes of monotonic coordinate descent over 30 percentile candidates (`[5%, 95%]`) further refine the thresholds on the training split to minimize Mean Absolute Depth Error (`MADE`).",
            "**Estimator 4 — Feature-Based Linear Classifier (`FeatureBasedEstimator`):** Fits L2-regularized multinomial Logistic Regression (`C = 1.0`, `lbfgs`, `max_iter = 500–1000`, `965` params for 5 depths / `1,158` params for 6 depths) directly on `h_2 in R^192`.",
            "**Estimator 5 — Learned Neural MLP (`DepthMLP` / `LearnedMLPEstimator`):** Compact 2-hidden-layer neural network `192 -> 128 -> 64 -> |D|` with `LayerNorm`, `GELU`, and `Dropout` (`0.1–0.2`), trained with `AdamW` and `CrossEntropyLoss`, selecting the best checkpoint strictly on the validation split (~33,285 parameters).",
        ]},

        {"type": "h2", "title": "5.2 Combined Early Depth-2 Estimators (Stage 2B)"},
        {"type": "p", "text": "To test whether combining complementary Depth-2 uncertainty signals and latent features outperforms single estimators on fine-grained 100-class CIFAR-100, NB-4 and `src/estimators/combined.py` introduce four combined routers strictly inside the Depth-2 boundary:"},
        {"type": "bullets", "items": [
            "**Estimator 6 — Multi-Scalar Fusion (`MultiScalarFusionEstimator`):** Fits a `StandardScaler` + `HistGradientBoostingClassifier` (`max_iter=200`, `max_depth=4`, `lr=0.05`, `min_samples_leaf=30`, `l2_regularization=1.0`, internal early stopping) on the 3D scalar tuple `[C_2, H_2, M_2]`, capturing non-linear interactions among confidence, entropy, and margin.",
            "**Estimator 7 — Hybrid Feature+Uncertainty MLP (`HybridFeatureScalarMLP`):** Constructs a **302-dimensional** Depth-2 descriptor concatenating 192D `[CLS]` token `h_2`, 100D raw Depth-2 logits `z^(2)`, and a 10D uncertainty/norm vector `[C_2, H_2, M_2, p_(2), sum(top-5 probs), max(z^(2)), z_(1)^(2)-z_(2)^(2), logsumexp(z^(2)), ||h_2||_2, ||z^(2)||_2]`. Processed by a standardized regularized MLP (`302 -> 256 -> 128 -> 6`, `LayerNorm`, `GELU`, `Dropout(0.25/0.20)`, `AdamW wd=2e-2`, CosineAnnealingLR 60 epochs).",
            "**Estimator 8 — Stacked Meta-Ensemble (`StackedMetaEnsembleEstimator`):** Combines class-probability matrices from four diverse Depth-2 models (`Feature-Based`, `Multi-Scalar Fusion`, `Learned MLP`, `Hybrid MLP`) strictly on the **Validation split** (`N = 2,642`, zero test leakage). Uses 5-fold stratified CV inside Validation to select between SLSQP convex simplex soft-voting (minimizing validation NLL subject to `w_k >= 0, sum_k w_k = 1`) and regularized log-probability meta-logistic regression. On CIFAR-100, simplex soft-voting won (`30.05%` vs `29.45%` CV acc) with weights `[Feature: 0.0000, ScalarFus: 0.1042, MLP: 0.1524, Hybrid: 0.7434]`.",
            "**Estimator 9 — Safety-Conservative Consensus (`SafetyConservativeEnsembleEstimator`):** Risk-averse element-wise maximum rule `d_hat_safe = max(d_hat_Hybrid, d_hat_Margin)`, requiring both latent and margin signals to agree before committing to an aggressive shallow exit.",
        ]},

        {"type": "h2", "title": "5.3 Diagnosis of Open-Loop Routing Failure"},
        {"type": "p", "text": "When Stage 2B's open-loop Depth-2 estimators were evaluated honestly across **all 3,000 unfiltered unseen CIFAR-100 test images** (`scripts/evaluate_skdr_local_cifar100.py`), a critical architectural limitation emerged: despite leading exact `d*` prediction (30.02%), open-loop `Stacked Meta-Ensemble` yielded only **60.63% end-to-end Top-1 accuracy** (-27.60% below Full D12's 88.23%), and even `Safety-Conservative` reached only **70.03%** (-18.20%)—far worse than a static 10-block ViT (84.83%). Three structural causes were diagnosed: (1) symmetric Cross-Entropy over discrete `d*` penalizes safe overestimation identically to catastrophic underestimation; (2) open-loop commitment at Depth 2 provides zero runtime feedback when an image is unexpectedly ambiguous at its predicted exit; and (3) non-distilled ViTs procrastinate semantic formation until Blocks 10–12."},

        {"type": "h2", "title": "5.4 SKDR-ViT Pillar 1: Anti-Procrastination Stop-Gradient Self-Distillation"},
        {"type": "p", "text": "To eliminate shallow-layer procrastination without destabilizing deep representations, NB-5, NB-6, and NB-7 train all six exits jointly using **Stop-Gradient Self-Distillation**. Depth 12 acts as an online teacher whose temperature-scaled softmax distribution `q_12^(T) = softmax(stopgrad(z_12) / T)` supervises every intermediate exit `d in {2, 4, 6, 8, 10}` alongside ground-truth cross-entropy:"},
        {"type": "equation", "text": "L_SKDR = CE_LS(z_12, y) + sum_{d in {2,4,6,8,10}} w_d * [ (1 - alpha) * CE(z_d, y) + alpha * T^2 * KL( softmax(z_d / T) || sg(softmax(z_12 / T)) ) ]", "number": "5.1"},
        {"type": "p", "text": "All three SKDR notebooks set `T = 3.0` and `alpha = 0.5`. On CIFAR-100 (NB-5), progressive exit weights `{2: 0.15, 4: 0.25, 6: 0.35, 8: 0.45, 10: 0.55}` and `label_smoothing = 0.1` are used over 8 epochs. To reduce the modest `-1.55%` Depth-12 distillation trade-off observed on CIFAR-100, the clinical notebooks (NB-6 & NB-7) apply gentler exit weights `{2: 0.10, 4: 0.20, 6: 0.25, 8: 0.30, 10: 0.35}` and `label_smoothing = 0.05` (plus inverse-power class weights in NB-7)."},

        {"type": "h2", "title": "5.5 SKDR-ViT Pillar 2: Kinematic Trajectory vs. Lean Hybrid Depth-2 Descriptor"},
        {"type": "p", "text": "NB-5 (`SKDRMultiExitViT`) extracts a rich **522-dimensional** descriptor strictly from token states `z_0 -> z_1 -> z_2` across Blocks 1–2: (a) 192D Depth-2 `[CLS]` token `cls_2`, (b) 192D `[CLS]` token velocity `v_2 = cls_2 - cls_1`, (c) 100D Depth-2 logits, (d) 10D uncertainty/norm scalars, and (e) **28 kinematic, spatial-clutter, and attention-focus scalars**: `[CLS]` velocity/acceleration norms (`||v_2||`, `||v_2 - v_1||`), cosine drifts (`cos(cls_1, cls_2)`, `cos(cls_0, cls_2)`), `||cls_2||`, 196-patch spatial motion mean/std/cosine/variance, center `8x8` vs. border patch norm ratio (`cb_ratio`), and **exact 3-head `[CLS]` attention entropy, max weight, and top-5 mass** in Blocks 1 and 2 (`2 x 9 = 18` scalars, computed directly from `(q_cls @ k_all^T) * scale` so it remains compatible with fused SDPA kernels at only `+0.075` MFLOPs)."},
        {"type": "p", "text": "Rigorous four-way ablation (`scripts/evaluate_skdr_full_cifar100.py`, presented in Section 7.3) revealed a pivotal empirical finding: adding the 220D raw token kinematics and attention scalars (`A2` / `A4`) did **not** statistically improve survival BCE over the **302D Hybrid `[CLS] + Early Logits + 10D Uncertainty`** vector (`A3`, BCE `0.4977` vs. `0.5008`, `p = 9.82e-5` mild overfitting). Guided strictly by this evidence, NB-6 and NB-7 adopt the **lean `(192 + C + 10)D` Hybrid Survival Router** (`211D` for 9-class PathMNIST-224 at `0.1789` MFLOPs; `209D` for 7-class DermaMNIST-224 at `0.1772` MFLOPs)."},

        {"type": "h2", "title": "5.6 SKDR-ViT Pillar 3: Survival Estimation, Calibration & Zero-Waste Speculative Jump"},
        {"type": "p", "text": "Figure 5.1 illustrates the complete runtime inference flow of `SKDR-ViT` (`src/estimators/skdr.py`, NB-5, NB-6, NB-7), composed of three coupled components:"},
        {
            "type": "figure",
            "number": "Figure 5.1",
            "caption": "Detailed SKDR-ViT runtime architecture illustrating the Depth-2 early information boundary, hybrid survival curve prediction, speculative jump to d1, calibrated reliability verification, and zero-waste course correction.",
            "path": os.path.join(DIAG, "fig2_skdr_architecture.png"),
            "width_frac": 0.98,
            "max_height_in": 3.85,
        },
        {"type": "bullets", "items": [
            "**1. Multi-Label Correctness Survival Estimator (`SurvivalDepthEstimator`):** Trained on **all unfiltered training images** (including full-model failures) using `BCEWithLogitsLoss` against the binary correctness vector `c(x) in {0, 1}^6` across `[2, 4, 6, 8, 10, 12]`. Architecture: `d_in -> 256 -> 128 -> 6` (`LayerNorm`, `GELU`, `Dropout`, `AdamW`, CosineAnnealingLR 40–45 epochs). Outputs calibrated survival probabilities `S_hat(d | x_2) = sigmoid(f_theta(x_2))_d` estimating `P(ViT correct at depth d | Depth-2 state)`.",
            "**2. Per-Depth Logistic Reliability Calibrator (`DepthReliabilityCalibrator`):** For each intermediate depth `d in {2, 4, 6, 8, 10}`, fits a standardized `LogisticRegression` on `[top1_confidence, prediction_margin, entropy]` strictly on the router training split to predict `R_hat(d) = P(correct at d | u_d)` on a unified `[0, 1]` scale.",
            "**3. Speculative Jump + Zero-Waste Course Correction (`SpeculativeDepthRouter`):** At Depth 2, the router selects the earliest speculative target `d_1 = min { d : S_hat(d | x_2) >= tau }` (defaulting to D12 if none exceeds `tau`) and **jumps directly to `d_1`**, skipping all intermediate exit heads between Depth 2 and `d_1`. At `d_1`, it performs a single calibrated check: if `d_1 = 12` or `R_hat(d_1) >= gamma`, the image exits immediately (**Speculation Hit**). On a **Speculation Miss (`R_hat(d_1) < gamma`)**, existing token states `z(d_1)` are forwarded seamlessly with **zero discarded Transformer blocks** to a fallback depth `d_2`—either `penultimate` (`d_2 = max(d_1 + 1 step, D10)`) or `adaptive_stride` (`d_2 = min(d_1 + 2 steps, D12)`). If `R_hat(d_2) < gamma`, execution finishes at Depth 12. Thresholds `(tau, gamma, fallback_mode)` are grid-searched strictly on the Validation split (or 5-fold OOF Validation in NB-7) to maximize real FLOPs saved subject to a target validation accuracy-drop budget `Delta_Val <= beta`.",
        ]},

        # =====================================================================
        # CHAPTER 6: EXPERIMENTAL SETUP & IMPLEMENTATION DETAILS
        # =====================================================================
        {"type": "chapter", "label": "Chapter 6", "title": "Experimental Setup and Implementation Details", "toc_title": "Chapter 6: Experimental Setup and Implementation Details"},

        {"type": "h2", "title": "6.1 Hardware, Software Stack, and Reproducibility"},
        {"type": "p", "text": "All GPU training and multi-depth profiling notebooks were developed for Google Colaboratory CUDA runtimes (verified in the executed `pathmnist224/Google_Colab_SKDR_ViT_PathMNIST224.ipynb` logs running on an **NVIDIA Tesla T4 GPU** with `PyTorch 2.14.1+cu130`, `timm 1.0.31`, and `medmnist 3.0.2`), while local verification, ablation, and audit scripts ran on Python 3.13.4 with `PyTorch`, `scikit-learn`, `scipy`, `pandas`, `pyarrow`, and `matplotlib`. Automatic Mixed Precision (`FP16 AMP` via version-agnostic `autocast_ctx()` and `make_grad_scaler()` wrappers) accelerates `224 x 224` ViT training while probability metrics (`softmax`, `margin`, `entropy`, `KL divergence`) are explicitly cast to `FP32` (`.float()`) to prevent half-precision underflow or `NaN` entropy values. Every notebook sets `SEED = 42` across `random`, `numpy`, and `torch` and persists artifacts to Google Drive (`MyDrive/dynamic_vit_project/`)."},

        {"type": "h2", "title": "6.2 Code-Level Implementation Walkthrough"},
        {"type": "p", "text": "Key engineering patterns verified across the seven notebooks and `src/` modules include:"},
        {"type": "bullets", "items": [
            "**Vectorized Single-Pass Profiling & Target Stabilization:** Rather than running six redundant forward passes per image, `forward_depths()` / `forward_all_exits()` executes Blocks 1–12 once per batch and records intermediate `[CLS]` tokens and exit logits in pre-allocated NumPy matrices. `compute_stabilized_targets_vectorized()` computes `d*` via backward suffix stability (`np.all(stable_step[:, j:], axis=1)`) in milliseconds, verified with **0 mismatches across 30,000+ images** against the loop reference in `src/targets/reference_depth.py`.",
            "**SDPA-Compatible Attention Focus Extraction (NB-5):** Modern `timm` ViT blocks use fused `F.scaled_dot_product_attention`, which does not expose attention weights by default. `_cls_attention_focus_stats()` extracts exact 3-head `[CLS]`-to-patch attention probabilities directly via `q_cls @ k_all.transpose(-2, -1)` (only 1 query row per head -> `0.075` MFLOPs across Blocks 1–2) without disabling SDPA for the main forward pass.",
            "**Python 3.13 Multiprocessing Rescue in PathMNIST-224 (NB-6):** Inspection of the executed `pathmnist224/Google_Colab_SKDR_ViT_PathMNIST224.ipynb` revealed that during 5-epoch training on 89,996 Arrow-backed patches, Epoch 1 reached 95.9% D12 train accuracy (`793.6 s`) and Epoch 2 reached **98.5% D12 train accuracy** (`D2: 89.1%, D4: 97.2%, D6: 98.3%, D8: 98.6%, D10: 98.6%, 797.1 s`), at which point Python 3.13's `_MultiProcessingDataLoaderIter.__del__` raised `AssertionError: can only test a child process` during worker shutdown. Cell 11 cleanly rescued and saved the 98.5% checkpoint (`skdr_distilled_vit_pathmnist224.pt`) and switched loaders to `num_workers = 0`. Both the updated root NB-6 and NB-7 permanently enforce `num_workers = 0` and per-epoch checkpointing.",
            "**Pickle-Free Router Bundle Serialization (NB-6 & NB-7):** To ensure cross-version portability without fragile `scikit-learn` pickle dependencies, `skdr_router_bundle_*.pt` exports pure PyTorch state dictionaries and NumPy `float32` arrays (`scaler_mean`, `scaler_scale`, per-depth logistic `mean/scale/coef/intercept`, `tuned_configs`, `flops_map`, `router_mflops`, `head_mflops`, and `class_names`).",
        ]},
        {"type": "code", "text": "# Speculative Depth Jump + Zero-Waste Course Correction (skdr.py, NB-5/6/7)\nd1 = np.full(n, K - 1, dtype=int)\nfor j in range(K - 2, -1, -1):\n    d1[surv[:, j] >= tau] = j               # Earliest depth S(d|x2) >= tau\nhit1 = (d1 == K - 1) | (rel[rows, d1] >= gamma)  # Calibrated check at d1\nd2 = np.where(hit1, d1, np.minimum(d1 + 2, K - 1))  # adaptive_stride step\nhit2 = hit1 | (d2 == K - 1) | (rel[rows, d2] >= gamma)  # Continuation chk\nfin = np.where(hit2, d2, K - 1)             # Terminal D12 safety fallback\nfails = (~hit1).astype(int) + ((~hit1) & (~hit2)).astype(int)\ncost = flops_arr[fin] + ROUTER_MFLOPS + HEAD_MFLOPS * fails"},

        {"type": "h2", "title": "6.3 Evaluation Metrics and Statistical Hypothesis Testing"},
        {"type": "p", "text": "Experiments report multi-objective metrics covering depth prediction quality, computational efficiency, end-to-end classification fidelity, and clinical oncology safety:"},
        {"type": "bullets", "items": [
            "**Depth Prediction Metrics (Stages 1–2):** Exact Depth Accuracy (`P(d_hat = d*)`), Gain over Modal Prior (`Delta vs Mode`), Within +/-1 Depth Step (`|d_hat - d*| <= 2` blocks), Mean Absolute Depth Error (`MADE = mean(|d_hat - d*|)`), Underestimation Rate (`P(d_hat < d*)`, critical safety risk), Overestimation Rate (`P(d_hat > d*)`), and Classification Accuracy Retained on Valid Targets.",
            "**End-to-End Unfiltered Metrics (Stages 3–4):** Overall Top-1 Accuracy across 100% of unseen test images (including full-model failures), `Delta vs Full D12`, Speculative Hit Rate (`mean(hit1)`), Average Executed Blocks, Average Total MFLOPs (including router + rejected check overheads), and Real FLOPs Saved (`(1 - mean(cost) / FLOPs_D12) * 100%`).",
            "**Clinical Oncology Safety Metrics (Stage 4):** 7-Class Balanced Accuracy (macro recall) and Macro-F1 (for imbalanced HAM10000), Class-specific Tumor Recall (`Class 8` Adenocarcinoma in PathMNIST-224; `Class 4` Melanoma in DermaMNIST-224), Combined Malignant Sensitivity (`Classes 7, 8` in PathMNIST; `Classes 0, 1, 4` in DermaMNIST), Malignant False-Negative Rate (`FNR = 100% - Malignant Sensitivity`), and Per-Tissue / Per-Lesion Average Executed Blocks.",
            "**Statistical Significance Tests:** 95% **Wilson Score Confidence Intervals** for binomial accuracy proportions; **Paired McNemar's Chi-Squared Test with Edwards continuity correction** (`chi2 = (|b - c| - 1)^2 / (b + c)`) for paired accuracy and underestimation comparisons; and **Paired Two-Sided Student's t-tests** for continuous MAE and survival BCE comparisons (`alpha = 0.01`).",
        ]},

        # =====================================================================
        # CHAPTER 7: RESULTS, PERFORMANCE EVALUATION & COMPARATIVE ANALYSIS
        # =====================================================================
        {"type": "chapter", "label": "Chapter 7", "title": "Results, Performance Evaluation, and Comparative Analysis", "toc_title": "Chapter 7: Results, Performance Evaluation, and Comparative Analysis"},

        {"type": "h2", "title": "7.1 Stage 1 Results: CIFAR-10 Profiling, Forensic Audit, and 5-Estimator Benchmark"},
        {"type": "p", "text": "Evaluating the 10-block `ReferenceViT` (`checkpoints/reference_vit.pt`) across all 10,000 CIFAR-10 test images (`50,000` observations in `dynamic_vit_results/data/profiles/computational_profiles.parquet`) demonstrates smooth monotonic accuracy gains with depth: **23.79%** at Depth 2 (`123.01` MFLOPs), **59.07%** at Depth 4 (`244.85` MFLOPs), **68.48%** at Depth 6 (`366.68` MFLOPs), **74.53%** at Depth 8 (`488.51` MFLOPs), and **80.27%** at Depth 10 (`610.34` MFLOPs), while mean entropy decreases monotonically from `1.6349` to `0.4203`. Applying the Monotonic Stabilization Target Rule yields **8,027 valid targets (80.27%)** with 0 audit mismatches (`1,973` failures isolated as `NaN`), heavily concentrated at Depth 4 (**3,388 images / 42.21%** modal peak; Depth 2: `17.74%`, Depth 6: `15.76%`, Depth 8: `12.47%`, Depth 10: `11.82%`)."},
        {"type": "p", "text": "Before scaling, a forensic audit (`audit/FINAL_AUDIT_REPORT.md`) resolved an apparent rank reversal between the initial 100-image pilot (`500` rows, only `13` valid test images) and the 10,000-image benchmark (`1,205` valid test images). On the pilot set, Prediction Margin led exact accuracy by literally **one image** (`6/13 = 46.15%` vs. Learned MLP `5/13 = 38.46%`, exact McNemar `p = 1.000`, 95% Wilson CI width 47.6 percentage points), because fitting 33,285 MLP parameters on 60 training samples suffered severe parameter-to-sample starvation (`554` params/sample). Expanding training data `93.6x` to 5,618 valid samples unlocked multidimensional representation routing: Table 7.1 presents the audited side-by-side results."},
        {
            "type": "table",
            "number": "Table 7.1",
            "caption": "Stage 1 CIFAR-10 Benchmark Comparing Pilot (N=13) vs. Scaled 10,000-Image Audit (N=1,205 Valid Test Images).",
            "headers": ["Estimator (Depth 2)", "Pilot Exact Acc (N=13)", "10k Exact Acc [95% CI]", "Within +/-1 Step", "10k MAE", "Underest. %", "Overest. %", "FLOPs Saved (Exact / Lin.)", "Acc Retained"],
            "col_fracs": [0.16, 0.10, 0.16, 0.09, 0.08, 0.09, 0.09, 0.14, 0.09],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.2,
            "rows": [
                ["**Learned MLP (192D)**", "38.46%", "**47.55%** `[44.7, 50.4]`", "72.86%", "**1.91**", "40.25%", "**12.20%**", "**60.10%** / 60.22%", "**66.47%**"],
                ["**Feature-Based (LogReg)**", "30.77%", "44.81% `[42.0, 47.6]`", "**73.78%**", "**1.91**", "40.41%", "14.77%", "59.20% / 59.32%", "65.73%"],
                ["**Prediction Margin**", "46.15%", "40.17% `[37.4, 43.0]`", "72.53%", "2.05", "**40.17%**", "19.67%", "57.85% / 57.96%", "**66.47%**"],
                ["**Confidence**", "7.69%", "39.09% `[36.4, 41.9]`", "72.45%", "2.08", "40.91%", "20.00%", "58.01% / 58.13%", "65.73%"],
                ["**Entropy**", "7.69%", "38.59% `[35.9, 41.4]`", "71.87%", "2.12", "41.33%", "20.08%", "58.00% / 58.11%", "65.31%"],
            ],
        },
        {"type": "p", "text": "On `N = 1,205` test images, **Learned MLP** statistically dominates Prediction Margin (`145` vs. `56` discordant wins, McNemar `chi2 = 38.53, p = 5.40e-10`; paired MAE `t = -2.97, p = 0.0030`) and Feature-Based Logistic Regression (`82` vs. `49` wins, `chi2 = 7.82, p = 0.0052`). However, Figures 7.1–7.3 expose an alarming limitation shared across all five single estimators: **underestimation remains ~40%**, capping classification accuracy retained at only ~66%."},
        {
            "type": "figure",
            "number": "Figure 7.1",
            "caption": "CIFAR-10 ground-truth stabilized required depth (d*) distribution across 8,027 valid test images showing the 42.21% modal peak at Depth 4.",
            "path": os.path.join(ROOT, "results", "comparison", "plots", "plot1_reference_depth_distribution.png"),
            "width_frac": 0.78,
            "max_height_in": 3.0,
        },
        {
            "type": "figure",
            "number": "Figure 7.2",
            "caption": "Normalized test confusion matrices (N = 1,205) across the five single Depth-2 difficulty estimators on CIFAR-10.",
            "path": os.path.join(ROOT, "results", "comparison", "plots", "plot3_confusion_matrices.png"),
            "width_frac": 0.98,
            "max_height_in": 2.3,
        },
        {
            "type": "figure",
            "number": "Figure 7.3",
            "caption": "Stage 1 CIFAR-10 Pareto trade-off between FLOPs saved (%) and classification accuracy retained (%) across single estimators and reference baselines.",
            "path": os.path.join(ROOT, "results", "comparison", "plots", "plot7_flops_saved_vs_accuracy_retained.png"),
            "width_frac": 0.78,
            "max_height_in": 3.1,
        },

        {"type": "h2", "title": "7.2 Stage 2 Results: CIFAR-100 Scaling and 9-Estimator Comparison"},
        {"type": "p", "text": "Scaling to 100 fine-grained classes at `224 x 224` in NB-3 (`MultiExitViT`, 20,000 unseen images, 120,000 rows) produced a dramatic shift in depth dynamics (Figure 7.4). Accuracy rises steadily from **20.35%** at Depth 2 (`467.49` MFLOPs) to **39.47%** (D4), **55.49%** (D6), **67.62%** (D8), **84.60%** (D10), and **88.06%** at Depth 12 (`2,515.75` MFLOPs). Note an insightful calibration artifact visible in Figure 7.4: Depth-12 mean entropy (`1.176`) is higher than Depth-10 mean entropy (`0.425`) because Phase A trained the Depth-12 head with `label_smoothing = 0.1` whereas Phase B trained intermediate heads with unsmoothed Cross-Entropy. Valid stabilized targets total **17,612 / 20,000 (88.06%)** and spread evenly across all six depths (`D2: 17.15%, D4: 19.58%, D6: 18.47%, D8: 17.12%, D10: 21.16% modal, D12: 6.52%`), reducing the trivial test modal baseline from 39.59% (CIFAR-10) to **22.94%** (CIFAR-100)."},
        {
            "type": "figure",
            "number": "Figure 7.4",
            "caption": "Stage 2A CIFAR-100 five-panel depth progression across 20,000 strictly unseen images (120,000 observations) showing accuracy, confidence, margin, entropy, and balanced d* distribution.",
            "path": os.path.join(ROOT, "cifar 100", "cifar100_depth_progression.png"),
            "width_frac": 0.99,
            "max_height_in": 2.4,
        },
        {"type": "p", "text": "Tables 7.2 and 7.3 present the verified 9-estimator leaderboard (5 Single vs. 4 Combined) and paired statistical significance tests on the `N = 2,642` held-out CIFAR-100 test split (`results/cifar100_comparison/`)."},
        {
            "type": "table",
            "number": "Table 7.2",
            "caption": "Stage 2B CIFAR-100 9-Estimator Depth-2 Benchmark Leaderboard (5 Single vs. 4 Combined, Held-Out Test N = 2,642, Modal Prior = 22.94%).",
            "headers": ["Estimator", "Category", "Exact Acc [95% CI]", "Gain vs Mode", "Within +/-1", "MAE", "Underest. %", "Overest. %", "FLOPs Saved", "Acc Retained"],
            "col_fracs": [0.20, 0.10, 0.14, 0.08, 0.07, 0.06, 0.09, 0.09, 0.08, 0.09],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.0,
            "rows": [
                ["Confidence", "Single Heur.", "20.40% `[18.9, 22.0]`", "-2.54%", "58.78%", "2.65", "41.86%", "37.74%", "46.30%", "62.45%"],
                ["Entropy", "Single Heur.", "20.02% `[18.5, 21.6]`", "-2.91%", "56.43%", "2.72", "43.75%", "36.22%", "**47.75%**", "61.77%"],
                ["Prediction Margin", "Single Heur.", "19.30% `[17.8, 20.9]`", "-3.63%", "**58.82%**", "2.68", "41.64%", "39.06%", "45.61%", "62.79%"],
                ["Feature-Based (192D)", "Single Latent", "27.37% `[25.7, 29.1]`", "+4.43%", "54.09%", "3.09", "39.48%", "33.16%", "46.55%", "64.19%"],
                ["Learned MLP (192D)", "Single Latent", "29.11% `[27.4, 30.9]`", "+6.17%", "55.72%", "2.93", "37.43%", "33.46%", "45.71%", "66.24%"],
                ["**Multi-Scalar Fusion (3D)**", "**Combined**", "27.21% `[25.6, 28.9]`", "+4.28%", "52.01%", "3.20", "35.35%", "37.43%", "43.73%", "68.13%"],
                ["**Hybrid Feat+Unc MLP (302D)**", "**Combined**", "29.79% `[28.1, 31.6]`", "+6.85%", "54.47%", "3.01", "38.00%", "32.21%", "46.94%", "65.78%"],
                ["**Stacked Meta-Ensemble**", "**Combined**", "**30.02%** `[28.3, 31.8]`", "**+7.08%**", "54.66%", "3.00", "37.81%", "**32.17%**", "46.63%", "65.56%"],
                ["**Safety-Conservative (Max)**", "**Combined**", "23.05% `[21.5, 24.7]`", "+0.11%", "56.21%", "2.86", "**25.93%**", "51.02%", "35.06%", "**76.65%**"],
            ],
        },
        {
            "type": "table",
            "number": "Table 7.3",
            "caption": "Paired Statistical Significance Tests on CIFAR-100 Held-Out Test Split (N = 2,642, alpha = 0.01).",
            "headers": ["Paired Comparison", "Criterion Tested", "Discordant Wins (A vs B)", "McNemar chi2", "p-value", "Significant (alpha=0.01)"],
            "col_fracs": [0.30, 0.24, 0.14, 0.10, 0.12, 0.10],
            "aligns": ["L", "L", "C", "C", "C", "C"],
            "font_size": 7.4,
            "rows": [
                ["Multi-Scalar Fusion vs. Prediction Margin", "3-Scalar GBDT vs. Best Single Scalar", "615 vs. 406", "42.37", "7.54e-11", "**YES**"],
                ["Learned MLP vs. Prediction Margin", "Mid-Sem Replication on 100 Classes", "623 vs. 364", "67.44", "2.17e-16", "**YES**"],
                ["Stacked Meta-Ensemble vs. Prediction Margin", "Best Combined vs. Best Single Scalar", "674 vs. 391", "74.67", "5.56e-18", "**YES**"],
                ["Stacked Meta-Ensemble vs. Learned MLP", "Best Combined vs. Best Single Latent", "253 vs. 229", "1.10", "2.95e-01", "No (+0.91%)"],
                ["Hybrid 302D MLP vs. Learned 192D MLP", "Adding Logits + Unc to CLS MLP", "278 vs. 260", "0.54", "4.64e-01", "No (+0.68%)"],
                ["**Safety-Conservative vs. Learned MLP**", "**Avoiding Underestimation (d_hat >= d*)**", "**436 vs. 132**", "**161.64**", "**4.97e-37**", "**YES**"],
            ],
        },
        {"type": "p", "text": "Three scientific findings stand out from Stage 2B and Figures 7.5–7.7: (1) On 100 fine-grained classes, all three single 1D scalar heuristics collapse *below* trivial modal guessing (`-2.54%` to `-3.63%`), whereas fusing the same three scalars via gradient-boosted trees (`Multi-Scalar Fusion`) leaps `+7.91%` over Margin to **27.21%** (`p = 7.54e-11`) and raises accuracy retained to **68.13%**. (2) `Stacked Meta-Ensemble` leads exact depth prediction at **30.02%** (`+7.08%` over mode, `p = 5.56e-18` vs. Margin). (3) `Safety-Conservative` slashes underestimation from 37.43%–43.75% down to **25.93%** (`p = 4.97e-37`) and boosts accuracy retained by `+10.41%` to **76.65%**—yet still leaves a 23.35% accuracy gap relative to Full D12."},
        {
            "type": "figure",
            "number": "Figure 7.5",
            "caption": "Stage 2B CIFAR-100 Pareto frontier comparing FLOPs saved vs. accuracy retained across all 9 Depth-2 estimators and oracle/static baselines.",
            "path": os.path.join(ROOT, "results", "cifar100_comparison", "plots", "plot4_pareto_flops_vs_accuracy_retained.png"),
            "width_frac": 0.80,
            "max_height_in": 3.1,
        },
        {
            "type": "figure",
            "number": "Figure 7.6",
            "caption": "Safety breakdown (underestimation vs. exact match vs. overestimation) across the 9 CIFAR-100 estimators highlighting Safety-Conservative risk reduction.",
            "path": os.path.join(ROOT, "results", "cifar100_comparison", "plots", "plot5_safety_under_vs_overestimation.png"),
            "width_frac": 0.86,
            "max_height_in": 3.0,
        },
        {
            "type": "figure",
            "number": "Figure 7.7",
            "caption": "Cross-dataset comparison of Depth-2 estimators from CIFAR-10 (10 classes, N=1,205) to CIFAR-100 (100 classes, N=2,642).",
            "path": os.path.join(ROOT, "results", "cifar100_comparison", "plots", "plot6_cifar10_vs_cifar100_comparison.png"),
            "width_frac": 0.96,
            "max_height_in": 2.9,
        },

        {"type": "h2", "title": "7.3 Stage 3 Results: Self-Distillation, Kinematic Ablation, and Full SKDR-ViT"},
        {"type": "p", "text": "Before retraining the backbone, `scripts/evaluate_skdr_local_cifar100.py` evaluated our survival-curve speculative router (`SKDR-Local`, `0.2605` MFLOPs router + `0.0388` MFLOPs/miss) directly on the non-distilled CIFAR-100 backbone across **all 3,000 unfiltered unseen test images**. Whereas blind Depth-2 `Learned MLP` crashed to **55.93%** and `Stacked Meta-Ensemble` to **60.63%**, `SKDR-Local (Zero-Loss)` preserved **88.23% Top-1 accuracy (0.00% drop, 0.15% underestimation)** while saving **9.81% real FLOPs**, and `SKDR-Local (Strict)` achieved **87.23%** (-1.00%) at **16.86% FLOPs saved**—already beating Static Depth 10 (84.83% at 16.28% saved)."},
        {"type": "p", "text": "Executing NB-5 (`Google_Colab_SKDR_ViT_CIFAR100.ipynb`) added Pillar 1 (Stop-Gradient Self-Distillation) and Pillar 2 (Block `0->1->2` Kinematics). Table 7.4 and Figure 7.8 quantify the dramatic anti-procrastination effect across all 20,000 unseen images: shallow accuracy jumps by **+14.74%** at D02, **+23.49%** at D04, **+19.96%** at D06, and **+13.45%** at D08, shifting **65.39%** of valid images to stabilize permanently by Depth 4 (up from 36.73%) and expanding Oracle theoretical FLOP savings from **44.76%** to **60.00%**. We honestly note the `-1.55%` Depth-12 trade-off (`88.06% -> 86.51%`) caused by jointly backpropagating six exits into a compact 5.5M-parameter ViT-Tiny backbone."},
        {
            "type": "table",
            "number": "Table 7.4",
            "caption": "Pillar 1 Anti-Procrastination Stop-Gradient Self-Distillation Impact on CIFAR-100 (All 20,000 Unseen Images).",
            "headers": ["Depth", "Analytical MFLOPs", "Non-Distilled Acc", "Self-Distilled Acc", "Delta Acc", "Non-Distilled d* Share", "Self-Distilled d* Share"],
            "col_fracs": [0.10, 0.15, 0.15, 0.15, 0.13, 0.16, 0.16],
            "aligns": ["C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.6,
            "rows": [
                ["**D02**", "467.49", "20.35%", "**35.09%**", "**+14.74%**", "17.15%", "**34.75%**"],
                ["**D04**", "877.14", "39.47%", "**62.96%**", "**+23.49%**", "19.58%", "**30.64%**"],
                ["**D06**", "1286.80", "55.48%", "**75.45%**", "**+19.96%**", "18.47%", "15.85%"],
                ["**D08**", "1696.45", "67.62%", "**81.07%**", "**+13.45%**", "17.12%", "8.87%"],
                ["**D10**", "2106.10", "84.60%", "**85.28%**", "+0.68%", "21.16%", "6.93%"],
                ["**D12**", "2515.75", "**88.06%**", "86.51%", "-1.55%", "6.52%", "2.97%"],
            ],
        },
        {
            "type": "figure",
            "number": "Figure 7.8",
            "caption": "Impact of stop-gradient self-distillation on CIFAR-100 per-depth accuracy and stabilized target depth (d*) shift across 20,000 unseen images.",
            "path": os.path.join(ROOT, "results", "skdr_full_cifar100", "plots", "plot1_self_distillation_depth_jump.png"),
            "width_frac": 0.96,
            "max_height_in": 2.9,
        },
        {"type": "p", "text": "Table 7.5 and Figure 7.9 report the four-way Depth-2 feature ablation (`scripts/evaluate_skdr_full_cifar100.py`, `N = 3,000` test). Comparing `A2` vs. `A1` shows that adding 220D kinematics and attention entropy without early logits yields no statistically significant improvement (`BCE 0.5174 vs 0.5188`, `t = -1.148, p = 0.251`; exact `d*` `p = 0.891`). Conversely, adding Depth-2 logits + 10D uncertainty (`A3: 302D`) slashes survival BCE to **0.4977**, elevates mean ROC-AUC to **0.6412** (D2 Pearson `r = 0.4421`), and jumps exact `d*` accuracy from 39.60% to **45.97%** (`77.42%` Within +/-1 step, `MAE = 1.87` blocks). Appending raw kinematics on top of `A3` (`A4: 522D`) slightly degrades test BCE (`0.5008`, `t = +3.90, p = 9.82e-5`) due to high-dimensional overfitting. This negative/refinement result directly established the leaner `(192 + C + 10)D` Hybrid Survival Router deployed in Stage 4."},
        {
            "type": "table",
            "number": "Table 7.5",
            "caption": "Four-Way Depth-2 Kinematic and Hybrid Feature Ablation on Self-Distilled CIFAR-100 (N = 3,000 Test).",
            "headers": ["Feature Set (Strictly Depth 2)", "Dim", "Test Survival BCE", "Mean ROC-AUC", "D2 ROC-AUC", "D2 Pearson r", "Exact d* Acc", "Within +/-1", "MAE"],
            "col_fracs": [0.30, 0.07, 0.10, 0.09, 0.09, 0.09, 0.09, 0.09, 0.08],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.2,
            "rows": [
                ["A1: Static CLS Only", "192", "0.5188", "0.5927", "0.6446", "0.2578", "39.60%", "73.49%", "2.14"],
                ["A2: CLS + Kinematics & Attn (No Logits)", "412", "0.5174", "0.6025", "0.6476", "0.2679", "39.71%", "74.06%", "2.13"],
                ["**A3: Hybrid CLS + Logits + Unc (Winner)**", "**302**", "**0.4977**", "**0.6412**", "**0.7429**", "**0.4421**", "45.97%", "**77.42%**", "**1.87**"],
                ["A4: Full SKDR (CLS + Kin/Attn + Logits + Unc)", "522", "0.5008", "0.6372", "0.7329", "0.4276", "**46.01%**", "76.53%", "1.90"],
            ],
        },
        {
            "type": "figure",
            "number": "Figure 7.9",
            "caption": "Four-way Depth-2 feature ablation comparing survival BCE, ROC-AUC, and exact stabilized depth accuracy across A1–A4.",
            "path": os.path.join(ROOT, "results", "skdr_full_cifar100", "plots", "plot2_kinematic_feature_ablation.png"),
            "width_frac": 0.96,
            "max_height_in": 2.8,
        },
        {"type": "p", "text": "Table 7.6 consolidates end-to-end CIFAR-100 performance on all `N = 3,000` unfiltered test images from both the local 6-budget audit (`results/skdr_full_cifar100/skdr_master_comparison.csv`, charging `0.4487` MFLOPs overhead) and the Colab GPU run (`cifar 100_sdkr/skdr_vit_full_results.csv`, minor variance due to GPU vs. CPU PyTorch router optimization order). Figures 7.10 and 7.11 confirm that `SKDR-ViT` strictly dominates static self-distilled ViTs and open-loop routers across the entire Pareto frontier: at `Strict (dVal<=0.5%)`, `SKDR-ViT` achieves **85.77% accuracy** (+0.44% above Static D10's 85.33%) while saving **23.94% real FLOPs** (vs. 16.28% for Static D10) and slashing underestimation from 40.49% (Blind MLP) to **0.93%**. At `Balanced`, it saves **28.99% FLOPs** at **85.47% accuracy** (Colab run: 85.47% at 28.02% saved)."},
        {
            "type": "table",
            "number": "Table 7.6",
            "caption": "Master End-to-End CIFAR-100 Benchmark on ALL N = 3,000 Unfiltered Unseen Test Images (Zero Oracle Filtering, Full Overhead Charged).",
            "headers": ["Method (Provenance)", "Top-1 Acc", "Delta vs Own D12", "Acc Retained (Valid)", "Underest. (Valid)", "Spec. Hit %", "Avg MFLOPs", "Real FLOPs Saved"],
            "col_fracs": [0.31, 0.09, 0.10, 0.11, 0.10, 0.09, 0.10, 0.10],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.1,
            "rows": [
                ["Static Distilled D12 (Full)", "86.37%", "0.00%", "100.00%", "0.00%", "—", "2515.75", "0.00%"],
                ["Static Distilled D10", "85.33%", "-1.03%", "97.26%", "2.74%", "—", "2106.10", "16.28%"],
                ["Static Distilled D08", "80.80%", "-5.57%", "90.78%", "9.84%", "—", "1696.45", "32.57%"],
                ["Static Distilled D06", "74.83%", "-11.53%", "83.71%", "19.03%", "—", "1286.80", "48.85%"],
                ["Blind Distilled: Static CLS MLP (192D)", "53.00%", "-33.37%", "58.63%", "46.31%", "—", "688.50", "72.63%"],
                ["Blind Distilled: Full Kinematic MLP (522D)", "58.27%", "-28.10%", "64.38%", "40.49%", "—", "734.48", "70.80%"],
                ["SKDR-Local Zero-Loss (Non-Distilled D12=88.23%)", "88.23%", "0.00%", "99.89%", "0.15%", "4.17%", "2269.05", "9.81%"],
                ["SKDR-Local Strict (Non-Distilled D12=88.23%)", "87.23%", "-1.00%", "98.38%", "1.78%", "31.17%", "2091.65", "16.86%"],
                ["Full SKDR-ViT Zero-Drop (Colab NB-5 CSV)", "86.37%", "0.00%", "—", "—", "85.8%", "2400.50", "4.58%"],
                ["Full SKDR-ViT Strict (Colab NB-5 CSV)", "85.57%", "-0.80%", "—", "—", "38.8%", "1892.30", "24.78%"],
                ["Full SKDR-ViT Balanced (Colab NB-5 CSV)", "85.47%", "-0.90%", "—", "—", "41.4%", "1810.80", "28.02%"],
                ["Full SKDR-ViT Fast (Colab NB-5 CSV)", "84.70%", "-1.67%", "—", "—", "51.4%", "1682.40", "33.12%"],
                ["**Full SKDR-ViT Zero-Drop (Local Audit)**", "**86.27%**", "-0.10%", "**99.88%**", "**0.12%**", "93.37%", "2301.00", "8.54%"],
                ["**Full SKDR-ViT Strict (Local Audit)**", "**85.77%**", "-0.60%", "99.23%", "0.93%", "34.37%", "1913.37", "**23.94%**"],
                ["**Full SKDR-ViT Balanced (Local Audit)**", "**85.47%**", "-0.90%", "98.69%", "1.62%", "48.47%", "1786.50", "**28.99%**"],
                ["**Full SKDR-ViT Fast (Local Audit)**", "84.57%", "-1.80%", "97.38%", "3.16%", "54.50%", "1655.27", "**34.20%**"],
                ["**Full SKDR-ViT Ultra-Fast (Local Audit)**", "83.37%", "-3.00%", "95.91%", "4.79%", "39.70%", "1576.35", "**37.34%**"],
            ],
        },
        {
            "type": "figure",
            "number": "Figure 7.10",
            "caption": "Master end-to-end Pareto frontier on CIFAR-100 (N = 3,000 unfiltered test images) showing Full SKDR-ViT dominating static and blind routers.",
            "path": os.path.join(ROOT, "results", "skdr_full_cifar100", "plots", "plot3_master_end_to_end_pareto_frontier.png"),
            "width_frac": 0.84,
            "max_height_in": 3.2,
        },
        {
            "type": "figure",
            "number": "Figure 7.11",
            "caption": "Distribution of initial speculative jump depths (d1) versus verified final executed depths on CIFAR-100 illustrating real-time course correction.",
            "path": os.path.join(ROOT, "results", "skdr_full_cifar100", "plots", "plot4_speculative_vs_final_depth_distribution.png"),
            "width_frac": 0.90,
            "max_height_in": 2.7,
        },

        {"type": "h2", "title": "7.4 Stage 4A Results: PathMNIST-224 External 50-Patient Hospital Evaluation"},
        {"type": "p", "text": "Transferring the lean `211D` `SKDR-ViT` architecture to `PathMNIST-224` (NB-6, `pathmnist224/pathmnist_skdr_benchmark_results.csv`, router overhead `0.1789` MFLOPs + `0.0038` MFLOPs/miss) yielded the strongest result of the entire study on the **independent 50-patient external hospital test cohort (`CRC-VAL-HE-7K`, `N = 7,180` unfiltered patches)**. As shown in Table 7.7 and Figure 7.12, `SKDR-ViT Clinical Ultra-Safe` (`tau = 0.875, gamma = 0.98, adaptive_stride`) achieves **95.72% overall 9-class tissue accuracy**—**+0.91% strictly higher than the full 12-block ViT (94.82%)**—while simultaneously improving Adenocarcinoma Tumor-8 Recall (`94.73% -> 95.13%`), raising combined Malignant Sensitivity (`92.81% -> 93.11%`), reducing Malignant False-Negative Rate (`7.19% -> 6.89%`), and saving **61.38% real FLOPs** (`4.46` average blocks). At `Clinical Strict` (`tau = 0.925, gamma = 0.88`), `SKDR-ViT` still beats Full D12 (`95.14%`, `+0.32%`) while saving **71.27% real FLOPs** (`3.25` blocks)."},
        {
            "type": "table",
            "number": "Table 7.7",
            "caption": "Stage 4A PathMNIST-224 External 50-Patient Hospital Cohort Benchmark (CRC-VAL-HE-7K, N = 7,180 Unfiltered Patches).",
            "headers": ["Method", "Top-1 Acc", "Delta vs D12", "Tumor-8 Recall", "Malig. Sens (7+8)", "Malig. FNR", "Underest. %", "Spec. Hit %", "Avg Blocks", "Real FLOPs Saved"],
            "col_fracs": [0.24, 0.08, 0.08, 0.09, 0.09, 0.08, 0.08, 0.08, 0.08, 0.10],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.0,
            "rows": [
                ["Static Distilled D12 (Full)", "94.82%", "0.00%", "94.73%", "92.81%", "7.19%", "0.00%", "—", "12.00", "0.00%"],
                ["Static Distilled D10", "94.96%", "+0.14%", "95.38%", "93.11%", "6.89%", "0.22%", "—", "10.00", "16.28%"],
                ["Static Distilled D08", "94.81%", "-0.01%", "94.97%", "92.68%", "7.32%", "0.59%", "—", "8.00", "32.57%"],
                ["Static Distilled D06", "94.78%", "-0.04%", "94.16%", "91.90%", "8.10%", "1.26%", "—", "6.00", "48.85%"],
                ["Static Distilled D04", "93.40%", "-1.42%", "95.54%", "91.29%", "8.71%", "3.82%", "—", "4.00", "65.13%"],
                ["Static Distilled D02", "89.47%", "-5.35%", "95.86%", "87.61%", "12.39%", "11.02%", "—", "2.00", "81.42%"],
                ["Blind Depth-2: Hybrid MLP (211D)", "91.25%", "-3.57%", "96.51%", "88.51%", "11.49%", "9.03%", "—", "2.13", "80.33%"],
                ["**SKDR Clinical Zero-Drop (dVal<=0.0%)**", "**95.65%**", "**+0.84%**", "94.81%", "92.87%", "7.13%", "**0.26%**", "50.9%", "6.86", "41.82%"],
                ["**SKDR Clinical Ultra-Safe (dVal<=0.25%)**", "**95.72%**", "**+0.91%**", "**95.13%**", "**93.11%**", "**6.89%**", "0.81%", "62.7%", "**4.46**", "**61.38%**"],
                ["**SKDR Clinical Strict (dVal<=0.5%)**", "**95.14%**", "**+0.32%**", "**95.86%**", "92.38%", "7.62%", "2.89%", "91.2%", "**3.25**", "**71.27%**"],
                ["SKDR Clinical Balanced (dVal<=1.0%)", "94.76%", "-0.06%", "96.43%", "92.14%", "7.86%", "3.72%", "94.2%", "2.87", "74.31%"],
                ["SKDR Clinical Fast (dVal<=1.5%)", "94.40%", "-0.42%", "97.08%", "92.14%", "7.86%", "4.35%", "92.8%", "2.74", "75.37%"],
            ],
        },
        {"type": "p", "text": "Table 7.8 (`pathmnist224/pathmnist_per_tissue_routing.csv`) reveals *why* `SKDR-ViT` outperforms Full D12 on the external hospital cohort. First, adaptive depth exhibits strong biological interpretability: visually uniform empty glass `background` exits at **exactly 2.00 blocks** (`100.00%` accuracy, `81.40%` FLOPs saved), whereas morphologically complex `cancer-associated stroma` automatically receives nearly **3x deeper computation (`5.81` blocks)**. Second, on `smooth muscle`, hospital-specific H&E stain shift caused deep Layers 10–12 to overfit (`76.18%` D12 accuracy), whereas `SKDR-ViT` exited cleanly at `3.58` blocks and achieved **89.86% (+13.68%)**—providing direct clinical evidence of **cross-hospital overthinking mitigation**."},
        {
            "type": "table",
            "number": "Table 7.8",
            "caption": "Per-Tissue Adaptive Computation Allocation on PathMNIST-224 External Hospital Cohort (SKDR-ViT Clinical Strict, N = 7,180).",
            "headers": ["Tissue Class", "Malignant?", "Patches", "Avg Executed Blocks", "SKDR Class Acc", "Full D12 Class Acc", "FLOPs Saved"],
            "col_fracs": [0.30, 0.11, 0.10, 0.14, 0.12, 0.12, 0.11],
            "aligns": ["L", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.5,
            "rows": [
                ["Background (Empty Glass)", "No", "847", "**2.00**", "**100.00%**", "100.00%", "**81.40%**"],
                ["Lymphocytes", "No", "634", "2.13", "**99.53%**", "99.21%", "80.39%"],
                ["Debris", "No", "339", "2.37", "**99.41%**", "98.53%", "78.39%"],
                ["Adipose (Fat)", "No", "1,338", "2.89", "**97.46%**", "97.01%", "74.14%"],
                ["**Colorectal Adenocarcinoma (Tumor)**", "**YES**", "1,233", "3.07", "**95.86%**", "94.73%", "72.69%"],
                ["**Smooth Muscle (Overthinking Catch)**", "No", "592", "3.58", "**89.86%**", "76.18%", "68.52%"],
                ["Normal Colon Mucosa", "No", "741", "3.89", "92.98%", "98.38%", "66.06%"],
                ["Mucus", "No", "1,035", "4.20", "93.33%", "95.65%", "63.53%"],
                ["**Cancer-Associated Stroma**", "**YES**", "421", "**5.81**", "81.47%", "85.99%", "50.36%"],
            ],
        },
        {
            "type": "figure",
            "number": "Figure 7.12",
            "caption": "Four-panel PathMNIST-224 clinical evaluation dashboard on the external 50-patient hospital test cohort (CRC-VAL-HE-7K, N = 7,180).",
            "path": os.path.join(ROOT, "pathmnist224", "pathmnist_clinical_dashboard.png"),
            "width_frac": 0.96,
            "max_height_in": 4.2,
        },

        {"type": "h2", "title": "7.5 Stage 4B Results: DermaMNIST-224 Skin Cancer Stress Test"},
        {"type": "p", "text": "Because `88.98%` of valid PathMNIST-224 external patches stabilize by Depth 2 (`6,058 / 6,808`), NB-7 stress-tested `SKDR-ViT` (`209D` router, `0.1772` MFLOPs overhead + `0.0031` MFLOPs/miss) on **DermaMNIST-224 (HAM10000)**, where subtle pigmented dermoscopy patterns strongly challenge shallow blocks: Static D02 achieves only **49.02% Balanced Accuracy** and **45.74% Melanoma Recall**, climbing steeply through D04 (61.43% Melanoma), D06 (66.37%), D08 (69.51%), D10 (73.54%), to Full D12 (**87.98% Top-1 Acc, 83.82% Balanced Acc, 82.03% Macro-F1, 77.13% Melanoma Recall, 84.18% Malignant Sensitivity**). Table 7.9 reports the complete CSV-verified official test results (`DermaMNIST-224/dermamnist_skdr_benchmark_results.csv`, `N = 2,005`)."},
        {
            "type": "table",
            "number": "Table 7.9",
            "caption": "Stage 4B DermaMNIST-224 Official Test Benchmark (HAM10000, N = 2,005 Unfiltered Images, Exact 0.1772 MFLOPs Overhead).",
            "headers": ["Method", "Top-1 Acc", "Balanced Acc", "Macro-F1", "Melanoma Rec (C4)", "Malig. Sens (0,1,4)", "Malig. FNR", "Underest. %", "Avg Blocks", "Real FLOPs Saved"],
            "col_fracs": [0.24, 0.08, 0.09, 0.08, 0.09, 0.09, 0.08, 0.08, 0.08, 0.09],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.0,
            "rows": [
                ["Static Distilled D12 (Full)", "87.98%", "83.82%", "82.03%", "77.13%", "84.18%", "15.82%", "0.00%", "12.00", "0.00%"],
                ["Static Distilled D10", "87.93%", "83.50%", "82.66%", "73.54%", "82.91%", "17.09%", "1.70%", "10.00", "16.28%"],
                ["Static Distilled D08", "87.33%", "82.59%", "81.33%", "69.51%", "80.87%", "19.13%", "3.80%", "8.00", "32.57%"],
                ["Static Distilled D06", "85.89%", "78.98%", "76.95%", "66.37%", "79.85%", "20.15%", "8.11%", "6.00", "48.85%"],
                ["Static Distilled D04", "82.04%", "70.24%", "68.62%", "61.43%", "78.57%", "21.43%", "14.17%", "4.00", "65.13%"],
                ["Static Distilled D02", "73.77%", "49.02%", "48.16%", "45.74%", "61.99%", "38.01%", "23.53%", "2.00", "81.42%"],
                ["Blind Depth-2: Hybrid MLP (209D)", "78.40%", "62.76%", "63.61%", "53.81%", "70.41%", "29.59%", "18.14%", "2.63", "76.25%"],
                ["**SKDR Zero-Drop (tau=0.45, g=0.74)**", "**86.28%**", "**79.65%**", "79.80%", "**70.85%**", "81.12%", "18.88%", "**4.71%**", "**4.79**", "**58.70%**"],
                ["**SKDR Strict (tau=0.45, g=0.72)**", "86.08%", "79.57%", "**79.87%**", "**70.85%**", "**81.38%**", "**18.62%**", "5.10%", "4.67", "59.65%"],
                ["SKDR Balanced (tau=0.45, g=0.70)", "85.79%", "78.55%", "79.29%", "70.40%", "80.87%", "19.13%", "5.44%", "4.55", "60.65%"],
                ["SKDR Fast (tau=0.45, g=0.70)", "85.79%", "78.55%", "79.29%", "70.40%", "80.87%", "19.13%", "5.44%", "4.55", "60.65%"],
            ],
        },
        {"type": "p", "text": "On this hard dermoscopy benchmark, blind Depth-2 routing fails severely (`78.40%` Acc, `53.81%` Melanoma Recall, `29.59%` Malignant FNR). In contrast, OOF-tuned `SKDR-ViT Zero-Drop` achieves **86.28% Top-1 accuracy**, **79.65% Balanced Accuracy**, and **70.85% Melanoma Recall**—surpassing Static Depth 8 (`69.51%` Melanoma Recall) while saving **58.70% real FLOPs** (nearly double Static D08's 32.57% savings) at `4.79` average blocks. Table 7.10 (`dermamnist_per_lesion_routing.csv`) and Figure 7.13 demonstrate clear diagnostic depth stratification: benign `melanocytic nevi` (`1,341` images) exit early at **3.54 blocks** (`92.39%` recall, `68.87%` saved), whereas all three malignant skin cancers automatically route **~2x deeper**: `melanoma` (**6.56 blocks**), `actinic keratoses/IEC` (**6.97 blocks**, exact 77.27% D12 recall match), and `basal cell carcinoma` (**7.05 blocks**, 87.38% recall)."},
        {"type": "p", "text": "**Provenance & Calibration Analysis Note:** While `PROJECT_PROGRESS_LOG.md` Section 5C also describes two manually selected higher-threshold operating points (`tau = 0.85, gamma = 0.93` and `tau = 0.75, gamma = 0.85`), inspection of `DermaMNIST-224/dermamnist_skdr_benchmark_results.csv` and `skdr_router_bundle_dermamnist224.pt` confirmed that those two manual rows are not stored in the CSV or serialized router bundle; hence Table 7.9 reports strictly the CSV-verified 5-fold OOF-tuned results. Furthermore, the `-1.70%` test Top-1 gap (`86.28%` vs. `87.98%`) and `-6.28%` melanoma recall gap (`70.85%` vs. `77.13%`) under `dVal <= 0.0%` reveal an important methodological lesson: grid-searching `(tau, gamma)` against **overall** accuracy on a small (`N = 1,003`), class-imbalanced validation split rewards aggressive early exits (`tau = 0.45`) driven by the 67% benign-mole majority class rather than enforcing a minority-class melanoma recall floor."},
        {
            "type": "table",
            "number": "Table 7.10",
            "caption": "Per-Lesion Adaptive Compute Allocation on DermaMNIST-224 Official Test Set (SKDR-ViT Balanced, N = 2,005).",
            "headers": ["Skin Lesion Diagnosis", "Malignant?", "Images", "Avg Executed Blocks", "SKDR Recall", "Full D12 Recall", "FLOPs Saved"],
            "col_fracs": [0.33, 0.11, 0.09, 0.14, 0.11, 0.11, 0.11],
            "aligns": ["L", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.4,
            "rows": [
                ["Melanocytic Nevi (Benign Moles)", "No", "1,341", "**3.54**", "92.39%", "92.92%", "**68.87%**"],
                ["Vascular Lesions", "No", "29", "5.45", "93.10%", "96.55%", "53.34%"],
                ["Benign Keratosis-Like Lesions", "No", "220", "6.40", "64.09%", "70.91%", "45.59%"],
                ["**Melanoma**", "**YES**", "223", "**6.56**", "70.40%", "77.13%", "44.32%"],
                ["Dermatofibroma", "No", "23", "6.96", "65.22%", "82.61%", "41.06%"],
                ["**Actinic Keratoses / IEC**", "**YES**", "66", "**6.97**", "**77.27%**", "77.27%", "40.96%"],
                ["**Basal Cell Carcinoma**", "**YES**", "103", "**7.05**", "87.38%", "89.32%", "40.31%"],
            ],
        },
        {
            "type": "figure",
            "number": "Figure 7.13",
            "caption": "Four-panel DermaMNIST-224 skin cancer evaluation dashboard showing Pareto frontier, per-lesion adaptive compute, balanced accuracy, and d* distribution (N = 2,005).",
            "path": os.path.join(ROOT, "DermaMNIST-224", "dermamnist_clinical_dashboard.png"),
            "width_frac": 0.96,
            "max_height_in": 4.2,
        },

        {"type": "h2", "title": "7.6 Cross-Domain Comparative Synthesis and Discussion"},
        {"type": "p", "text": "Synthesizing results across all four benchmarks clarifies when and why adaptive depth works in Vision Transformers: (1) **Representation geometry beats 1D scalars**, especially as class count grows (CIFAR-10 `+7.38%`, CIFAR-100 `+10.72%` for Stacked vs. Margin); (2) **Closed-loop speculative verification is indispensable**—without calibrated runtime verification, Depth-2 routers lose 18%–33% Top-1 accuracy on CIFAR-100 and 9.6% on DermaMNIST-224, whereas `SKDR-ViT` bounds underestimation below 1%–5% across every domain; (3) **Self-distillation and lean hybrid descriptors synergize cleanly**, eliminating procrastination while keeping router overhead below `0.02%` of full ViT FLOPs; and (4) **Medical imaging magnifies both benefits and safety stakes**, enabling `61%–71%` real FLOP reductions on high-volume pathology slides while actively combating cross-hospital overthinking."},

        # =====================================================================
        # CHAPTER 8: LIMITATIONS, CONCLUSION & FUTURE SCOPE
        # =====================================================================
        {"type": "chapter", "label": "Chapter 8", "title": "Limitations, Conclusion, and Future Scope", "toc_title": "Chapter 8: Limitations, Conclusion, and Future Scope"},

        {"type": "h2", "title": "8.1 Technical and Methodological Limitations"},
        {"type": "bullets", "items": [
            "**Joint Self-Distillation Depth-12 Trade-Off on CIFAR-100:** Backpropagating five intermediate exit losses alongside Depth 12 reduced CIFAR-100 Depth-12 accuracy by `-1.55%` (`88.06% -> 86.51%`) despite boosting Depth 4–8 by `+13.5%` to `+23.5%`. Mitigated partially via gentler exit weights in NB-6/NB-7, but still reflects capacity contention inside 5.5M-parameter ViT-Tiny.",
            "**Analytical FLOPs vs. Batched Wall-Clock Speedup:** All notebooks verify deterministic analytical MFLOPs (`1 MAC = 2 FLOPs`). While single-image (`batch_size = 1`) edge or clinical inference directly translates FLOP reduction into latency savings, large-batch GPU inference requires dynamic batch compaction or ragged-tensor scheduling so early-exiting images do not wait behind Depth-12 images in the same batch.",
            "**Small-Validation Threshold Drift on Imbalanced Medical Data:** On DermaMNIST-224 (`N_val = 1,003`), tuning `(tau, gamma)` solely for overall Top-1 accuracy drop selected aggressive `tau = 0.45`, yielding `-1.70%` Top-1 and `-6.28%` melanoma recall gaps on test despite 5-fold OOF CV. Clinical deployment on rare cancers requires minority-sensitivity-constrained budget optimization.",
            "**Discrete Even-Block Exit Grid & Notebook Output Storage:** Candidate exit depths are fixed to even blocks `[2, 4, 6, 8, 10, 12]`. Additionally, six of the seven repository root `.ipynb` files were stored in cleaned unexecuted form (zero embedded cell outputs), whereas executed outputs are preserved in `pathmnist224/Google_Colab_SKDR_ViT_PathMNIST224.ipynb` and verified across all `.parquet`, `.csv`, `.json`, and `.pt` artifacts.",
        ]},

        {"type": "h2", "title": "8.2 Conclusion"},
        {"type": "p", "text": "This project systematically investigated difficulty-aware dynamic depth computation in Vision Transformers across seven Google Colab notebooks and four visual recognition domains. Starting from a rigorously audited 10-block CIFAR-10 proof-of-concept (`47.55%` exact depth accuracy, `60.10%` FLOP savings, `p = 5.40e-10`), scaling to fine-grained 100-class CIFAR-100 exposed both the breakdown of 1D scalar heuristics and the end-to-end failure of open-loop Depth-2 routers under unfiltered evaluation. Our proposed **SKDR-ViT** framework resolved these bottlenecks by uniting stop-gradient self-distillation, an ablation-validated lean `(192 + C + 10)D` hybrid survival-curve router, per-depth logistic reliability calibration, and zero-waste speculative course correction. Validated across `291,152` multi-depth observations—including an independent 50-patient external colorectal pathology cohort (`95.72%` accuracy, `+0.91%` over Full D12 at `61.38%` FLOPs saved) and the imbalanced HAM10000 skin cancer benchmark (`86.28%` accuracy at `58.70%` FLOPs saved with 2x deeper routing on malignant lesions)—the research establishes a reproducible, safety-aware foundation for adaptive Vision Transformer inference."},

        {"type": "h2", "title": "8.3 Future Scope"},
        {"type": "bullets", "items": [
            "**Class-Conditional & Minority-Recall-Constrained Calibration:** Extend `tune_for_accuracy_budget()` to enforce explicit class-specific recall constraints (e.g., Melanoma FNR <= Full D12 FNR) alongside overall accuracy budgets on imbalanced clinical benchmarks.",
            "**Adapter/LoRA Decoupled Self-Distillation:** Attach lightweight per-depth LoRA or residual adapter modules before intermediate exit heads to prevent shallow gradients from degrading Depth-12 peak accuracy on high-class-count natural datasets.",
            "**Joint Depth-and-Token Co-Adaptation:** Combine SKDR-ViT's depth-axis speculative jumps with token-axis spatial pruning [6] for multiplicative FLOP reductions on high-resolution pathology tiles (`512 x 512` and gigapixel whole-slide imaging).",
            "**Dynamic Batch Compaction Kernels:** Implement custom PyTorch/Triton sample-eviction batching so completed early-exit samples are physically evicted from active GPU batches at each verified exit depth, converting analytical FLOP savings directly into batched throughput gains.",
            "**Extension to Larger ViT Scales & 3D Volumetric Imaging:** Evaluate SKDR-ViT across `ViT-Small`, `ViT-Base`, and `ViT-Large` backbones as well as 3D volumetric medical scans (CT/MRI).",
        ]},

        # =====================================================================
        # REFERENCES
        # =====================================================================
        {"type": "h1", "title": "References", "toc_title": "References", "page_break": True},
        {
            "type": "references",
            "items": [
                "A. Dosovitskiy et al., \"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,\" in *Proc. International Conference on Learning Representations (ICLR)*, 2021.",
                "S. Teerapittayanon, B. McDanel, and H. T. Kung, \"BranchyNet: Fast Inference via Early Exiting from Deep Neural Networks,\" in *Proc. 23rd International Conference on Pattern Recognition (ICPR)*, pp. 2464–2469, 2016.",
                "Y. Kaya, S. Hong, and T. Dumitras, \"Shallow-Deep Networks: Understanding and Mitigating Network Overthinking,\" in *Proc. International Conference on Machine Learning (ICML)*, PMLR vol. 97, pp. 3301–3310, 2019.",
                "W. Zhou, C. Xu, T. Ge, J. McAuley, K. Xu, and F. Wei, \"BERT Loses Patience: Fast and Robust Inference with Early Exit,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 18330–18341, 2020.",
                "J. Xin, R. Tang, J. Lee, Y. Yu, and J. Lin, \"DeeBERT: Dynamic Early Exiting for Accelerating BERT Inference,\" in *Proc. 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 2246–2251, 2020.",
                "Y. Rao, W. Zhao, B. Liu, J. Lu, J. Zhou, and C.-J. Hsieh, \"DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 13937–13949, 2021.",
                "A. Bakhtiarnia, Q. Zhang, and A. Iosifidis, \"Multi-Exit Vision Transformer for Dynamic Inference,\" in *Proc. British Machine Vision Conference (BMVC)*, 2021.",
                "G. Hinton, O. Vinyals, and J. Dean, \"Distilling the Knowledge in a Neural Network,\" *arXiv preprint arXiv:1503.02531*, 2015.",
                "L. Zhang, J. Song, A. Gao, J. Chen, C. Bao, and K. Ma, \"Be Your Own Teacher: Improve the Performance of Convolutional Neural Networks via Self Distillation,\" in *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 3713–3722, 2019.",
                "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On Calibration of Modern Neural Networks,\" in *Proc. International Conference on Machine Learning (ICML)*, PMLR vol. 70, pp. 1321–1330, 2017.",
                "A. Krizhevsky, \"Learning Multiple Layers of Features from Tiny Images,\" Technical Report, University of Toronto, 2009.",
                "J. N. Kather et al., \"Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study,\" *PLOS Medicine*, vol. 16, no. 1, e1002730, 2019.",
                "P. Tschandl, C. Rosendahl, and H. Kittler, \"The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions,\" *Scientific Data*, vol. 5, 180161, 2018.",
                "J. Yang et al., \"MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification,\" *Scientific Data*, vol. 10, no. 1, 41, 2023.",
                "R. Wightman, \"PyTorch Image Models (timm),\" GitHub Repository, https://github.com/huggingface/pytorch-image-models, 2019.",
                "A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, pp. 8024–8035, 2019.",
                "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" *Journal of Machine Learning Research (JMLR)*, vol. 12, pp. 2825–2830, 2011.",
                "Q. McNemar, \"Note on the sampling error of the difference between correlated proportions or percentages,\" *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.",
                "E. B. Wilson, \"Probable inference, the law of succession, and statistical inference,\" *Journal of the American Statistical Association*, vol. 22, no. 158, pp. 209–212, 1927.",
                "H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jegou, \"Training data-efficient image transformers & distillation through attention,\" in *Proc. International Conference on Machine Learning (ICML)*, PMLR vol. 139, pp. 10347–10357, 2021.",
            ],
        },

        # =====================================================================
        # APPENDICES
        # =====================================================================
        {"type": "chapter", "label": "Appendix A", "title": "Notebook-to-Artifact Provenance Inventory", "toc_title": "Appendix A: Notebook-to-Artifact Provenance Inventory"},
        {"type": "p", "text": "Table A.1 maps each verified experimental artifact in the repository to its generating Colab notebook or audit script, recording dataset dimensions and verification status."},
        {
            "type": "table",
            "number": "Table A.1",
            "caption": "Verified Provenance Map Linking Colab Notebooks, Local Scripts, and Stored Research Artifacts.",
            "headers": ["Artifact Path", "Generating Source", "Key Dimensions / Contents", "Audit Verification"],
            "col_fracs": [0.34, 0.24, 0.27, 0.15],
            "aligns": ["L", "L", "L", "C"],
            "font_size": 7.1,
            "rows": [
                ["`dynamic_vit_results/data/profiles/computational_profiles.parquet`", "NB-1 (`Dynamic_ViT_CIFAR10`)", "50,000 rows (10,000 imgs x 5 depths)", "100% verified (0 NaN)"],
                ["`audit/recomputed_metrics_10k.csv` & `audit/FINAL_AUDIT_REPORT.md`", "NB-2 & `audit/run_audit_computations.py`", "5 single estimators, `N=1,205` test", "0 target mismatches"],
                ["`cifar 100/cifar100_computational_profiles.parquet`", "NB-3 (`Dynamic_ViT_CIFAR100`)", "120,000 rows (20,000 unseen x 6 depths)", "17,612 valid targets"],
                ["`results/cifar100_comparison/cifar100_estimator_benchmark_results.csv`", "NB-4 & `compare_cifar100_estimators.py`", "9 estimators (5 single + 4 combined), `N=2,642`", "6 McNemar tests"],
                ["`results/skdr_local_cifar100/skdr_end_to_end_results.csv`", "`evaluate_skdr_local_cifar100.py`", "Unfiltered `N=3,000` non-distilled SKDR", "Full overhead charged"],
                ["`cifar 100_sdkr/skdr_vit_full_results.csv` & `skdr_kinematic_features_depth2.pt`", "NB-5 (`SKDR_ViT_CIFAR100`)", "120k rows + 192D CLS/vel + 28D kin + 100D logits", "Zero NaNs verified"],
                ["`results/skdr_full_cifar100/skdr_master_comparison.csv` & `kinematic_feature_ablation.csv`", "`evaluate_skdr_full_cifar100.py`", "4-way ablation (A1–A4) + 6 SKDR budgets", "100% D12 parity (86.37%)"],
                ["`pathmnist224/pathmnist_skdr_benchmark_results.csv` & `skdr_router_bundle_pathmnist224.pt`", "NB-6 (`SKDR_ViT_PathMNIST224`)", "103,104 rows; external `N=7,180`; 211D bundle", "Executed nb preserved"],
                ["`DermaMNIST-224/dermamnist_skdr_benchmark_results.csv` & `skdr_router_bundle_dermamnist224.pt`", "NB-7 (`SKDR_ViT_DermaMNIST224`)", "18,048 rows; official `N=2,005`; 209D bundle", "5-fold OOF val tuned"],
            ],
        },

        {"type": "chapter", "label": "Appendix B", "title": "Analytical FLOP Breakdown Across Architectures", "toc_title": "Appendix B: Analytical FLOP Breakdown Across Architectures"},
        {"type": "p", "text": "Table B.1 summarizes the exact deterministic analytical MFLOPs (`1 MAC = 2 FLOPs`) for every evaluated ViT configuration and SKDR auxiliary router component across the repository."},
        {
            "type": "table",
            "number": "Table B.1",
            "caption": "Exact Deterministic Analytical MFLOPs by Depth, Classification Head, and Auxiliary Router Component.",
            "headers": ["Architecture / Component", "Input & Tokens", "D02", "D04", "D06", "D08", "D10", "D12 (Full)", "Router / Head Overhead"],
            "col_fracs": [0.22, 0.14, 0.08, 0.08, 0.08, 0.08, 0.08, 0.09, 0.15],
            "aligns": ["L", "C", "C", "C", "C", "C", "C", "C", "C"],
            "font_size": 7.1,
            "rows": [
                ["CIFAR-10 `ReferenceViT` (Exact `src/utils.py`)", "`32x32`, `N=65`", "123.01", "244.85", "366.68", "488.51", "610.34", "—", "Head: `0.0042` MF"],
                ["CIFAR-10 `ReferenceViT` (NB-1/2 Linear)", "`32x32`, `N=65`", "122.07", "244.14", "366.21", "488.29", "610.36", "—", "Linear 20%/step"],
                ["CIFAR-100 `MultiExitViT` / `SKDR` (`C=100`)", "`224x224`, `N=197`", "467.49", "877.14", "1286.80", "1696.45", "2106.10", "2515.75", "302D: `0.2605` / 522D: `0.4487` / Miss: `0.0388` MF"],
                ["PathMNIST-224 `SKDRMedicalViT` (`C=9`)", "`224x224`, `N=197`", "467.46", "877.11", "1286.76", "1696.41", "2106.06", "2515.72", "211D: `0.1789` / Miss: `0.0038` MF"],
                ["DermaMNIST-224 `SKDRDermaViT` (`C=7`)", "`224x224`, `N=197`", "467.46", "877.11", "1286.76", "1696.41", "2106.06", "2515.72", "209D: `0.1772` / Miss: `0.0031` MF"],
            ],
        },
    ]

    return DocSpec(
        doc_type="report",
        running_header="Major Project Technical Report — Difficulty-Aware Dynamic Vision Transformers (SKDR-ViT)",
        running_footer_left="School of Computer Science, UPES Dehradun",
        cover=cover,
        front_pages=front_pages,
        body=body,
    )


if __name__ == "__main__":
    spec = build_technical_report_spec()
    pdf_out = os.path.join(ROOT, "Technical_Report_Adaptive_Dynamic_ViT.pdf")
    docx_out = os.path.join(ROOT, "Technical_Report_Adaptive_Dynamic_ViT.docx")
    stats = build_dual_documents(spec, pdf_out, docx_out)
    print("Technical Report generated successfully:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
