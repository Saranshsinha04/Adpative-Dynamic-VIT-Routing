# Difficulty-Aware Dynamic Computation in Vision Transformers

This repository contains the complete research pipeline for **Difficulty-Aware Dynamic Computation in Vision Transformers (ViTs)** on CIFAR-10.

The project investigates whether the computational depth ultimately required by a Vision Transformer for an image can be predicted from cheap internal information available after early processing blocks ($\text{depth} = 2$).

---

## 1. Project Architecture and Workflow

The system is organized into modular research stages:

```text
                  CIFAR-10 Input Image
                           │
       ┌───────────────────┴───────────────────┐
       ▼                                       ▼
Stage 1 & 2: Offline Profiling           Stage 2.5: Early Estimation
10-Block Reference ViT                   ViT Blocks 1 & 2 ONLY
Evaluated at depths: [2, 4, 6, 8, 10]    Early Signals & Features (h₂ ∈ ℝ¹⁹²)
       │                                       │
       ▼                                       ▼
Stabilized Reference Target:             Five Difficulty Estimators:
earliest depth where correct & stable    1. Confidence
(reference_required_depth)               2. Entropy
       │                                 3. Prediction Margin
       │                                 4. Feature-Based (Linear)
       │                                 5. Learned MLP (DepthMLP)
       │                                       │
       └───────────────────┬───────────────────┘
                           ▼
             Multi-Objective Evaluation:
             • Exact Depth Accuracy (%)
             • Mean Absolute Depth Error (MADE)
             • Underestimate Rate (% - Critical Safety Metric)
             • Overestimate Rate (%)
             • FLOPs Saved (%) vs Full Model
             • Accuracy Retained (%)
```

---

## 2. Directory Structure

```text
dynamic_vit_project/
├── configs/
│   └── default_config.yaml         # Architecture and experiment hyperparameters
├── data/
│   ├── raw/                        # CIFAR-10 dataset (batches)
│   └── profiles/
│       ├── computational_profiles.parquet
│       └── computational_profiles.csv  # 500 multi-depth observations
├── checkpoints/
│   ├── reference_vit.pt            # Trained reference ViT weights (80.27% accuracy)
│   └── learned_estimator.pt        # Trained Learned MLP difficulty estimator
├── results/
│   ├── targets/
│   │   └── reference_targets.csv   # Image-level reference depth targets (86 valid, 14 failures)
│   ├── comparison/
│   │   ├── dataset_splits.csv      # Deterministic 70/15/15 train/val/test splits
│   │   ├── early_features_depth2.pt# Cached early CLS token embeddings (dim=192)
│   │   ├── estimator_comparison_results.csv
│   │   ├── estimator_predictions.csv
│   │   ├── estimator_experiment_metadata.json
│   │   ├── estimator_comparison.md # Detailed experimental report
│   │   ├── plots/                  # Diagnostic plots 1 through 8
│   │   ├── confidence/             # Fitted confidence thresholds
│   │   ├── entropy/                # Fitted entropy thresholds
│   │   ├── margin/                 # Fitted margin thresholds
│   │   ├── feature_based/          # Fitted logistic regression model
│   │   └── learned/                # Learned MLP checkpoint
│   ├── plots/                      # Reference model diagnostic curves
│   └── validation_plots/           # Master validation suite plots
├── src/
│   ├── dataset.py                  # CIFAR-10 loader & balanced deterministic sampler
│   ├── model.py                    # 10-block reference ViT with early feature extraction
│   ├── metrics.py                  # Probabilities, margins, entropies, correctness
│   ├── profile_generator.py        # Depth sweep execution & profiling pipeline
│   ├── train.py                    # Reference ViT training loop
│   ├── utils.py                    # Analytical FLOP counter, seeding, device detection
│   ├── targets/
│   │   └── reference_depth.py      # Reference required-depth target derivation
│   └── estimators/
│       ├── base.py                 # Common BaseEstimator interface
│       ├── confidence.py           # Estimator 1: Early top-1 confidence
│       ├── entropy.py              # Estimator 2: Early predictive entropy
│       ├── margin.py               # Estimator 3: Early prediction margin
│       ├── feature_based.py        # Estimator 4: Regularized feature mapping
│       └── learned.py              # Estimator 5: DepthMLP neural estimator
├── scripts/
│   ├── train_reference.py          # Stage 1: Train reference ViT
│   ├── generate_profiles.py        # Stage 2: Generate computational profiles
│   ├── generate_targets.py         # Stage 2.1: Derive stabilized depth targets
│   └── compare_estimators.py       # Stage 2.5: Unified estimator comparison framework
├── tests/
│   ├── test_validation.py          # Automated validation test suite
│   └── run_full_validation.py      # Comprehensive 27-check runner
├── requirements.txt
└── README.md
```

---

## 3. Strict Methodological Principles

### A. The Operational Target: `reference_required_depth`
To prevent misleading exits due to transient non-monotonic fluctuations, the required computational depth is defined as:
> **The earliest evaluated depth at which the model's prediction is correct relative to the true label, agrees with the full-depth (10-block) prediction, and remains identical to the full-depth prediction at every subsequently evaluated depth.**

- Images where the full 10-block model is incorrect are marked `full_model_correct = 0` with `reference_required_depth = null`. They are preserved for dataset analysis but excluded from depth loss fitting to prevent arbitrary target assignment.

### B. The Early Information Boundary ($\text{EARLY\_DEPTH} = 2$)
Estimators predict future computational need *before* expensive computation is performed:
- Allowed inputs: Block-2 logits, probabilities, confidence, entropy, margin, or internal representations ($\mathbf{h}_2 \in \mathbb{R}^{192}$).
- Prohibited inputs: Any information from blocks 3, 4, 6, 8, or 10.

### C. Split Isolation
- All estimators are fitted strictly on the **Training split (70%)**.
- Hyperparameter selection and early stopping use the **Validation split (15%)**.
- Final multi-objective metrics are evaluated once on the **Held-out Test split (15%)**.

---

## 4. Benchmark Results

Evaluated on the held-out test split under identical experimental conditions:

| Estimator | Exact Depth Acc. | MAE (MADE) | Underestimate Rate | Overestimate Rate | Avg FLOPs | FLOPs Saved | Accuracy Retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Confidence** | 7.69% | 2.46 | 38.46% | 53.85% | 347.9 MFLOPs | 42.99% | 84.62% |
| **Entropy** | 7.69% | 2.77 | 38.46% | 53.85% | 366.7 MFLOPs | 39.92% | 84.62% |
| **Prediction Margin** | **46.15%** | 2.31 | 38.46% | **15.38%** | **263.6 MFLOPs** | **56.81%** | **92.31%** |
| **Feature-Based** | 30.77% | 2.62 | **30.77%** | 38.46% | 357.3 MFLOPs | 41.46% | 84.62% |
| **Learned MLP** | 38.46% | **2.15** | **30.77%** | 30.77% | 329.2 MFLOPs | 46.06% | 84.62% |

### Baseline References
- **Always Depth 2 (Cheapest):** Exact Acc = 7.7%, Underestimate = 92.3%, FLOPs = 123.0 MFLOPs (79.8% saved), Acc Retained = 23.1%
- **Always Depth 10 (Full Model):** Exact Acc = 15.4%, Overestimate = 84.6%, FLOPs = 610.3 MFLOPs (0.0% saved), Acc Retained = 100.0%
- **Oracle Required Depth:** Exact Acc = 100.0%, Underestimate = 0.0%, FLOPs = 347.9 MFLOPs (43.0% saved), Acc Retained = 100.0%

---

## 5. Execution Guide

### 1. Derive Stabilized Reference Targets
```bash
python scripts/generate_targets.py \
    --profiles-path data/profiles/computational_profiles.csv \
    --output-dir results/targets
```

### 2. Run Unified Estimator Comparison
```bash
python scripts/compare_estimators.py --estimators all
```

*To evaluate specific estimators:*
```bash
python scripts/compare_estimators.py --estimators confidence entropy margin
python scripts/compare_estimators.py --estimators feature learned
```

---

## 6. Generated Visualizations

Plots are saved to `results/comparison/plots/`:
1. `plot1_reference_depth_distribution.png`: Distribution of required depth targets across valid samples.
2. `plot2_predicted_vs_actual_depth.png`: Depth frequency comparison of estimator predictions against reference targets.
3. `plot3_confusion_matrices.png`: Test set confusion matrices across all five estimators.
4. `plot4_absolute_depth_error_distribution.png`: Histogram of absolute depth errors ($|d - \widehat{d}|$).
5. `plot5_underestimation_vs_overestimation.png`: Safety breakdown (Underestimate vs Exact vs Overestimate).
6. `plot6_average_flops_vs_estimator.png`: Average FLOPs comparison against baselines.
7. `plot7_flops_saved_vs_accuracy_retained.png`: Pareto frontier of computational savings vs accuracy retained.
8. `plot8_signals_vs_required_depth.png`: Early signals (Confidence, Entropy, Margin) as functions of required depth.
