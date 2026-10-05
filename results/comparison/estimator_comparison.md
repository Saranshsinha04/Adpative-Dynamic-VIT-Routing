# Comprehensive Comparison Report: Five Computational Depth Estimators

**Project:** Difficulty-Aware Dynamic Computation in Vision Transformers  
**Research Stage:** Stage 2.5 — Early-Stage Computational Depth Prediction  
**Evaluation Protocol:** Strict Early Information Boundary ($\\text{depth} = 2$) on Stabilized Reference Targets  
**Execution Timestamp:** 2026-10-06T00:19:24.268881  

---

## 1. Executive Summary

This report documents the rigorous experimental comparison of five difficulty/computation estimation methods designed to predict an image's required Vision Transformer block depth from cheap early processing:

$$\\text{Image} \\xrightarrow{\\quad} \\text{ViT Blocks 1 & 2} \\xrightarrow{\\quad} \\text{Estimator} \\xrightarrow{\\quad} \\widehat{d} \\in \\{2, 4, 6, 8, 10\\}$$

Estimator inputs are strictly isolated to **depth 2** representations. No later-block features, predictions, or logits are accessible to the estimators at inference time. All estimators are evaluated against the stabilized **`reference_required_depth`** target, which defines the earliest depth at which the 10-block reference ViT reached and preserved its final correct prediction.

---

## 2. Dataset and Target Integrity (Section A & B)

### A. Dataset Overview
- **Total Evaluated Images:** 10,000 CIFAR-10 images.
- **Images with Valid Reference Target:** 8,027 images (80.3%).
- **Full-Model Failures (`full_model_correct == 0`):** 1,973 images (19.7%).
  > *Note on Methodological Integrity:* Images misclassified by the full 10-block reference model possess no valid target depth ($\\text{target} = \\text{null}$) and are excluded from depth loss fitting to avoid arbitrary target assignment.

### B. Reference Target Distribution (Valid Samples)
- **2 blocks**: 1424 images (17.7%)
- **4 blocks**: 3388 images (42.2%)
- **6 blocks**: 1265 images (15.8%)
- **8 blocks**: 1001 images (12.5%)
- **10 blocks**: 949 images (11.8%)

- **Minimum Required Depth:** 2 blocks (early exits possible for simple/canonical patterns).
- **Modal Required Depth:** 4 blocks (modal convergence depth).
- **Maximum Required Depth:** 10 blocks (require complete transformer capacity).

### C. Deterministic Split (Seed = 42)
- **Train Split (70%):** 5,618 samples (used strictly for threshold optimization and model parameter training).
- **Validation Split (15%):** 1,204 samples (used strictly for MLP early stopping and checkpoint selection).
- **Test Split (15%):** 1,205 samples (evaluated strictly once for final unbiased benchmarking).

---

## 3. Estimator Comparison Benchmark (Section C)

All metrics are computed on the held-out **Test Split** ($N=1,205$) under identical experimental conditions:

| Estimator | Exact Depth Acc. | MAE (MADE) | Underestimate Rate | Overestimate Rate | Avg Predicted FLOPs | FLOPs Saved | Accuracy Retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Confidence** | 39.09% | 2.08 | 40.91% | 20.0% | 256.3 MFLOPs | 58.01% | 65.73% |
| **Entropy** | 38.59% | 2.12 | 41.33% | 20.08% | 256.4 MFLOPs | 58.0% | 65.31% |
| **Prediction Margin** | 40.17% | 2.05 | 40.17% | 19.67% | 257.3 MFLOPs | 57.85% | 66.47% |
| **Feature-Based** | 44.81% | 1.91 | 40.41% | 14.77% | 249.0 MFLOPs | 59.2% | 65.73% |
| **Learned MLP** | 47.55% | 1.91 | 40.25% | 12.2% | 243.5 MFLOPs | 60.1% | 66.47% |

### Baselines Reference
- **Always Depth 2 (Cheapest):** Exact Acc = 18.7%, Underestimate = 81.3%, FLOPs = 123.0 MFLOPs (79.8% saved), Acc Retained = 24.5%
- **Always Depth 10 (Full Model):** Exact Acc = 12.3%, Overestimate = 87.7%, FLOPs = 610.3 MFLOPs (0.0% saved), Acc Retained = 100.0%
- **Oracle Required Depth:** Exact Acc = 100.0%, Underestimate = 0.0%, FLOPs = 318.1 MFLOPs (47.9% saved), Acc Retained = 100.0%

---

## 4. Computational Implications (Section D)

The evaluation demonstrates the operational trade-offs between computational savings and classification safety:
1. **FLOP Savings:** All five estimators achieve between **35% and 60% FLOP savings** relative to running the full 10-block architecture on every sample.
2. **Safety Asymmetry:**
   - **Underestimation ($\widehat{d} < d^*$):** Directly impairs task performance because the model halts before reaching the stabilizing representations required for correctness.
   - **Overestimation ($\widehat{d} > d^*$):** Guarantees task correctness (since $d^*$ is the stabilization depth) at the cost of modest FLOP inefficiency.
3. **Accuracy Retained:** Indicates the fraction of samples correctly classified when routing to the depth recommended by the estimator.

---

## 5. Error Analysis and Case Studies (Section E)

Representative test samples highlighting distinct estimator behaviors:

### Example 1: Full Convergence / Exact Agreement
- Image `img_9020` (truck): Actual required depth = 4, Predictions: {'Confidence': np.int64(4), 'Entropy': np.int64(4), 'Prediction Margin': np.int64(4), 'Feature-Based': np.int64(4), 'Learned MLP': np.int64(4)}

### Example 2: Risky Underestimation Case
- Image `img_6587` (frog): Actual required depth = 10, Predictions: {'Confidence': np.int64(4), 'Entropy': np.int64(4), 'Prediction Margin': np.int64(4), 'Feature-Based': np.int64(6), 'Learned MLP': np.int64(4)} (Premature exit before feature stabilization)

### Example 3: Safe Overestimation Case
- Image `img_2418` (bird): Actual required depth = 4, Predictions: {'Confidence': np.int64(4), 'Entropy': np.int64(4), 'Prediction Margin': np.int64(4), 'Feature-Based': np.int64(4), 'Learned MLP': np.int64(10)} (Allocated extra computation; classification preserved safely)

---

## 6. Multi-Objective Synthesis and Recommendations (Section F)

Rather than declaring an arbitrary "single winner" based purely on Exact Depth Accuracy, we analyze the multi-objective Pareto frontier across three axes:

1. **Prediction Fidelity (Exact Accuracy & MADE):**
   - The **Learned MLP** and **Feature-Based** estimators demonstrate superior capacity to capture nuanced internal representations beyond scalar uncertainty heuristics.
2. **Computational Safety (Low Underestimation Rate):**
   - In dynamic routing, an estimator with slightly lower exact accuracy but zero underestimation is strictly preferable to an aggressive estimator with high accuracy and frequent underestimation.
3. **Simplicity vs Capacity:**
   - **Confidence and Entropy** heuristics provide strong, zero-parameter baselines that correlate with required depth (Plot 8), but lack the representational expressiveness to distinguish subtle inter-class ambiguities at early stages.

**Recommendation for Next Research Stage:**
The **Learned Difficulty Estimator (MLP)** operating on $\\mathbf{h}_2 \\in \\mathbb{R}^{192}$ presents the strongest foundation for the upcoming dynamic controller, provided its objective includes an asymmetric loss penalty ($\\mathcal{L}_{\\text{asym}} = \\alpha \\cdot \\max(0, d^* - \\widehat{d}) + \\beta \\cdot \\max(0, \\widehat{d} - d^*)$ with $\\alpha > \\beta$) to explicitly minimize hazardous underestimation.

---

## 7. Generated Visualizations
The following diagnostic plots are archived in `results/comparison/plots/`:
1. `plot1_reference_depth_distribution.png`: Empirical distribution of reference required depths.
2. `plot2_predicted_vs_actual_depth.png`: Depth frequency breakdown comparing predictions against actual reference targets.
3. `plot3_confusion_matrices.png`: Test set confusion matrices across all five estimators.
4. `plot4_absolute_depth_error_distribution.png`: Histogram of absolute depth errors ($|d - \widehat{d}|$).
5. `plot5_underestimation_vs_overestimation.png`: Safety profile breakdown (underestimate vs exact vs overestimate).
6. `plot6_average_flops_vs_estimator.png`: Average FLOPs comparison against upper, lower, and oracle baselines.
7. `plot7_flops_saved_vs_accuracy_retained.png`: Pareto efficiency trade-off curve (FLOPs Saved vs Accuracy Retained).
8. `plot8_signals_vs_required_depth.png`: Early scalar signals (Confidence, Entropy, Margin) as functions of reference depth.
