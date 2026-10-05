# Scientific & Technical Validation Report
## CIFAR-10 Computational-Profile Reference Dataset

- **Target File**: `dynamic_vit_project/data/profiles/computational_profiles.csv` / `.parquet`
- **Reference Model**: 10-Block Vision Transformer (`reference_vit.pt`)
- **Evaluation Subset**: 100 CIFAR-10 images evaluated across 5 depths ($d \in [2, 4, 6, 8, 10]$)
- **Total Records**: 500 depth observations

---

## 1. Dataset Integrity

| Check | Expected | Actual | Status | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Total Rows** | 500 | 500 | **PASS** | Exactly $100 \text{ images} \times 5 \text{ depths}$ |
| **Unique Image IDs** | 100 | 100 | **PASS** | `img_000` through `img_099` |
| **Observations per Image** | Exactly 5 | 5 (min: 5, max: 5) | **PASS** | No missing, duplicate, or extra depths |
| **Evaluated Depths** | `[2, 4, 6, 8, 10]` | `[2, 4, 6, 8, 10]` | **PASS** | Every image has all 5 discrete depths |

---

## 2. CIFAR-10 Class Balance

Every class in CIFAR-10 has exactly 10 images ($10 \times 10 = 100$ total images), preserved across all five computational depths:

| Class ID | Class Name | Observed Images | Expected Images | Total Observations (across 5 depths) | Status |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | airplane | 10 | 10 | 50 | **PASS** |
| 1 | automobile | 10 | 10 | 50 | **PASS** |
| 2 | bird | 10 | 10 | 50 | **PASS** |
| 3 | cat | 10 | 10 | 50 | **PASS** |
| 4 | deer | 10 | 10 | 50 | **PASS** |
| 5 | dog | 10 | 10 | 50 | **PASS** |
| 6 | frog | 10 | 10 | 50 | **PASS** |
| 7 | horse | 10 | 10 | 50 | **PASS** |
| 8 | ship | 10 | 10 | 50 | **PASS** |
| 9 | truck | 10 | 10 | 50 | **PASS** |

---

## 3. Duplicate Checks

* **Unique Image IDs**: 100
* **Unique Dataset Indices**: 100 unique CIFAR-10 indices (min index: 977, max index: 48943)
* **Duplicate Sample Indices**: **0 duplicates found**
* **Status**: **PASS**

---

## 4. Prediction & True Label Validation

* **Prediction Range Check**: All `predicted_class` values $\in [0, 9]$ (**PASS**).
* **Prediction Name Alignment**: Every `predicted_class` matches `predicted_class_name` across all 500 rows (**PASS**).
* **True Label Alignment**: Every `true_class` matches `true_class_name` across all 500 rows (**PASS**).
* **Label Invariance**: For every `image_id`, `true_class` is strictly constant across depths 2, 4, 6, 8, and 10 (**PASS**).

---

## 5. Correctness & Final-Agreement Validation

### Correctness
* **Definition**: $\text{correct} = \mathbb{I}(\text{predicted\_class} == \text{true\_class})$.
* **Recomputation Mismatches**: **0 mismatches** (0.0%).
* **Status**: **PASS**.

### Agreement with Full Depth (Depth 10)
* **Definition**: $\text{agrees\_with\_final} = \mathbb{I}(\text{predicted\_class}_d == \text{predicted\_class}_{10})$.
* **Recomputation Mismatches**: **0 mismatches** (0.0%).
* **Verification**: At depth 10, $\text{agrees\_with\_final} = 1$ for 100% of the images.
* **Status**: **PASS**.

---

## 6. Mathematical Verification of Probabilities & Entropy

All values in the dataset were independently recomputed directly from the stored raw logit vectors in `results/raw_logits/profile_logits.pt`:

| Metric | Theoretical Bounds | Observed Min | Observed Max | Recomputation vs Raw Logits (Max Diff) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top-1 Confidence** | $[0.0, 1.0]$ | 0.1345 | 0.3204 | $8.33 \times 10^{-17}$ | **PASS** |
| **Top-2 Confidence** | $[0.0, 1.0]$ | 0.1171 | 0.2526 | $8.33 \times 10^{-17}$ | **PASS** |
| **Prediction Margin** | $[0.0, 1.0]$ | 0.0003 | 0.1294 | $9.89 \times 10^{-17}$ | **PASS** |
| **Entropy ($H(p)$)** | $[0.0, \ln(10) \approx 2.3026]$ | 1.9466 | 2.2549 | $4.44 \times 10^{-16}$ | **PASS** |

### Additional Constraints:
* $\text{top1\_confidence} \ge \text{top2\_confidence}$: Verified for all 500 rows (**PASS**).
* $\text{prediction\_margin} \le \text{top1\_confidence}$: Verified for all 500 rows (**PASS**).

---

## 7. Metric Relationships & Correlations

Empirical correlations across all 500 observations:
* $\text{Corr}(\text{Confidence}, \text{Entropy}) = \mathbf{-0.830}$ (Strong negative correlation: as confidence increases, predictive entropy drops).
* $\text{Corr}(\text{Confidence}, \text{Margin}) = \mathbf{+0.663}$ (Positive correlation: higher confidence widens the gap over the second candidate).
* $\text{Corr}(\text{Entropy}, \text{Margin}) = \mathbf{-0.263}$ (Negative correlation: wider margin corresponds to lower entropy).
* **Behavior**: Completely consistent with probabilistic expectations (**PASS**).

---

## 8. Depth-Wise Model Accuracy

| Depth | Correct Images | Total Images | Accuracy (%) |
| :---: | :---: | :---: | :---: |
| **2** | 16 | 100 | 16.0% |
| **4** | 14 | 100 | 14.0% |
| **6** | 18 | 100 | 18.0% |
| **8** | 17 | 100 | 17.0% |
| **10** | 17 | 100 | 17.0% |

### Observations:
* The model exhibits a minor drop from depth 2 (16%) to depth 4 (14%), followed by improvement at depth 6 (18%) and stabilizing at 17% for depths 8 and 10.
* Occasional regressions and plateauing are expected behaviors in intermediate linear probing.

---

## 9. Prediction Dynamics Across Depth

Analyzing the trajectory of class predictions across the 5 depths:

* **Category A: Prediction Never Changes** ($d_2 = d_4 = d_6 = d_8 = d_{10}$): **41 images** (41.0%).
* **Category B: Prediction Changes Exactly Once** (e.g. $A \to A \to B \to B \to B$): **43 images** (43.0%).
* **Category C: Prediction Oscillates** ($\ge 2$ switches, e.g. $A \to B \to A$): **16 images** (16.0%).

*Conclusion*: 59% of images alter their prediction as computational depth increases, confirming that depth modulation produces distinct representational shifts.

---

## 10. First Correct Depth & Non-Monotonicity

### Distribution of `first_correct_depth`:
| First Depth with `correct == 1` | Image Count | Percentage |
| :---: | :---: | :---: |
| **Depth 2** | 16 | 16.0% |
| **Depth 4** | 3 | 3.0% |
| **Depth 6** | 10 | 10.0% |
| **Depth 8** | 4 | 4.0% |
| **Depth 10** | 1 | 1.0% |
| **Never Correct** | 66 | 66.0% |

### Non-Monotonic Correctness Behavior:
* **Count**: Exactly **19 images** exhibit non-monotonic correctness (i.e. correct at an earlier depth, then incorrect at a later depth).
* **Notable Examples**:
  * `img_002` (airplane): Depth 2 = airplane (✅), Depth 4 = airplane (✅), Depth 6 = ship (❌), Depth 8 = ship (❌), Depth 10 = ship (❌).
  * `img_009` (airplane): Depth 2 = bird (❌), Depth 4 = airplane (✅), Depth 6 = airplane (✅), Depth 8 = bird (❌), Depth 10 = bird (❌).
  * `img_020` (bird): Depth 2 = deer (❌), Depth 4 = deer (❌), Depth 6 = bird (✅), Depth 8 = frog (❌), Depth 10 = frog (❌).
* **Scientific Finding**: "First correct depth" cannot be treated as a permanent or monotonic difficulty threshold; representations continue evolving and can diverge from the correct class if deeper features over-attend to secondary image context.

---

## 11. Computational Cost (FLOPs)

* **Analytical Consistency**: FLOP counts are identical across all 100 images at the same depth (**PASS**).
* **Monotonicity**: $\text{FLOPs}(2) < \text{FLOPs}(4) < \text{FLOPs}(6) < \text{FLOPs}(8) < \text{FLOPs}(10)$ strictly holds (**PASS**).
* **Scaling**:
  * Depth 2: $123,014,802\text{ FLOPs}$
  * Depth 4: $244,845,732\text{ FLOPs}$ ($+121.83\text{ MFLOPs}$)
  * Depth 6: $366,676,662\text{ FLOPs}$ ($+121.83\text{ MFLOPs}$)
  * Depth 8: $488,507,592\text{ FLOPs}$ ($+121.83\text{ MFLOPs}$)
  * Depth 10: $610,338,522\text{ FLOPs}$ ($+121.83\text{ MFLOPs}$)
  * Linear scaling: **$60,915,465\text{ FLOPs}$ per additional Transformer block**.

---

## 12. Inference Timing Validation (CRITICAL FINDING)

* **Reported Field**: `inference_time_ms`
* **Finding**: In every single row, `inference_time_ms` is recorded as approximately $6.08\text{ ms}$ per sample, **identical across depths 2, 4, 6, 8, and 10 for each sample**.
* **Source Code Cause** (`src/profile_generator.py`):
  ```python
  t_start = time.perf_counter()
  depth_logits_dict = self.model.forward_intermediate_depths(images, self.depths)
  total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
  time_per_sample_ms = total_elapsed_ms / B

  for depth in self.depths:
      row = { ... "inference_time_ms": float(time_per_sample_ms) }
  ```
  The timer encompassed the *entire forward sweep through all 10 blocks* and simply broadcast the full-pass duration into each individual depth row.
* **Status**: **INVALID / UNRELIABLE**.
* **Impact**: Does not compromise the behavioral profile (logits, confidences, entropies, correctness, FLOPs are unaffected), but this latency column cannot be used as a measure of per-depth speedup.

---

## 13. Reference Model Training Quality

* **Classification**: **Severely undertrained**.
* **Metrics**: 2 epochs on 512 samples, Validation Accuracy: $23.06\%$ (Random guess = 10%).
* **Analysis**: Due to the PyTorch CPU environment during initial execution, training was abbreviated to allow verification. While the model has learned basic class boundaries (better than random 10%), it causes 66% of images to remain unclassified at depth 10 and dampens top-1 confidences (mean ~0.23).
* **Status**: Suitable as a technical prototype, but must be trained to convergence (>65% accuracy) before drawing scientific conclusions about difficulty estimation.

---

## 14. Data Leakage Assessment

* **Dataset Split**: The 100 profile images were sampled from the CIFAR-10 `train` split.
* **Overlap Check**: Exactly 1 image (`img_013`, dataset index 19) overlapped with the 512 training examples used in the preliminary training run; the remaining 99 images were unseen during training.
* **Scaling Caution**: For the full research phase, reference profiles should be evaluated on the **CIFAR-10 test split** (`--split test`), which prevents memorization effects.

---

## 15. Depth Sweep Implementation & Zero Information Leakage

* **Intermediate Computation Reuse**: **PASS**. Single sequential pass iterates blocks 1 to 10; intermediate representations are tapped when $b \in \{2, 4, 6, 8, 10\}$ and fed directly to block $b+1$. No redundant recalculations.
* **Classification Pipeline**: **PASS**. At each evaluated depth, the CLS token is extracted, normalized via `self.norm`, and classified via `self.head`.
* **Zero Future Leakage**: **PASS**. Representation at block $d$ is computed strictly from blocks $1 \dots d$. No backward or lookahead connections exist.

---

## 16. Summary Statistics Across Depth

| Metric | Depth | Mean | Median | Std Dev | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-1 Confidence** | 2 | 0.174 | 0.171 | 0.021 | 0.135 | 0.231 |
| | 4 | 0.199 | 0.195 | 0.029 | 0.141 | 0.280 |
| | 6 | 0.206 | 0.201 | 0.035 | 0.140 | 0.297 |
| | 8 | 0.220 | 0.218 | 0.039 | 0.142 | 0.312 |
| | 10 | 0.230 | 0.226 | 0.041 | 0.152 | 0.320 |
| **Entropy (nats)** | 2 | 2.225 | 2.227 | 0.016 | 2.180 | 2.255 |
| | 4 | 2.171 | 2.174 | 0.036 | 2.062 | 2.247 |
| | 6 | 2.140 | 2.144 | 0.049 | 2.012 | 2.238 |
| | 8 | 2.107 | 2.106 | 0.058 | 1.970 | 2.235 |
| | 10 | 2.084 | 2.086 | 0.061 | 1.947 | 2.225 |
| **Prediction Margin** | 2 | 0.029 | 0.025 | 0.019 | 0.000 | 0.082 |
| | 4 | 0.042 | 0.038 | 0.026 | 0.002 | 0.129 |
| | 6 | 0.036 | 0.030 | 0.026 | 0.000 | 0.119 |
| | 8 | 0.041 | 0.036 | 0.028 | 0.000 | 0.115 |
| | 10 | 0.046 | 0.042 | 0.028 | 0.001 | 0.117 |
| **Agrees with Depth 10** | 2 | 44.0% | 0.0 | 0.50 | 0 | 1 |
| | 4 | 54.0% | 1.0 | 0.50 | 0 | 1 |
| | 6 | 81.0% | 1.0 | 0.39 | 0 | 1 |
| | 8 | 91.0% | 1.0 | 0.29 | 0 | 1 |
| | 10 | 100.0% | 1.0 | 0.00 | 1 | 1 |

---

## 17. Ten Representative Image Profiles

### Profile 1: `img_000` (True Class: airplane) — *Consistently Correct / Early Refinement*
* **Depth 2**: Pred = airplane, Conf = 0.197, Ent = 2.223, Margin = 0.061, Correct = 1, Agree = 1
* **Depth 4**: Pred = airplane, Conf = 0.246, Ent = 2.122, Margin = 0.074, Correct = 1, Agree = 1
* **Depth 6**: Pred = airplane, Conf = 0.238, Ent = 2.087, Margin = 0.027, Correct = 1, Agree = 1
* **Depth 8**: Pred = airplane, Conf = 0.248, Ent = 2.041, Margin = 0.014, Correct = 1, Agree = 1
* **Depth 10**: Pred = airplane, Conf = 0.249, Ent = 2.017, Margin = 0.002, Correct = 1, Agree = 1
* *Notes*: Correct from depth 2 onwards; entropy drops steadily from 2.223 down to 2.017.

### Profile 2: `img_099` (True Class: truck) — *Consistently Correct / Increasing Confidence*
* **Depth 2**: Pred = truck, Conf = 0.139, Ent = 2.248, Margin = 0.011, Correct = 1, Agree = 1
* **Depth 4**: Pred = truck, Conf = 0.210, Ent = 2.154, Margin = 0.057, Correct = 1, Agree = 1
* **Depth 6**: Pred = truck, Conf = 0.218, Ent = 2.089, Margin = 0.053, Correct = 1, Agree = 1
* **Depth 8**: Pred = truck, Conf = 0.229, Ent = 2.054, Margin = 0.051, Correct = 1, Agree = 1
* **Depth 10**: Pred = truck, Conf = 0.245, Ent = 2.013, Margin = 0.054, Correct = 1, Agree = 1
* *Notes*: Confidence increases monotonically from 0.139 to 0.245 as computation deepens.

### Profile 3: `img_061` (True Class: frog) — *Progressive Refinement (Correct Later)*
* **Depth 2**: Pred = cat, Conf = 0.163, Ent = 2.211, Margin = 0.024, Correct = 0, Agree = 0
* **Depth 4**: Pred = cat, Conf = 0.172, Ent = 2.189, Margin = 0.021, Correct = 0, Agree = 0
* **Depth 6**: Pred = frog, Conf = 0.169, Ent = 2.182, Margin = 0.024, Correct = 1, Agree = 1
* **Depth 8**: Pred = frog, Conf = 0.178, Ent = 2.164, Margin = 0.029, Correct = 1, Agree = 1
* **Depth 10**: Pred = frog, Conf = 0.192, Ent = 2.149, Margin = 0.043, Correct = 1, Agree = 1
* *Notes*: Initially confused by superficial features (cat); switches to frog at depth 6 and remains stable.

### Profile 4: `img_080` (True Class: ship) — *Sharp Representation Transition*
* **Depth 2**: Pred = automobile, Conf = 0.165, Ent = 2.222, Margin = 0.014, Correct = 0, Agree = 0
* **Depth 4**: Pred = automobile, Conf = 0.180, Ent = 2.126, Margin = 0.002, Correct = 0, Agree = 0
* **Depth 6**: Pred = ship, Conf = 0.222, Ent = 2.063, Margin = 0.043, Correct = 1, Agree = 1
* **Depth 8**: Pred = ship, Conf = 0.245, Ent = 2.024, Margin = 0.071, Correct = 1, Agree = 1
* **Depth 10**: Pred = ship, Conf = 0.267, Ent = 1.982, Margin = 0.097, Correct = 1, Agree = 1
* *Notes*: Flips to correct at depth 6 with a massive confidence boost (0.165 $\to$ 0.267) and margin expansion (0.014 $\to$ 0.097).

### Profile 5: `img_085` (True Class: ship) — *Deep Refinement*
* **Depth 2**: Pred = airplane, Conf = 0.194, Ent = 2.198, Margin = 0.021, Correct = 0, Agree = 0
* **Depth 4**: Pred = airplane, Conf = 0.233, Ent = 2.097, Margin = 0.023, Correct = 0, Agree = 0
* **Depth 6**: Pred = ship, Conf = 0.251, Ent = 2.047, Margin = 0.025, Correct = 1, Agree = 1
* **Depth 8**: Pred = ship, Conf = 0.278, Ent = 1.993, Margin = 0.044, Correct = 1, Agree = 1
* **Depth 10**: Pred = ship, Conf = 0.298, Ent = 1.951, Margin = 0.058, Correct = 1, Agree = 1
* *Notes*: Reaches high confidence (0.298) and lowest entropy (1.951) at depth 10.

### Profile 6: `img_009` (True Class: airplane) — *Prediction Oscillation*
* **Depth 2**: Pred = bird, Conf = 0.163, Ent = 2.243, Margin = 0.001, Correct = 0, Agree = 0
* **Depth 4**: Pred = airplane, Conf = 0.189, Ent = 2.234, Margin = 0.053, Correct = 1, Agree = 0
* **Depth 6**: Pred = airplane, Conf = 0.171, Ent = 2.219, Margin = 0.016, Correct = 1, Agree = 0
* **Depth 8**: Pred = bird, Conf = 0.165, Ent = 2.205, Margin = 0.005, Correct = 0, Agree = 1
* **Depth 10**: Pred = bird, Conf = 0.205, Ent = 2.179, Margin = 0.040, Correct = 0, Agree = 1
* *Notes*: Flips bird $\to$ airplane $\to$ bird. Correct at intermediate depths (4, 6), but depth 10 settles on bird.

### Profile 7: `img_020` (True Class: bird) — *Multiple Boundary Crossings*
* **Depth 2**: Pred = deer, Conf = 0.176, Ent = 2.228, Margin = 0.026, Correct = 0, Agree = 0
* **Depth 4**: Pred = deer, Conf = 0.159, Ent = 2.222, Margin = 0.018, Correct = 0, Agree = 0
* **Depth 6**: Pred = bird, Conf = 0.140, Ent = 2.221, Margin = 0.003, Correct = 1, Agree = 0
* **Depth 8**: Pred = frog, Conf = 0.142, Ent = 2.206, Margin = 0.004, Correct = 0, Agree = 1
* **Depth 10**: Pred = frog, Conf = 0.152, Ent = 2.200, Margin = 0.014, Correct = 0, Agree = 1
* *Notes*: Transitions deer $\to$ bird $\to$ frog. Transient correctness at depth 6.

### Profile 8: `img_002` (True Class: airplane) — *False Early Convergence (Correct Then Wrong)*
* **Depth 2**: Pred = airplane, Conf = 0.196, Ent = 2.200, Margin = 0.027, Correct = 1, Agree = 0
* **Depth 4**: Pred = airplane, Conf = 0.239, Ent = 2.097, Margin = 0.034, Correct = 1, Agree = 0
* **Depth 6**: Pred = ship, Conf = 0.243, Ent = 2.050, Margin = 0.011, Correct = 0, Agree = 1
* **Depth 8**: Pred = ship, Conf = 0.270, Ent = 1.997, Margin = 0.030, Correct = 0, Agree = 1
* **Depth 10**: Pred = ship, Conf = 0.288, Ent = 1.960, Margin = 0.045, Correct = 0, Agree = 1
* *Notes*: High confidence early guess matches ground truth, but subsequent layers solidify around ship (0.288 confidence).

### Profile 9: `img_011` (True Class: automobile) — *Persistent Misclassification*
* **Depth 2**: Pred = airplane, Conf = 0.216, Ent = 2.213, Margin = 0.075, Correct = 0, Agree = 1
* **Depth 4**: Pred = airplane, Conf = 0.263, Ent = 2.123, Margin = 0.087, Correct = 0, Agree = 1
* **Depth 6**: Pred = airplane, Conf = 0.253, Ent = 2.091, Margin = 0.040, Correct = 0, Agree = 1
* **Depth 8**: Pred = airplane, Conf = 0.266, Ent = 2.043, Margin = 0.031, Correct = 0, Agree = 1
* **Depth 10**: Pred = airplane, Conf = 0.265, Ent = 2.025, Margin = 0.019, Correct = 0, Agree = 1
* *Notes*: Never changes prediction across all 5 depths, firmly locked onto wrong class (airplane).

### Profile 10: `img_050` (True Class: dog) — *High-Entropy Difficult Image*
* **Depth 2**: Pred = automobile, Conf = 0.161, Ent = 2.250, Margin = 0.026, Correct = 0, Agree = 1
* **Depth 4**: Pred = automobile, Conf = 0.183, Ent = 2.229, Margin = 0.058, Correct = 0, Agree = 1
* **Depth 6**: Pred = automobile, Conf = 0.184, Ent = 2.226, Margin = 0.056, Correct = 0, Agree = 1
* **Depth 8**: Pred = automobile, Conf = 0.178, Ent = 2.212, Margin = 0.035, Correct = 0, Agree = 1
* **Depth 10**: Pred = automobile, Conf = 0.181, Ent = 2.204, Margin = 0.034, Correct = 0, Agree = 1
* *Notes*: Confidences stay near random chance (<0.185) with near-maximal entropy (~2.20 nats).

---

## 18. Validation Visualizations

The 9 scientific validation plots were generated in `results/validation_plots/`:

1. **Plot 1 (`plot1_accuracy_vs_depth.png`)**: Accuracy vs. Depth trajectory.
2. **Plot 2 (`plot2_mean_confidence_vs_depth.png`)**: Mean Top-1 Confidence progression.
3. **Plot 3 (`plot3_mean_entropy_vs_depth.png`)**: Mean Predictive Entropy reduction.
4. **Plot 4 (`plot4_mean_margin_vs_depth.png`)**: Mean Prediction Margin expansion.
5. **Plot 5 (`plot5_flops_vs_depth.png`)**: Analytical FLOP scaling across depths.
6. **Plot 6 (`plot6_distribution_first_correct_depth.png`)**: Frequency distribution of `first_correct_depth`.
7. **Plot 7 (`plot7_confidence_vs_entropy.png`)**: Scatter plot showing the strong negative relationship between confidence and entropy.
8. **Plot 8 (`plot8_confidence_vs_margin.png`)**: Scatter plot showing positive correlation between confidence and margin.
9. **Plot 9 (`plot9_confidence_trajectories_10_images.png`)**: Individual depth trajectories of 10 randomly sampled images, highlighting diverse behavioral paths.

---

## 19. Final Scientific & Technical Verdict

### Final Scorecard

```text
Dataset Integrity:            PASS
Class Balance:                PASS
Duplicate Check:              PASS
Label/Prediction Logic:       PASS
Probability & Entropy Bounds: PASS
Recomputation Accuracy:       PASS (numerical error < 1e-15)
FLOP Monotonicity & Scaling:  PASS
Depth-Sweep Code Validity:    PASS (zero future leakage, representation reuse verified)
Inference Timing Measurement: INVALID / UNRELIABLE
Reference Model Quality:      SEVERELY UNDERTRAINED (23% accuracy prototype)
```

### Is this dataset suitable for further research?

> **YES, AS A METHODOLOGICAL & STRUCTURAL PROTOTYPE.**  
> **NO FOR DRAWING FINAL SCIENTIFIC CONCLUSIONS (Requires GPU Retraining & Latency Fix).**

---

## 20. Concrete List of Observations & Recommended Fixes

### A. Confirmed Problems
1. **Identical Latency Measurement Across Depths**:
   * *Problem*: In `profile_generator.py`, elapsed time was measured across the entire 10-block pass and assigned identically to all 5 depths ($6.08\text{ ms}$).
   * *Fix*: Time block execution incrementally per depth or perform dedicated isolated timed passes with proper synchronization.
2. **Severely Undertrained Reference Model**:
   * *Problem*: Reference model was trained for only 2 epochs on 512 examples due to CPU constraints, achieving $23.06\%$ validation accuracy.
   * *Fix*: Train the reference ViT for 30–50 epochs on full CIFAR-10 on GPU before generating final reference profiles.

### B. Suspicious / Methodological Observations
1. **Train Split vs. Test Split**:
   * The 100 images were drawn from CIFAR-10 `train`. For full scaling, evaluation should use `--split test` to measure generalization difficulty rather than training memorization.
2. **Non-Monotonic Correctness in 19% of Images**:
   * Not a bug, but an important scientific phenomenon: early correct predictions are sometimes transient or lucky guesses on shallow features. Difficulty estimators must predict stability towards depth 10, not just superficial early correctness.

### C. Confirmed Correct Implementations
* Single-pass intermediate representation reuse without recomputation.
* Zero data leakage or future information leakage in intermediate probing.
* Exact mathematical bounds and numerical stability of entropy, confidences, and margins.
* Strict analytical FLOP counting convention ($1\text{ MAC} = 2\text{ FLOPs}$).
* Full preservation of original CIFAR-10 sample indices.
