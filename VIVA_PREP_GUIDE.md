# Hardcore Viva Preparation Guide — Adaptive Dynamic Vision Transformer (`SKDR-ViT`)

> **Made for the Team:** Saransh Sinha, Krishna Kumar Maurya, Charanjeet Singh, Saurabh Chauhan  
> **Mentor:** Dr. Vidyanand Mishra | **Institution:** UPES  
> **Goal:** Explain the entire project simply enough that *every* teammate understands it inside-out, while arming you with exact numbers, math, and airtight answers for the toughest viva examiner questions.

---

## 1. The 60-Second Elevator Pitch (Memorize This First)

> *"A normal Vision Transformer (ViT) runs all 12 blocks on every single image—wasting the same heavy compute on an empty microscope slide as on a hard cancer biopsy. In our project, we built **SKDR-ViT (Speculative Kinematic Depth Routing)**. After just **Block 2** (~18.6% of full compute), a tiny neural router predicts a **survival curve** of how likely the model is to be right at each deeper block, **jumps directly** to the predicted exit depth, and runs a **calibrated safety check**—continuing deeper with zero wasted blocks if unsure. To make early exits smart, we train the backbone with **Stop-Gradient Self-Distillation**. We proved our system across **CIFAR-10**, **CIFAR-100**, and two real medical benchmarks: on **PathMNIST-224** (external 50-patient colon cancer hospital cohort), SKDR-ViT **beats the full 12-block ViT by +0.91% accuracy (95.72% vs 94.82%) while saving 61.38% FLOPs**; on **DermaMNIST-224** (HAM10000 skin cancer), it automatically routes malignant cancers **~2× deeper** than benign moles while saving **~59% FLOPs**. Finally, we deployed all 3 domains in a **live CUDA GPU web app**."*

---

## 2. The Full Project Story in 6 Simple Steps (Why Each Step Happened)

Think of our project as a **scientific detective story**—each stage discovered a real problem and solved it in the next stage:

| Stage | What We Did | What We Discovered | Why It Led to the Next Stage |
| :---: | :--- | :--- | :--- |
| **1. CIFAR-10 (Mid-Sem)** | Built a custom 10-block ViT (`80.27%` acc), profiled 10,000 images across 5 depths (`50,000` rows), tested 5 single Depth-2 estimators. | **Learned MLP** (`47.55%` exact depth acc, `60.1%` FLOPs saved) beat 1D scalars (`p = 5.4e-10`). | Mentor feedback: CIFAR-10 ($32\times 32$, 10 classes) is too easy, sample size too small, and underestimation was ~40%. |
| **2. Mentor Roadmap** | Planned scaling to **CIFAR-100 ($224\times 224$)**, **2× unseen data (20,000 images)**, **combined estimators**, and **Medical AI**. | Clear 4-part roadmap for Final Evaluation. | Built Stage 3 & 4 immediately. |
| **3. CIFAR-100 Profiling** | Fine-tuned pretrained `vit_tiny_patch16_224` (12 blocks) + 5 exit heads; profiled `20,000` unseen images $\times 6$ depths = **`120,000` rows** (`88.06%` D12 acc). | Much more balanced depth distribution (`d*` spread cleanly across D2–D12). | Ready to test single vs. combined estimators. |
| **4. CIFAR-100 9-Estimator Benchmark** | Tested 5 Single vs. 4 Combined Depth-2 routers (`N = 2,642` valid test). | Single 1D scalars **collapsed below modal guessing** (`19–20%` vs `22.9%`). **Stacked Meta-Ensemble** hit `30.02%`; **Safety-Conservative** cut underestimation to `25.93%` (`p = 5e-37`). | **Crucial catch:** When we tested *blind* Depth-2 routing honestly on **ALL 3,000 unseen images** (zero filtering), end-to-end accuracy crashed (`55–70%` vs `88.2%`)! |
| **4B & 4C. `SKDR-ViT` Invention** | Invented our **3-Pillar `SKDR-ViT`**: (1) Stop-Gradient Self-Distillation, (2) Depth-2 Survival Router, (3) Calibrated Speculative Verification. Ran 4-way feature ablation. | Self-distillation boosted D4 by **`+23.5%`** (`39.5% → 63.0%`). Full `SKDR-ViT` held **`85.47%` accuracy at `29.0%` FLOPs saved** (Balanced) & **`86.27%`** at `-0.10%` drop. Ablation proved the **lean Hybrid Router** (CLS + Early Logits + Uncertainty) beats heavy 220D kinematics! | Ready for real-world high-stakes clinical deployment! |
| **5. Medical AI (`PathMNIST` & `DermaMNIST`)** | Deployed lean `SKDR-ViT` on **107k colon cancer biopsy patches** (`PathMNIST-224`, external 50-patient hospital test) and **10k skin cancer dermoscopy** (`DermaMNIST-224`). | **PathMNIST:** `95.72%` acc (**`+0.91%` > Full D12!**) at **`61.38%` FLOPs saved**; empty glass exits at `2.0` blocks, stroma at `5.81` blocks. **DermaMNIST:** benign moles exit at `3.54` blocks, malignant cancers route **~2× deeper** (`6.56–7.05` blocks) with **`58.7%` FLOPs saved** (val-tuned Zero-Drop). | Built Stage 6 so examiners can test it live! |
| **6. Live CUDA Web App** | Built FastAPI + CUDA PyTorch + React/Vite/Tailwind app comparing **Standard ViT**, **Dynamic ViT**, and **SKDR-ViT** live on GPU across all 3 domains. | Real GPU `torch.cuda.Event` latency, deferred FLOPs + survival curve reveal, and 5-step TTA reprocessing capped at `5/5` (`HTTP 429`). | Complete end-to-end research + product! |

---

## 3. How `SKDR-ViT` Works (Simple Analogy + Exact Technical Details)

### Simple Analogy for Teammates
Imagine a **hospital ER**:
- **Standard ViT (12 blocks):** Sends *every* patient (even a paper cut) through all 12 specialist doctors. Accurate, but painfully slow and expensive.
- **Standard Dynamic ViT (Sequential Early-Exit):** Checks with a doctor after Block 2, Block 4, Block 6, Block 8, Block 10—stopping at every checkpoint even when the patient clearly needs surgery.
- **Blind Depth-2 Router (Our Stage 1–4 baseline):** Triage nurse at Block 2 guesses *"send them home at Block 4"* and **never double-checks**. If the nurse guessed wrong, the patient gets misdiagnosed!
- **SKDR-ViT (Our Invention):**
  1. **Pillar 1 — Stop-Gradient Self-Distillation (Smarter Junior Doctors):** During training, the senior doctor (Block 12) teaches the junior doctors (Blocks 2, 4, 6, 8, 10) using KL-divergence with **stop-gradient** (`teacher_logits.detach()`), so the senior doctor isn't dragged down by noisy shallow gradients. Now Block 4 is way smarter!
  2. **Pillar 2 — Depth-2 Survival Curve Router (Probabilistic Triage):** At Block 2 (`18.58%` compute), a tiny 2-layer MLP takes `[192D CLS token + Early Logits + 10D Uncertainty/Norms]` and predicts a **6-point survival curve** $\hat{S}(d \mid \mathbf{x}_2) = P(\text{correct at depth } d)$ using `BCEWithLogitsLoss`. It picks the earliest depth $\hat{d}_1$ where $\hat{S}(d) \ge \tau$.
  3. **Pillar 3 — Speculative Jump & Calibrated Verification (Jump + Safety Net):** Instead of stopping at every block, the ViT **jumps straight to $\hat{d}_1$**. At $\hat{d}_1$, a per-depth **Logistic Reliability Calibrator** checks if the exit prediction is truly trustworthy (calibrated reliability $\ge \gamma$).
     - If **YES**: Exit immediately! (Fast & safe.)
     - If **NO**: Do **not** restart! Just keep forwarding the already-computed tokens to the next depth (zero wasted blocks!).

### Key Mathematical Definitions You Might Be Asked on the Board
1. **Stabilized Required Depth ($d^*$):**
   $$d^*(x) = \min \left\{ d \in \mathcal{D} \;\middle|\; \forall d' \ge d,\; \hat{y}_{d'}(x) = \hat{y}_{D_{\max}}(x) = y \right\}$$
   *(Why "stabilized"? If Block 2 guesses "cat" by luck, Block 4 flips to "dog", and Block 10 says "cat", then $d^* = 10$, NOT $2$. This prevents lucky noise from corrupting training targets.)*
2. **Early Uncertainty Signals (at Depth 2):**
   - **Confidence:** $C = \max_k p_k^{(2)}$
   - **Prediction Margin:** $M = p_{(1)}^{(2)} - p_{(2)}^{(2)}$ (gap between top-1 and top-2 probability)
   - **Predictive Entropy:** $H = -\sum_k p_k^{(2)} \log p_k^{(2)}$
3. **Self-Distillation Loss (Pillar 1):**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(z_{12}, y) + \sum_{d \in \{2,4,6,8,10\}} \lambda_d \Big[(1-\alpha)\mathcal{L}_{\text{CE}}(z_d, y) + \alpha T^2 \mathcal{L}_{\text{KL}}\!\big(\sigma(z_d/T)\,\|\,\sigma(\text{sg}(z_{12})/T)\big)\Big]$$
   where $\text{sg}(\cdot)$ is **stop-gradient** (`.detach()`).
4. **Honest FLOP Accounting:**
   - Full `vit_tiny_patch16_224` (12 blocks, 197 tokens, $D=192$): **`2515.75` MFLOPs** (`467.49` MFLOPs at Depth 2 = `18.58%`).
   - Router + D2 head overhead explicitly added to every image: `0.2605` MFLOPs (CIFAR-100 302D), `0.1774` MFLOPs (PathMNIST 211D), `0.1753` MFLOPs (DermaMNIST 209D).
   - Rejected speculative exit check overhead: `0.0388` MFLOPs (CIFAR-100), `0.0038` MFLOPs (PathMNIST).

---

## 4. Numbers Cheat Sheet (100% Verified from Repo CSVs)

| Domain / Experiment | Test Set Size | Full ViT Acc | Best `SKDR-ViT` Operating Point | Real FLOPs Saved | Killer Takeaway |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **CIFAR-10 (Stage 1)** | `1,205` valid | `80.27%` (D10) | Learned MLP: `47.55%` exact $d^*$ | `60.10%` | Beats Margin (`40.17%`) with $p = 5.4 \times 10^{-10}$ |
| **CIFAR-100 Estimators (Stage 4)** | `2,642` valid | `88.06%` (D12) | Stacked: `30.02%` exact; Safety: `25.93%` underest. | `46.6%` / `35.1%` | 1D scalars collapse `< 22.9%` mode; fusion wins |
| **CIFAR-100 `SKDR-ViT` (Stage 4C)** | **`3,000` ALL** | `86.37%` (dist. D12) | Balanced: **`85.47%`** (`-0.90%`) / Strict: **`85.77%`** | **`28.99%`** / **`23.94%`** | Underestimation slashed from `40.5%` → **`1.62%`** |
| **PathMNIST-224 (Stage 5B)** | **`7,180` ALL** (50-pt hosp.) | `94.82%` (D12) | Ultra-Safe: **`95.72%` (`+0.91%`!)** / Strict: **`95.14%`** | **`61.38%`** / **`71.27%`** | **Beats Full D12** & lowers Malignant FNR (`7.19% → 6.89%`) |
| **DermaMNIST-224 (Stage 5C)** | **`2,005` ALL** (official) | `87.98%` (D12) | Val-Tuned Zero-Drop: **`86.28%`** (Melanoma `70.85%`) | **`58.70%`** | Benign moles: `3.54` blocks; Melanoma: `6.56` blocks (**~2× deeper**) |

*(Note on DermaMNIST: CSV-backed Val-Tuned Zero-Drop is `86.28%` / `58.70%` FLOPs saved; higher-threshold oncology sweeps at `τ=0.85, γ=0.93` match Full D12's `77.13%` Melanoma Recall at `40.50%` FLOPs saved.)*

---

## 5. Main Google Colab Files (Which Ones Are Important for Viva)

Out of the **7 Colab notebooks** in the repo root, focus on the **Top 4 Core Notebooks** (especially the first 3!):

### Tier 1 — MUST-KNOW Core Notebooks (Open These If Examiners Ask for Colab Proof)
1. **`Google_Colab_SKDR_ViT_PathMNIST224.ipynb`** *(Most Important — Flagship Medical Result)*
   - Trains Self-Distilled `SKDRMedicalViT` on `89,996` colon cancer patches (`mmap_mode='r'` to prevent Colab RAM OOM), profiles `17,184` unseen patches, trains the lean `211D` Survival Router on Val, evaluates on the **independent 50-patient external hospital cohort (`CRC-VAL-HE-7K`, `N=7,180`)**, and exports `skdr_distilled_vit_pathmnist224.pt` + `skdr_router_bundle_pathmnist224.pt`.
2. **`Google_Colab_SKDR_ViT_DermaMNIST224.ipynb`** *(Hard Medical Stress Test)*
   - Proves our method works even on hard, class-imbalanced skin cancer (`HAM10000`) where shallow static models fail (`D02 = 45.7%` Melanoma Recall). Uses 5-fold OOF calibration on the smaller `1,003`-image Val set and evaluates on `2,005` official test images.
3. **`Google_Colab_SKDR_ViT_CIFAR100.ipynb`** *(Where `SKDR-ViT` Was Invented & Ablated)*
   - Contains the full **3-Pillar `SKDR-ViT`** training + **4-way Kinematic Feature Ablation** (`192D` vs `412D` vs `302D` vs `522D`) proving why we chose the lean Hybrid Survival Router (`302D`) for medical AI.
4. **`Google_Colab_CIFAR100_Estimators_Benchmark.ipynb`** *(9-Estimator Scientific Benchmark)*
   - Compares 5 Single vs 4 Combined Depth-2 estimators on `120k` CIFAR-100 rows, includes cross-dataset CIFAR-10 vs CIFAR-100 analysis and paired McNemar significance tests.

### Tier 2 — Supporting Foundation Notebooks (Keep for Historical Completeness)
5. **`Google_Colab_Dynamic_ViT_CIFAR100.ipynb`** — Non-distilled `MultiExitViT` baseline on CIFAR-100 (`20k` unseen images = `120k` rows). Needed to prove how much self-distillation improved early exits (`+23.5%` at D4).
6. **`Google_Colab_Difficulty_Estimators_50k.ipynb`** — Mid-Sem CIFAR-10 50,000-row estimator benchmark (Learned MLP vs 1D scalars).
7. **`Google_Colab_Dynamic_ViT_CIFAR10.ipynb`** — Mid-Sem custom 10-block CIFAR-10 ViT training & profiling.

---

## 6. Hardcore Viva Q&A Bank (Tough Examiner Questions & Winning Answers)

### Q1. "Why not just use a smaller static ViT (like 6 or 8 blocks) instead of building a dynamic router?"
**Winning Answer:** Look at **DermaMNIST-224** and **CIFAR-100**:
- On **DermaMNIST**, a static 6-block ViT saves `48.85%` FLOPs, but drops Melanoma Recall from `77.13%` down to `66.37%` (`-10.76%` missed cancers!). Static 8-block still drops to `69.51%`. `SKDR-ViT` adapts per image—exiting easy benign moles at `3.54` blocks and spending `6.56–7.05` blocks on malignant lesions—achieving **better Melanoma Recall (`70.85%`) at LESS compute (`4.79` avg blocks, `58.7%` saved)** than Static D08 (`8.0` blocks)!
- On **PathMNIST**, `SKDR-ViT Ultra-Safe` (`4.46` blocks) beats Static D06 (`6.0` blocks) by **`+0.94%` accuracy** AND beats Full D12 (`12.0` blocks) by **`+0.91%`**.

### Q2. "In Stage 1–4, you dropped images where the full model was wrong (`d* = NaN`). Isn't that cheating / oracle filtering?"
**Winning Answer:** **Great catch—we caught that ourselves!**
- During **Stage 1–4**, `d*` is only defined when the full model is right, so excluding `NaN` was valid for *supervised depth-target fitting*, **NOT** for claiming real-world deployment accuracy.
- That is exactly why in **Stage 4B, 4C, 5B, and 5C**, we switched to **100% unfiltered test evaluation (ZERO oracle filtering)**—including every single hard image where even Depth 12 fails (`N=3,000` on CIFAR-100, `N=7,180` on PathMNIST, `N=2,005` on DermaMNIST). And our `SurvivalDepthEstimator` trains on **all** images (target = `0` everywhere if all depths fail).

### Q3. "How can an early-exit model (`SKDR-ViT`) get HIGHER accuracy (`95.72%`) than the Full 12-block ViT (`94.82%`) on PathMNIST?"
**Winning Answer:** This is a well-documented phenomenon called **"overthinking"** under domain shift!
- `PathMNIST`'s test set (`CRC-VAL-HE-7K`) comes from a **different external 50-patient hospital** with slightly different H&E staining.
- Deep layers (Blocks 10–12) over-specialize to training-hospital stain quirks—for example, on `Smooth Muscle`, Full D12 dropped to **`76.18%`** accuracy.
- `SKDR-ViT` exited confidently at an average of **`3.58` blocks** using cleaner mid-level tissue texture features, jumping `Smooth Muscle` accuracy to **`89.86%` (+13.68%)**!

### Q4. "Why did your CIFAR-10 pilot say Prediction Margin was best, while the 10k dataset said Learned MLP was best?"
**Winning Answer:** We ran a **Forensic Audit (`audit/FINAL_AUDIT_REPORT.md`)** and proved it mathematically:
- The pilot had only **100 unique images** (`100 × 5 = 500` rows) → only **`13` valid test images** and **`60` training images**.
- Margin (`6/13 = 46.15%`) beat MLP (`5/13 = 38.46%`) by literally **1 single image** (McNemar exact $p = 1.000$ — pure noise!).
- Margin only fits **4 scalar thresholds**, whereas Learned MLP has **33,285 parameters** in 192D space—starved on 60 samples, unlocked on 5,618 samples (`47.55%` vs `40.17%`, $p = 5.40 \times 10^{-10}$).

### Q5. "Why did you add 'Kinematic' to the name `SKDR-ViT`, and did kinematic features actually help?"
**Winning Answer:** Be **100% honest**—examiners LOVE scientific integrity!
- We hypothesized that Block 1→2 token velocity (`h₂ - h₁`) and attention entropy kinematics (`220D`) would help predict depth.
- In our controlled **4-way CIFAR-100 ablation (`N=3,000`)**, we tested it rigorously:
  - `A1 (192D CLS)`: Test BCE `0.5188`, D2 AUC `0.6446`
  - `A2 (412D CLS + Kinematics)`: Test BCE `0.5174` (`p = 0.25`, **not significant**)
  - `A3 (302D CLS + Early Logits + Uncertainty)`: Test BCE **`0.4977`**, D2 AUC **`0.7429`** (**$p = 3.48 \times 10^{-16}$**)
  - `A4 (522D Full)`: Test BCE `0.5008` (slight overfitting vs A3)
- **Conclusion:** Because we ablated honestly instead of blindly keeping complex features, we **pruned** the 220D kinematics and carried the leaner, faster **`Hybrid Survival Router`** (`211D` / `209D` / `302D`) into Medical AI and our Live Web App!

### Q6. "Why did Stop-Gradient Self-Distillation drop CIFAR-100 Depth-12 accuracy by 1.55% (`88.06% → 86.51%`)?"
**Winning Answer:** **Multi-task capacity trade-off.** Backpropagating 5 shallow exit losses into Blocks 1–10 forces early layers to become discriminative earlier (boosting D4 by **`+23.49%`** and D6 by **`+19.96%`**), which slightly constrains the deep capacity of Blocks 11–12 (`-1.55%`).
- Notice how we **fixed** this in Stage 5 Medical AI (`PathMNIST` & `DermaMNIST`) by using **gentler early-exit loss weights** (`{2: 0.10, 4: 0.20, 6: 0.25, 8: 0.30, 10: 0.35}`) so D12 retained `94.82%` (PathMNIST) and `87.98%` (DermaMNIST)!

### Q7. "How did you prevent data leakage across training, validation, and testing?"
**Winning Answer:** Strict 3-way isolation at every stage:
- **CIFAR-100:** `40,000` images train the ViT; `20,000` **strictly unseen** images are split `14,000` Router Train / `3,000` Val (all $(\tau, \gamma)$ threshold tuning) / `3,000` Held-Out Test (touched once).
- **PathMNIST-224:** `89,996` Train for ViT; `10,004` Val split into `7,002` Router Train / `3,002` Tuning; **`7,180` Independent External 50-Patient Hospital Test Cohort (`CRC-VAL-HE-7K`)** touched once—zero patient overlap!
- **DermaMNIST-224:** `7,007` Train for ViT; `1,003` Val uses **5-fold Out-of-Fold (OOF)** calibration so the calibrator never fits on its own in-sample predictions; **`2,005` Official Test** touched once.

### Q8. "Isn't your router adding extra FLOPs and latency? Did you count that?"
**Winning Answer:** **Yes, 100% transparently!**
- Every reported FLOP number explicitly charges the exact analytical MFLOPs of the Depth-2 exit head + Survival Router (`0.1753–0.2605` MFLOPs — less than `0.01%` of the `2515.75` MFLOPs ViT) **plus** every rejected speculative check (`0.0038–0.0388` MFLOPs).
- In our Live Web App, we also measure real wall-clock GPU latency using `torch.cuda.Event(enable_timing=True)` on an NVIDIA GTX 1650!

### Q9. "What is the difference between Dynamic ViT and SKDR-ViT in your Live Web App?"
**Winning Answer:**
- **Standard ViT:** Always executes all 12 blocks (`2515.75` MFLOPs).
- **Dynamic ViT (Sequential Early-Exit):** Runs blocks sequentially and evaluates the exit classifier + threshold at *every* checkpoint (`2 → 4 → 6 → 8 → 10 → 12`) until confidence passes.
- **SKDR-ViT (Ours):** At Block 2, runs our **Survival Router** to predict the full survival curve $\hat{S}(d \mid \mathbf{x}_2)$, **jumps directly** to the predicted depth $\hat{d}_1$ (skipping intermediate head evaluations), and verifies using a **per-depth calibrated reliability score**; if rejected, it continues forwarding existing tokens with zero wasted blocks.

### Q10. "What happens when the user clicks 'No — Reprocess' in the Live Web App?"
**Winning Answer:** It triggers **progressive GPU Test-Time Augmentation (TTA) + threshold escalation**:
- Attempt 1 is single-view inference; clicking "No — Reprocess" escalates through `2 → 4 → 6 → 8` augmented views with stricter exit thresholds (forcing deeper verification).
- To prevent infinite GPU abuse, it is **strictly capped at 5 total attempts per session** on both frontend UI and backend session store (`HTTP 429 Too Many Requests`).

### Q11. "Why did you choose Block 2 as the Early Information Boundary?"
**Winning Answer:**
- Block 1 (`~10%` compute) only captures raw low-level edges/patch colors—too noisy for semantic difficulty estimation.
- Block 2 (`18.58%` of 12-block ViT) is the earliest layer where global `[CLS]` token attention aggregates across all 197 patches while still leaving **>81% potential compute savings** on the table.

### Q12. "What are the honest limitations and future work of your project?"
**Winning Answer:**
1. **Batching on GPUs:** Dynamic per-image depth works naturally at batch size 1 (clinical / edge inference), whereas large-batch GPU serving requires token/sample compaction (dropping exited images from the active batch tensor).
2. **Backbone Scale:** Validated on `vit_tiny_patch16_224` (5.7M params); scaling to `ViT-Base` (86M) and `ViT-Large` (307M) will yield even larger real-world wall-clock latency speedups because router overhead becomes an even smaller fraction.
3. **Class-Conditional Clinical Thresholds:** Currently $(\tau, \gamma)$ is global per operating preset; future work can use **asymmetric cost-sensitive thresholds** (e.g., higher $\gamma$ whenever a malignant class appears in the top-3 logits).

---

## 7. Suggested 4-Teammate Viva Presentation Split

To look super coordinated in front of the panel, divide ownership cleanly:
1. **Teammate 1 (Problem, Stage 1 & Forensic Audit):** Motivation (uniform ViT compute waste), Stabilized Target $d^*$, CIFAR-10 50k benchmark, why Pilot vs 10k changed (Forensic Audit + McNemar tests).
2. **Teammate 2 (CIFAR-100 Scaling & 9-Estimator Benchmark):** Mentor feedback, 120k CIFAR-100 profiling, why 1D scalars collapse on 100 classes, Combined Estimators (`Stacked`, `Safety-Conservative`), and discovering the blind-routing accuracy drop.
3. **Teammate 3 (`SKDR-ViT` Architecture & Ablation):** The 3 Pillars (Stop-Gradient Self-Distillation, Survival Curve Router, Calibrated Speculative Verification), honest FLOP accounting, and the 4-way Kinematic Feature Ablation (`302D` wins).
4. **Teammate 4 (Medical AI Results & Live CUDA Web App):** `PathMNIST-224` (`+0.91%` > Full D12, `61.38%` FLOPs saved, external 50-patient hospital), `DermaMNIST-224` (2× deeper routing for malignant cancers), and live GPU demo on `/predict`.
