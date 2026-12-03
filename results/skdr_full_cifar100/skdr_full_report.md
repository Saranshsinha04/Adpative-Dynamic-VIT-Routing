# Full 3-Pillar `SKDR-ViT` Audit, Kinematic Ablation & Master CIFAR-100 Benchmark Report

**Generated:** 2026-12-02T03:17:38.836778  
**Dataset:** 20,000 Unseen CIFAR-100 Images (`120,000` depth rows, zero oracle filtering; `14,000` Train / `3,000` Val / `3,000` Test)  
**Exact Overhead Charged:** `0.4487` MFLOPs (522D Kinematic Survival Router + Block 1–2 Attention Extraction + Depth-2 Head) + `0.0388` MFLOPs per rejected speculative check.

---

## 1. Anti-Procrastination Self-Distillation Impact (All 20,000 Unseen Images)

| Depth | MFLOPs | Non-Distilled Acc | Self-Distilled Acc | Δ Accuracy | Non-Distilled $d^*$ Share | Self-Distilled $d^*$ Share |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D02** | 467.49 | 20.35% | 35.09% | +14.74% | 17.15% | 34.75% |
| **D04** | 877.14 | 39.47% | 62.96% | +23.49% | 19.58% | 30.64% |
| **D06** | 1286.80 | 55.48% | 75.45% | +19.96% | 18.47% | 15.85% |
| **D08** | 1696.45 | 67.62% | 81.07% | +13.45% | 17.12% | 8.87% |
| **D10** | 2106.10 | 84.60% | 85.28% | +0.68% | 21.16% | 6.93% |
| **D12** | 2515.75 | 88.06% | 86.51% | -1.55% | 6.52% | 2.97% |

- **Oracle Ideal Max Savings:** Jumped from **`44.76%`** (`1389.7` MFLOPs) $\longrightarrow$ **`60.00%`** (`1006.2` MFLOPs).
- **Early Convergence Shift:** **`65.39%`** of valid 100-class images now stabilize permanently by Depth 4 (up from `36.73%`).
- **Honest Trade-Off Noted:** Jointly backpropagating 6 exits shifted Depth-12 accuracy by `-1.55%` (`88.06% -> 86.51%`) while boosting Depth 4 by **`+23.49%`**, Depth 6 by **`+19.96%`**, and Depth 8 by **`+13.45%`**.

---

## 2. Depth-2 Kinematic & Spatial Feature Ablation (`N = 3,000` Test)

| Feature Set (Strictly Depth 2) | Dim | Test Survival BCE | Mean ROC-AUC | D2 Pearson $r$ | Exact $d^*$ Acc | Within ±1 Step | MAE (Blocks) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1: Static CLS Only (192D)** | 192 | 0.5188 | 0.5927 | 0.2578 | 39.60% | 73.5% | 2.14 |
| **A2: CLS + Kinematics & Attn (412D, No Logits)** | 412 | 0.5174 | 0.6025 | 0.2679 | 39.71% | 74.1% | 2.13 |
| **A3: Hybrid CLS + Logits + Unc (302D, No Kin)** | 302 | 0.4977 | 0.6412 | 0.4421 | 45.97% | 77.4% | 1.87 |
| **A4: Full SKDR Features (522D)** | 522 | 0.5008 | 0.6372 | 0.4276 | 46.01% | 76.5% | 1.90 |

---

## 3. Master End-to-End Leaderboard (`N = 3,000` ALL Unseen Test Images)

| Method | Group | Top-1 Acc (%) | Δ vs Own D12 | Acc Retained (Valid) | Underest. (Valid) | Spec. Hit Rate | Avg MFLOPs | Real FLOPs Saved |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static Distilled D02** | Static Self-Distilled | 35.57% | -50.80% | 39.41% | 64.69% | — | 467.5 | 81.42% |
| **Static Distilled D04** | Static Self-Distilled | 63.80% | -22.57% | 70.67% | 34.20% | — | 877.1 | 65.13% |
| **Static Distilled D06** | Static Self-Distilled | 74.83% | -11.53% | 83.71% | 19.03% | — | 1286.8 | 48.85% |
| **Static Distilled D08** | Static Self-Distilled | 80.80% | -5.57% | 90.78% | 9.84% | — | 1696.5 | 32.57% |
| **Static Distilled D10** | Static Self-Distilled | 85.33% | -1.03% | 97.26% | 2.74% | — | 2106.1 | 16.28% |
| **Static Distilled D12** | Static Self-Distilled | 86.37% | +0.00% | 100.00% | 0.00% | — | 2515.8 | 0.00% |
| **Blind Distilled: Prediction Margin** | Blind Self-Distilled | 63.37% | -23.00% | 70.28% | 34.00% | — | 883.7 | 64.87% |
| **Blind Distilled: Static CLS MLP (192D)** | Blind Self-Distilled | 53.00% | -33.37% | 58.63% | 46.31% | — | 688.5 | 72.63% |
| **Blind Distilled: Full Kinematic MLP (522D)** | Blind Self-Distilled | 58.27% | -28.10% | 64.38% | 40.49% | — | 734.5 | 70.80% |
| **Full SKDR-ViT (Zero-Drop: dVal<=0.0%)** | Full SKDR-ViT | 86.27% | -0.10% | 99.88% | 0.12% | 93.4% | 2301.0 | 8.54% |
| **Full SKDR-ViT (Strict: dVal<=0.5%)** | Full SKDR-ViT | 85.77% | -0.60% | 99.23% | 0.93% | 34.4% | 1913.4 | 23.94% |
| **Full SKDR-ViT (Balanced: dVal<=1.0%)** | Full SKDR-ViT | 85.47% | -0.90% | 98.69% | 1.62% | 48.5% | 1786.5 | 28.99% |
| **Full SKDR-ViT (Mid-Fast: dVal<=1.5%)** | Full SKDR-ViT | 85.10% | -1.27% | 98.22% | 2.16% | 43.2% | 1729.0 | 31.27% |
| **Full SKDR-ViT (Fast: dVal<=2.0%)** | Full SKDR-ViT | 84.57% | -1.80% | 97.38% | 3.16% | 54.5% | 1655.3 | 34.20% |
| **Full SKDR-ViT (Ultra-Fast: dVal<=3.0%)** | Full SKDR-ViT | 83.37% | -3.00% | 95.91% | 4.79% | 39.7% | 1576.3 | 37.34% |
