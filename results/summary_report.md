# Reference Computational Profiles — Prototype Summary Report

## 1. Dataset Overview

- **Total Images Processed**: 100
- **Unique Classes**: 10
- **Images per Class**: 10
- **Evaluated Depths**: [2, 4, 6, 8, 10]
- **Total Profile Observations**: 500

## 2. Reference Model Specification

- **Architecture**: 10-Block Vision Transformer (ViT)
- **Patch Size**: 4x4
- **Embedding Dimension**: 192
- **Attention Heads**: 3 (Head Dim: 64)
- **MLP Hidden Dimension**: 768
- **Total Parameters**: 4,473,034

## 3. Depth Results

| Depth | Accuracy | Avg Confidence | Avg Entropy | Avg Margin | Final Agreement | FLOPs (MFLOPs) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 16.00% | 0.174 | 2.225 | 0.029 | 44.00% | 123.01 |
| 4 | 14.00% | 0.199 | 2.171 | 0.042 | 54.00% | 244.85 |
| 6 | 18.00% | 0.206 | 2.140 | 0.036 | 81.00% | 366.68 |
| 8 | 17.00% | 0.220 | 2.107 | 0.041 | 91.00% | 488.51 |
| 10 | 17.00% | 0.230 | 2.084 | 0.046 | 100.00% | 610.34 |

## 4. Derived Target Distribution

### Distribution of `reference_required_depth_correct`:
- **Depth 10.0**: 1 images (1.0%)
- **Depth 2.0**: 16 images (16.0%)
- **Depth 4.0**: 3 images (3.0%)
- **Depth 6.0**: 10 images (10.0%)
- **Depth 8.0**: 4 images (4.0%)
- **Never Correct**: 66 images (66.0%)

### Distribution of `reference_required_depth_final_agreement`:
- **Depth 10**: 6 images (6.0%)
- **Depth 2**: 44 images (44.0%)
- **Depth 4**: 13 images (13.0%)
- **Depth 6**: 25 images (25.0%)
- **Depth 8**: 12 images (12.0%)

---
*Note: Derived targets are reference measurements for evaluating difficulty estimators; they are not objective ground truth.*
