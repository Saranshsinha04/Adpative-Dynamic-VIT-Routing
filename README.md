# Difficulty-Aware Dynamic Computation — CIFAR-10 Reference Dataset Prototype

This repository implements the **offline reference computational-profile measurement system** for research on difficulty-aware dynamic computation in Vision Transformers (ViTs).

---

## 1. Research Purpose & Principle

The goal of the broader research project is to determine whether the computational depth required by a Vision Transformer for a given image can be predicted from early/cheap features.

### Offline Reference Measurement vs. Future Estimator
- **Offline Reference Measurement (This Codebase)**: Evaluates a fixed reference ViT across 5 depths ($d \in [2, 4, 6, 8, 10]$) on a deterministic 100-image CIFAR-10 subset to map out each image's true behavioral profile. Intermediate representations are captured sequentially in a single pass.
- **Future Difficulty Estimator (Next Stage)**: Will use only initial/early representations to predict required depth. It is intentionally *not* implemented here to prevent methodological leakage.

---

## 2. Directory Structure

```text
dynamic_vit_project/
├── configs/
│   └── default_config.yaml         # Architecture and experiment hyperparameters
├── data/
│   ├── raw/                        # CIFAR-10 dataset
│   └── profiles/
│       ├── computational_profiles.parquet
│       └── computational_profiles.csv
├── checkpoints/
│   └── reference_vit.pt            # Trained reference ViT weights
├── results/
│   ├── plots/                      # Diagnostic plots (accuracy, confidence, entropy, margin, FLOPs)
│   ├── raw_logits/
│   │   └── profile_logits.pt       # Complete raw logits for all 100 images and 5 depths
│   ├── reference_profiles_summary.csv # Image-level derived target summary
│   ├── summary_report.md           # Markdown depth breakdown report
│   └── experiment_metadata.json    # Complete experiment metadata and sample indices
├── src/
│   ├── __init__.py
│   ├── dataset.py                  # CIFAR-10 loader & balanced deterministic sampler
│   ├── model.py                    # 10-block reference ViT with depth probing
│   ├── metrics.py                  # Probabilities, margins, entropies, correctness
│   ├── profile_generator.py        # Depth sweep execution & profiling pipeline
│   ├── train.py                    # Reference ViT training loop & checkpointing
│   └── utils.py                    # Seeds, device detection, analytical FLOP counter
├── scripts/
│   ├── train_reference.py          # Stage 1: Train reference ViT
│   └── generate_profiles.py        # Stage 2: Generate 100-image profiles
├── tests/
│   └── test_validation.py          # Automated Section 27 validation test suite
├── requirements.txt
└── README.md
```

---

## 3. Reference ViT Architecture

| Component | Specification |
| :--- | :--- |
| **Input Shape** | $32 \times 32 \times 3$ RGB |
| **Patch Size** | $4 \times 4$ ($8 \times 8 = 64$ patch tokens) |
| **CLS Token** | $1$ learnable token (Total Sequence Length = $65$) |
| **Embedding Dimension ($D$)** | $192$ |
| **Transformer Blocks** | $10$ sequential Pre-LayerNorm blocks |
| **Attention Heads** | $3$ (Head Dimension $d_k = 64$) |
| **MLP Dimension** | $768$ (Linear $\to$ GELU $\to$ Linear) |
| **Classifier Head** | LayerNorm(192) $\to$ Linear(192, 10) on CLS token |
| **Total Parameters** | $\approx 4.50\text{ M}$ |

---

## 4. Execution Instructions

### Installation
```bash
pip install -r requirements.txt
```

### Stage 1: Train Reference ViT
Train the reference ViT on CIFAR-10:
```bash
python scripts/train_reference.py --config configs/default_config.yaml
```

*For quick testing or CPU environments, use `--subset-train-size` or `--epochs`:*
```bash
python scripts/train_reference.py --epochs 5 --subset-train-size 5000
```

### Stage 2: Generate Reference Profiles
Generate computational profiles across depths $[2, 4, 6, 8, 10]$:
```bash
python scripts/generate_profiles.py \
    --checkpoint checkpoints/reference_vit.pt \
    --num-images 100 \
    --images-per-class 10 \
    --depths 2 4 6 8 10 \
    --batch-size 32
```

### Stage 3: Run Validation Checks
Verify all 27 integrity constraints:
```bash
python tests/test_validation.py
```

---

## 5. Output Data Schema

Each row in `computational_profiles.csv` / `parquet` contains:
- `image_id`: Unique identifier (`img_000` to `img_099`)
- `dataset_index`: Original CIFAR-10 index
- `true_class`, `true_class_name`: Ground truth label
- `depth`: Evaluated block depth ($2, 4, 6, 8, 10$)
- `predicted_class`, `predicted_class_name`: Model prediction at this depth
- `top1_confidence`, `top2_confidence`: Softmax probabilities
- `prediction_margin`: $\text{top1} - \text{top2}$
- `entropy`: Shannon predictive entropy $-\sum p_i \ln p_i$
- `correct`: $1$ if prediction matches true class, else $0$
- `agrees_with_final`: $1$ if prediction matches depth-10 prediction, else $0$
- `estimated_flops`, `cumulative_flops`: Analytical FLOPs up to this depth
- `inference_time_ms`: Inference latency (synchronized)
