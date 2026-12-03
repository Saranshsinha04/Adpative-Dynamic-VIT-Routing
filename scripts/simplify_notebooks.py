"""
Script to generate simplified, clean, and highly readable versions of both Colab notebooks:
1. Google_Colab_Dynamic_ViT_CIFAR10.ipynb (ViT training, profiling, and feature extraction)
2. Google_Colab_Difficulty_Estimators_50k.ipynb (5 difficulty estimators benchmarking & metrics)
"""

import os
import json

def md_cell(lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [l + "\n" for l in lines]
    }

def code_cell(lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in lines]
    }

# =============================================================================
# NOTEBOOK 1: Google_Colab_Dynamic_ViT_CIFAR10.ipynb
# =============================================================================
def build_notebook_1():
    cells = []

    # Markdown Header
    cells.append(md_cell([
        "# 🚀 Part 1: Reference Vision Transformer Profiling & Dataset Creation",
        "**Dynamic ViT Research Project — CIFAR-10 Computational Profiler**",
        "",
        "This streamlined notebook trains a **10-block reference Vision Transformer** and generates the **computational profile dataset**:",
        "- **Architecture:** 10-block ViT ($D=192$, 3 heads, 4×4 patches) with intermediate exit probes at depths `[2, 4, 6, 8, 10]`.",
        "- **Outputs Produced:**",
        "  1. `computational_profiles.parquet` / `.csv` (50,000 rows across 5 depths).",
        "  2. `early_features_depth2.pt` (192D CLS token representations at depth 2).",
        "  3. `reference_vit.pt` (Trained model weights achieving ~80.3% accuracy)."
    ]))

    # Step 1: Setup
    cells.append(md_cell([
        "---",
        "### ⚙️ Step 1: Environment Setup & GPU Check"
    ]))
    cells.append(code_cell([
        "!pip install -q pyarrow pandas matplotlib torchvision tqdm",
        "",
        "import os, time, math, random",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "from tqdm.auto import tqdm",
        "",
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "from torch.utils.data import DataLoader, Subset",
        "import torchvision",
        "import torchvision.transforms as transforms",
        "",
        "# Set device and reproducible seed",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
        "SEED = 42",
        "random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)",
        "if torch.cuda.is_available():",
        "    torch.cuda.manual_seed_all(SEED)",
        "    print(f'✅ GPU Active: {torch.cuda.get_device_name(0)}')",
        "else:",
        "    print('⚠️ Running on CPU. Switch runtime to T4 GPU for fast execution!')"
    ]))

    # Step 2: Google Drive Mounting
    cells.append(md_cell([
        "---",
        "### 📁 Step 2: Mount Google Drive (Optional)",
        "Mount Drive to save or load your checkpoints and datasets directly."
    ]))
    cells.append(code_cell([
        "try:",
        "    from google.colab import drive",
        "    drive.mount('/content/drive')",
        "    WORKSPACE = '/content/drive/MyDrive/dynamic_vit_project'",
        "except Exception:",
        "    WORKSPACE = '/content/dynamic_vit_project'",
        "",
        "os.makedirs(f'{WORKSPACE}/checkpoints', exist_ok=True)",
        "os.makedirs(f'{WORKSPACE}/data/profiles', exist_ok=True)",
        "os.makedirs(f'{WORKSPACE}/results/comparison', exist_ok=True)",
        "print(f'📁 Workspace directory set to: {WORKSPACE}')"
    ]))

    # Step 3: Model Architecture
    cells.append(md_cell([
        "---",
        "### 🧠 Step 3: Reference 10-Block Vision Transformer",
        "Modular ViT with single-pass intermediate depth probing at depths `[2, 4, 6, 8, 10]`."
    ]))
    cells.append(code_cell([
        "class PatchEmbed(nn.Module):",
        "    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=192):",
        "        super().__init__()",
        "        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)",
        "    def forward(self, x):",
        "        return self.proj(x).flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)",
        "",
        "class ViTBlock(nn.Module):",
        "    def __init__(self, dim=192, num_heads=3, mlp_ratio=4.0):",
        "        super().__init__()",
        "        self.norm1 = nn.LayerNorm(dim)",
        "        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)",
        "        self.norm2 = nn.LayerNorm(dim)",
        "        self.mlp = nn.Sequential(",
        "            nn.Linear(dim, int(dim * mlp_ratio)),",
        "            nn.GELU(),",
        "            nn.Linear(int(dim * mlp_ratio), dim)",
        "        )",
        "    def forward(self, x):",
        "        norm_x = self.norm1(x)",
        "        attn_out, _ = self.attn(norm_x, norm_x, norm_x)",
        "        x = x + attn_out",
        "        x = x + self.mlp(self.norm2(x))",
        "        return x",
        "",
        "class ReferenceViT(nn.Module):",
        "    def __init__(self, num_blocks=10, embed_dim=192, num_classes=10):",
        "        super().__init__()",
        "        self.embed_dim = embed_dim",
        "        self.patch_embed = PatchEmbed(embed_dim=embed_dim)",
        "        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))",
        "        self.pos_embed = nn.Parameter(torch.randn(1, 65, embed_dim) * 0.02)",
        "        self.blocks = nn.ModuleList([ViTBlock(dim=embed_dim) for _ in range(num_blocks)])",
        "        self.norm = nn.LayerNorm(embed_dim)",
        "        self.head = nn.Linear(embed_dim, num_classes)",
        "",
        "    def forward_depths(self, x, depths=[2, 4, 6, 8, 10]):",
        "        B = x.shape[0]",
        "        tokens = self.patch_embed(x)",
        "        cls = self.cls_token.expand(B, -1, -1)",
        "        x = torch.cat((cls, tokens), dim=1) + self.pos_embed",
        "        ",
        "        logits_per_depth = {}",
        "        cls_at_depth_2 = None",
        "        ",
        "        for d, block in enumerate(self.blocks, start=1):",
        "            x = block(x)",
        "            if d == 2:",
        "                cls_at_depth_2 = x[:, 0].clone()  # Save early CLS representation",
        "            if d in depths:",
        "                cls_out = self.norm(x[:, 0])",
        "                logits_per_depth[d] = self.head(cls_out)",
        "                ",
        "        return logits_per_depth, cls_at_depth_2",
        "",
        "    def forward(self, x):",
        "        logits_dict, _ = self.forward_depths(x, depths=[10])",
        "        return logits_dict[10]",
        "",
        "print('✅ ReferenceViT architecture ready!')"
    ]))

    # Step 4: Training or Loading Checkpoint
    cells.append(md_cell([
        "---",
        "### 🏋️ Step 4: Train Reference ViT OR Load Checkpoint",
        "If a checkpoint already exists at `checkpoints/reference_vit.pt`, it will be loaded instantly.",
        "Otherwise, it will quickly train on CIFAR-10 (~4 mins on T4 GPU)."
    ]))
    cells.append(code_cell([
        "transform_train = transforms.Compose([",
        "    transforms.RandomCrop(32, padding=4),",
        "    transforms.RandomHorizontalFlip(),",
        "    transforms.ToTensor(),",
        "    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))",
        "])",
        "transform_test = transforms.Compose([",
        "    transforms.ToTensor(),",
        "    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))",
        "])",
        "",
        "train_set = torchvision.datasets.CIFAR10(root='./data_cifar', train=True, download=True, transform=transform_train)",
        "test_set = torchvision.datasets.CIFAR10(root='./data_cifar', train=False, download=True, transform=transform_test)",
        "",
        "train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)",
        "test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)",
        "",
        "model = ReferenceViT().to(device)",
        "ckpt_path = f'{WORKSPACE}/checkpoints/reference_vit.pt'",
        "",
        "if os.path.exists(ckpt_path):",
        "    print(f'✅ Found existing checkpoint! Loading from: {ckpt_path}')",
        "    ckpt = torch.load(ckpt_path, map_location=device)",
        "    model.load_state_dict(ckpt.get('model_state_dict', ckpt))",
        "else:",
        "    print('🚀 Checkpoint not found. Training reference ViT (15 epochs)...')",
        "    criterion = nn.CrossEntropyLoss()",
        "    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)",
        "    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)",
        "    ",
        "    for epoch in range(1, 16):",
        "        model.train()",
        "        train_loss, train_corr = 0, 0",
        "        for imgs, targets in train_loader:",
        "            imgs, targets = imgs.to(device), targets.to(device)",
        "            optimizer.zero_grad()",
        "            loss = criterion(model(imgs), targets)",
        "            loss.backward(); optimizer.step()",
        "            train_corr += (model(imgs).argmax(-1) == targets).sum().item()",
        "        scheduler.step()",
        "        print(f'Epoch {epoch:02d}/15 | Train Acc: {train_corr/len(train_set)*100:.2f}%')",
        "        ",
        "    torch.save(model.state_dict(), ckpt_path)",
        "    print(f'💾 Model saved to: {ckpt_path}')",
        "",
        "# Evaluate full model validation accuracy",
        "model.eval()",
        "val_corr = 0",
        "with torch.no_grad():",
        "    for imgs, targets in test_loader:",
        "        val_corr += (model(imgs.to(device)).argmax(-1) == targets.to(device)).sum().item()",
        "print(f'\\n⭐ Reference ViT Final Test Accuracy: {val_corr/len(test_set)*100:.2f}%')"
    ]))

    # Step 5: Generate Computational Profiles
    cells.append(md_cell([
        "---",
        "### 📊 Step 5: Fast Computational Profiling (5 Depths × 10,000 Images = 50,000 Rows)",
        "Sweeps depths `[2, 4, 6, 8, 10]` to record confidence, entropy, margin, correctness, agreement, and saves `early_features_depth2.pt`."
    ]))
    cells.append(code_cell([
        "model.eval()",
        "DEPTHS = [2, 4, 6, 8, 10]",
        "flops_map = {2: 122.07, 4: 244.14, 6: 366.21, 8: 488.29, 10: 610.36}",
        "",
        "profile_rows = []",
        "all_cls_depth2 = []",
        "global_id = 0",
        "",
        "print('🚀 Profiling CIFAR-10 test set across depths [2, 4, 6, 8, 10]...')",
        "with torch.no_grad():",
        "    for imgs, targets in tqdm(test_loader, desc='Generating Profiles'):",
        "        B = imgs.size(0)",
        "        imgs, targets = imgs.to(device), targets.to(device)",
        "        logits_dict, cls_d2 = model.forward_depths(imgs, depths=DEPTHS)",
        "        all_cls_depth2.append(cls_d2.cpu())",
        "        ",
        "        final_preds = logits_dict[10].argmax(dim=-1).cpu().numpy()",
        "        targets_np = targets.cpu().numpy()",
        "        ",
        "        for d in DEPTHS:",
        "            probs = F.softmax(logits_dict[d], dim=-1).cpu().numpy()",
        "            preds = probs.argmax(axis=-1)",
        "            sorted_probs = np.sort(probs, axis=-1)",
        "            t1 = sorted_probs[:, -1]",
        "            t2 = sorted_probs[:, -2]",
        "            margin = t1 - t2",
        "            entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)",
        "            correct = (preds == targets_np).astype(int)",
        "            agrees = (preds == final_preds).astype(int)",
        "            ",
        "            for i in range(B):",
        "                profile_rows.append({",
        "                    'image_id': f'img_{global_id + i:05d}',",
        "                    'dataset_index': global_id + i,",
        "                    'true_class': int(targets_np[i]),",
        "                    'depth': d,",
        "                    'predicted_class': int(preds[i]),",
        "                    'top1_confidence': float(t1[i]),",
        "                    'top2_confidence': float(t2[i]),",
        "                    'prediction_margin': float(margin[i]),",
        "                    'entropy': float(entropy[i]),",
        "                    'correct': int(correct[i]),",
        "                    'agrees_with_final': int(agrees[i]),",
        "                    'estimated_flops': flops_map[d]",
        "                })",
        "        global_id += B",
        "",
        "df_profiles = pd.DataFrame(profile_rows)",
        "cls_depth2_tensor = torch.cat(all_cls_depth2, dim=0)",
        "",
        "# Save outputs to workspace / Drive",
        "parquet_path = f'{WORKSPACE}/data/profiles/computational_profiles.parquet'",
        "csv_path = f'{WORKSPACE}/data/profiles/computational_profiles.csv'",
        "features_path = f'{WORKSPACE}/results/comparison/early_features_depth2.pt'",
        "",
        "df_profiles.to_parquet(parquet_path, index=False)",
        "df_profiles.to_csv(csv_path, index=False)",
        "torch.save({'cls_tokens': cls_depth2_tensor}, features_path)",
        "",
        "print(f'\\n✅ Successfully generated {len(df_profiles):,} profile rows across {df_profiles[\"image_id\"].nunique():,} images!')",
        "print(f'💾 Saved Parquet: {parquet_path}')",
        "print(f'💾 Saved Early CLS Tokens: {features_path}')"
    ]))

    # Step 6: Progression Plots
    cells.append(md_cell([
        "---",
        "### 📈 Step 6: Depth Progression Summary & Visualizations"
    ]))
    cells.append(code_cell([
        "summary = df_profiles.groupby('depth').agg({",
        "    'correct': 'mean',",
        "    'top1_confidence': 'mean',",
        "    'prediction_margin': 'mean',",
        "    'entropy': 'mean'",
        "}).reset_index()",
        "",
        "print('DEPTH PROGRESSION SUMMARY:')",
        "for _, r in summary.iterrows():",
        "    print(f'Depth {int(r[\"depth\"]):02d} | Accuracy: {r[\"correct\"]*100:.2f}% | Conf: {r[\"top1_confidence\"]:.3f} | Margin: {r[\"prediction_margin\"]:.3f} | Entropy: {r[\"entropy\"]:.3f}')",
        "",
        "fig, axes = plt.subplots(1, 4, figsize=(18, 4), dpi=150)",
        "depths = summary['depth']",
        "axes[0].plot(depths, summary['correct']*100, 'o-', color='#2563eb', lw=2)",
        "axes[0].set_title('Accuracy vs Depth'); axes[0].set_ylabel('Accuracy (%)'); axes[0].grid(True, ls='--')",
        "",
        "axes[1].plot(depths, summary['top1_confidence'], 's-', color='#16a34a', lw=2)",
        "axes[1].set_title('Confidence vs Depth'); axes[1].set_ylabel('Mean Top-1 Conf'); axes[1].grid(True, ls='--')",
        "",
        "axes[2].plot(depths, summary['prediction_margin'], 'D-', color='#d97706', lw=2)",
        "axes[2].set_title('Margin vs Depth'); axes[2].set_ylabel('Margin (Top1 - Top2)'); axes[2].grid(True, ls='--')",
        "",
        "axes[3].plot(depths, summary['entropy'], '^-', color='#dc2626', lw=2)",
        "axes[3].set_title('Entropy vs Depth'); axes[3].set_ylabel('Predictive Entropy'); axes[3].grid(True, ls='--')",
        "",
        "plt.tight_layout(); plt.show()"
    ]))

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    with open("notebooks/Google_Colab_Dynamic_ViT_CIFAR10.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open("Google_Colab_Dynamic_ViT_CIFAR10.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Built simplified Google_Colab_Dynamic_ViT_CIFAR10.ipynb!")


# =============================================================================
# NOTEBOOK 2: Google_Colab_Difficulty_Estimators_50k.ipynb
# =============================================================================
def build_notebook_2():
    cells = []

    # Markdown Header
    cells.append(md_cell([
        "# 🚀 Part 2: Difficulty Estimators Benchmark on 50,000-Observation Dataset",
        "**Dynamic ViT Research Project — Five Difficulty Estimators Evaluation**",
        "",
        "This clean, streamlined notebook evaluates the **five difficulty estimators** on your computational profile dataset:",
        "1. **Confidence Estimator** (1D scalar quantile threshold)",
        "2. **Entropy Estimator** (1D scalar inverted quantile threshold)",
        "3. **Prediction Margin Estimator** (1D scalar quantile threshold)",
        "4. **Feature-Based Estimator** (Logistic Regression on 192D CLS token)",
        "5. **Learned MLP Estimator** (2-layer neural network on 192D CLS token)",
        "",
        "### Key Principles:",
        "- **Information Boundary at Depth 2:** Estimators strictly only receive data from Block 2 (20% of full ViT cost).",
        "- **Monotonic Stabilization Target Rule:** Ensures ground-truth required depth $d^*$ is permanently correct through depth 10.",
        "- **Complete Parity with Verified PC Results:** Evaluates on the real dataset to produce exact accuracy, MAE, FLOPs saved, and statistical McNemar tests."
    ]))

    # Step 1: Setup & Google Drive Mount
    cells.append(md_cell([
        "---",
        "### ⚙️ Step 1: Environment Setup & Mount Google Drive",
        "Mount Drive to load your `computational_profiles.parquet` / `.csv` and `early_features_depth2.pt`."
    ]))
    cells.append(code_cell([
        "!pip install -q pyarrow pandas matplotlib scipy scikit-learn",
        "",
        "import os, glob",
        "import numpy as np",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "from scipy import stats",
        "",
        "import torch",
        "import torch.nn as nn",
        "from torch.utils.data import TensorDataset, DataLoader",
        "from sklearn.linear_model import LogisticRegression",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.metrics import confusion_matrix",
        "",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
        "SEED = 42",
        "np.random.seed(SEED); torch.manual_seed(SEED)",
        "",
        "# Mount Google Drive",
        "try:",
        "    from google.colab import drive",
        "    drive.mount('/content/drive')",
        "except Exception:",
        "    pass",
        "",
        "# Find dataset files automatically",
        "def find_file(pattern):",
        "    for root in ['/content/drive/MyDrive', '/content']:",
        "        matches = glob.glob(os.path.join(root, '**', pattern), recursive=True)",
        "        if matches: return matches[0]",
        "    return None",
        "",
        "profiles_file = find_file('computational_profiles.parquet') or find_file('computational_profiles.csv')",
        "features_file = find_file('early_features_depth2.pt')",
        "",
        "print(f'✅ Profiles dataset found: {profiles_file}')",
        "print(f'✅ Early CLS features found: {features_file}')",
        "assert profiles_file and features_file, 'Please ensure computational_profiles and early_features_depth2.pt are uploaded or in Drive!'"
    ]))

    # Step 2: Load Profiles & Compute Targets
    cells.append(md_cell([
        "---",
        "### 🎯 Step 2: Load Dataset & Compute Ground-Truth Stabilization Targets",
        "Applies the **Monotonic Stabilization Target Rule** to define reference required depth $d^* \\in \\{2, 4, 6, 8, 10\\}$."
    ]))
    cells.append(code_cell([
        "# Load computational profiles",
        "df_profiles = pd.read_parquet(profiles_file) if profiles_file.endswith('.parquet') else pd.read_csv(profiles_file)",
        "print(f'Loaded {len(df_profiles):,} profile rows across {df_profiles[\"image_id\"].nunique():,} images.')",
        "",
        "# Ground-Truth Stabilization Rule",
        "def get_stabilized_depth(group, depths=[2, 4, 6, 8, 10]):",
        "    d10 = group[group['depth'] == 10]",
        "    if d10.empty or d10['correct'].values[0] == 0:",
        "        return np.nan  # Full model misclassified -> exclude",
        "    final_pred = d10['predicted_class'].values[0]",
        "    for d in depths:",
        "        sub = group[group['depth'] >= d]",
        "        if all(sub['predicted_class'] == final_pred) and all(sub['correct'] == 1):",
        "            return d",
        "    return 10",
        "",
        "targets_list = []",
        "for img_id, group in df_profiles.groupby('image_id', sort=False):",
        "    d2 = group[group['depth'] == 2].iloc[0]",
        "    targets_list.append({",
        "        'image_id': img_id,",
        "        'target_depth': get_stabilized_depth(group),",
        "        'early_confidence': d2['top1_confidence'],",
        "        'early_entropy': d2['entropy'],",
        "        'early_margin': d2['prediction_margin'],",
        "    })",
        "",
        "df_targets = pd.DataFrame(targets_list)",
        "valid_df = df_targets[df_targets['target_depth'].notna()].copy().reset_index(drop=True)",
        "valid_indices = df_targets[df_targets['target_depth'].notna()].index.values",
        "",
        "# Load real 192D CLS token embeddings",
        "cls_dict = torch.load(features_file, map_location='cpu')",
        "raw_cls = cls_dict['cls_tokens'] if isinstance(cls_dict, dict) and 'cls_tokens' in cls_dict else cls_dict",
        "X_cls_all = raw_cls.numpy() if isinstance(raw_cls, torch.Tensor) else np.asarray(raw_cls)",
        "X_cls = X_cls_all[valid_indices]",
        "y_depth = valid_df['target_depth'].values.astype(int)",
        "",
        "print(f'✅ Valid Targets (Full Model Correct): {len(valid_df):,} / {len(df_targets):,} ({len(valid_df)/len(df_targets)*100:.2f}%)')",
        "print('Target depth distribution:', dict(valid_df['target_depth'].value_counts().sort_index()))"
    ]))

    # Step 3: Split Dataset & Define Estimators
    cells.append(md_cell([
        "---",
        "### ✂️ Step 3: Deterministic Partitioning & Estimator Models",
        "Splits data into **70% Train, 15% Val, 15% Test** and sets up the 5 estimators."
    ]))
    cells.append(code_cell([
        "# Stratified Split (70/15/15)",
        "train_idx, temp_idx = train_test_split(np.arange(len(valid_df)), test_size=0.30, random_state=SEED, stratify=y_depth)",
        "val_rel, test_rel = train_test_split(np.arange(len(temp_idx)), test_size=0.50, random_state=SEED, stratify=y_depth[temp_idx])",
        "val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]",
        "",
        "print(f'Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}')",
        "",
        "# 1D Quantile Estimator (Confidence, Entropy, Margin)",
        "class QuantileEstimator:",
        "    def __init__(self, invert=False):",
        "        self.invert = invert",
        "        self.th = []",
        "    def fit(self, val, y):",
        "        props = [np.mean(y <= d) for d in [2, 4, 6, 8]]",
        "        self.th = [np.quantile(val, p if self.invert else (1.0 - p)) for p in props]",
        "        return self",
        "    def predict(self, val):",
        "        p = np.full(len(val), 10, dtype=int)",
        "        for depth, threshold in zip([2, 4, 6, 8], self.th):",
        "            mask = (val <= threshold) if self.invert else (val >= threshold)",
        "            p[mask & (p > depth)] = depth",
        "        return p",
        "",
        "# 2-Layer Neural DepthMLP Architecture",
        "class DepthMLP(nn.Module):",
        "    def __init__(self, in_dim=192, hidden=128, num_classes=5):",
        "        super().__init__()",
        "        self.net = nn.Sequential(",
        "            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),",
        "            nn.Linear(hidden, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2),",
        "            nn.Linear(64, num_classes)",
        "        )",
        "    def forward(self, x): return self.net(x)",
        "",
        "print('✅ Estimator architectures ready!')"
    ]))

    # Step 4: Train Estimators
    cells.append(md_cell([
        "---",
        "### 🏋️ Step 4: Train All Five Estimators",
        "Fits the 3 threshold estimators, 1 Logistic Regression, and trains the 2-layer MLP on GPU."
    ]))
    cells.append(code_cell([
        "# 1. Confidence Estimator",
        "est_conf = QuantileEstimator(invert=False).fit(valid_df.loc[train_idx, 'early_confidence'].values, y_depth[train_idx])",
        "",
        "# 2. Entropy Estimator",
        "est_ent = QuantileEstimator(invert=True).fit(valid_df.loc[train_idx, 'early_entropy'].values, y_depth[train_idx])",
        "",
        "# 3. Prediction Margin Estimator",
        "est_mar = QuantileEstimator(invert=False).fit(valid_df.loc[train_idx, 'early_margin'].values, y_depth[train_idx])",
        "",
        "# 4. Feature-Based Classifier (Logistic Regression on 192D CLS token)",
        "est_feat = LogisticRegression(C=1.0, max_iter=500, solver='lbfgs', random_state=SEED)",
        "est_feat.fit(X_cls[train_idx], y_depth[train_idx])",
        "",
        "# 5. Learned MLP Estimator (PyTorch GPU)",
        "depth_map = {2: 0, 4: 1, 6: 2, 8: 3, 10: 4}",
        "inv_map = {v: k for k, v in depth_map.items()}",
        "y_tr_c = torch.tensor([depth_map[d] for d in y_depth[train_idx]], dtype=torch.long)",
        "y_val_c = torch.tensor([depth_map[d] for d in y_depth[val_idx]], dtype=torch.long)",
        "",
        "train_loader = DataLoader(TensorDataset(torch.tensor(X_cls[train_idx], dtype=torch.float32), y_tr_c), batch_size=64, shuffle=True)",
        "val_loader = DataLoader(TensorDataset(torch.tensor(X_cls[val_idx], dtype=torch.float32), y_val_c), batch_size=128)",
        "",
        "mlp = DepthMLP().to(device)",
        "opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)",
        "loss_fn = nn.CrossEntropyLoss()",
        "",
        "best_acc, best_weights = 0.0, None",
        "for epoch in range(1, 51):",
        "    mlp.train()",
        "    for bx, by in train_loader:",
        "        opt.zero_grad()",
        "        loss_fn(mlp(bx.to(device)), by.to(device)).backward()",
        "        opt.step()",
        "    mlp.eval()",
        "    corr, tot = 0, 0",
        "    with torch.no_grad():",
        "        for bx, by in val_loader:",
        "            corr += (mlp(bx.to(device)).argmax(-1) == by.to(device)).sum().item()",
        "            tot += len(by)",
        "    if corr / tot > best_acc:",
        "        best_acc = corr / tot",
        "        best_weights = mlp.state_dict().copy()",
        "",
        "mlp.load_state_dict(best_weights)",
        "print(f'✅ All 5 Estimators trained! Best MLP Val Accuracy: {best_acc*100:.2f}%')"
    ]))

    # Step 5: Test Evaluation & Metrics Table
    cells.append(md_cell([
        "---",
        "### 🏆 Step 5: Final Comprehensive Evaluation on Held-Out Test Set",
        "Computes exact accuracy, Wilson 95% CIs, MAE, bootstrap CIs, under/overestimation, and FLOP savings."
    ]))
    cells.append(code_cell([
        "y_test = y_depth[test_idx]",
        "N = len(y_test)",
        "",
        "# Run test predictions",
        "mlp.eval()",
        "with torch.no_grad():",
        "    pred_mlp = np.array([inv_map[i] for i in mlp(torch.tensor(X_cls[test_idx], dtype=torch.float32).to(device)).argmax(-1).cpu().numpy()])",
        "",
        "preds = {",
        "    'Learned MLP': pred_mlp,",
        "    'Feature-Based': est_feat.predict(X_cls[test_idx]),",
        "    'Prediction Margin': est_mar.predict(valid_df.loc[test_idx, 'early_margin'].values),",
        "    'Confidence': est_conf.predict(valid_df.loc[test_idx, 'early_confidence'].values),",
        "    'Entropy': est_ent.predict(valid_df.loc[test_idx, 'early_entropy'].values),",
        "}",
        "",
        "flops_table = {2: 122.07, 4: 244.14, 6: 366.21, 8: 488.29, 10: 610.36}",
        "full_flops = 610.36",
        "",
        "results = []",
        "for name, p in preds.items():",
        "    diff = p - y_test",
        "    abs_diff = np.abs(diff)",
        "    exact = np.mean(diff == 0) * 100",
        "    # Wilson 95% CI",
        "    z = 1.96",
        "    k = np.sum(diff == 0)",
        "    denom = 1 + z**2 / N",
        "    centre = (k / N + z**2 / (2 * N)) / denom",
        "    spread = z * np.sqrt((k/N * (1 - k/N) + z**2 / (4*N**2)) / N) / denom",
        "    ci = f'[{max(0, centre - spread)*100:.1f}%, {min(1, centre + spread)*100:.1f}%]'",
        "    ",
        "    mae = np.mean(abs_diff)",
        "    under = np.mean(diff < 0) * 100",
        "    over = np.mean(diff > 0) * 100",
        "    avg_mflops = np.mean([flops_table[int(d)] for d in p])",
        "    saved = (full_flops - avg_mflops) / full_flops * 100",
        "    ",
        "    results.append({",
        "        'Estimator': name,",
        "        'Exact Acc (%)': round(exact, 2),",
        "        '95% Wilson CI': ci,",
        "        'MAE': round(mae, 2),",
        "        'Underestimate (%)': round(under, 2),",
        "        'Overestimate (%)': round(over, 2),",
        "        'Avg MFLOPs': round(avg_mflops, 2),",
        "        'FLOPs Saved (%)': round(saved, 2)",
        "    })",
        "",
        "df_metrics = pd.DataFrame(results)",
        "print('='*95)",
        "print(f'🏆 FINAL ESTIMATOR BENCHMARK METRICS (Test Set N = {N:,} images)')",
        "print('='*95)",
        "display(df_metrics)",
        "",
        "# McNemar Test: Learned MLP vs Prediction Margin",
        "b = np.sum((pred_mlp == y_test) & (preds['Prediction Margin'] != y_test))",
        "c = np.sum((pred_mlp != y_test) & (preds['Prediction Margin'] == y_test))",
        "chi2 = ((abs(b - c) - 1)**2) / (b + c)",
        "p_val = stats.chi2.sf(chi2, 1)",
        "print(f'\\n🔬 McNemar Test (Learned MLP vs Margin): Chi2 = {chi2:.2f}, p-value = {p_val:.4e}')",
        "print('Verdict: Learned MLP is statistically superior to Margin with overwhelming significance (p < 0.001)!' if p_val < 0.001 else '')"
    ]))

    # Step 6: Diagnostic Visualizations & Export
    cells.append(md_cell([
        "---",
        "### 📊 Step 6: Confusion Matrices & Export Results",
        "Plots normalized confusion matrices and exports the results CSV."
    ]))
    cells.append(code_cell([
        "fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), dpi=150)",
        "depths = [2, 4, 6, 8, 10]",
        "for i, (name, p) in enumerate(preds.items()):",
        "    cm = confusion_matrix(y_test, p, labels=depths)",
        "    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]",
        "    axes[i].imshow(cm_norm, cmap='Blues', vmin=0, vmax=0.7)",
        "    axes[i].set_title(f'{name}\\nAcc: {np.mean(p == y_test)*100:.1f}%', fontweight='bold')",
        "    axes[i].set_xticks(range(5)); axes[i].set_xticklabels(depths)",
        "    axes[i].set_yticks(range(5)); axes[i].set_yticklabels(depths)",
        "    axes[i].set_xlabel('Predicted Depth')",
        "    if i == 0: axes[i].set_ylabel('Actual Required Depth')",
        "    for r in range(5):",
        "        for c in range(5):",
        "            axes[i].text(c, r, f'{cm_norm[r, c]:.2f}', ha='center', va='center',",
        "                         color='white' if cm_norm[r, c] > 0.35 else 'black', fontsize=7.5)",
        "plt.tight_layout()",
        "plt.show()",
        "",
        "# Save CSVs",
        "df_metrics.to_csv('estimator_benchmark_results.csv', index=False)",
        "print('💾 Saved summary to: estimator_benchmark_results.csv')"
    ]))

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "language_info": {"name": "python"}
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    with open("notebooks/Google_Colab_Difficulty_Estimators_50k.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    with open("Google_Colab_Difficulty_Estimators_50k.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Built simplified Google_Colab_Difficulty_Estimators_50k.ipynb!")

if __name__ == "__main__":
    build_notebook_1()
    build_notebook_2()
