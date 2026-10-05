"""
Script to generate the 6 system architecture diagrams for the SRS report:
- Figure 2.1: Use Case Diagram
- Figure 2.2: Class Diagram
- Figure 2.3: Activity Diagram
- Figure 2.4: Sequence Diagram
- Figure 2.5: Data Flow Diagram (Level 1)
- Figure 2.6: State Diagram
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUTPUT_DIR = "audit/diagrams"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'

def draw_actor(ax, x, y, label, scale=1.0):
    # Head
    head = plt.Circle((x, y + 0.35 * scale), 0.12 * scale, color='black', fill=False, lw=1.5)
    ax.add_patch(head)
    # Body
    ax.plot([x, x], [y + 0.23 * scale, y - 0.1 * scale], color='black', lw=1.5)
    # Arms
    ax.plot([x - 0.2 * scale, x + 0.2 * scale], [y + 0.1 * scale, y + 0.1 * scale], color='black', lw=1.5)
    # Legs
    ax.plot([x, x - 0.18 * scale], [y - 0.1 * scale, y - 0.35 * scale], color='black', lw=1.5)
    ax.plot([x, x + 0.18 * scale], [y - 0.1 * scale, y - 0.35 * scale], color='black', lw=1.5)
    # Label
    ax.text(x, y - 0.48 * scale, label, ha='center', va='top', fontsize=9, fontweight='bold')

def generate_use_case():
    fig, ax = plt.subplots(figsize=(8.5, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # System boundary box
    sys_box = patches.FancyBboxPatch((2.2, 0.4), 5.6, 9.0, boxstyle="square,pad=0",
                                     edgecolor='#1f2937', facecolor='#f8fafc', lw=1.8)
    ax.add_patch(sys_box)
    ax.text(5.0, 9.15, "Adaptive Dynamic ViT Routing System", ha='center', va='center',
            fontsize=12, fontweight='bold', color='#111827')

    # Actors
    draw_actor(ax, 1.0, 7.5, "ML Researcher /\nEngineer", scale=0.85)
    draw_actor(ax, 1.0, 2.5, "Edge Inference\nController", scale=0.85)
    draw_actor(ax, 9.0, 5.0, "CIFAR-10\nImage Stream", scale=0.85)

    # Use Cases (Ellipses)
    use_cases = [
        ("Load Reference ViT Checkpoint", 5.0, 8.4),
        ("Extract Early Features (Depth 2)", 5.0, 7.3),
        ("Generate Computational Profiles", 5.0, 6.2),
        ("Compute Reference Required Depth", 5.0, 5.1),
        ("Train Difficulty Estimators (MLP)", 5.0, 4.0),
        ("Predict Computational Depth", 5.0, 2.9),
        ("Execute Dynamic Depth Routing", 5.0, 1.8),
        ("Export Evaluation Metrics & Plots", 5.0, 0.8),
    ]

    for label, cx, cy in use_cases:
        ellipse = patches.Ellipse((cx, cy), 3.8, 0.75, edgecolor='#2563eb', facecolor='#ffffff', lw=1.4)
        ax.add_patch(ellipse)
        ax.text(cx, cy, label, ha='center', va='center', fontsize=8.5, color='#1e293b')

    # Connectors Actor 1 (Researcher)
    for cy in [8.4, 7.3, 6.2, 5.1, 4.0, 0.8]:
        ax.plot([1.3, 3.1], [7.5, cy], color='#475569', lw=1.1, linestyle='-')

    # Connectors Actor 2 (Edge Controller)
    for cy in [2.9, 1.8]:
        ax.plot([1.3, 3.1], [2.5, cy], color='#475569', lw=1.1, linestyle='-')

    # Connectors Actor 3 (CIFAR-10 Stream)
    for cy in [7.3, 6.2, 2.9, 1.8]:
        ax.plot([8.7, 6.9], [5.0, cy], color='#475569', lw=1.1, linestyle='-')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_1_use_case.png"), bbox_inches='tight')
    plt.close(fig)

def generate_class_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    def draw_class(x, y, w, h, name, attrs, methods):
        # Outer box
        rect = patches.Rectangle((x, y), w, h, edgecolor='#1e3a8a', facecolor='#ffffff', lw=1.4)
        ax.add_patch(rect)
        # Header banner
        header = patches.Rectangle((x, y + h - 0.45), w, 0.45, edgecolor='#1e3a8a', facecolor='#dbeafe', lw=1.4)
        ax.add_patch(header)
        ax.text(x + w/2, y + h - 0.23, name, ha='center', va='center', fontsize=9, fontweight='bold', color='#1e3a8a')
        
        # Attributes
        curr_y = y + h - 0.6
        for attr in attrs:
            ax.text(x + 0.1, curr_y, attr, ha='left', va='center', fontsize=7.2, color='#334155')
            curr_y -= 0.22
        
        # Dividing line
        div_y = y + h - 0.5 - len(attrs) * 0.22
        ax.plot([x, x + w], [div_y, div_y], color='#1e3a8a', lw=1.0)
        
        # Methods
        curr_y = div_y - 0.15
        for meth in methods:
            ax.text(x + 0.1, curr_y, meth, ha='left', va='center', fontsize=7.2, color='#0f172a')
            curr_y -= 0.22

    # 1. VisionTransformer
    draw_class(0.4, 6.8, 3.8, 2.8, "VisionTransformer",
               ["- blocks: nn.ModuleList (10)", "- embed_dim: int = 192", "- patch_embed: PatchEmbed", "- early_depth: int = 2"],
               ["+ forward(x: Tensor, depth: int): Tensor", "+ extract_cls_token(depth: int): Tensor", "+ forward_early(x: Tensor): Tuple"])

    # 2. ComputationalProfiler
    draw_class(5.5, 6.8, 4.1, 2.8, "ComputationalProfiler",
               ["- model: VisionTransformer", "- depths: List[int] = [2,4,6,8,10]", "- num_classes: int = 10"],
               ["+ evaluate_depths(image: Tensor): DataFrame", "+ compute_flops(depth: int): float", "+ generate_dataset_profiles(): DataFrame"])

    # 3. ReferenceTargetGenerator
    draw_class(0.4, 3.6, 4.0, 2.5, "ReferenceTargetGenerator",
               ["- stabilization_rule: Callable", "- allowed_depths: List[int]"],
               ["+ compute_required_depth(profiles): Tuple", "+ filter_full_model_failures(): DataFrame", "+ save_targets(csv_path: str): void"])

    # 4. DifficultyEstimator (Base)
    draw_class(5.5, 3.6, 4.1, 2.5, "DifficultyEstimator (Base)",
               ["# estimator_name: str", "# early_dim: int = 192", "# target_depths: List[int]"],
               ["+ fit(X_train: Tensor, y_train: Tensor)", "+ predict(X_test: Tensor): Tensor", "+ evaluate(y_pred, y_true): Dict"])

    # 5. LearnedMLPEstimator
    draw_class(0.4, 0.4, 3.8, 2.5, "LearnedMLPEstimator",
               ["- net: nn.Sequential (192->128->64->5)", "- lr: float = 1e-3", "- weight_decay: float = 1e-4"],
               ["+ forward(cls_token: Tensor): Tensor", "+ train_epochs(loader, epochs=50)", "+ predict_depth(cls_token): int"])

    # 6. DynamicRouter
    draw_class(5.5, 0.4, 4.1, 2.5, "DynamicRouter",
               ["- vit: VisionTransformer", "- estimator: DifficultyEstimator", "- total_flops_consumed: float"],
               ["+ route_and_infer(img: Tensor): Tuple", "+ get_compute_savings(): float", "+ generate_benchmark_summary(): Report"])

    # Connectors
    ax.annotate('', xy=(4.2, 8.2), xytext=(5.5, 8.2), arrowprops=dict(arrowstyle="<-", color="#1e3a8a", lw=1.4))
    ax.text(4.85, 8.35, "profiles", ha='center', fontsize=7.5, color='#1e3a8a')

    ax.annotate('', xy=(2.4, 6.1), xytext=(2.4, 6.8), arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.4))
    ax.annotate('', xy=(7.55, 6.1), xytext=(7.55, 6.8), arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.4))
    ax.annotate('', xy=(2.4, 2.9), xytext=(2.4, 3.6), arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.4))
    ax.annotate('', xy=(7.55, 2.9), xytext=(7.55, 3.6), arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.4))

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_2_class_diagram.png"), bbox_inches='tight')
    plt.close(fig)

def generate_activity_diagram():
    fig, ax = plt.subplots(figsize=(8.5, 10.0), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Start Node
    start = plt.Circle((5.0, 9.6), 0.18, color='black', fill=True)
    ax.add_patch(start)

    def draw_action(y, text, w=4.4, h=0.55):
        rect = patches.FancyBboxPatch((5.0 - w/2, y - h/2), w, h, boxstyle="round,pad=0.1,rounding_size=0.12",
                                     edgecolor='#1e40af', facecolor='#eff6ff', lw=1.3)
        ax.add_patch(rect)
        ax.text(5.0, y, text, ha='center', va='center', fontsize=8.5, color='#1e3a8a')

    def draw_decision(y, text, w=2.8, h=0.7):
        # Diamond
        pts = [[5.0, y + h/2], [5.0 + w/2, y], [5.0, y - h/2], [5.0 - w/2, y]]
        poly = patches.Polygon(pts, edgecolor='#b45309', facecolor='#fef3c7', lw=1.3)
        ax.add_patch(poly)
        ax.text(5.0, y, text, ha='center', va='center', fontsize=8, color='#92400e')

    # Pipeline steps
    draw_action(8.8, "Input CIFAR-10 Image (32x32x3)")
    draw_action(7.9, "Execute ViT Blocks 1 & 2 (Depth 2)")
    draw_action(7.0, "Extract CLS Token (192D) & Early Logits")
    draw_action(6.1, "Evaluate Difficulty Estimator (Learned MLP)")
    
    # Decision: Predicted Depth == 2?
    draw_decision(5.0, "Predicted Depth\n== 2 ?")
    
    # Left Branch (Early Exit)
    draw_action(3.8, "Execute Early Exit Head (Depth 2)", w=3.4)
    # Right Branch (Continue Forward Pass)
    draw_action(3.8, "Execute Blocks up to Depth d\nin {4, 6, 8, 10}", w=3.4)
    # Adjust horizontal positions
    ax.patches[-2].set_x(1.2) # Early Exit box
    ax.texts[-2].set_position((2.9, 3.8))
    ax.patches[-1].set_x(5.4) # Deep pass box
    ax.texts[-1].set_position((7.1, 3.8))

    draw_action(2.3, "Compute Softmax & Output Class Label", w=4.8)
    draw_action(1.3, "Log Compute Savings (FLOPs Saved %)", w=4.8)

    # Stop Node
    stop_outer = plt.Circle((5.0, 0.4), 0.22, color='black', fill=False, lw=1.5)
    stop_inner = plt.Circle((5.0, 0.4), 0.14, color='black', fill=True)
    ax.add_patch(stop_outer)
    ax.add_patch(stop_inner)

    # Arrows
    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
        if label:
            ax.text((x1+x2)/2 + 0.15, (y1+y2)/2, label, fontsize=8, color='#1e293b')

    arrow(5.0, 9.42, 5.0, 9.08)
    arrow(5.0, 8.52, 5.0, 8.18)
    arrow(5.0, 7.62, 5.0, 7.28)
    arrow(5.0, 6.72, 5.0, 6.38)
    arrow(5.0, 5.82, 5.0, 5.35)

    # Decision branches
    ax.plot([3.6, 2.9, 2.9], [5.0, 5.0, 4.08], color='#334155', lw=1.2)
    ax.annotate('', xy=(2.9, 4.08), xytext=(2.9, 4.15), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
    ax.text(3.1, 5.15, "Yes (Easy)", fontsize=8, color='#047857')

    ax.plot([6.4, 7.1, 7.1], [5.0, 5.0, 4.08], color='#334155', lw=1.2)
    ax.annotate('', xy=(7.1, 4.08), xytext=(7.1, 4.15), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
    ax.text(6.6, 5.15, "No (Hard)", fontsize=8, color='#b91c1c')

    # Rejoin branches
    ax.plot([2.9, 2.9, 5.0], [3.52, 2.8, 2.8], color='#334155', lw=1.2)
    ax.plot([7.1, 7.1, 5.0], [3.52, 2.8, 2.8], color='#334155', lw=1.2)
    ax.annotate('', xy=(5.0, 2.58), xytext=(5.0, 2.8), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))

    arrow(5.0, 2.02, 5.0, 1.58)
    arrow(5.0, 1.02, 5.0, 0.62)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_3_activity_diagram.png"), bbox_inches='tight')
    plt.close(fig)

def generate_sequence_diagram():
    fig, ax = plt.subplots(figsize=(9.5, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    lifelines = [
        ("Client /\nApp", 1.2),
        ("DynamicRouter\n(Orchestrator)", 3.4),
        ("VisionTransformer\n(Reference Model)", 5.6),
        ("LearnedMLP\n(Estimator)", 7.6),
        ("Benchmark\nEngine", 9.2)
    ]

    for name, x in lifelines:
        # Box header
        rect = patches.Rectangle((x - 0.8, 8.8), 1.6, 0.8, edgecolor='#1e3a8a', facecolor='#dbeafe', lw=1.3)
        ax.add_patch(rect)
        ax.text(x, 9.2, name, ha='center', va='center', fontsize=8, fontweight='bold', color='#1e3a8a')
        # Dashed lifeline
        ax.plot([x, x], [8.8, 0.6], color='#94a3b8', linestyle='--', lw=1.2)

    messages = [
        (1.2, 3.4, 8.3, "infer(image)", True),
        (3.4, 5.6, 7.7, "forward_early(depth=2)", True),
        (5.6, 3.4, 7.1, "return (CLS_token, logits)", False),
        (3.4, 7.6, 6.4, "predict_depth(CLS_token)", True),
        (7.6, 3.4, 5.8, "return predicted_depth (e.g., 4)", False),
        (3.4, 5.6, 5.0, "forward_remaining(from=2, to=4)", True),
        (5.6, 3.4, 4.3, "return final_logits", False),
        (3.4, 9.2, 3.6, "log_inference(depth=4, flops=244M)", True),
        (9.2, 3.4, 2.9, "ack_logged", False),
        (3.4, 1.2, 2.1, "return (class_label, flops_saved)", False)
    ]

    for x1, x2, y, text, is_call in messages:
        style = "->" if is_call else "-->"
        ls = '-' if is_call else '--'
        color = '#1e40af' if is_call else '#047857'
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2, linestyle=ls))
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, y + 0.15, text, ha='center', va='bottom', fontsize=7.5, color='#0f172a')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_4_sequence_diagram.png"), bbox_inches='tight')
    plt.close(fig)

def generate_dfd():
    fig, ax = plt.subplots(figsize=(9.0, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # External Entity
    def draw_entity(x, y, w, h, text):
        rect = patches.Rectangle((x, y), w, h, edgecolor='#0f172a', facecolor='#f1f5f9', lw=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=8.5, fontweight='bold')

    # Process Circle
    def draw_process(x, y, r, p_num, p_name):
        circle = plt.Circle((x, y), r, edgecolor='#1e40af', facecolor='#eff6ff', lw=1.5)
        ax.add_patch(circle)
        ax.plot([x - r * 0.9, x + r * 0.9], [y + 0.15, y + 0.15], color='#1e40af', lw=1.0)
        ax.text(x, y + 0.35, p_num, ha='center', va='center', fontsize=8, fontweight='bold', color='#1e40af')
        ax.text(x, y - 0.15, p_name, ha='center', va='center', fontsize=7.5, color='#1e3a8a')

    # Data Store (Open ended rectangle)
    def draw_store(x, y, w, h, s_num, s_name):
        ax.plot([x + w, x, x, x + w], [y + h, y + h, y, y], color='#334155', lw=1.4)
        ax.plot([x + 0.7, x + 0.7], [y, y + h], color='#334155', lw=1.0)
        ax.text(x + 0.35, y + h/2, s_num, ha='center', va='center', fontsize=7.5, fontweight='bold', color='#334155')
        ax.text(x + 0.8 + (w - 0.8)/2, y + h/2, s_name, ha='center', va='center', fontsize=7.5, color='#0f172a')

    # Entities
    draw_entity(0.5, 7.8, 2.0, 1.2, "CIFAR-10\nImage Stream")
    draw_entity(7.5, 1.0, 2.0, 1.2, "Client / Edge\nApplication")

    # Processes
    draw_process(4.5, 8.4, 0.85, "1.0", "Early Patch\n& Block 1-2")
    draw_process(4.5, 6.0, 0.85, "2.0", "Difficulty\nEstimator (MLP)")
    draw_process(4.5, 3.6, 0.85, "3.0", "Dynamic Depth\nController")
    draw_process(4.5, 1.2, 0.85, "4.0", "Metrics &\nReporting")

    # Data Stores
    draw_store(7.0, 8.0, 2.5, 0.7, "D1", "Pretrained ViT Checkpoint")
    draw_store(0.5, 5.7, 2.5, 0.7, "D2", "Early Feature Cache")
    draw_store(7.0, 5.7, 2.5, 0.7, "D3", "Trained MLP Checkpoint")
    draw_store(0.5, 3.3, 2.5, 0.7, "D4", "Benchmark Results CSV")

    # Flow arrows
    def flow(x1, y1, x2, y2, text):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#1e40af", lw=1.2))
        ax.text((x1+x2)/2 + 0.1, (y1+y2)/2, text, fontsize=7, color='#1e293b')

    flow(2.5, 8.4, 3.65, 8.4, "raw image")
    flow(7.0, 8.35, 5.35, 8.4, "ViT weights")
    flow(4.5, 7.55, 4.5, 6.85, "CLS token (192D)")
    flow(4.5, 6.0, 1.8, 6.0, "cache features")
    flow(7.0, 6.0, 5.35, 6.0, "MLP weights")
    flow(4.5, 5.15, 4.5, 4.45, "predicted depth")
    flow(4.5, 2.75, 4.5, 2.05, "execution stats")
    flow(4.5, 1.6, 7.5, 1.6, "final prediction")
    flow(4.5, 1.2, 3.0, 3.3, "log CSV")

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_5_dfd_level1.png"), bbox_inches='tight')
    plt.close(fig)

def generate_state_diagram():
    fig, ax = plt.subplots(figsize=(8.5, 9.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Start Node
    start = plt.Circle((5.0, 9.4), 0.16, color='black', fill=True)
    ax.add_patch(start)

    def draw_state(x, y, w, h, name):
        rect = patches.FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                                     edgecolor='#1e3a8a', facecolor='#f8fafc', lw=1.4)
        ax.add_patch(rect)
        ax.text(x, y, name, ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1e3a8a')

    # States
    draw_state(5.0, 8.4, 3.2, 0.6, "IDLE")
    draw_state(5.0, 7.2, 3.2, 0.6, "IMAGE_LOADED")
    draw_state(5.0, 6.0, 3.6, 0.6, "EARLY_FORWARD_PASS (Depth 2)")
    draw_state(5.0, 4.8, 3.6, 0.6, "DIFFICULTY_ESTIMATION")
    
    # Split states: Early exit vs Deep execution
    draw_state(2.6, 3.4, 3.2, 0.7, "EARLY_EXIT_EXECUTION\n(Depth = 2)")
    draw_state(7.4, 3.4, 3.2, 0.7, "DEEP_PATH_EXECUTION\n(Depth in {4, 6, 8, 10})")

    draw_state(5.0, 1.8, 3.6, 0.6, "PREDICTION_AGGREGATED")
    draw_state(5.0, 0.8, 3.2, 0.6, "METRICS_LOGGED")

    # End Node
    stop_outer = plt.Circle((5.0, 0.15), 0.18, color='black', fill=False, lw=1.4)
    stop_inner = plt.Circle((5.0, 0.15), 0.11, color='black', fill=True)
    ax.add_patch(stop_outer)
    ax.add_patch(stop_inner)

    # Transitions
    def transition(x1, y1, x2, y2, text=""):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
        if text:
            ax.text((x1+x2)/2 + 0.15, (y1+y2)/2, text, fontsize=7.5, color='#0f172a')

    transition(5.0, 9.24, 5.0, 8.7)
    transition(5.0, 8.1, 5.0, 7.5, "image_received")
    transition(5.0, 6.9, 5.0, 6.3, "patch_and_embed")
    transition(5.0, 5.7, 5.0, 5.1, "features_extracted")

    # Split arrows
    ax.plot([5.0, 2.6], [4.5, 4.5], color='#334155', lw=1.2)
    ax.annotate('', xy=(2.6, 3.75), xytext=(2.6, 4.5), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
    ax.text(3.3, 4.65, "predicted_depth == 2", fontsize=7, color='#047857')

    ax.plot([5.0, 7.4], [4.5, 4.5], color='#334155', lw=1.2)
    ax.annotate('', xy=(7.4, 3.75), xytext=(7.4, 4.5), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
    ax.text(5.5, 4.65, "predicted_depth > 2", fontsize=7, color='#b91c1c')

    # Join transitions
    ax.plot([2.6, 2.6, 5.0], [3.05, 2.4, 2.4], color='#334155', lw=1.2)
    ax.plot([7.4, 7.4, 5.0], [3.05, 2.4, 2.4], color='#334155', lw=1.2)
    ax.annotate('', xy=(5.0, 2.1), xytext=(5.0, 2.4), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))

    transition(5.0, 1.5, 5.0, 1.1, "record_flops")
    transition(5.0, 0.5, 5.0, 0.33)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2_6_state_diagram.png"), bbox_inches='tight')
    plt.close(fig)

print("Generating diagrams...")
generate_use_case()
generate_class_diagram()
generate_activity_diagram()
generate_sequence_diagram()
generate_dfd()
generate_state_diagram()
print("All 6 diagrams generated successfully in", OUTPUT_DIR)
