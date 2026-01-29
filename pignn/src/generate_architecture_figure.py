"""
PI-GNN Architecture Figure Generator
====================================

Generates publication-quality architecture diagrams for the PI-GNN model.

Usage:
    python generate_architecture_figure.py

Output:
    - icml2026/figures/fig_architecture_main.png: Main architecture overview
    - icml2026/figures/fig_architecture_dlpw.png: D-LPW module detail
    - icml2026/figures/fig_architecture_diffconv.png: Diffusion Convolution detail
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D
import numpy as np

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12

# Color scheme
COLORS = {
    'input': '#4A90D9',      # Blue
    'innovation': '#2ECC71', # Green
    'standard': '#F39C12',   # Orange
    'activation': '#9B59B6', # Purple
    'output': '#E74C3C',     # Red
    'background': '#F8F9FA', # Light gray
    'text': '#2C3E50',       # Dark blue-gray
    'arrow': '#7F8C8D',      # Gray
    'highlight': '#1ABC9C',  # Teal
}


def create_rounded_box(ax, x, y, width, height, label, color, fontsize=9, 
                       text_color='white', alpha=0.9, bold=False):
    """Create a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=color, edgecolor='white', linewidth=1.5, alpha=alpha
    )
    ax.add_patch(box)
    
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, label, ha='center', va='center', fontsize=fontsize,
            color=text_color, weight=weight, wrap=True)
    return box


def create_arrow(ax, start, end, color=COLORS['arrow'], style='->', 
                 connectionstyle='arc3,rad=0', linewidth=1.5):
    """Create an arrow between two points."""
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style,
        color=color,
        connectionstyle=connectionstyle,
        linewidth=linewidth,
        mutation_scale=15
    )
    ax.add_patch(arrow)
    return arrow


def generate_main_architecture():
    """Generate the main PI-GNN architecture figure."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'PI-GNN Architecture for Link Prediction', 
            ha='center', va='center', fontsize=16, fontweight='bold',
            color=COLORS['text'])
    
    # ========== INPUT SECTION ==========
    ax.text(1.5, 8.5, 'Inputs', ha='center', fontsize=12, fontweight='bold',
            color=COLORS['text'])
    
    # Input boxes
    create_rounded_box(ax, 1.5, 7.5, 2.2, 0.7, 'Node Features\nX ∈ ℝ^(N×F)', 
                       COLORS['input'], fontsize=8)
    create_rounded_box(ax, 1.5, 6.5, 2.2, 0.7, 'Adjacency Matrix\nA ∈ ℝ^(N×N)', 
                       COLORS['input'], fontsize=8)
    create_rounded_box(ax, 1.5, 5.5, 2.2, 0.7, 'Prior Matrices\nP₁, P₂, ...', 
                       COLORS['input'], fontsize=8)
    create_rounded_box(ax, 1.5, 4.5, 2.2, 0.7, 'Edge Pairs\n(src, dst)', 
                       COLORS['input'], fontsize=8)
    
    # ========== ENCODER SECTION ==========
    # Encoder background
    encoder_bg = FancyBboxPatch(
        (3.5, 2.8), 6.5, 6,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['background'], edgecolor=COLORS['text'], 
        linewidth=2, alpha=0.3
    )
    ax.add_patch(encoder_bg)
    ax.text(6.75, 8.5, 'Encoder (×L layers)', ha='center', fontsize=12, 
            fontweight='bold', color=COLORS['text'])
    
    # Input Projection
    create_rounded_box(ax, 5, 7.8, 2.5, 0.6, 'Input Projection\nLinear(F → D)', 
                       COLORS['standard'], fontsize=8)
    
    # Layer block
    layer_bg = FancyBboxPatch(
        (3.8, 3.2), 5.9, 4,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor='white', edgecolor=COLORS['text'], 
        linewidth=1.5, linestyle='--', alpha=0.5
    )
    ax.add_patch(layer_bg)
    ax.text(6.75, 7, 'Layer l', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['text'], style='italic')
    
    # D-LPW Module (Innovation)
    create_rounded_box(ax, 5.5, 6.2, 3.2, 0.8, 'Dynamic LPW (D-LPW)\nα = softmax(MLP(h)/τ)', 
                       COLORS['innovation'], fontsize=8, bold=True)
    
    # Adjacency Combination
    create_rounded_box(ax, 5.5, 5.2, 3.2, 0.6, 'A_combined = Σ αₖ · Mₖ', 
                       COLORS['innovation'], fontsize=8, alpha=0.7)
    
    # Diffusion Convolution
    create_rounded_box(ax, 5.5, 4.2, 3.2, 0.8, 'Diffusion Convolution\nBidirectional Random Walk', 
                       COLORS['standard'], fontsize=8)
    
    # LayerNorm + ReLU + Residual
    create_rounded_box(ax, 5.5, 3.4, 3.2, 0.5, 'LayerNorm + ReLU + Residual', 
                       COLORS['activation'], fontsize=8)
    
    # Skip connection arrow
    ax.annotate('', xy=(8.5, 3.4), xytext=(8.5, 6.2),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], 
                               connectionstyle='arc3,rad=0.3', linewidth=1.5))
    ax.text(9, 4.8, 'Skip', fontsize=8, color=COLORS['arrow'])
    
    # ========== DECODER SECTION ==========
    ax.text(11.5, 8.5, 'Decoder', ha='center', fontsize=12, fontweight='bold',
            color=COLORS['text'])
    
    # Node Embeddings
    create_rounded_box(ax, 11.5, 7, 2.2, 0.6, 'Node Embeddings\nz ∈ ℝ^(N×D)', 
                       COLORS['standard'], fontsize=8)
    
    # Edge Features
    create_rounded_box(ax, 11.5, 6, 2.2, 0.8, 'Edge Features\n[z_s; z_d; z_s⊙z_d; |z_s-z_d|]', 
                       COLORS['standard'], fontsize=8)
    
    # Edge MLP
    create_rounded_box(ax, 11.5, 5, 2.2, 0.6, 'Edge MLP\n(3-layer)', 
                       COLORS['standard'], fontsize=8)
    
    # Output
    create_rounded_box(ax, 11.5, 4, 2.2, 0.6, 'Edge Scores\ns ∈ ℝ^E', 
                       COLORS['output'], fontsize=8, bold=True)
    
    # ========== LOSS SECTION ==========
    loss_bg = FancyBboxPatch(
        (3.5, 1), 9, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=COLORS['background'], edgecolor=COLORS['text'], 
        linewidth=1.5, alpha=0.3
    )
    ax.add_patch(loss_bg)
    ax.text(8, 2.3, 'Training Loss', ha='center', fontsize=11, 
            fontweight='bold', color=COLORS['text'])
    
    create_rounded_box(ax, 5.5, 1.5, 2.5, 0.6, 'L_BCE\n(Link Prediction)', 
                       COLORS['output'], fontsize=8)
    create_rounded_box(ax, 8, 1.5, 0.5, 0.4, '+', 
                       'white', fontsize=12, text_color=COLORS['text'])
    create_rounded_box(ax, 10.5, 1.5, 2.5, 0.6, 'λ · L_PD\n(Prior Distillation)', 
                       COLORS['innovation'], fontsize=8)
    
    # ========== ARROWS ==========
    # Input to Encoder
    create_arrow(ax, (2.6, 7.5), (3.7, 7.8))
    create_arrow(ax, (2.6, 6.5), (3.7, 6.2))
    create_arrow(ax, (2.6, 5.5), (3.7, 5.5))
    
    # Within Encoder
    create_arrow(ax, (5, 7.5), (5, 6.6))
    create_arrow(ax, (5.5, 5.8), (5.5, 5.5))
    create_arrow(ax, (5.5, 4.9), (5.5, 4.6))
    create_arrow(ax, (5.5, 3.8), (5.5, 3.7))
    
    # Encoder to Decoder
    create_arrow(ax, (9.7, 5.5), (10.4, 7))
    
    # Within Decoder
    create_arrow(ax, (11.5, 6.7), (11.5, 6.4))
    create_arrow(ax, (11.5, 5.6), (11.5, 5.3))
    create_arrow(ax, (11.5, 4.7), (11.5, 4.3))
    
    # To Loss
    create_arrow(ax, (11.5, 3.7), (10.5, 2.5))
    create_arrow(ax, (5.5, 3.1), (5.5, 2.5))
    
    # Edge pairs to decoder
    create_arrow(ax, (2.6, 4.5), (10.4, 6))
    
    # ========== LEGEND ==========
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['input'], label='Input'),
        mpatches.Patch(facecolor=COLORS['innovation'], label='Innovation (D-LPW, PD)'),
        mpatches.Patch(facecolor=COLORS['standard'], label='Standard Components'),
        mpatches.Patch(facecolor=COLORS['activation'], label='Activation/Norm'),
        mpatches.Patch(facecolor=COLORS['output'], label='Output/Loss'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9, 
              framealpha=0.9, ncol=5, bbox_to_anchor=(0, -0.02))
    
    plt.tight_layout()
    return fig


def generate_dlpw_detail():
    """Generate detailed D-LPW module figure."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Title
    ax.text(6, 7.5, 'Dynamic Learnable Prior Weighting (D-LPW) Module', 
            ha='center', va='center', fontsize=14, fontweight='bold',
            color=COLORS['text'])
    
    # ========== INPUTS ==========
    ax.text(1.5, 6.8, 'Inputs', ha='center', fontsize=11, fontweight='bold',
            color=COLORS['text'])
    
    create_rounded_box(ax, 1.5, 6, 2, 0.6, 'Node Features\nH ∈ ℝ^(B×N×D)', 
                       COLORS['input'], fontsize=8)
    create_rounded_box(ax, 1.5, 5.2, 2, 0.6, 'Adjacency\nA ∈ ℝ^(N×N)', 
                       COLORS['input'], fontsize=8)
    create_rounded_box(ax, 1.5, 4.4, 2, 0.6, 'Priors\nP₁, P₂, ...', 
                       COLORS['input'], fontsize=8)
    
    # ========== STEP 1: Feature Aggregation ==========
    step1_bg = FancyBboxPatch(
        (3, 5), 2.5, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=COLORS['background'], edgecolor=COLORS['innovation'], 
        linewidth=1.5, alpha=0.5
    )
    ax.add_patch(step1_bg)
    ax.text(4.25, 6.3, 'Step 1: Feature Aggregation', ha='center', fontsize=9, 
            fontweight='bold', color=COLORS['innovation'])
    
    create_rounded_box(ax, 4.25, 5.8, 2, 0.4, 'mean(H, dim=1)', 
                       COLORS['standard'], fontsize=8)
    create_rounded_box(ax, 4.25, 5.3, 2, 0.4, 'MLP: D→D/2→D/4', 
                       COLORS['standard'], fontsize=8)
    
    # ========== STEP 2: Weight Generation ==========
    step2_bg = FancyBboxPatch(
        (6, 5), 2.5, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=COLORS['background'], edgecolor=COLORS['innovation'], 
        linewidth=1.5, alpha=0.5
    )
    ax.add_patch(step2_bg)
    ax.text(7.25, 6.3, 'Step 2: Weight Generation', ha='center', fontsize=9, 
            fontweight='bold', color=COLORS['innovation'])
    
    create_rounded_box(ax, 7.25, 5.8, 2, 0.4, 'MLP: D/4→D/4→K+1', 
                       COLORS['standard'], fontsize=8)
    create_rounded_box(ax, 7.25, 5.3, 2, 0.4, '+ base_logits', 
                       COLORS['activation'], fontsize=8)
    
    # ========== STEP 3: Softmax ==========
    step3_bg = FancyBboxPatch(
        (9, 5), 2.5, 1.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=COLORS['background'], edgecolor=COLORS['innovation'], 
        linewidth=1.5, alpha=0.5
    )
    ax.add_patch(step3_bg)
    ax.text(10.25, 6.3, 'Step 3: Softmax', ha='center', fontsize=9, 
            fontweight='bold', color=COLORS['innovation'])
    
    create_rounded_box(ax, 10.25, 5.55, 2, 0.6, 'α = softmax(·/τ)\nΣαᵢ=1, αᵢ≥0', 
                       COLORS['innovation'], fontsize=8)
    
    # ========== STEP 4: Combination ==========
    ax.text(6, 3.8, 'Step 4: Weighted Combination', ha='center', fontsize=11, 
            fontweight='bold', color=COLORS['innovation'])
    
    # Combination visualization
    create_rounded_box(ax, 3, 2.8, 1.5, 0.6, 'A\n(N×N)', 
                       COLORS['input'], fontsize=8)
    ax.text(3, 2.2, '× α₀', ha='center', fontsize=9, color=COLORS['text'])
    
    create_rounded_box(ax, 5, 2.8, 1.5, 0.6, 'P₁\n(N×N)', 
                       COLORS['input'], fontsize=8)
    ax.text(5, 2.2, '× α₁', ha='center', fontsize=9, color=COLORS['text'])
    
    create_rounded_box(ax, 7, 2.8, 1.5, 0.6, 'P₂\n(N×N)', 
                       COLORS['input'], fontsize=8)
    ax.text(7, 2.2, '× α₂', ha='center', fontsize=9, color=COLORS['text'])
    
    ax.text(8.5, 2.8, '...', ha='center', fontsize=14, color=COLORS['text'])
    
    # Sum symbol
    ax.text(6, 1.5, '∑', ha='center', fontsize=24, color=COLORS['innovation'])
    
    # Output
    create_rounded_box(ax, 6, 0.7, 3, 0.6, 'A_combined = α₀·A + Σαₖ·Pₖ', 
                       COLORS['innovation'], fontsize=9, bold=True)
    
    # ========== ARROWS ==========
    create_arrow(ax, (2.5, 6), (3.2, 5.8))
    create_arrow(ax, (5.3, 5.55), (6.2, 5.55))
    create_arrow(ax, (8.3, 5.55), (9.2, 5.55))
    
    create_arrow(ax, (10.25, 5.2), (10.25, 4.2))
    ax.text(10.5, 4.7, 'α', fontsize=10, color=COLORS['innovation'])
    
    # To combination
    create_arrow(ax, (10.25, 4), (3, 3.1))
    create_arrow(ax, (10.25, 4), (5, 3.1))
    create_arrow(ax, (10.25, 4), (7, 3.1))
    
    # From priors
    create_arrow(ax, (2.5, 5.2), (3, 3.1))
    create_arrow(ax, (2.5, 4.4), (5, 3.1))
    
    # To output
    create_arrow(ax, (3, 2.5), (5, 1.5))
    create_arrow(ax, (5, 2.5), (5.5, 1.5))
    create_arrow(ax, (7, 2.5), (6.5, 1.5))
    
    # ========== FORMULA BOX ==========
    formula_bg = FancyBboxPatch(
        (0.5, 0), 11, 0.5,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='white', edgecolor=COLORS['text'], 
        linewidth=1, alpha=0.8
    )
    ax.add_patch(formula_bg)
    ax.text(6, 0.25, 'Key Innovation: Weights α are dynamically generated based on input features H, not fixed parameters',
            ha='center', fontsize=9, style='italic', color=COLORS['text'])
    
    plt.tight_layout()
    return fig


def generate_diffconv_detail():
    """Generate detailed Diffusion Convolution figure."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')
    
    # Title
    ax.text(6, 6.5, 'Diffusion Convolution (Bidirectional Random Walk)', 
            ha='center', va='center', fontsize=14, fontweight='bold',
            color=COLORS['text'])
    
    # ========== INPUT ==========
    create_rounded_box(ax, 1.5, 5, 2, 0.8, 'Input\nH ∈ ℝ^(B×N×D)', 
                       COLORS['input'], fontsize=9)
    create_rounded_box(ax, 1.5, 3.8, 2, 0.6, 'A_combined\n(from D-LPW)', 
                       COLORS['innovation'], fontsize=8)
    
    # ========== TRANSITION MATRICES ==========
    ax.text(4.5, 5.8, 'Transition Matrices', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['text'])
    
    create_rounded_box(ax, 3.8, 5, 1.8, 0.6, 'Forward\nP_f = D⁻¹A', 
                       COLORS['standard'], fontsize=8)
    create_rounded_box(ax, 5.8, 5, 1.8, 0.6, 'Backward\nP_b = D⁻¹Aᵀ', 
                       COLORS['standard'], fontsize=8)
    
    # ========== DIFFUSION SUPPORTS ==========
    ax.text(4.8, 3.8, 'Diffusion Supports (K=2)', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['text'])
    
    # Support matrices
    supports = ['I', 'P_f', 'P_f²', 'P_b', 'P_b²']
    labels = ['Identity', '1-hop\nforward', '2-hop\nforward', '1-hop\nbackward', '2-hop\nbackward']
    
    for i, (s, l) in enumerate(zip(supports, labels)):
        x = 2.5 + i * 1.5
        create_rounded_box(ax, x, 3, 1.2, 0.5, s, COLORS['standard'], fontsize=9)
        ax.text(x, 2.4, l, ha='center', fontsize=7, color=COLORS['text'])
    
    # ========== CONVOLUTION ==========
    ax.text(10, 5, 'Weighted Sum', ha='center', fontsize=10, 
            fontweight='bold', color=COLORS['text'])
    
    create_rounded_box(ax, 10, 4, 2, 1.2, 'H\' = Σᵢ Sᵢ·H·Wᵢ + b\n\nSᵢ: support matrix\nWᵢ: learnable weights', 
                       COLORS['standard'], fontsize=8)
    
    # ========== OUTPUT ==========
    create_rounded_box(ax, 10, 2, 2, 0.6, 'Output\nH\' ∈ ℝ^(B×N×D\')', 
                       COLORS['output'], fontsize=9)
    
    # ========== ARROWS ==========
    create_arrow(ax, (2.5, 5), (2.9, 5))
    create_arrow(ax, (2.5, 3.8), (2.9, 3.8))
    create_arrow(ax, (4.7, 4.7), (4.7, 3.3))
    
    for i in range(5):
        x = 2.5 + i * 1.5
        create_arrow(ax, (x, 2.7), (9, 3.5))
    
    create_arrow(ax, (10, 3.4), (10, 2.3))
    
    # ========== GRAPH VISUALIZATION ==========
    # Small graph to show diffusion
    graph_center = (1.5, 1.2)
    node_positions = [
        (1.5, 1.8), (0.8, 1.2), (2.2, 1.2), (1.2, 0.6), (1.8, 0.6)
    ]
    
    ax.text(1.5, 2.3, 'Graph Diffusion', ha='center', fontsize=9, 
            fontweight='bold', color=COLORS['text'])
    
    # Draw edges
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)]
    for e in edges:
        ax.plot([node_positions[e[0]][0], node_positions[e[1]][0]],
                [node_positions[e[0]][1], node_positions[e[1]][1]],
                color=COLORS['arrow'], linewidth=1.5, alpha=0.6)
    
    # Draw nodes
    for i, pos in enumerate(node_positions):
        circle = Circle(pos, 0.12, facecolor=COLORS['highlight'] if i == 0 else COLORS['input'],
                       edgecolor='white', linewidth=1.5)
        ax.add_patch(circle)
    
    ax.text(1.5, 0.1, 'Information propagates\nvia random walks', ha='center', 
            fontsize=8, style='italic', color=COLORS['text'])
    
    plt.tight_layout()
    return fig


def main():
    """Generate all architecture figures."""
    import os
    
    output_dir = '../icml2026/figures'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating PI-GNN architecture figures...")
    
    # Main architecture
    print("  1. Main architecture overview...")
    fig1 = generate_main_architecture()
    fig1.savefig(f'{output_dir}/fig_architecture_main.png', dpi=300, 
                 bbox_inches='tight', facecolor='white')
    plt.close(fig1)
    
    # D-LPW detail
    print("  2. D-LPW module detail...")
    fig2 = generate_dlpw_detail()
    fig2.savefig(f'{output_dir}/fig_architecture_dlpw.png', dpi=300, 
                 bbox_inches='tight', facecolor='white')
    plt.close(fig2)
    
    # Diffusion Convolution detail
    print("  3. Diffusion Convolution detail...")
    fig3 = generate_diffconv_detail()
    fig3.savefig(f'{output_dir}/fig_architecture_diffconv.png', dpi=300, 
                 bbox_inches='tight', facecolor='white')
    plt.close(fig3)
    
    print(f"\nDone! Figures saved to {output_dir}/")
    print("  - fig_architecture_main.png")
    print("  - fig_architecture_dlpw.png")
    print("  - fig_architecture_diffconv.png")


if __name__ == "__main__":
    main()

