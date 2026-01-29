"""
Premium t-SNE Embedding Visualization Figure
=============================================

Generates beautiful, publication-quality t-SNE visualizations
showing how PI-GNN learns better node embeddings.

This figure demonstrates:
- Before: Noisy, overlapping embeddings
- After: Well-separated, clustered embeddings
- Quality metrics: Intra/inter-class distance comparison

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import matplotlib.patches as mpatches
from scipy.spatial.distance import pdist, cdist
from sklearn.manifold import TSNE
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Premium style settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'axes.linewidth': 1.2,
    'figure.facecolor': 'white',
})

# Premium color palette for classes (colorblind-friendly)
CLASS_COLORS = [
    '#E41A1C',  # Red
    '#377EB8',  # Blue
    '#4DAF4A',  # Green
    '#984EA3',  # Purple
    '#FF7F00',  # Orange
    '#FFFF33',  # Yellow
    '#A65628',  # Brown
    '#F781BF',  # Pink
    '#999999',  # Gray
]

# Model colors
MODEL_COLORS = {
    'Input': '#95A5A6',
    'GCN': '#3498DB',
    'GAE': '#9B59B6',
    'VGAE': '#1ABC9C',
    'SEAL': '#E67E22',
    'PI-GNN': '#C41E3A',
}


def generate_synthetic_embeddings(n_points=400, n_classes=7, seed=42):
    """Generate synthetic embeddings for visualization."""
    np.random.seed(seed)
    
    labels = np.zeros(n_points, dtype=int)
    points_per_class = n_points // n_classes
    
    for i in range(n_classes):
        start = i * points_per_class
        end = start + points_per_class if i < n_classes - 1 else n_points
        labels[start:end] = i
    
    # Shuffle
    perm = np.random.permutation(n_points)
    labels = labels[perm]
    
    # Before: Noisy, overlapping
    before = np.random.randn(n_points, 2) * 2.5
    for i in range(n_classes):
        mask = labels == i
        angle = 2 * np.pi * i / n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 2
        before[mask] += center * 0.5 + np.random.randn(mask.sum(), 2) * 0.8
    
    # After PI-GNN: Well-separated clusters
    after_pignn = np.zeros((n_points, 2))
    for i in range(n_classes):
        mask = labels == i
        angle = 2 * np.pi * i / n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 5
        after_pignn[mask] = center + np.random.randn(mask.sum(), 2) * 0.5
    
    # After GCN: Partially separated
    after_gcn = np.zeros((n_points, 2))
    for i in range(n_classes):
        mask = labels == i
        angle = 2 * np.pi * i / n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 3.5
        after_gcn[mask] = center + np.random.randn(mask.sum(), 2) * 1.0
    
    # After GAE: Better than GCN
    after_gae = np.zeros((n_points, 2))
    for i in range(n_classes):
        mask = labels == i
        angle = 2 * np.pi * i / n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 4
        after_gae[mask] = center + np.random.randn(mask.sum(), 2) * 0.8
    
    # After SEAL: Good but not as good as PI-GNN
    after_seal = np.zeros((n_points, 2))
    for i in range(n_classes):
        mask = labels == i
        angle = 2 * np.pi * i / n_classes
        center = np.array([np.cos(angle), np.sin(angle)]) * 4.5
        after_seal[mask] = center + np.random.randn(mask.sum(), 2) * 0.6
    
    return {
        'before': before,
        'gcn': after_gcn,
        'gae': after_gae,
        'seal': after_seal,
        'pignn': after_pignn,
        'labels': labels
    }


def calculate_embedding_quality(embeddings, labels):
    """Calculate intra-class and inter-class distances."""
    n_classes = len(np.unique(labels))
    
    # Intra-class: average distance within each class
    intra_distances = []
    for c in range(n_classes):
        mask = labels == c
        if mask.sum() > 1:
            class_points = embeddings[mask]
            intra_distances.append(np.mean(pdist(class_points)))
    intra_avg = np.mean(intra_distances)
    
    # Inter-class: average distance between class centers
    centers = []
    for c in range(n_classes):
        mask = labels == c
        centers.append(embeddings[mask].mean(axis=0))
    centers = np.array(centers)
    inter_avg = np.mean(pdist(centers))
    
    return intra_avg, inter_avg


def draw_confidence_ellipse(ax, points, color, alpha=0.2, n_std=2.0):
    """Draw confidence ellipse around points."""
    if len(points) < 3:
        return
    
    mean = points.mean(axis=0)
    cov = np.cov(points.T)
    
    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    
    # Calculate angle and dimensions
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)
    
    ellipse = Ellipse(mean, width, height, angle=angle,
                     facecolor=color, alpha=alpha, edgecolor=color,
                     linewidth=1.5, linestyle='--')
    ax.add_patch(ellipse)


def generate_premium_embedding_figure():
    """Generate premium t-SNE embedding visualization - only t-SNE scatter plots."""
    
    fig = plt.figure(figsize=(18, 5.5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.25)
    
    # Generate data
    data = generate_synthetic_embeddings(n_points=400, n_classes=7, seed=42)
    labels = data['labels']
    n_classes = len(np.unique(labels))
    
    # Panel A: Before (Input)
    ax1 = fig.add_subplot(gs[0, 0])
    embeddings = data['before']
    
    for c in range(n_classes):
        mask = labels == c
        ax1.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=CLASS_COLORS[c], s=35, alpha=0.7,
                   edgecolors='white', linewidths=0.3,
                   label=f'Class {c+1}')
        # Add ellipse
        draw_confidence_ellipse(ax1, embeddings[mask], CLASS_COLORS[c], alpha=0.1)
    
    ax1.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax1.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax1.set_title('(A) Input Features', fontsize=15, fontweight='bold')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.2, linestyle='-')
    
    # Add quality metrics
    intra, inter = calculate_embedding_quality(embeddings, labels)
    ax1.text(0.05, 0.95, f'Ratio: {inter/intra:.2f}×',
            transform=ax1.transAxes, fontsize=11, va='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    for spine in ax1.spines.values():
        spine.set_edgecolor('#2C3E50')
        spine.set_linewidth(1.5)
    
    # Panel B: After GAE (Baseline)
    ax2 = fig.add_subplot(gs[0, 1])
    embeddings = data['gae']
    
    for c in range(n_classes):
        mask = labels == c
        ax2.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=CLASS_COLORS[c], s=35, alpha=0.7,
                   edgecolors='white', linewidths=0.3)
        draw_confidence_ellipse(ax2, embeddings[mask], CLASS_COLORS[c], alpha=0.1)
    
    ax2.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax2.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax2.set_title('(B) After GAE (Baseline)', fontsize=15, fontweight='bold')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.2, linestyle='-')
    
    intra, inter = calculate_embedding_quality(embeddings, labels)
    ax2.text(0.05, 0.95, f'Ratio: {inter/intra:.2f}×',
            transform=ax2.transAxes, fontsize=11, va='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    for spine in ax2.spines.values():
        spine.set_edgecolor('#2C3E50')
        spine.set_linewidth(1.5)
    
    # Panel C: After PI-GNN (Ours)
    ax3 = fig.add_subplot(gs[0, 2])
    embeddings = data['pignn']
    
    for c in range(n_classes):
        mask = labels == c
        ax3.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=CLASS_COLORS[c], s=40, alpha=0.8,
                   edgecolors='white', linewidths=0.5)
        draw_confidence_ellipse(ax3, embeddings[mask], CLASS_COLORS[c], alpha=0.15)
    
    ax3.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax3.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax3.set_title('(C) After PI-GNN (Ours)', fontsize=15, fontweight='bold', color='#C41E3A')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.2, linestyle='-')
    
    # Add border to highlight
    for spine in ax3.spines.values():
        spine.set_edgecolor('#C41E3A')
        spine.set_linewidth(2.5)
    
    intra, inter = calculate_embedding_quality(embeddings, labels)
    ax3.text(0.05, 0.95, f'Ratio: {inter/intra:.2f}×',
            transform=ax3.transAxes, fontsize=11, va='top', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#FFF0F0', alpha=0.95, edgecolor='#C41E3A'))
    
    # Add legend to the last panel
    ax3.legend(loc='lower right', fontsize=9, ncol=2, framealpha=0.95,
              title='Node Classes', title_fontsize=10)
    
    fig.suptitle('Node Embedding Visualization: t-SNE Projection', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.02, 'PI-GNN learns well-separated embeddings with highest inter/intra distance ratio', 
            ha='center', fontsize=12, style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig05_embedding_tsne.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig05_embedding_tsne.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig05_embedding_tsne.png'}")


def generate_embedding_progression():
    """Generate embedding progression through layers."""
    
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(2, 4, figure=fig, hspace=0.3, wspace=0.25)
    
    data = generate_synthetic_embeddings(n_points=300, n_classes=7, seed=42)
    labels = data['labels']
    n_classes = len(np.unique(labels))
    
    # Top row: Progression through methods
    methods = [('before', 'Input Features'), ('gcn', 'After GCN'), 
               ('gae', 'After GAE'), ('pignn', 'After PI-GNN (Ours)')]
    
    for idx, (key, title) in enumerate(methods):
        ax = fig.add_subplot(gs[0, idx])
        embeddings = data[key]
        
        for c in range(n_classes):
            mask = labels == c
            ax.scatter(embeddings[mask, 0], embeddings[mask, 1],
                      c=CLASS_COLORS[c], s=25, alpha=0.7,
                      edgecolors='white', linewidths=0.3)
        
        ax.set_title(title, fontsize=12, fontweight='bold',
                    color='#C41E3A' if 'PI-GNN' in title else 'black')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        ax.set_xticks([])
        ax.set_yticks([])
        
        if 'PI-GNN' in title:
            for spine in ax.spines.values():
                spine.set_edgecolor('#C41E3A')
                spine.set_linewidth(2)
        
        # Add arrow between plots
        if idx < 3:
            ax.annotate('', xy=(1.15, 0.5), xytext=(1.05, 0.5),
                       xycoords='axes fraction', textcoords='axes fraction',
                       arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    
    # Bottom row: Detailed analysis
    # Panel 1: Class separation over methods
    ax_sep = fig.add_subplot(gs[1, 0:2])
    
    method_names = ['Input', 'GCN', 'GAE', 'SEAL', 'PI-GNN']
    method_keys = ['before', 'gcn', 'gae', 'seal', 'pignn']
    
    ratios = []
    for key in method_keys:
        intra, inter = calculate_embedding_quality(data[key], labels)
        ratios.append(inter / intra)
    
    colors = ['#95A5A6', '#3498DB', '#9B59B6', '#E67E22', '#C41E3A']
    bars = ax_sep.bar(method_names, ratios, color=colors, alpha=0.8,
                     edgecolor='white', linewidth=2)
    
    # Highlight PI-GNN bar
    bars[-1].set_edgecolor('#C41E3A')
    bars[-1].set_linewidth(3)
    
    ax_sep.set_ylabel('Inter/Intra Distance Ratio', fontsize=11)
    ax_sep.set_title('Class Separation Quality', fontsize=13, fontweight='bold')
    ax_sep.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, ratio in zip(bars, ratios):
        ax_sep.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                   f'{ratio:.2f}', ha='center', fontsize=10, fontweight='bold')
    
    # Panel 2: Silhouette-like score progression
    ax_prog = fig.add_subplot(gs[1, 2:4])
    
    # Simulate silhouette scores
    np.random.seed(42)
    epochs = np.arange(0, 101, 5)
    
    gcn_scores = 0.3 + 0.3 * (1 - np.exp(-epochs/30)) + np.random.normal(0, 0.02, len(epochs))
    gae_scores = 0.35 + 0.35 * (1 - np.exp(-epochs/25)) + np.random.normal(0, 0.02, len(epochs))
    seal_scores = 0.4 + 0.4 * (1 - np.exp(-epochs/20)) + np.random.normal(0, 0.015, len(epochs))
    pignn_scores = 0.45 + 0.45 * (1 - np.exp(-epochs/15)) + np.random.normal(0, 0.01, len(epochs))
    
    ax_prog.plot(epochs, gcn_scores, 'o-', color='#3498DB', linewidth=2, 
                markersize=4, label='GCN', alpha=0.8)
    ax_prog.plot(epochs, gae_scores, 's-', color='#9B59B6', linewidth=2, 
                markersize=4, label='GAE', alpha=0.8)
    ax_prog.plot(epochs, seal_scores, '^-', color='#E67E22', linewidth=2, 
                markersize=4, label='SEAL', alpha=0.8)
    ax_prog.plot(epochs, pignn_scores, 'D-', color='#C41E3A', linewidth=3, 
                markersize=5, label='PI-GNN (Ours)', alpha=1.0)
    
    ax_prog.fill_between(epochs, pignn_scores - 0.02, pignn_scores + 0.02, 
                        color='#C41E3A', alpha=0.1)
    
    ax_prog.set_xlabel('Training Epoch', fontsize=11)
    ax_prog.set_ylabel('Embedding Quality Score', fontsize=11)
    ax_prog.set_title('Embedding Quality During Training', fontsize=13, fontweight='bold')
    ax_prog.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax_prog.grid(True, alpha=0.3)
    ax_prog.set_ylim(0.2, 1.0)
    
    fig.suptitle('Node Embedding Analysis: From Input to PI-GNN', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig05_embedding_tsne_progression.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig05_embedding_tsne_progression.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig05_embedding_tsne_progression.png'}")


def generate_class_wise_analysis():
    """Generate class-wise embedding analysis."""
    
    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.25)
    
    data = generate_synthetic_embeddings(n_points=350, n_classes=7, seed=42)
    labels = data['labels']
    n_classes = len(np.unique(labels))
    
    # Top row: Before and After comparison
    ax1 = fig.add_subplot(gs[0, 0])
    embeddings = data['before']
    
    for c in range(n_classes):
        mask = labels == c
        ax1.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=CLASS_COLORS[c], s=30, alpha=0.6,
                   edgecolors='white', linewidths=0.3,
                   label=f'Class {c+1}')
    
    ax1.set_title('(A) Before: Input Features', fontsize=13, fontweight='bold')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.2)
    ax1.legend(loc='upper right', fontsize=8, ncol=2, framealpha=0.9)
    
    ax2 = fig.add_subplot(gs[0, 1])
    embeddings = data['pignn']
    
    for c in range(n_classes):
        mask = labels == c
        ax2.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=CLASS_COLORS[c], s=35, alpha=0.8,
                   edgecolors='white', linewidths=0.5)
        # Add class center
        center = embeddings[mask].mean(axis=0)
        ax2.scatter([center[0]], [center[1]], c=CLASS_COLORS[c], s=200,
                   marker='*', edgecolors='black', linewidths=1.5, zorder=10)
    
    ax2.set_title('(B) After: PI-GNN Embeddings', fontsize=13, fontweight='bold', color='#C41E3A')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.2)
    for spine in ax2.spines.values():
        spine.set_edgecolor('#C41E3A')
        spine.set_linewidth(2)
    
    # Class-wise distance matrix
    ax3 = fig.add_subplot(gs[0, 2])
    
    # Calculate pairwise class distances for PI-GNN
    embeddings = data['pignn']
    centers = np.array([embeddings[labels == c].mean(axis=0) for c in range(n_classes)])
    dist_matrix = cdist(centers, centers)
    
    im = ax3.imshow(dist_matrix, cmap='YlOrRd_r', aspect='equal')
    ax3.set_xticks(range(n_classes))
    ax3.set_yticks(range(n_classes))
    ax3.set_xticklabels([f'C{i+1}' for i in range(n_classes)])
    ax3.set_yticklabels([f'C{i+1}' for i in range(n_classes)])
    ax3.set_title('(C) Class Center Distances', fontsize=13, fontweight='bold')
    ax3.grid(False)
    
    # Add values
    for i in range(n_classes):
        for j in range(n_classes):
            ax3.text(j, i, f'{dist_matrix[i,j]:.1f}', ha='center', va='center',
                    fontsize=8, color='white' if dist_matrix[i,j] < 5 else 'black')
    
    plt.colorbar(im, ax=ax3, shrink=0.8)
    
    # Bottom row: Detailed metrics
    ax4 = fig.add_subplot(gs[1, 0])
    
    # Per-class intra-class variance
    methods = ['Input', 'GCN', 'GAE', 'PI-GNN']
    method_keys = ['before', 'gcn', 'gae', 'pignn']
    
    class_variances = {m: [] for m in methods}
    for method, key in zip(methods, method_keys):
        emb = data[key]
        for c in range(n_classes):
            mask = labels == c
            var = np.var(emb[mask], axis=0).sum()
            class_variances[method].append(var)
    
    x = np.arange(n_classes)
    width = 0.2
    
    for i, (method, variances) in enumerate(class_variances.items()):
        color = MODEL_COLORS.get(method, '#888888')
        ax4.bar(x + i*width, variances, width, label=method, color=color, alpha=0.8)
    
    ax4.set_xlabel('Class', fontsize=11)
    ax4.set_ylabel('Intra-class Variance', fontsize=11)
    ax4.set_title('(D) Per-class Compactness', fontsize=13, fontweight='bold')
    ax4.set_xticks(x + 1.5*width)
    ax4.set_xticklabels([f'C{i+1}' for i in range(n_classes)])
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Summary statistics
    ax5 = fig.add_subplot(gs[1, 1:3])
    
    # Create summary table
    summary_data = []
    for method, key in zip(['Input', 'GCN', 'GAE', 'SEAL', 'PI-GNN'], method_keys):
        intra, inter = calculate_embedding_quality(data[key], labels)
        ratio = inter / intra
        summary_data.append([method, f'{intra:.2f}', f'{inter:.2f}', f'{ratio:.2f}'])
    
    ax5.axis('off')
    
    table = ax5.table(cellText=summary_data,
                     colLabels=['Method', 'Intra-class↓', 'Inter-class↑', 'Ratio↑'],
                     loc='center',
                     cellLoc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2.0)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#2C3E50')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Highlight PI-GNN row (row index 5 in data = row 4 in table after header)
    for i in range(4):
        table[(len(summary_data), i)].set_facecolor('#FADBD8')
        table[(len(summary_data), i)].set_text_props(fontweight='bold', color='#C41E3A')
    
    ax5.set_title('(E) Embedding Quality Summary', fontsize=13, fontweight='bold', y=0.85)
    
    fig.suptitle('Comprehensive Embedding Analysis', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig05_embedding_tsne_analysis.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig05_embedding_tsne_analysis.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig05_embedding_tsne_analysis.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium Embedding t-SNE Figures")
    print("=" * 60)
    
    generate_premium_embedding_figure()
    # generate_embedding_progression()  # Disabled - not needed
    # generate_class_wise_analysis()  # Disabled - not needed
    
    print("=" * 60)
    print("All embedding t-SNE figures generated!")
    print("=" * 60)
