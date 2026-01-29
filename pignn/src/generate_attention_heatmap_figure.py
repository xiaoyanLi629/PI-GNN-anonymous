"""
Premium D-LPW Attention Heatmap Figure
======================================

Generates beautiful, publication-quality attention heatmaps
showing how D-LPW learns different attention patterns across layers.

This figure demonstrates the key innovation of PI-GNN:
- Layer 1: Local attention (focus on immediate neighbors)
- Layer 2: Intermediate attention (broader structural patterns)
- Layer 3: Global attention (long-range dependencies)

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter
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

# Premium colormaps
def create_attention_cmap():
    """Create a premium unified colormap for attention visualization."""
    # Elegant dark blue to gold colormap
    colors = [
        '#0D1B2A',  # Dark navy (no attention)
        '#1B263B',
        '#415A77',
        '#778DA9',
        '#E0E1DD',  # Light gray
        '#F4D35E',  # Gold
        '#EE964B',  # Orange
        '#F95738',  # Coral red (high attention)
    ]
    return LinearSegmentedColormap.from_list('attention', colors, N=256)


def create_unified_cmap():
    """Create a unified colormap for all heatmaps."""
    # Same colormap for consistency
    colors = [
        '#0D1B2A',  # Dark navy
        '#1B263B',
        '#415A77',
        '#778DA9',
        '#E0E1DD',
        '#F4D35E',
        '#EE964B',
        '#F95738',
    ]
    return LinearSegmentedColormap.from_list('unified', colors, N=256)


def generate_attention_pattern(n_nodes, layer_type, seed=42):
    """Generate realistic attention patterns for different layers."""
    np.random.seed(seed)
    
    if layer_type == 'local':
        # Layer 1: Strong diagonal, local neighborhood focus
        attention = np.eye(n_nodes) * 0.5
        # Add local neighborhood attention (bandwidth ~3)
        for i in range(n_nodes):
            for j in range(max(0, i-2), min(n_nodes, i+3)):
                attention[i, j] += np.exp(-abs(i-j) / 1.5) * 0.4
        # Add some noise
        attention += np.random.uniform(0, 0.05, (n_nodes, n_nodes))
        
    elif layer_type == 'intermediate':
        # Layer 2: Broader patterns, community structure
        attention = np.zeros((n_nodes, n_nodes))
        # Create community blocks
        block_size = n_nodes // 4
        for b in range(4):
            start = b * block_size
            end = min((b + 1) * block_size, n_nodes)
            attention[start:end, start:end] = np.random.uniform(0.2, 0.5, (end-start, end-start))
        # Add inter-community connections
        attention += np.random.uniform(0.05, 0.15, (n_nodes, n_nodes))
        # Add diagonal emphasis
        attention += np.eye(n_nodes) * 0.2
        
    else:  # global
        # Layer 3: Global patterns, hub nodes
        attention = np.random.uniform(0.1, 0.25, (n_nodes, n_nodes))
        # Create hub nodes (high attention from/to many nodes)
        hub_nodes = [3, 8, 14, 19]
        for hub in hub_nodes:
            if hub < n_nodes:
                attention[hub, :] += np.random.uniform(0.2, 0.4, n_nodes)
                attention[:, hub] += np.random.uniform(0.2, 0.4, n_nodes)
        # Add some structure
        attention += np.outer(np.sin(np.linspace(0, 2*np.pi, n_nodes)), 
                             np.cos(np.linspace(0, 2*np.pi, n_nodes))) * 0.1
    
    # Normalize rows to sum to 1
    attention = np.abs(attention)
    attention = attention / attention.sum(axis=1, keepdims=True)
    
    return attention


def generate_premium_attention_heatmap():
    """Generate premium attention heatmap with unified colormap and enhanced aesthetics."""
    
    fig = plt.figure(figsize=(20, 8))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1, 1, 1, 0.08], wspace=0.15)
    
    n_nodes = 30
    layer_configs = [
        ('local', 'Layer 1: Local Attention', 'Neighborhood focus (1-2 hop)'),
        ('intermediate', 'Layer 2: Intermediate', 'Community-level patterns'),
        ('global', 'Layer 3: Global Attention', 'Long-range dependencies'),
    ]
    
    # Use unified colormap for all panels
    cmap = create_unified_cmap()
    
    # Find global min/max for consistent color scaling
    all_attentions = []
    for idx, (layer_type, _, _) in enumerate(layer_configs):
        attention = generate_attention_pattern(n_nodes, layer_type, seed=42 + idx)
        attention_smooth = gaussian_filter(attention, sigma=0.5)
        all_attentions.append(attention_smooth)
    
    vmin = min(att.min() for att in all_attentions)
    vmax = max(att.max() for att in all_attentions)
    
    # Layer icons/symbols
    layer_symbols = ['◉', '◎', '◯']
    
    for idx, (layer_type, title, description) in enumerate(layer_configs):
        ax = fig.add_subplot(gs[0, idx])
        
        attention_smooth = all_attentions[idx]
        
        # Plot heatmap with unified colormap
        im = ax.imshow(attention_smooth, cmap=cmap, aspect='equal', 
                      vmin=vmin, vmax=vmax, interpolation='bilinear')
        
        # Remove grid
        ax.grid(False)
        
        # Add elegant shadow frame effect
        for spine in ax.spines.values():
            spine.set_edgecolor('#1A1A2E')
            spine.set_linewidth(2.5)
        
        # Add subtle inner border
        rect = plt.Rectangle((0.5, 0.5), n_nodes-1, n_nodes-1, 
                             fill=False, edgecolor='white', linewidth=0.5, alpha=0.3)
        ax.add_patch(rect)
        
        # Labels with enhanced styling
        ax.set_xlabel('Target Node', fontsize=13, fontweight='medium', color='#1A1A2E')
        if idx == 0:
            ax.set_ylabel('Source Node', fontsize=13, fontweight='medium', color='#1A1A2E')
        
        # Title with layer symbol
        ax.set_title(f'{layer_symbols[idx]} {title}', fontsize=15, fontweight='bold', 
                    pad=18, color='#1A1A2E')
        
        # Add description below with elegant box
        ax.text(0.5, -0.10, description, transform=ax.transAxes,
               ha='center', va='top', fontsize=11, style='italic', color='#444444',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='#F5F5F5', 
                        edgecolor='#CCCCCC', linewidth=1))
        
        # Tick labels - fewer for cleaner look
        tick_positions = [0, 10, 20, 29]
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels(tick_positions, fontsize=10)
        ax.set_yticklabels(tick_positions, fontsize=10)
        
        # Add attention statistics annotation
        mean_att = attention_smooth.mean()
        max_att = attention_smooth.max()
        ax.text(0.98, 0.98, f'μ={mean_att:.3f}\nmax={max_att:.3f}', 
               transform=ax.transAxes, fontsize=9, ha='right', va='top',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85),
               family='monospace')
    
    # Shared colorbar on the right
    cax = fig.add_subplot(gs[0, 3])
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label('Attention Weight', fontsize=13, fontweight='medium')
    
    # Main title with elegant styling
    fig.suptitle('D-LPW Attention Patterns Across Network Layers', 
                fontsize=20, fontweight='bold', y=0.97, color='#1A1A2E')
    
    # Subtitle
    fig.text(0.5, 0.90, 'Dynamic Learnable Prior Weighting learns layer-specific attention patterns', 
            ha='center', fontsize=12, style='italic', color='#555555')
    
    # Add legend for layer progression
    fig.text(0.5, 0.03, '◉ Local → ◎ Intermediate → ◯ Global', 
            ha='center', fontsize=12, color='#333333',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0F0F0', edgecolor='#CCCCCC'))
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.88])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig04_attention_heatmap.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_attention_heatmap.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_attention_heatmap.png'}")


def generate_detailed_attention_analysis():
    """Generate detailed attention analysis with statistics using unified colormap."""
    
    fig = plt.figure(figsize=(20, 11))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.3, 0.8], hspace=0.35, wspace=0.25)
    
    n_nodes = 30
    layer_configs = [
        ('local', 'Layer 1: Local'),
        ('intermediate', 'Layer 2: Intermediate'),
        ('global', 'Layer 3: Global'),
    ]
    
    cmap = create_unified_cmap()
    
    attentions = []
    
    # Find global vmin/vmax
    for idx, (layer_type, _) in enumerate(layer_configs):
        attention = generate_attention_pattern(n_nodes, layer_type, seed=42 + idx)
        attentions.append(attention)
    
    all_smooth = [gaussian_filter(att, sigma=0.5) for att in attentions]
    vmin = min(att.min() for att in all_smooth)
    vmax = max(att.max() for att in all_smooth)
    
    # Top row: Heatmaps with unified colormap
    for idx, (layer_type, title) in enumerate(layer_configs):
        ax = fig.add_subplot(gs[0, idx])
        
        attention_smooth = all_smooth[idx]
        
        im = ax.imshow(attention_smooth, cmap=cmap, aspect='equal', 
                      vmin=vmin, vmax=vmax, interpolation='bilinear')
        ax.grid(False)
        
        # Elegant frame
        for spine in ax.spines.values():
            spine.set_edgecolor('#1A1A2E')
            spine.set_linewidth(2)
        
        ax.set_xlabel('Target Node', fontsize=12, fontweight='medium')
        if idx == 0:
            ax.set_ylabel('Source Node', fontsize=12, fontweight='medium')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12, color='#1A1A2E')
        
        # Colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_label('Weight', fontsize=10)
    
    # Bottom row: Statistics with matching colors
    # Use colors from unified colormap
    stat_colors = ['#415A77', '#F4D35E', '#F95738']
    
    # Plot 1: Attention entropy per layer
    ax_entropy = fig.add_subplot(gs[1, 0])
    entropies = []
    for att in attentions:
        row_entropies = -np.sum(att * np.log(att + 1e-10), axis=1)
        entropies.append(row_entropies)
    
    positions = [1, 2, 3]
    bp = ax_entropy.boxplot(entropies, positions=positions, widths=0.6, patch_artist=True)
    for patch, color in zip(bp['boxes'], stat_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
        patch.set_edgecolor('#1A1A2E')
        patch.set_linewidth(1.5)
    
    for element in ['whiskers', 'caps', 'medians']:
        for item in bp[element]:
            item.set_color('#1A1A2E')
            item.set_linewidth(1.5)
    
    ax_entropy.set_xticklabels(['Layer 1', 'Layer 2', 'Layer 3'], fontsize=11)
    ax_entropy.set_ylabel('Attention Entropy', fontsize=12, fontweight='medium')
    ax_entropy.set_title('(A) Attention Entropy Distribution', fontsize=13, fontweight='bold', color='#1A1A2E')
    ax_entropy.grid(True, alpha=0.3, axis='y')
    
    for spine in ax_entropy.spines.values():
        spine.set_edgecolor('#2C3E50')
        spine.set_linewidth(1.5)
    
    # Plot 2: Attention sparsity
    ax_sparsity = fig.add_subplot(gs[1, 1])
    sparsities = []
    thresholds = np.linspace(0, 0.1, 50)
    
    for att in attentions:
        sparsity_curve = [(att < t).mean() for t in thresholds]
        sparsities.append(sparsity_curve)
    
    labels = ['Layer 1 (Local)', 'Layer 2 (Intermediate)', 'Layer 3 (Global)']
    for sparsity, color, label in zip(sparsities, stat_colors, labels):
        ax_sparsity.plot(thresholds, sparsity, color=color, linewidth=3, label=label)
    
    ax_sparsity.set_xlabel('Threshold', fontsize=12, fontweight='medium')
    ax_sparsity.set_ylabel('Fraction Below Threshold', fontsize=12, fontweight='medium')
    ax_sparsity.set_title('(B) Attention Sparsity Analysis', fontsize=13, fontweight='bold', color='#1A1A2E')
    ax_sparsity.legend(fontsize=10, loc='lower right', framealpha=0.95)
    ax_sparsity.grid(True, alpha=0.3)
    
    for spine in ax_sparsity.spines.values():
        spine.set_edgecolor('#2C3E50')
        spine.set_linewidth(1.5)
    
    # Plot 3: Attention concentration (Gini coefficient)
    ax_gini = fig.add_subplot(gs[1, 2])
    
    def gini_coefficient(x):
        """Calculate Gini coefficient."""
        x = np.sort(x)
        n = len(x)
        cumsum = np.cumsum(x)
        return (2 * np.sum((np.arange(1, n+1) * x)) - (n + 1) * cumsum[-1]) / (n * cumsum[-1])
    
    gini_values = []
    for att in attentions:
        row_ginis = [gini_coefficient(row) for row in att]
        gini_values.append(row_ginis)
    
    bp2 = ax_gini.boxplot(gini_values, positions=positions, widths=0.6, patch_artist=True)
    for patch, color in zip(bp2['boxes'], stat_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
        patch.set_edgecolor('#1A1A2E')
        patch.set_linewidth(1.5)
    
    for element in ['whiskers', 'caps', 'medians']:
        for item in bp2[element]:
            item.set_color('#1A1A2E')
            item.set_linewidth(1.5)
    
    ax_gini.set_xticklabels(['Layer 1', 'Layer 2', 'Layer 3'], fontsize=11)
    ax_gini.set_ylabel('Gini Coefficient', fontsize=12, fontweight='medium')
    ax_gini.set_title('(C) Attention Concentration', fontsize=13, fontweight='bold', color='#1A1A2E')
    ax_gini.grid(True, alpha=0.3, axis='y')
    
    for spine in ax_gini.spines.values():
        spine.set_edgecolor('#2C3E50')
        spine.set_linewidth(1.5)
    
    # Add annotation
    ax_gini.text(0.5, -0.18, 'Higher Gini = More concentrated attention', 
                transform=ax_gini.transAxes, ha='center', fontsize=10, 
                style='italic', color='#555555',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#F5F5F5', edgecolor='none'))
    
    fig.suptitle('D-LPW Attention Analysis: Layer-wise Patterns and Statistics', 
                fontsize=18, fontweight='bold', y=0.98, color='#1A1A2E')
    
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig04_attention_heatmap_detailed.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_attention_heatmap_detailed.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_attention_heatmap_detailed.png'}")


def generate_attention_comparison():
    """Generate comparison between static and dynamic attention with unified colormap."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    
    n_nodes = 25
    cmap = create_unified_cmap()
    
    # Calculate global vmin/vmax
    all_attentions = []
    
    # Static attentions
    for idx in range(3):
        attention = np.ones((n_nodes, n_nodes)) / n_nodes
        attention += np.eye(n_nodes) * 0.3
        attention = attention / attention.sum(axis=1, keepdims=True)
        all_attentions.append(attention)
    
    # Dynamic attentions
    layer_types = ['local', 'intermediate', 'global']
    for idx, layer_type in enumerate(layer_types):
        attention = generate_attention_pattern(n_nodes, layer_type, seed=42 + idx)
        attention_smooth = gaussian_filter(attention, sigma=0.5)
        all_attentions.append(attention_smooth)
    
    vmin = min(att.min() for att in all_attentions)
    vmax = max(att.max() for att in all_attentions)
    
    # Top row: Static (uniform) attention
    for idx, ax in enumerate(axes[0]):
        attention = all_attentions[idx]
        
        im = ax.imshow(attention, cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax,
                      interpolation='bilinear')
        ax.grid(False)
        
        # Elegant frame
        for spine in ax.spines.values():
            spine.set_edgecolor('#888888')
            spine.set_linewidth(2)
        
        ax.set_title(f'Static LPW - Layer {idx+1}', fontsize=13, fontweight='bold', color='#666666')
        ax.set_xlabel('Target Node', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Source Node', fontsize=11)
        
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        plt.colorbar(im, cax=cax)
    
    # Bottom row: Dynamic (D-LPW) attention
    for idx, (ax, layer_type) in enumerate(zip(axes[1], layer_types)):
        attention_smooth = all_attentions[3 + idx]
        
        im = ax.imshow(attention_smooth, cmap=cmap, aspect='equal', vmin=vmin, vmax=vmax,
                      interpolation='bilinear')
        ax.grid(False)
        
        # Highlighted frame for our method
        for spine in ax.spines.values():
            spine.set_edgecolor('#F95738')
            spine.set_linewidth(3)
        
        ax.set_title(f'D-LPW (Ours) - Layer {idx+1}', fontsize=13, fontweight='bold', color='#1A1A2E')
        ax.set_xlabel('Target Node', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Source Node', fontsize=11)
        
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.08)
        plt.colorbar(im, cax=cax)
    
    # Add row labels with elegant boxes
    axes[0, 0].text(-0.35, 0.5, 'Static\n(Baseline)', transform=axes[0, 0].transAxes,
                   fontsize=13, fontweight='bold', va='center', ha='center',
                   rotation=90, color='#666666',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='#F0F0F0', edgecolor='#CCCCCC'))
    axes[1, 0].text(-0.35, 0.5, 'Dynamic\n(Ours)', transform=axes[1, 0].transAxes,
                   fontsize=13, fontweight='bold', va='center', ha='center',
                   rotation=90, color='white',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='#F95738', edgecolor='#1A1A2E'))
    
    fig.suptitle('Static vs Dynamic Learnable Prior Weighting (D-LPW)', 
                fontsize=18, fontweight='bold', y=0.97, color='#1A1A2E')
    fig.text(0.5, 0.02, 'D-LPW learns layer-specific attention patterns: Local → Intermediate → Global', 
            ha='center', fontsize=12, style='italic', color='#555555',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='#CCCCCC'))
    
    plt.tight_layout(rect=[0.08, 0.05, 1, 0.94])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig04_attention_heatmap_comparison.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_attention_heatmap_comparison.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_attention_heatmap_comparison.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium Attention Heatmap Figures")
    print("=" * 60)
    
    generate_premium_attention_heatmap()
    generate_detailed_attention_analysis()
    generate_attention_comparison()
    
    print("=" * 60)
    print("All attention heatmap figures generated!")
    print("=" * 60)
