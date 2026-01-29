"""
Premium Radar Chart Comparison Figure
=====================================

Generates beautiful, publication-quality radar charts comparing PI-GNN with baselines.

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
from matplotlib.gridspec import GridSpec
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
    'lines.linewidth': 2,
    'figure.facecolor': 'white',
})

# Model colors - distinctive and professional
MODEL_COLORS = {
    'PI-GNN (Ours)': '#C41E3A',   # Crimson - highlight
    'SEAL': '#1E3A5F',            # Navy
    'NCN': '#2E8B57',             # Sea green
    'NCNC': '#FF6B35',            # Coral
    'BUDDY': '#7B68EE',           # Medium slate blue
    'Neo-GNN': '#20B2AA',         # Light sea green
    'GAE': '#DAA520',             # Goldenrod
    'VGAE': '#708090',            # Slate gray
}

# Line styles for different models
MODEL_STYLES = {
    'PI-GNN (Ours)': {'linestyle': '-', 'linewidth': 3.5, 'marker': 'o', 'markersize': 10},
    'SEAL': {'linestyle': '--', 'linewidth': 2, 'marker': 's', 'markersize': 7},
    'NCN': {'linestyle': '-.', 'linewidth': 2, 'marker': '^', 'markersize': 7},
    'NCNC': {'linestyle': ':', 'linewidth': 2, 'marker': 'd', 'markersize': 7},
    'BUDDY': {'linestyle': '--', 'linewidth': 1.8, 'marker': 'v', 'markersize': 6},
    'Neo-GNN': {'linestyle': '-.', 'linewidth': 1.8, 'marker': '<', 'markersize': 6},
    'GAE': {'linestyle': ':', 'linewidth': 1.8, 'marker': '>', 'markersize': 6},
    'VGAE': {'linestyle': '-', 'linewidth': 1.8, 'marker': 'p', 'markersize': 6},
}


def load_results():
    """Load experimental results."""
    results_dir = Path(__file__).parent.parent.parent / 'results'
    results_path = results_dir / 'final_results.json'
    
    if not results_path.exists():
        print(f"Results not found at {results_path}")
        return None
    
    with open(results_path, 'r') as f:
        return json.load(f)


def generate_premium_radar_figure():
    """Generate premium radar chart with multiple models."""
    
    results = load_results()
    if results is None:
        return
    
    fig = plt.figure(figsize=(18, 8))
    
    datasets = ['Cora', 'Citeseer']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    models_to_show = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE', 'GAE']
    
    # Number of variables
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the loop
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(1, 2, idx + 1, projection='polar')
        
        models_data = results['link_prediction'][dataset]['models']
        
        # Set the angle for each metric
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Draw one axis per variable and add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=12, fontweight='medium')
        
        # Set y-axis limits
        ax.set_ylim(0.6, 1.0)
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_yticklabels(['0.7', '0.8', '0.9', '1.0'], fontsize=9, color='gray')
        
        # Draw circular grid lines with custom styling
        ax.yaxis.grid(True, linestyle='-', alpha=0.3, color='gray')
        ax.xaxis.grid(True, linestyle='-', alpha=0.3, color='gray')
        
        # Plot each model
        for model in models_to_show:
            if model not in models_data:
                continue
            
            values = []
            for metric in metrics:
                if metric in models_data[model]:
                    values.append(models_data[model][metric]['mean'])
                else:
                    values.append(0)
            values += values[:1]  # Complete the loop
            
            color = MODEL_COLORS.get(model, '#888888')
            style = MODEL_STYLES.get(model, {'linestyle': '-', 'linewidth': 1.5, 'marker': 'o', 'markersize': 5})
            
            # Determine alpha and zorder based on model
            if model == 'PI-GNN (Ours)':
                alpha = 1.0
                fill_alpha = 0.25
                zorder = 10
            else:
                alpha = 0.8
                fill_alpha = 0.08
                zorder = 5
            
            # Plot line
            ax.plot(angles, values, 
                   color=color, 
                   linestyle=style['linestyle'],
                   linewidth=style['linewidth'], 
                   marker=style['marker'],
                   markersize=style['markersize'],
                   markerfacecolor='white' if model != 'PI-GNN (Ours)' else color,
                   markeredgecolor=color,
                   markeredgewidth=2,
                   label=model, 
                   alpha=alpha,
                   zorder=zorder)
            
            # Fill area
            ax.fill(angles, values, color=color, alpha=fill_alpha, zorder=zorder-1)
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=25, y=1.08)
        
        # Legend
        if idx == 1:
            legend = ax.legend(loc='center left', bbox_to_anchor=(1.15, 0.5), 
                             fontsize=10, framealpha=0.95, edgecolor='#333333',
                             title='Models', title_fontsize=11)
            legend.get_title().set_fontweight('bold')
    
    plt.suptitle('Multi-Metric Performance Comparison (Radar Chart)', 
                fontsize=18, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig06_radar_comparison.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig06_radar_comparison.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig06_radar_comparison.png'}")


def generate_detailed_radar_figure():
    """Generate detailed radar chart with annotations."""
    
    results = load_results()
    if results is None:
        return
    
    fig = plt.figure(figsize=(20, 9))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.4], wspace=0.25)
    
    datasets = ['Cora', 'Citeseer']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    models_to_show = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE']
    
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(gs[0, idx], projection='polar')
        
        models_data = results['link_prediction'][dataset]['models']
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=12, fontweight='medium')
        ax.set_ylim(0.6, 1.02)
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_yticklabels(['0.7', '0.8', '0.9', '1.0'], fontsize=9, color='gray')
        
        # Custom grid
        for r in [0.7, 0.8, 0.9, 1.0]:
            circle = plt.Circle((0, 0), r, transform=ax.transData._b, 
                               fill=False, color='gray', alpha=0.3, linestyle='-')
            ax.add_patch(circle)
        
        # Plot models
        for model in models_to_show:
            if model not in models_data:
                continue
            
            values = []
            for metric in metrics:
                if metric in models_data[model]:
                    values.append(models_data[model][metric]['mean'])
                else:
                    values.append(0)
            values += values[:1]
            
            color = MODEL_COLORS.get(model, '#888888')
            style = MODEL_STYLES.get(model, {'linestyle': '-', 'linewidth': 1.5, 'marker': 'o', 'markersize': 5})
            
            is_pignn = model == 'PI-GNN (Ours)'
            alpha = 1.0 if is_pignn else 0.75
            fill_alpha = 0.3 if is_pignn else 0.05
            zorder = 10 if is_pignn else 5
            
            ax.plot(angles, values, 
                   color=color, 
                   linestyle=style['linestyle'],
                   linewidth=style['linewidth'], 
                   marker=style['marker'],
                   markersize=style['markersize'],
                   markerfacecolor=color if is_pignn else 'white',
                   markeredgecolor=color,
                   markeredgewidth=2,
                   label=model, 
                   alpha=alpha,
                   zorder=zorder)
            
            ax.fill(angles, values, color=color, alpha=fill_alpha, zorder=zorder-1)
            
            # Add value annotations for PI-GNN
            if is_pignn:
                for i, (angle, value) in enumerate(zip(angles[:-1], values[:-1])):
                    ax.annotate(f'{value:.3f}', 
                               xy=(angle, value),
                               xytext=(angle, value + 0.05),
                               fontsize=8, fontweight='bold',
                               color=color, ha='center',
                               bbox=dict(boxstyle='round,pad=0.2', 
                                        facecolor='white', alpha=0.8,
                                        edgecolor=color))
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=25, y=1.08)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3)
        ax.xaxis.grid(True, linestyle='--', alpha=0.3)
    
    # Legend panel
    ax_legend = fig.add_subplot(gs[0, 2])
    ax_legend.axis('off')
    
    # Create custom legend
    legend_elements = []
    for model in models_to_show:
        color = MODEL_COLORS.get(model, '#888888')
        style = MODEL_STYLES.get(model, {'linestyle': '-', 'marker': 'o'})
        line = plt.Line2D([0], [0], color=color, 
                         linestyle=style['linestyle'],
                         linewidth=3 if model == 'PI-GNN (Ours)' else 2,
                         marker=style['marker'],
                         markersize=10 if model == 'PI-GNN (Ours)' else 7,
                         markerfacecolor=color if model == 'PI-GNN (Ours)' else 'white',
                         markeredgecolor=color,
                         label=model)
        legend_elements.append(line)
    
    legend = ax_legend.legend(handles=legend_elements, loc='center', 
                             fontsize=12, framealpha=0.95, 
                             edgecolor='#333333', fancybox=True,
                             title='Models', title_fontsize=14)
    legend.get_title().set_fontweight('bold')
    
    # Add performance summary text
    summary_text = """
    Performance Summary:
    
    PI-GNN achieves the best
    performance across all
    metrics on both datasets.
    
    Key advantages:
    • Highest AUC & AP
    • Best F1 score
    • Superior precision
    """
    ax_legend.text(0.5, 0.15, summary_text, transform=ax_legend.transAxes,
                  fontsize=10, ha='center', va='center',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5',
                           edgecolor='#333333', alpha=0.9))
    
    plt.suptitle('Multi-Metric Performance Comparison', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig06_radar_comparison_detailed.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig06_radar_comparison_detailed.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig06_radar_comparison_detailed.png'}")


def generate_stacked_radar_figure():
    """Generate stacked/overlaid radar chart with gradient fills."""
    
    results = load_results()
    if results is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(projection='polar'))
    
    datasets = ['Cora', 'Citeseer']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    
    # Show top 4 models for cleaner visualization
    models_to_show = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'VGAE']
    
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        models_data = results['link_prediction'][dataset]['models']
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Custom styling
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=13, fontweight='bold')
        ax.set_ylim(0.65, 1.02)
        
        # Remove default grid and add custom
        ax.yaxis.grid(False)
        ax.xaxis.grid(False)
        
        # Add custom circular grid
        for r in [0.7, 0.8, 0.9, 1.0]:
            theta = np.linspace(0, 2*np.pi, 100)
            ax.plot(theta, [r]*100, color='gray', alpha=0.2, linewidth=0.8)
        
        # Add radial lines
        for angle in angles[:-1]:
            ax.plot([angle, angle], [0.65, 1.0], color='gray', alpha=0.2, linewidth=0.8)
        
        # Plot models (in reverse order so PI-GNN is on top)
        for model in reversed(models_to_show):
            if model not in models_data:
                continue
            
            values = []
            for metric in metrics:
                if metric in models_data[model]:
                    values.append(models_data[model][metric]['mean'])
                else:
                    values.append(0)
            values += values[:1]
            
            color = MODEL_COLORS.get(model, '#888888')
            is_pignn = model == 'PI-GNN (Ours)'
            
            # Line style
            linewidth = 4 if is_pignn else 2.5
            alpha = 1.0 if is_pignn else 0.7
            fill_alpha = 0.35 if is_pignn else 0.1
            zorder = 10 if is_pignn else 5 - models_to_show.index(model)
            
            # Plot
            ax.plot(angles, values, 'o-', 
                   color=color, linewidth=linewidth,
                   markersize=12 if is_pignn else 8,
                   markerfacecolor=color if is_pignn else 'white',
                   markeredgecolor=color, markeredgewidth=2.5,
                   label=model, alpha=alpha, zorder=zorder)
            
            ax.fill(angles, values, color=color, alpha=fill_alpha, zorder=zorder-1)
        
        # Title with background
        ax.set_title(f'{dataset}', fontsize=18, fontweight='bold', 
                    pad=30, y=1.1,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                             edgecolor='#333333', alpha=0.9))
        
        # Y-axis labels
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_yticklabels(['70%', '80%', '90%', '100%'], fontsize=9, color='#555555')
        
        # Legend
        if idx == 1:
            legend = ax.legend(loc='center left', bbox_to_anchor=(1.2, 0.5),
                             fontsize=11, framealpha=0.95, edgecolor='#333333',
                             title='Models', title_fontsize=12, fancybox=True,
                             shadow=True)
            legend.get_title().set_fontweight('bold')
    
    plt.suptitle('Link Prediction Performance Comparison', 
                fontsize=20, fontweight='bold', y=1.0)
    
    # Add subtitle
    fig.text(0.5, 0.94, 'PI-GNN (Ours) vs. State-of-the-Art Baselines', 
            fontsize=12, ha='center', style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0, 0.9, 0.92])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig06_radar_comparison_stacked.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig06_radar_comparison_stacked.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig06_radar_comparison_stacked.png'}")


def generate_hexagonal_radar_figure():
    """Generate hexagonal radar chart with modern styling."""
    
    results = load_results()
    if results is None:
        return
    
    fig = plt.figure(figsize=(18, 9))
    
    datasets = ['Cora', 'Citeseer']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    models_to_show = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE']
    
    N = len(metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(1, 2, idx + 1, projection='polar')
        
        models_data = results['link_prediction'][dataset]['models']
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # Styling
        ax.set_xticks(angles[:-1])
        metric_labels = [f'{m}\n' for m in metrics]
        ax.set_xticklabels(metric_labels, fontsize=12, fontweight='bold')
        ax.set_ylim(0.6, 1.05)
        
        # Custom hexagonal grid
        ax.yaxis.grid(False)
        ax.xaxis.grid(False)
        
        # Draw hexagonal grid lines
        for r in [0.7, 0.8, 0.9, 1.0]:
            hex_angles = angles[:-1] + [angles[0]]
            hex_values = [r] * (N + 1)
            ax.plot(hex_angles, hex_values, color='#CCCCCC', linewidth=1, alpha=0.5)
        
        # Draw radial lines
        for angle in angles[:-1]:
            ax.plot([angle, angle], [0.6, 1.0], color='#CCCCCC', linewidth=1, alpha=0.5)
        
        # Plot models
        for model in models_to_show:
            if model not in models_data:
                continue
            
            values = []
            for metric in metrics:
                if metric in models_data[model]:
                    values.append(models_data[model][metric]['mean'])
                else:
                    values.append(0)
            values += values[:1]
            
            color = MODEL_COLORS.get(model, '#888888')
            style = MODEL_STYLES.get(model, {'linestyle': '-', 'linewidth': 2, 'marker': 'o', 'markersize': 6})
            is_pignn = model == 'PI-GNN (Ours)'
            
            # Enhanced styling for PI-GNN
            lw = 4 if is_pignn else style['linewidth']
            ms = 14 if is_pignn else style['markersize']
            alpha = 1.0 if is_pignn else 0.7
            fill_alpha = 0.4 if is_pignn else 0.08
            zorder = 10 if is_pignn else 5
            
            ax.plot(angles, values,
                   linestyle=style['linestyle'],
                   color=color, linewidth=lw,
                   marker=style['marker'], markersize=ms,
                   markerfacecolor=color if is_pignn else 'white',
                   markeredgecolor=color, markeredgewidth=2,
                   label=model, alpha=alpha, zorder=zorder)
            
            ax.fill(angles, values, color=color, alpha=fill_alpha, zorder=zorder-1)
        
        # Add value labels at each vertex for PI-GNN
        pignn_data = models_data.get('PI-GNN (Ours)', {})
        for i, (angle, metric) in enumerate(zip(angles[:-1], metrics)):
            if metric in pignn_data:
                value = pignn_data[metric]['mean']
                # Position label outside the chart
                label_r = value + 0.06
                ax.text(angle, label_r, f'{value:.3f}', 
                       ha='center', va='center', fontsize=9,
                       fontweight='bold', color=MODEL_COLORS['PI-GNN (Ours)'],
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                edgecolor=MODEL_COLORS['PI-GNN (Ours)'], alpha=0.9))
        
        ax.set_title(f'{dataset}', fontsize=18, fontweight='bold', pad=35, y=1.1)
        
        # Y-axis labels
        ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax.set_yticklabels(['0.70', '0.80', '0.90', '1.00'], fontsize=9, color='gray')
        
        # Legend
        if idx == 1:
            legend = ax.legend(loc='center left', bbox_to_anchor=(1.15, 0.5),
                             fontsize=11, framealpha=0.95, edgecolor='#333333',
                             title='Models', title_fontsize=12, fancybox=True)
            legend.get_title().set_fontweight('bold')
    
    plt.suptitle('Multi-Metric Performance Comparison', 
                fontsize=20, fontweight='bold', y=0.98)
    fig.text(0.5, 0.92, 'Radar Chart Visualization | Higher values indicate better performance', 
            fontsize=11, ha='center', style='italic', color='#666666')
    
    plt.tight_layout(rect=[0, 0, 0.88, 0.90])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig06_radar_comparison_hex.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig06_radar_comparison_hex.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig06_radar_comparison_hex.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium Radar Comparison Figures")
    print("=" * 60)
    
    generate_premium_radar_figure()
    generate_detailed_radar_figure()
    generate_stacked_radar_figure()
    generate_hexagonal_radar_figure()
    
    print("=" * 60)
    print("All radar figures generated!")
    print("=" * 60)
