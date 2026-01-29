"""
Premium Hyperparameter Sensitivity Analysis Figure
===================================================

Generates a beautiful, publication-quality hyperparameter sensitivity figure
with modern, elegant design suitable for top-tier venues like ICML.

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle, ConnectionPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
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
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 18,
    'axes.linewidth': 1.5,
    'lines.linewidth': 2.5,
    'figure.facecolor': 'white',
})

# Elegant color palette
PALETTE = {
    'primary': '#1A1A2E',      # Dark navy
    'secondary': '#16213E',    # Deep blue
    'accent1': '#0F3460',      # Royal blue
    'accent2': '#E94560',      # Coral red
    'gold': '#F4D35E',         # Gold
    'silver': '#A0A0A0',       # Silver
    'cora': '#3498DB',         # Blue for Cora
    'citeseer': '#E74C3C',     # Red for Citeseer
    'auc': '#2E86AB',          # Teal blue
    'ap': '#A23B72',           # Magenta
    'bg_light': '#F8F9FA',     # Light background
    'grid': '#E5E5E5',         # Grid color
}


def load_sensitivity_data():
    """Load hyperparameter sensitivity results."""
    results_dir = Path(__file__).parent.parent.parent / 'results'
    sensitivity_path = results_dir / 'hyperparameter_sensitivity' / 'sensitivity_results_latest.json'
    
    if not sensitivity_path.exists():
        print(f"Sensitivity results not found at {sensitivity_path}")
        return None
    
    with open(sensitivity_path, 'r') as f:
        return json.load(f)


def smooth_curve(x, y, num_points=100):
    """Create smooth interpolated curve."""
    if len(x) < 3:
        return x, y
    
    x_new = np.linspace(min(x), max(x), num_points)
    try:
        spl = make_interp_spline(x, y, k=min(3, len(x)-1))
        y_new = spl(x_new)
    except:
        y_new = np.interp(x_new, x, y)
    
    return x_new, y_new


def generate_premium_hyperparameter_figure():
    """Generate premium hyperparameter sensitivity figure with elegant design."""
    
    sensitivity_results = load_sensitivity_data()
    if sensitivity_results is None:
        return
    
    # Create figure with elegant layout
    fig = plt.figure(figsize=(20, 12))
    
    # Create main grid
    gs_main = GridSpec(3, 4, figure=fig, height_ratios=[0.08, 1, 1], 
                       hspace=0.35, wspace=0.25,
                       left=0.06, right=0.96, top=0.92, bottom=0.08)
    
    # Header row for parameter names
    params = ['hidden_dim', 'n_layers', 'distill_weight', 'learning_rate']
    param_labels = ['Hidden Dimension', 'Number of Layers', 'Distillation Weight', 'Learning Rate']
    param_symbols = [r'$D$', r'$L$', r'$\lambda$', r'$\eta$']
    
    datasets = ['Cora', 'Citeseer']
    dataset_colors = [PALETTE['cora'], PALETTE['citeseer']]
    
    # Add header labels
    for col, (label, symbol) in enumerate(zip(param_labels, param_symbols)):
        ax_header = fig.add_subplot(gs_main[0, col])
        ax_header.axis('off')
        ax_header.text(0.5, 0.5, f'{label}\n{symbol}', 
                      ha='center', va='center', fontsize=13, fontweight='bold',
                      color=PALETTE['primary'],
                      bbox=dict(boxstyle='round,pad=0.5', facecolor='#E8F4FD', 
                               edgecolor=PALETTE['accent1'], linewidth=2))
    
    # Plot data for each dataset and parameter
    for row, (dataset, ds_color) in enumerate(zip(datasets, dataset_colors)):
        if dataset not in sensitivity_results:
            continue
        
        for col, param in enumerate(params):
            ax = fig.add_subplot(gs_main[row + 1, col])
            
            if param not in sensitivity_results[dataset]:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center', 
                       transform=ax.transAxes, fontsize=12, color='gray')
                continue
            
            data = sensitivity_results[dataset][param]
            x_vals = np.array([d[param] for d in data])
            auc_vals = np.array([d['AUC'] for d in data])
            ap_vals = np.array([d['AP'] for d in data])
            
            # Normalize x for plotting
            x_norm = np.arange(len(x_vals))
            
            # Create smooth curves
            if len(x_vals) > 2:
                x_smooth, auc_smooth = smooth_curve(x_norm, auc_vals, 50)
                _, ap_smooth = smooth_curve(x_norm, ap_vals, 50)
            else:
                x_smooth, auc_smooth, ap_smooth = x_norm, auc_vals, ap_vals
            
            # Plot gradient fill under curves
            ax.fill_between(x_smooth, auc_smooth.min() - 0.001, auc_smooth, 
                           alpha=0.15, color=PALETTE['auc'])
            ax.fill_between(x_smooth, ap_smooth.min() - 0.001, ap_smooth, 
                           alpha=0.15, color=PALETTE['ap'])
            
            # Plot smooth curves
            ax.plot(x_smooth, auc_smooth, '-', color=PALETTE['auc'], 
                   linewidth=2, alpha=0.5)
            ax.plot(x_smooth, ap_smooth, '-', color=PALETTE['ap'], 
                   linewidth=2, alpha=0.5)
            
            # Plot actual data points with elegant markers
            ax.plot(x_norm, auc_vals, 'o', color=PALETTE['auc'], 
                   markersize=12, markerfacecolor='white', markeredgewidth=3,
                   label='AUC', zorder=5)
            ax.plot(x_norm, ap_vals, 's', color=PALETTE['ap'], 
                   markersize=10, markerfacecolor='white', markeredgewidth=3,
                   label='AP', zorder=5)
            
            # Connect points with lines
            ax.plot(x_norm, auc_vals, '-', color=PALETTE['auc'], 
                   linewidth=2.5, alpha=0.8, zorder=4)
            ax.plot(x_norm, ap_vals, '-', color=PALETTE['ap'], 
                   linewidth=2.5, alpha=0.8, zorder=4)
            
            # Mark best points with stars
            best_auc_idx = np.argmax(auc_vals)
            best_ap_idx = np.argmax(ap_vals)
            
            # Best AUC star
            ax.scatter([best_auc_idx], [auc_vals[best_auc_idx]], 
                      s=400, color=PALETTE['gold'], marker='*', 
                      edgecolors=PALETTE['primary'], linewidths=2, zorder=10)
            
            # Add value annotation for best AUC
            ax.annotate(f'{auc_vals[best_auc_idx]:.4f}', 
                       xy=(best_auc_idx, auc_vals[best_auc_idx]),
                       xytext=(8, 15), textcoords='offset points',
                       fontsize=10, fontweight='bold', color=PALETTE['auc'],
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor=PALETTE['auc'], alpha=0.95, linewidth=1.5),
                       zorder=11)
            
            # If best AP is different, mark it too
            if best_ap_idx != best_auc_idx:
                ax.scatter([best_ap_idx], [ap_vals[best_ap_idx]], 
                          s=300, color=PALETTE['gold'], marker='*', 
                          edgecolors=PALETTE['primary'], linewidths=1.5, zorder=9)
            
            # X-axis labels
            if param == 'learning_rate':
                x_labels = [f'{v}' for v in x_vals]
            elif param == 'distill_weight':
                x_labels = [f'{v}' for v in x_vals]
            else:
                x_labels = [str(int(v)) for v in x_vals]
            
            ax.set_xticks(x_norm)
            ax.set_xticklabels(x_labels, fontsize=10, rotation=0)
            
            # Y-axis limits with padding
            y_min = min(auc_vals.min(), ap_vals.min())
            y_max = max(auc_vals.max(), ap_vals.max())
            y_range = y_max - y_min
            ax.set_ylim(y_min - y_range * 0.2, y_max + y_range * 0.25)
            
            # Styling
            ax.set_facecolor(PALETTE['bg_light'])
            ax.grid(True, alpha=0.5, linestyle='-', color=PALETTE['grid'], zorder=0)
            ax.set_axisbelow(True)
            
            # Elegant frame
            for spine in ax.spines.values():
                spine.set_edgecolor(PALETTE['primary'])
                spine.set_linewidth(1.5)
            
            # Dataset label on left
            if col == 0:
                ax.set_ylabel(f'{dataset}', fontsize=14, fontweight='bold', 
                             color=ds_color, labelpad=10)
            
            # Legend only on first subplot
            if row == 0 and col == 0:
                legend = ax.legend(loc='lower left', framealpha=0.95, 
                                  edgecolor=PALETTE['primary'], fancybox=True,
                                  fontsize=10)
                legend.get_frame().set_linewidth(1.5)
    
    # Main title
    fig.suptitle('Hyperparameter Sensitivity Analysis', 
                fontsize=20, fontweight='bold', y=0.97, color=PALETTE['primary'])
    
    # Subtitle
    fig.text(0.5, 0.93, 'PI-GNN performance across different hyperparameter configurations', 
            ha='center', fontsize=12, style='italic', color='#555555')
    
    # Bottom legend
    fig.text(0.5, 0.02, 
            '★ Best performance  |  ● AUC (Area Under ROC Curve)  |  ■ AP (Average Precision)', 
            ha='center', fontsize=11, color=PALETTE['primary'],
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0F0F0', 
                     edgecolor=PALETTE['grid'], linewidth=1))
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig04_hyperparameter_sensitivity.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_hyperparameter_sensitivity.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_hyperparameter_sensitivity.png'}")


def generate_parallel_coordinates():
    """Generate parallel coordinates plot for hyperparameter analysis."""
    
    sensitivity_results = load_sensitivity_data()
    if sensitivity_results is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    datasets = ['Cora', 'Citeseer']
    params = ['hidden_dim', 'n_layers', 'learning_rate']
    param_labels = ['Hidden Dim', 'Layers', 'Learning Rate']
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        if dataset not in sensitivity_results:
            continue
        
        # Collect all configurations
        configs = []
        for param in params:
            if param in sensitivity_results[dataset]:
                for d in sensitivity_results[dataset][param]:
                    config = {
                        'hidden_dim': d.get('hidden_dim', 128),
                        'n_layers': d.get('n_layers', 3),
                        'learning_rate': d.get('learning_rate', 0.005),
                        'AUC': d['AUC']
                    }
                    configs.append(config)
        
        # Normalize values for parallel coordinates
        param_ranges = {
            'hidden_dim': (32, 256),
            'n_layers': (1, 5),
            'learning_rate': (0.001, 0.1),
        }
        
        # Create colormap based on AUC
        auc_values = [c['AUC'] for c in configs]
        auc_min, auc_max = min(auc_values), max(auc_values)
        
        cmap = LinearSegmentedColormap.from_list('performance',
            ['#3498DB', '#2ECC71', '#F1C40F', '#E74C3C'])
        
        # Plot each configuration
        x_positions = np.arange(len(params) + 1)  # +1 for AUC
        
        for config in configs:
            y_vals = []
            for param in params:
                val = config[param]
                pmin, pmax = param_ranges[param]
                y_norm = (val - pmin) / (pmax - pmin)
                y_vals.append(y_norm)
            
            # Add AUC (normalized)
            auc_norm = (config['AUC'] - auc_min) / (auc_max - auc_min + 1e-8)
            y_vals.append(auc_norm)
            
            # Color based on AUC
            color = cmap(auc_norm)
            alpha = 0.3 + 0.7 * auc_norm  # Higher AUC = more visible
            linewidth = 1 + 2 * auc_norm
            
            ax.plot(x_positions, y_vals, '-', color=color, alpha=alpha, 
                   linewidth=linewidth, zorder=int(auc_norm * 10))
        
        # Add vertical lines for each parameter
        for i in x_positions:
            ax.axvline(x=i, color=PALETTE['primary'], linewidth=2, alpha=0.3)
        
        # Labels
        ax.set_xticks(x_positions)
        ax.set_xticklabels(param_labels + ['AUC'], fontsize=12, fontweight='medium')
        ax.set_ylabel('Normalized Value', fontsize=12)
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', 
                    color=PALETTE['cora'] if dataset == 'Cora' else PALETTE['citeseer'])
        
        ax.set_ylim(-0.1, 1.1)
        ax.set_xlim(-0.3, len(params) + 0.3)
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(auc_min, auc_max))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.6, aspect=20, pad=0.02)
        cbar.set_label('AUC Score', fontsize=11)
        
        ax.set_facecolor(PALETTE['bg_light'])
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Hyperparameter Configuration Space (Parallel Coordinates)', 
                fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig04_hyperparameter_parallel.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_hyperparameter_parallel.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_hyperparameter_parallel.png'}")


def generate_radar_sensitivity():
    """Generate radar chart for hyperparameter sensitivity."""
    
    sensitivity_results = load_sensitivity_data()
    if sensitivity_results is None:
        return
    
    fig = plt.figure(figsize=(16, 7))
    
    datasets = ['Cora', 'Citeseer']
    params = ['hidden_dim', 'n_layers', 'distill_weight', 'learning_rate']
    param_labels = ['Hidden Dim', 'Layers', 'Distill λ', 'Learn Rate']
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(1, 2, idx + 1, projection='polar')
        
        if dataset not in sensitivity_results:
            continue
        
        # Calculate sensitivity (variance) for each parameter
        sensitivities_auc = []
        sensitivities_ap = []
        
        for param in params:
            if param in sensitivity_results[dataset]:
                data = sensitivity_results[dataset][param]
                auc_vals = [d['AUC'] for d in data]
                ap_vals = [d['AP'] for d in data]
                
                # Sensitivity = range of values
                sens_auc = (max(auc_vals) - min(auc_vals)) * 1000  # Scale for visibility
                sens_ap = (max(ap_vals) - min(ap_vals)) * 1000
                
                sensitivities_auc.append(sens_auc)
                sensitivities_ap.append(sens_ap)
            else:
                sensitivities_auc.append(0)
                sensitivities_ap.append(0)
        
        # Close the radar chart
        angles = np.linspace(0, 2 * np.pi, len(params), endpoint=False).tolist()
        angles += angles[:1]
        
        sensitivities_auc += sensitivities_auc[:1]
        sensitivities_ap += sensitivities_ap[:1]
        
        # Plot
        ax.plot(angles, sensitivities_auc, 'o-', linewidth=2.5, 
               color=PALETTE['auc'], label='AUC Sensitivity', markersize=8)
        ax.fill(angles, sensitivities_auc, alpha=0.2, color=PALETTE['auc'])
        
        ax.plot(angles, sensitivities_ap, 's-', linewidth=2.5, 
               color=PALETTE['ap'], label='AP Sensitivity', markersize=7)
        ax.fill(angles, sensitivities_ap, alpha=0.2, color=PALETTE['ap'])
        
        # Labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(param_labels, fontsize=11, fontweight='medium')
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=20,
                    color=PALETTE['cora'] if dataset == 'Cora' else PALETTE['citeseer'])
        
        if idx == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=10)
    
    plt.suptitle('Hyperparameter Sensitivity Analysis (Radar View)', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.02, 'Higher values indicate greater sensitivity to the hyperparameter', 
            ha='center', fontsize=11, style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig04_hyperparameter_radar.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_hyperparameter_radar.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_hyperparameter_radar.png'}")


def generate_bubble_sensitivity():
    """Generate bubble chart for hyperparameter sensitivity."""
    
    sensitivity_results = load_sensitivity_data()
    if sensitivity_results is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    datasets = ['Cora', 'Citeseer']
    params = ['hidden_dim', 'n_layers', 'learning_rate']
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        if dataset not in sensitivity_results:
            continue
        
        # Collect data points
        x_data = []  # hidden_dim (normalized)
        y_data = []  # n_layers (normalized)
        size_data = []  # AUC (for bubble size)
        color_data = []  # learning_rate (for color)
        
        # Get ranges for normalization
        hd_range = (32, 256)
        nl_range = (1, 5)
        lr_range = (0.001, 0.1)
        
        for param in params:
            if param in sensitivity_results[dataset]:
                for d in sensitivity_results[dataset][param]:
                    hd = d.get('hidden_dim', 128)
                    nl = d.get('n_layers', 3)
                    lr = d.get('learning_rate', 0.005)
                    auc = d['AUC']
                    
                    x_data.append((hd - hd_range[0]) / (hd_range[1] - hd_range[0]))
                    y_data.append((nl - nl_range[0]) / (nl_range[1] - nl_range[0]))
                    size_data.append((auc - 0.99) * 50000)  # Scale for visibility
                    color_data.append((lr - lr_range[0]) / (lr_range[1] - lr_range[0]))
        
        # Create colormap
        cmap = LinearSegmentedColormap.from_list('lr_cmap',
            ['#3498DB', '#9B59B6', '#E74C3C'])
        
        # Plot bubbles
        scatter = ax.scatter(x_data, y_data, s=size_data, c=color_data, 
                           cmap=cmap, alpha=0.7, edgecolors='white', linewidths=2)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, aspect=20)
        cbar.set_label('Learning Rate (normalized)', fontsize=11)
        
        # Labels
        ax.set_xlabel('Hidden Dimension (normalized)', fontsize=12)
        ax.set_ylabel('Number of Layers (normalized)', fontsize=12)
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold',
                    color=PALETTE['cora'] if dataset == 'Cora' else PALETTE['citeseer'])
        
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        ax.set_facecolor(PALETTE['bg_light'])
        ax.grid(True, alpha=0.3)
        
        # Add size legend
        sizes = [100, 300, 500]
        labels = ['0.992', '0.996', '1.000']
        for s, l in zip(sizes, labels):
            ax.scatter([], [], s=s, c='gray', alpha=0.5, label=f'AUC ≈ {l}')
        ax.legend(loc='upper left', fontsize=9, title='Bubble Size', title_fontsize=10)
    
    plt.suptitle('Hyperparameter Space Exploration (Bubble Chart)', 
                fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig04_hyperparameter_bubble.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig04_hyperparameter_bubble.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig04_hyperparameter_bubble.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium Hyperparameter Sensitivity Figures")
    print("=" * 60)
    
    generate_premium_hyperparameter_figure()
    generate_parallel_coordinates()
    generate_radar_sensitivity()
    generate_bubble_sensitivity()
    
    print("=" * 60)
    print("All hyperparameter figures generated!")
    print("=" * 60)
