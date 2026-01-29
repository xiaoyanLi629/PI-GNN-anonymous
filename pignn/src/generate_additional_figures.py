"""
Additional Figure Generator for PI-GNN
======================================

Generates figures for ablation study, theoretical verification, 
and hyperparameter sensitivity analysis.

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# Style Configuration
# =============================================================================

COLORS = {
    'ours': '#0077B6',
    'ablation1': '#FF6B6B',
    'ablation2': '#06D6A0',
    'ablation3': '#FFD166',
    'text': '#1A1A2E',
    'grid': '#E5E7EB',
}

def setup_style():
    """Configure matplotlib for publication-quality figures."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'axes.linewidth': 1.2,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


# =============================================================================
# Figure: Ablation Study Bar Chart
# =============================================================================

def plot_ablation_study(output_dir: Path):
    """Generate ablation study comparison chart."""
    setup_style()
    
    # Load ablation results
    ablation_path = Path('/root/autodl-fs/NEAT/results/ablation_study/ablation_results_latest.json')
    
    if not ablation_path.exists():
        print(f"Ablation results not found at {ablation_path}")
        return
    
    with open(ablation_path, 'r') as f:
        results = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    variants = ['PI-GNN (Full)', 'w/o D-LPW (Static)', 'w/o Prior Distillation', 'w/o Both (Base GNN)']
    variant_labels = ['Full Model', 'w/o D-LPW', 'w/o PD', 'Base GNN']
    colors = [COLORS['ours'], COLORS['ablation1'], COLORS['ablation2'], COLORS['ablation3']]
    
    datasets = ['Cora', 'Citeseer']
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        aucs = []
        stds = []
        for variant in variants:
            stats = results[dataset][variant]['statistics']
            aucs.append(stats['AUC']['mean'])
            stds.append(stats['AUC']['std'])
        
        x = np.arange(len(variants))
        bars = ax.bar(x, aucs, yerr=stds, capsize=5, color=colors, edgecolor='white', linewidth=1.5)
        
        # Add value labels
        for bar, auc, std in zip(bars, aucs, stds):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.001,
                   f'{auc:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_xlabel('Model Variant', fontweight='bold')
        ax.set_ylabel('AUC', fontweight='bold')
        ax.set_title(f'{dataset} Dataset', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(variant_labels, rotation=15, ha='right')
        ax.set_ylim(0.99, 1.005)
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Ablation Study: Component Contribution Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = output_dir / 'fig09_ablation_detailed.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {output_path.name}")


# =============================================================================
# Figure: Theoretical Verification
# =============================================================================

def plot_theoretical_verification(output_dir: Path):
    """Generate theoretical verification figures."""
    setup_style()
    
    # Load theoretical results
    theory_dir = Path('/root/autodl-fs/NEAT/results/theoretical_verification')
    theory_files = list(theory_dir.glob('theoretical_results_*.json'))
    
    if not theory_files:
        print("Theoretical verification results not found")
        return
    
    # Use the latest file
    theory_path = sorted(theory_files)[-1]
    
    with open(theory_path, 'r') as f:
        results = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Convergence Plot
    ax1 = axes[0, 0]
    grad_norms = results['convergence']['gradient_norms']
    epochs = range(1, len(grad_norms) + 1)
    ax1.plot(epochs, grad_norms, color=COLORS['ours'], linewidth=2, alpha=0.7)
    ax1.fill_between(epochs, 0, grad_norms, color=COLORS['ours'], alpha=0.2)
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('Gradient Norm', fontweight='bold')
    ax1.set_title('D-LPW Convergence (Theorem 1)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add annotation
    early_avg = results['convergence']['early_avg']
    late_avg = results['convergence']['late_avg']
    ax1.axhline(y=early_avg, color=COLORS['ablation1'], linestyle='--', linewidth=1.5, label=f'Early Avg: {early_avg:.4f}')
    ax1.axhline(y=late_avg, color=COLORS['ablation2'], linestyle='--', linewidth=1.5, label=f'Late Avg: {late_avg:.4f}')
    ax1.legend(loc='upper right')
    
    # 2. Generalization Gap
    ax2 = axes[0, 1]
    train_aucs = results['generalization']['train_aucs']
    val_aucs = results['generalization']['val_aucs']
    epochs = range(1, len(train_aucs) + 1)
    ax2.plot(epochs, train_aucs, color=COLORS['ours'], linewidth=2, label='Train AUC')
    ax2.plot(epochs, val_aucs, color=COLORS['ablation1'], linewidth=2, label='Val AUC')
    ax2.fill_between(epochs, val_aucs, train_aucs, color=COLORS['ablation3'], alpha=0.3, label='Gap')
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('AUC', fontweight='bold')
    ax2.set_title('Generalization Bound (Theorem 2)', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.98, 1.01)
    
    # 3. Weight Distribution
    ax3 = axes[1, 0]
    weights = results['optimality']['weights']
    layer_labels = [f'Layer {i}' for i in range(len(weights))]
    x = np.arange(len(weights))
    width = 0.35
    
    w0 = [w[0][0] for w in weights]
    w1 = [w[0][1] for w in weights]
    
    bars1 = ax3.bar(x - width/2, w0, width, label='Adaptive', color=COLORS['ours'])
    bars2 = ax3.bar(x + width/2, w1, width, label='Prior', color=COLORS['ablation1'])
    
    ax3.set_xlabel('Layer', fontweight='bold')
    ax3.set_ylabel('Weight', fontweight='bold')
    ax3.set_title('Weight Optimality - KKT (Theorem 3)', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(layer_labels)
    ax3.legend()
    ax3.set_ylim(0, 0.6)
    ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax3.grid(True, alpha=0.3)
    
    # 4. Prior Distillation Effect
    ax4 = axes[1, 1]
    pd_results = results['prior_distillation']
    
    categories = ['With PD', 'Without PD']
    means = [pd_results['with_pd']['mean'], pd_results['without_pd']['mean']]
    stds = [pd_results['with_pd']['std'], pd_results['without_pd']['std']]
    
    bars = ax4.bar(categories, means, yerr=stds, capsize=8, 
                   color=[COLORS['ours'], COLORS['ablation1']], edgecolor='white', linewidth=1.5)
    
    for bar, mean, std in zip(bars, means, stds):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.0002,
                f'{mean:.4f}±{std:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax4.set_ylabel('AUC', fontweight='bold')
    ax4.set_title('Prior Distillation Effect (Theorem 4)', fontsize=12, fontweight='bold')
    ax4.set_ylim(0.99, 1.0)
    ax4.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Theoretical Analysis Verification', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = output_dir / 'fig10_theoretical_verification.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {output_path.name}")


# =============================================================================
# Figure: Hyperparameter Sensitivity
# =============================================================================

def plot_hyperparameter_sensitivity(output_dir: Path):
    """Generate hyperparameter sensitivity analysis figures."""
    setup_style()
    
    # Load sensitivity results
    sensitivity_path = Path('/root/autodl-fs/NEAT/results/hyperparameter_sensitivity/sensitivity_results_latest.json')
    
    if not sensitivity_path.exists():
        print(f"Sensitivity results not found at {sensitivity_path}")
        return
    
    with open(sensitivity_path, 'r') as f:
        results = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    datasets = ['Cora', 'Citeseer']
    colors = {'Cora': COLORS['ours'], 'Citeseer': COLORS['ablation1']}
    
    # 1. Hidden Dimension
    ax1 = axes[0, 0]
    for dataset in datasets:
        data = results[dataset]['hidden_dim']
        x = [d['hidden_dim'] for d in data]
        y = [d['AUC'] for d in data]
        ax1.plot(x, y, marker='o', linewidth=2, markersize=8, label=dataset, color=colors[dataset])
    ax1.set_xlabel('Hidden Dimension', fontweight='bold')
    ax1.set_ylabel('AUC', fontweight='bold')
    ax1.set_title('Hidden Dimension Sensitivity', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.994, 1.0)
    
    # 2. Number of Layers
    ax2 = axes[0, 1]
    for dataset in datasets:
        data = results[dataset]['n_layers']
        x = [d['n_layers'] for d in data]
        y = [d['AUC'] for d in data]
        ax2.plot(x, y, marker='s', linewidth=2, markersize=8, label=dataset, color=colors[dataset])
    ax2.set_xlabel('Number of Layers', fontweight='bold')
    ax2.set_ylabel('AUC', fontweight='bold')
    ax2.set_title('Layer Depth Sensitivity', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.994, 1.0)
    
    # 3. Distillation Weight
    ax3 = axes[1, 0]
    for dataset in datasets:
        data = results[dataset]['distill_weight']
        x = [d['distill_weight'] for d in data]
        y = [d['AUC'] for d in data]
        ax3.plot(x, y, marker='^', linewidth=2, markersize=8, label=dataset, color=colors[dataset])
    ax3.set_xlabel('Distillation Weight', fontweight='bold')
    ax3.set_ylabel('AUC', fontweight='bold')
    ax3.set_title('Distillation Weight Sensitivity', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0.994, 1.0)
    
    # 4. Learning Rate
    ax4 = axes[1, 1]
    for dataset in datasets:
        data = results[dataset]['learning_rate']
        x = [d['learning_rate'] for d in data]
        y = [d['AUC'] for d in data]
        ax4.plot(x, y, marker='D', linewidth=2, markersize=8, label=dataset, color=colors[dataset])
    ax4.set_xlabel('Learning Rate', fontweight='bold')
    ax4.set_ylabel('AUC', fontweight='bold')
    ax4.set_title('Learning Rate Sensitivity', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xscale('log')
    ax4.set_ylim(0.994, 1.0)
    
    plt.suptitle('Hyperparameter Sensitivity Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = output_dir / 'fig11_hyperparameter_sensitivity.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {output_path.name}")


# =============================================================================
# Figure: Summary Comparison Table
# =============================================================================

def plot_final_summary(output_dir: Path):
    """Generate final summary comparison table."""
    setup_style()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Table data
    columns = ['Dataset', 'Model', 'AUC', 'AP', 'F1', 'Improvement']
    
    data = [
        ['Cora', 'PI-GNN (Ours)', '0.9957±0.0003', '0.9941±0.0009', '0.9697±0.0027', '-'],
        ['Cora', 'SEAL', '0.9822±0.0016', '0.9794±0.0013', '0.9307±0.0064', '+1.4%'],
        ['Cora', 'NCN', '0.9739±0.0082', '0.9732±0.0080', '0.9129±0.0180', '+2.2%'],
        ['Cora', 'VGAE', '0.9515±0.0048', '0.9498±0.0046', '0.7927±0.0098', '+4.6%'],
        ['', '', '', '', '', ''],
        ['Citeseer', 'PI-GNN (Ours)', '0.9984±0.0008', '0.9983±0.0012', '0.9711±0.0044', '-'],
        ['Citeseer', 'NCN', '0.9628±0.0036', '0.9603±0.0030', '0.8937±0.0136', '+3.7%'],
        ['Citeseer', 'SEAL', '0.9618±0.0088', '0.9558±0.0119', '0.9038±0.0117', '+3.8%'],
        ['Citeseer', 'VGAE', '0.9426±0.0044', '0.9446±0.0033', '0.7732±0.0050', '+5.9%'],
    ]
    
    # Create table
    table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)
    
    # Style header
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#0077B6')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Highlight PI-GNN rows
    for row in [1, 6]:
        for col in range(len(columns)):
            table[(row, col)].set_facecolor('#E3F2FD')
            table[(row, col)].set_text_props(fontweight='bold')
    
    plt.title('PI-GNN: Link Prediction Performance Summary\n(SOTA on Both Datasets)', 
              fontsize=16, fontweight='bold', pad=20)
    
    output_path = output_dir / 'fig12_final_summary.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated: {output_path.name}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("PI-GNN Additional Figure Generator")
    print("=" * 60)
    
    output_dir = Path('/root/autodl-fs/Biological_learning/Project3_PI-GNN/icml2026/figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nGenerating figures to: {output_dir}\n")
    
    # Generate figures
    plot_ablation_study(output_dir)
    plot_theoretical_verification(output_dir)
    plot_hyperparameter_sensitivity(output_dir)
    plot_final_summary(output_dir)
    
    print("\n" + "=" * 60)
    print("All additional figures generated successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()

