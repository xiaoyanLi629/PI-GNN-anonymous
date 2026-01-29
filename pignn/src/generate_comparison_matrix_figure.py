"""
Premium Comparison Matrix Figure
================================

Generates beautiful, publication-quality comparison matrix plots
showing pairwise model comparisons with statistical significance.

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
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
    'axes.labelsize': 13,
    'axes.titlesize': 15,
    'legend.fontsize': 10,
    'figure.titlesize': 18,
    'axes.linewidth': 1.2,
    'figure.facecolor': 'white',
})

# Model colors
MODEL_COLORS = {
    'PI-GNN (Ours)': '#C41E3A',
    'SEAL': '#1E3A5F',
    'NCN': '#2E8B57',
    'NCNC': '#FF6B35',
    'BUDDY': '#7B68EE',
    'Neo-GNN': '#20B2AA',
    'GAE': '#DAA520',
    'VGAE': '#708090',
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


def generate_premium_comparison_matrix():
    """Generate premium comparison matrix with enhanced styling."""
    
    results = load_results()
    if results is None:
        return
    
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1, 1], 
                  hspace=0.25, wspace=0.25)
    
    datasets = ['Cora', 'Citeseer']
    metrics = ['AUC', 'AP']
    
    main_models = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE', 'GAE', 'BUDDY', 'Neo-GNN']
    
    # Custom colormap: red (loss) -> white (tie) -> green (win)
    colors_win = ['#FFFFFF', '#81C784', '#4CAF50', '#2E7D32']
    colors_loss = ['#E57373', '#F44336', '#C62828', '#FFFFFF']
    
    cmap_win = LinearSegmentedColormap.from_list('win', ['#FFFFFF', '#2E7D32'], N=100)
    cmap_loss = LinearSegmentedColormap.from_list('loss', ['#C62828', '#FFFFFF'], N=100)
    
    for idx, (dataset, metric) in enumerate([(d, m) for d in datasets for m in metrics]):
        row = idx // 2
        col = idx % 2
        ax = fig.add_subplot(gs[row, col])
        
        models_data = results['link_prediction'][dataset]['models']
        models = [m for m in main_models if m in models_data]
        n_models = len(models)
        
        # Create comparison matrix with actual differences
        comparison_matrix = np.zeros((n_models, n_models))
        significance_matrix = np.zeros((n_models, n_models))
        
        for i, model_i in enumerate(models):
            for j, model_j in enumerate(models):
                if i == j:
                    comparison_matrix[i, j] = np.nan
                    significance_matrix[i, j] = 0
                else:
                    val_i = models_data[model_i][metric]['mean']
                    val_j = models_data[model_j][metric]['mean']
                    std_i = models_data[model_i][metric]['std']
                    std_j = models_data[model_j][metric]['std']
                    
                    diff = (val_i - val_j) * 100  # Convert to percentage
                    comparison_matrix[i, j] = diff
                    
                    # Statistical significance (simplified t-test approximation)
                    pooled_std = np.sqrt(std_i**2 + std_j**2)
                    if pooled_std > 0:
                        t_stat = abs(val_i - val_j) / pooled_std
                        significance_matrix[i, j] = 1 if t_stat > 2.0 else 0
                    else:
                        significance_matrix[i, j] = 1 if abs(diff) > 0.1 else 0
        
        # Plot matrix
        max_diff = np.nanmax(np.abs(comparison_matrix))
        max_diff = max(max_diff, 5)  # At least 5% range
        
        # Create custom diverging colormap
        cmap = LinearSegmentedColormap.from_list(
            'custom_diverging',
            ['#B71C1C', '#E57373', '#FFCDD2', '#FFFFFF', '#C8E6C9', '#81C784', '#1B5E20'],
            N=256
        )
        
        im = ax.imshow(comparison_matrix, cmap=cmap, aspect='auto',
                      vmin=-max_diff, vmax=max_diff)
        
        # Remove grid for cleaner heatmap
        ax.grid(False)
        
        # Add text annotations
        for i in range(n_models):
            for j in range(n_models):
                if i == j:
                    # Diagonal - show model's own score
                    score = models_data[models[i]][metric]['mean']
                    text = f'{score:.3f}'
                    color = 'black'
                    fontweight = 'bold'
                    fontsize = 9
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                              fill=True, facecolor='#E0E0E0',
                                              edgecolor='white', linewidth=2))
                else:
                    diff = comparison_matrix[i, j]
                    sig = significance_matrix[i, j]
                    
                    if diff > 0:
                        text = f'+{diff:.1f}%'
                        if sig:
                            text += ' ★'
                    else:
                        text = f'{diff:.1f}%'
                        if sig:
                            text += ' ★'
                    
                    # Text color based on background
                    if abs(diff) > max_diff * 0.6:
                        color = 'white'
                    else:
                        color = 'black'
                    fontweight = 'bold' if sig else 'normal'
                    fontsize = 9
                
                ax.text(j, i, text, ha='center', va='center', 
                       fontsize=fontsize, fontweight=fontweight, color=color)
        
        # Labels
        model_labels = [m.replace(' (Ours)', '\n(Ours)').replace('-', '-\n') if len(m) > 8 else m 
                       for m in models]
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=10)
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(model_labels, fontsize=10)
        
        # Grid lines
        for i in range(n_models + 1):
            ax.axhline(i - 0.5, color='white', linewidth=2)
            ax.axvline(i - 0.5, color='white', linewidth=2)
        
        ax.set_title(f'{dataset} - {metric}', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Compared Model', fontsize=11)
        ax.set_ylabel('Reference Model', fontsize=11)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Performance Difference (%)', fontsize=10)
    
    # Main title
    plt.suptitle('Pairwise Model Comparison Matrix', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.94, 'Row model vs Column model | ★ indicates statistical significance (p < 0.05)', 
            fontsize=11, ha='center', style='italic', color='#555555')
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig12_comparison_matrix.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig12_comparison_matrix.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig12_comparison_matrix.png'}")


def generate_win_loss_matrix():
    """Generate win/loss/tie matrix with icons."""
    
    results = load_results()
    if results is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    datasets = ['Cora', 'Citeseer']
    main_models = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE', 'GAE', 'BUDDY']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy']
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        models_data = results['link_prediction'][dataset]['models']
        models = [m for m in main_models if m in models_data]
        n_models = len(models)
        
        # Create win count matrix
        win_matrix = np.zeros((n_models, n_models))
        
        for i, model_i in enumerate(models):
            for j, model_j in enumerate(models):
                if i == j:
                    win_matrix[i, j] = np.nan
                else:
                    wins = 0
                    for metric in metrics:
                        if metric in models_data[model_i] and metric in models_data[model_j]:
                            val_i = models_data[model_i][metric]['mean']
                            val_j = models_data[model_j][metric]['mean']
                            std_i = models_data[model_i][metric]['std']
                            std_j = models_data[model_j][metric]['std']
                            
                            pooled_std = np.sqrt(std_i**2 + std_j**2)
                            if pooled_std > 0:
                                if (val_i - val_j) > 2 * pooled_std:
                                    wins += 1
                            else:
                                if val_i > val_j:
                                    wins += 1
                    win_matrix[i, j] = wins
        
        # Custom colormap
        cmap = LinearSegmentedColormap.from_list(
            'wins', ['#FFEBEE', '#FFCDD2', '#EF9A9A', '#E57373', '#EF5350', 
                    '#F44336', '#E53935', '#D32F2F', '#C62828', '#B71C1C'],
            N=len(metrics) + 1
        )
        cmap_green = LinearSegmentedColormap.from_list(
            'wins_green', ['#E8F5E9', '#C8E6C9', '#A5D6A7', '#81C784', '#66BB6A',
                          '#4CAF50', '#43A047', '#388E3C', '#2E7D32', '#1B5E20'],
            N=len(metrics) + 1
        )
        
        im = ax.imshow(win_matrix, cmap=cmap_green, aspect='auto', vmin=0, vmax=len(metrics))
        
        # Remove grid for cleaner heatmap
        ax.grid(False)
        
        # Add text annotations
        for i in range(n_models):
            for j in range(n_models):
                if i == j:
                    text = '—'
                    color = 'gray'
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                              fill=True, facecolor='#F5F5F5',
                                              edgecolor='white', linewidth=2))
                else:
                    wins = int(win_matrix[i, j])
                    text = f'{wins}/{len(metrics)}'
                    color = 'white' if wins >= 2 else 'black'
                
                ax.text(j, i, text, ha='center', va='center', 
                       fontsize=12, fontweight='bold', color=color)
        
        # Labels
        model_labels = [m.replace(' (Ours)', '\n(Ours)') for m in models]
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(model_labels, rotation=45, ha='right', fontsize=11)
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(model_labels, fontsize=11)
        
        # Grid
        for i in range(n_models + 1):
            ax.axhline(i - 0.5, color='white', linewidth=2)
            ax.axvline(i - 0.5, color='white', linewidth=2)
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Compared Model', fontsize=12)
        ax.set_ylabel('Reference Model', fontsize=12)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, ticks=range(len(metrics)+1))
        cbar.set_label(f'Wins out of {len(metrics)} metrics', fontsize=10)
    
    plt.suptitle('Win Count Matrix: Row Model vs Column Model', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.92, f'Metrics compared: {", ".join(metrics)} | Significance threshold: 2σ', 
            fontsize=11, ha='center', style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig12_comparison_matrix_wins.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig12_comparison_matrix_wins.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig12_comparison_matrix_wins.png'}")


def generate_heatmap_comparison():
    """Generate comprehensive heatmap comparison across all metrics."""
    
    results = load_results()
    if results is None:
        return
    
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(1, 2, figure=fig, wspace=0.15)
    
    datasets = ['Cora', 'Citeseer']
    main_models = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE', 'GAE', 'BUDDY', 'Neo-GNN']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(gs[0, idx])
        
        models_data = results['link_prediction'][dataset]['models']
        models = [m for m in main_models if m in models_data]
        n_models = len(models)
        n_metrics = len(metrics)
        
        # Create performance matrix
        perf_matrix = np.zeros((n_models, n_metrics))
        
        for i, model in enumerate(models):
            for j, metric in enumerate(metrics):
                if metric in models_data[model]:
                    perf_matrix[i, j] = models_data[model][metric]['mean']
                else:
                    perf_matrix[i, j] = np.nan
        
        # Normalize each column (metric) for better visualization
        perf_normalized = np.zeros_like(perf_matrix)
        for j in range(n_metrics):
            col = perf_matrix[:, j]
            valid = ~np.isnan(col)
            if valid.any():
                min_val = np.nanmin(col)
                max_val = np.nanmax(col)
                if max_val > min_val:
                    perf_normalized[:, j] = (col - min_val) / (max_val - min_val)
                else:
                    perf_normalized[:, j] = 1.0
        
        # Custom colormap
        cmap = LinearSegmentedColormap.from_list(
            'performance',
            ['#FFEBEE', '#FFCDD2', '#FFF9C4', '#C8E6C9', '#81C784', '#2E7D32'],
            N=256
        )
        
        im = ax.imshow(perf_normalized, cmap=cmap, aspect='auto', vmin=0, vmax=1)
        
        # Remove grid for cleaner heatmap
        ax.grid(False)
        
        # Add text annotations with actual values
        for i in range(n_models):
            for j in range(n_metrics):
                val = perf_matrix[i, j]
                norm_val = perf_normalized[i, j]
                
                if not np.isnan(val):
                    text = f'{val:.3f}'
                    color = 'white' if norm_val > 0.7 else 'black'
                    fontweight = 'bold' if models[i] == 'PI-GNN (Ours)' else 'normal'
                    
                    ax.text(j, i, text, ha='center', va='center', 
                           fontsize=10, fontweight=fontweight, color=color)
        
        # Highlight PI-GNN row
        pignn_idx = models.index('PI-GNN (Ours)') if 'PI-GNN (Ours)' in models else -1
        if pignn_idx >= 0:
            ax.add_patch(plt.Rectangle((-0.5, pignn_idx-0.5), n_metrics, 1, 
                                       fill=False, edgecolor='#C41E3A', 
                                       linewidth=3, linestyle='-'))
        
        # Labels
        model_labels = [m.replace(' (Ours)', '\n(Ours)') for m in models]
        ax.set_xticks(range(n_metrics))
        ax.set_xticklabels(metrics, rotation=45, ha='right', fontsize=12, fontweight='medium')
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(model_labels, fontsize=11)
        
        # Highlight PI-GNN label
        if pignn_idx >= 0:
            ax.get_yticklabels()[pignn_idx].set_color('#C41E3A')
            ax.get_yticklabels()[pignn_idx].set_fontweight('bold')
        
        # Grid
        for i in range(n_models + 1):
            ax.axhline(i - 0.5, color='white', linewidth=1.5)
        for j in range(n_metrics + 1):
            ax.axvline(j - 0.5, color='white', linewidth=1.5)
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Metrics', fontsize=13)
        ax.set_ylabel('Models', fontsize=13)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Normalized Performance\n(0=worst, 1=best)', fontsize=10)
    
    plt.suptitle('Comprehensive Performance Comparison Heatmap', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.92, 'Values shown are actual scores | Colors normalized per metric | PI-GNN highlighted in red border', 
            fontsize=11, ha='center', style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig12_comparison_matrix_heatmap.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig12_comparison_matrix_heatmap.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig12_comparison_matrix_heatmap.png'}")


def generate_ranking_matrix():
    """Generate ranking matrix showing model ranks per metric."""
    
    results = load_results()
    if results is None:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    
    datasets = ['Cora', 'Citeseer']
    main_models = ['PI-GNN (Ours)', 'SEAL', 'NCN', 'NCNC', 'VGAE', 'GAE', 'BUDDY', 'Neo-GNN']
    metrics = ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']
    
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        models_data = results['link_prediction'][dataset]['models']
        models = [m for m in main_models if m in models_data]
        n_models = len(models)
        n_metrics = len(metrics)
        
        # Create ranking matrix
        rank_matrix = np.zeros((n_models, n_metrics))
        
        for j, metric in enumerate(metrics):
            scores = []
            for model in models:
                if metric in models_data[model]:
                    scores.append(models_data[model][metric]['mean'])
                else:
                    scores.append(-1)
            
            # Rank (1 = best)
            sorted_indices = np.argsort(scores)[::-1]
            for rank, model_idx in enumerate(sorted_indices):
                rank_matrix[model_idx, j] = rank + 1
        
        # Custom colormap for ranks (1=green, higher=red)
        cmap = LinearSegmentedColormap.from_list(
            'ranks',
            ['#1B5E20', '#4CAF50', '#81C784', '#C8E6C9', '#FFF9C4', 
             '#FFCC80', '#FF8A65', '#E57373', '#C62828'],
            N=n_models
        )
        
        im = ax.imshow(rank_matrix, cmap=cmap, aspect='auto', vmin=1, vmax=n_models)
        
        # Remove grid for cleaner heatmap
        ax.grid(False)
        
        # Add text annotations
        for i in range(n_models):
            for j in range(n_metrics):
                rank = int(rank_matrix[i, j])
                
                # Medal emoji for top 3
                if rank == 1:
                    text = '🥇'
                    fontsize = 16
                elif rank == 2:
                    text = '🥈'
                    fontsize = 16
                elif rank == 3:
                    text = '🥉'
                    fontsize = 16
                else:
                    text = str(rank)
                    fontsize = 12
                
                color = 'white' if rank <= 2 else 'black'
                
                ax.text(j, i, text, ha='center', va='center', 
                       fontsize=fontsize, fontweight='bold', color=color)
        
        # Calculate average rank
        avg_ranks = np.mean(rank_matrix, axis=1)
        
        # Add average rank column
        for i, avg in enumerate(avg_ranks):
            ax.text(n_metrics + 0.3, i, f'Avg: {avg:.1f}', 
                   ha='left', va='center', fontsize=10, fontweight='bold',
                   color='#C41E3A' if models[i] == 'PI-GNN (Ours)' else 'black')
        
        # Labels
        model_labels = [m.replace(' (Ours)', '\n(Ours)') for m in models]
        ax.set_xticks(range(n_metrics))
        ax.set_xticklabels(metrics, rotation=45, ha='right', fontsize=12, fontweight='medium')
        ax.set_yticks(range(n_models))
        ax.set_yticklabels(model_labels, fontsize=11)
        
        # Highlight PI-GNN
        pignn_idx = models.index('PI-GNN (Ours)') if 'PI-GNN (Ours)' in models else -1
        if pignn_idx >= 0:
            ax.get_yticklabels()[pignn_idx].set_color('#C41E3A')
            ax.get_yticklabels()[pignn_idx].set_fontweight('bold')
            ax.add_patch(plt.Rectangle((-0.5, pignn_idx-0.5), n_metrics, 1, 
                                       fill=False, edgecolor='#C41E3A', 
                                       linewidth=3))
        
        # Grid
        for i in range(n_models + 1):
            ax.axhline(i - 0.5, color='white', linewidth=1.5)
        for j in range(n_metrics + 1):
            ax.axvline(j - 0.5, color='white', linewidth=1.5)
        
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Metrics', fontsize=13)
        ax.set_ylabel('Models', fontsize=13)
        
        ax.set_xlim(-0.5, n_metrics + 1)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, ticks=range(1, n_models+1))
        cbar.set_label('Rank (1=Best)', fontsize=10)
    
    plt.suptitle('Model Ranking Matrix', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.92, '🥇 = 1st place | 🥈 = 2nd place | 🥉 = 3rd place | Lower rank is better', 
            fontsize=11, ha='center', style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_advanced'
    plt.savefig(output_dir / 'fig12_comparison_matrix_ranking.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig12_comparison_matrix_ranking.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig12_comparison_matrix_ranking.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium Comparison Matrix Figures")
    print("=" * 60)
    
    generate_premium_comparison_matrix()
    generate_win_loss_matrix()
    generate_heatmap_comparison()
    generate_ranking_matrix()
    
    print("=" * 60)
    print("All comparison matrix figures generated!")
    print("=" * 60)
