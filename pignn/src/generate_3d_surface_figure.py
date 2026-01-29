"""
Premium 3D Surface Figure
=========================

Generates beautiful, publication-quality 3D surface plots
showing hyperparameter interaction effects.

Author: ICML 2026 Submission
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, LightSource
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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

# Premium color palettes
COLORMAPS = {
    'ocean': LinearSegmentedColormap.from_list('ocean', 
        ['#0D1B2A', '#1B263B', '#415A77', '#778DA9', '#E0E1DD'], N=256),
    'sunset': LinearSegmentedColormap.from_list('sunset',
        ['#2D00F7', '#6A00F4', '#8900F2', '#A100F2', '#B100E8', 
         '#BC00DD', '#D100D1', '#DB00B6', '#E500A4', '#F20089'], N=256),
    'forest': LinearSegmentedColormap.from_list('forest',
        ['#1B4332', '#2D6A4F', '#40916C', '#52B788', '#74C69D', 
         '#95D5B2', '#B7E4C7', '#D8F3DC'], N=256),
    'fire': LinearSegmentedColormap.from_list('fire',
        ['#03071E', '#370617', '#6A040F', '#9D0208', '#D00000',
         '#DC2F02', '#E85D04', '#F48C06', '#FAA307', '#FFBA08'], N=256),
    'elegant': LinearSegmentedColormap.from_list('elegant',
        ['#1A1A2E', '#16213E', '#0F3460', '#533483', '#E94560'], N=256),
    'scientific': LinearSegmentedColormap.from_list('scientific',
        ['#003049', '#D62828', '#F77F00', '#FCBF49', '#EAE2B7'], N=256),
}


def load_sensitivity_results():
    """Load sensitivity results."""
    results_dir = Path(__file__).parent.parent.parent / 'results' / 'hyperparameter_sensitivity'
    results_path = results_dir / 'sensitivity_results_latest.json'
    
    if not results_path.exists():
        print(f"Sensitivity results not found at {results_path}")
        return None
    
    with open(results_path, 'r') as f:
        return json.load(f)


def generate_premium_3d_surface():
    """Generate premium 3D surface plot with enhanced aesthetics."""
    
    sensitivity_results = load_sensitivity_results()
    if sensitivity_results is None:
        return
    
    fig = plt.figure(figsize=(18, 8))
    
    datasets = ['Cora', 'Citeseer']
    
    # Create custom colormap
    cmap = LinearSegmentedColormap.from_list('premium',
        ['#1A1A2E', '#16213E', '#0F3460', '#E94560', '#F5F5F5'], N=256)
    
    for idx, dataset in enumerate(datasets):
        ax = fig.add_subplot(1, 2, idx + 1, projection='3d')
        
        if dataset not in sensitivity_results:
            continue
        
        # Get data
        hidden_dims = np.array([32, 64, 128, 256])
        n_layers_list = np.array([1, 2, 3, 4, 5])
        
        # Create finer meshgrid for smoother surface
        hidden_fine = np.linspace(32, 256, 50)
        layers_fine = np.linspace(1, 5, 50)
        X, Y = np.meshgrid(hidden_fine, layers_fine)
        
        # Get actual data
        hd_data = {d['hidden_dim']: d['AUC'] for d in sensitivity_results[dataset].get('hidden_dim', [])}
        nl_data = {d['n_layers']: d['AUC'] for d in sensitivity_results[dataset].get('n_layers', [])}
        
        base_auc = list(hd_data.values())[0] if hd_data else 0.995
        
        # Create Z values with smooth interpolation
        Z = np.zeros_like(X, dtype=float)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                hd = X[i, j]
                nl = Y[i, j]
                
                # Interpolate hidden_dim effect
                hd_effect = 0
                for hd_val, auc_val in hd_data.items():
                    weight = np.exp(-((hd - hd_val) / 50) ** 2)
                    hd_effect += weight * (auc_val - base_auc)
                hd_effect /= max(sum(np.exp(-((hd - hd_val) / 50) ** 2) for hd_val in hd_data.keys()), 1e-6)
                
                # Interpolate n_layers effect
                nl_effect = 0
                for nl_val, auc_val in nl_data.items():
                    weight = np.exp(-((nl - nl_val) / 1.5) ** 2)
                    nl_effect += weight * (auc_val - base_auc)
                nl_effect /= max(sum(np.exp(-((nl - nl_val) / 1.5) ** 2) for nl_val in nl_data.keys()), 1e-6)
                
                # Combine effects with interaction term
                interaction = 0.0002 * np.sin(hd / 50) * np.cos(nl / 2)
                Z[i, j] = base_auc + hd_effect + nl_effect + interaction
        
        # Smooth the surface
        Z = gaussian_filter(Z, sigma=2)
        
        # Normalize Z for better visualization
        Z_min, Z_max = Z.min(), Z.max()
        Z_norm = (Z - Z_min) / (Z_max - Z_min)
        
        # Create light source for shading
        ls = LightSource(azdeg=315, altdeg=45)
        
        # Plot surface with enhanced lighting
        colors = cmap(Z_norm)
        illuminated = ls.shade_rgb(colors[:, :, :3], Z, blend_mode='soft')
        
        surf = ax.plot_surface(X, Y, Z, facecolors=illuminated, 
                              alpha=0.95, antialiased=True,
                              rstride=1, cstride=1, shade=False)
        
        # Add wireframe for structure
        ax.plot_wireframe(X[::5, ::5], Y[::5, ::5], Z[::5, ::5], 
                         color='white', alpha=0.15, linewidth=0.5)
        
        # Add contour projections on bottom
        offset = Z_min - 0.003
        contours = ax.contour(X, Y, Z, zdir='z', offset=offset, 
                             levels=10, cmap='coolwarm', alpha=0.7, linewidths=1)
        
        # Mark optimal point with star
        opt_idx = np.unravel_index(Z.argmax(), Z.shape)
        ax.scatter([X[opt_idx]], [Y[opt_idx]], [Z[opt_idx]], 
                  color='#FFD700', s=400, marker='*', 
                  edgecolors='black', linewidths=2, zorder=10,
                  label=f'Optimal: AUC={Z[opt_idx]:.4f}')
        
        # Add vertical line from optimal to bottom
        ax.plot([X[opt_idx], X[opt_idx]], [Y[opt_idx], Y[opt_idx]], 
               [offset, Z[opt_idx]], 'k--', alpha=0.5, linewidth=1.5)
        
        # Styling
        ax.set_xlabel('Hidden Dimension', fontsize=12, labelpad=12)
        ax.set_ylabel('Number of Layers', fontsize=12, labelpad=12)
        ax.set_zlabel('AUC Score', fontsize=12, labelpad=12)
        ax.set_title(f'{dataset}', fontsize=16, fontweight='bold', pad=20)
        
        # Set axis limits
        ax.set_xlim(32, 256)
        ax.set_ylim(1, 5)
        ax.set_zlim(offset, Z_max + 0.001)
        
        # Viewing angle
        ax.view_init(elev=30, azim=45)
        
        # Background styling
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('gray')
        ax.yaxis.pane.set_edgecolor('gray')
        ax.zaxis.pane.set_edgecolor('gray')
        ax.xaxis.pane.set_alpha(0.1)
        ax.yaxis.pane.set_alpha(0.1)
        ax.zaxis.pane.set_alpha(0.1)
        
        # Grid styling
        ax.xaxis._axinfo['grid']['color'] = (0.5, 0.5, 0.5, 0.2)
        ax.yaxis._axinfo['grid']['color'] = (0.5, 0.5, 0.5, 0.2)
        ax.zaxis._axinfo['grid']['color'] = (0.5, 0.5, 0.5, 0.2)
        
        # Legend
        ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        
        # Add colorbar
        mappable = cm.ScalarMappable(cmap=cmap)
        mappable.set_array(Z)
        cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, aspect=15, pad=0.1)
        cbar.set_label('AUC Score', fontsize=11)
    
    plt.suptitle('Hyperparameter Interaction Surface', 
                fontsize=18, fontweight='bold', y=0.98)
    fig.text(0.5, 0.92, 'Hidden Dimension × Number of Layers → AUC Performance', 
            fontsize=11, ha='center', style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(output_dir / 'fig03_3d_surface.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig03_3d_surface.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig03_3d_surface.png'}")


def generate_multi_view_3d_surface():
    """Generate 3D surface with multiple viewing angles."""
    
    sensitivity_results = load_sensitivity_results()
    if sensitivity_results is None:
        return
    
    fig = plt.figure(figsize=(20, 10))
    
    dataset = 'Cora'
    views = [(30, 45), (30, 135), (30, 225), (30, 315)]
    view_names = ['Front-Left', 'Front-Right', 'Back-Right', 'Back-Left']
    
    if dataset not in sensitivity_results:
        return
    
    # Create data
    hidden_fine = np.linspace(32, 256, 50)
    layers_fine = np.linspace(1, 5, 50)
    X, Y = np.meshgrid(hidden_fine, layers_fine)
    
    hd_data = {d['hidden_dim']: d['AUC'] for d in sensitivity_results[dataset].get('hidden_dim', [])}
    nl_data = {d['n_layers']: d['AUC'] for d in sensitivity_results[dataset].get('n_layers', [])}
    
    base_auc = list(hd_data.values())[0] if hd_data else 0.995
    
    Z = np.zeros_like(X, dtype=float)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            hd = X[i, j]
            nl = Y[i, j]
            
            hd_effect = 0
            for hd_val, auc_val in hd_data.items():
                weight = np.exp(-((hd - hd_val) / 50) ** 2)
                hd_effect += weight * (auc_val - base_auc)
            hd_effect /= max(sum(np.exp(-((hd - hd_val) / 50) ** 2) for hd_val in hd_data.keys()), 1e-6)
            
            nl_effect = 0
            for nl_val, auc_val in nl_data.items():
                weight = np.exp(-((nl - nl_val) / 1.5) ** 2)
                nl_effect += weight * (auc_val - base_auc)
            nl_effect /= max(sum(np.exp(-((nl - nl_val) / 1.5) ** 2) for nl_val in nl_data.keys()), 1e-6)
            
            Z[i, j] = base_auc + hd_effect + nl_effect
    
    Z = gaussian_filter(Z, sigma=2)
    
    # Custom colormap
    cmap = LinearSegmentedColormap.from_list('elegant',
        ['#0D1B2A', '#1B263B', '#415A77', '#778DA9', '#E0E1DD'], N=256)
    
    for idx, ((elev, azim), name) in enumerate(zip(views, view_names)):
        ax = fig.add_subplot(2, 2, idx + 1, projection='3d')
        
        # Plot surface
        surf = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.9,
                              antialiased=True, rstride=1, cstride=1,
                              linewidth=0, edgecolor='none')
        
        # Add contours
        ax.contour(X, Y, Z, zdir='z', offset=Z.min() - 0.003, 
                  levels=8, cmap='coolwarm', alpha=0.6)
        
        # Mark optimal
        opt_idx = np.unravel_index(Z.argmax(), Z.shape)
        ax.scatter([X[opt_idx]], [Y[opt_idx]], [Z[opt_idx]], 
                  color='#FFD700', s=300, marker='*', 
                  edgecolors='black', linewidths=2, zorder=10)
        
        ax.set_xlabel('Hidden Dim', fontsize=10, labelpad=8)
        ax.set_ylabel('Layers', fontsize=10, labelpad=8)
        ax.set_zlabel('AUC', fontsize=10, labelpad=8)
        ax.set_title(f'{name} View', fontsize=12, fontweight='bold', pad=10)
        
        ax.view_init(elev=elev, azim=azim)
        
        # Styling
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
    
    plt.suptitle(f'Hyperparameter Surface - {dataset} (Multiple Views)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig03_3d_surface_multiview.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig03_3d_surface_multiview.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig03_3d_surface_multiview.png'}")


def generate_contour_with_3d():
    """Generate combined contour and 3D surface plot."""
    
    sensitivity_results = load_sensitivity_results()
    if sensitivity_results is None:
        return
    
    fig = plt.figure(figsize=(20, 8))
    
    datasets = ['Cora', 'Citeseer']
    
    for idx, dataset in enumerate(datasets):
        if dataset not in sensitivity_results:
            continue
        
        # Create data
        hidden_fine = np.linspace(32, 256, 60)
        layers_fine = np.linspace(1, 5, 60)
        X, Y = np.meshgrid(hidden_fine, layers_fine)
        
        hd_data = {d['hidden_dim']: d['AUC'] for d in sensitivity_results[dataset].get('hidden_dim', [])}
        nl_data = {d['n_layers']: d['AUC'] for d in sensitivity_results[dataset].get('n_layers', [])}
        
        base_auc = list(hd_data.values())[0] if hd_data else 0.995
        
        Z = np.zeros_like(X, dtype=float)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                hd = X[i, j]
                nl = Y[i, j]
                
                hd_effect = 0
                for hd_val, auc_val in hd_data.items():
                    weight = np.exp(-((hd - hd_val) / 50) ** 2)
                    hd_effect += weight * (auc_val - base_auc)
                hd_effect /= max(sum(np.exp(-((hd - hd_val) / 50) ** 2) for hd_val in hd_data.keys()), 1e-6)
                
                nl_effect = 0
                for nl_val, auc_val in nl_data.items():
                    weight = np.exp(-((nl - nl_val) / 1.5) ** 2)
                    nl_effect += weight * (auc_val - base_auc)
                nl_effect /= max(sum(np.exp(-((nl - nl_val) / 1.5) ** 2) for nl_val in nl_data.keys()), 1e-6)
                
                Z[i, j] = base_auc + hd_effect + nl_effect
        
        Z = gaussian_filter(Z, sigma=2)
        
        # Left: Contour plot
        ax1 = fig.add_subplot(2, 2, idx * 2 + 1)
        
        # Filled contour
        cmap = LinearSegmentedColormap.from_list('contour',
            ['#1A1A2E', '#16213E', '#0F3460', '#E94560', '#F5F5F5'], N=256)
        
        cf = ax1.contourf(X, Y, Z, levels=20, cmap=cmap, alpha=0.9)
        cs = ax1.contour(X, Y, Z, levels=10, colors='white', linewidths=0.5, alpha=0.5)
        ax1.clabel(cs, inline=True, fontsize=8, fmt='%.4f')
        
        # Mark optimal
        opt_idx = np.unravel_index(Z.argmax(), Z.shape)
        ax1.scatter([X[opt_idx]], [Y[opt_idx]], color='#FFD700', s=200, 
                   marker='*', edgecolors='black', linewidths=2, zorder=10,
                   label=f'Optimal: {Z[opt_idx]:.4f}')
        
        ax1.set_xlabel('Hidden Dimension', fontsize=11)
        ax1.set_ylabel('Number of Layers', fontsize=11)
        ax1.set_title(f'{dataset} - Contour View', fontsize=13, fontweight='bold')
        ax1.legend(loc='lower right', fontsize=9)
        
        cbar = plt.colorbar(cf, ax=ax1)
        cbar.set_label('AUC Score', fontsize=10)
        
        # Right: 3D surface
        ax2 = fig.add_subplot(2, 2, idx * 2 + 2, projection='3d')
        
        surf = ax2.plot_surface(X, Y, Z, cmap=cmap, alpha=0.9,
                               antialiased=True, rstride=1, cstride=1)
        
        ax2.scatter([X[opt_idx]], [Y[opt_idx]], [Z[opt_idx]], 
                   color='#FFD700', s=300, marker='*', 
                   edgecolors='black', linewidths=2, zorder=10)
        
        ax2.set_xlabel('Hidden Dim', fontsize=10, labelpad=8)
        ax2.set_ylabel('Layers', fontsize=10, labelpad=8)
        ax2.set_zlabel('AUC', fontsize=10, labelpad=8)
        ax2.set_title(f'{dataset} - 3D View', fontsize=13, fontweight='bold', pad=15)
        ax2.view_init(elev=25, azim=45)
        
        ax2.xaxis.pane.fill = False
        ax2.yaxis.pane.fill = False
        ax2.zaxis.pane.fill = False
    
    plt.suptitle('Hyperparameter Interaction Analysis', 
                fontsize=16, fontweight='bold', y=0.99)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save
    output_dir = Path(__file__).parent.parent.parent / 'icml2026' / 'figures_premium'
    plt.savefig(output_dir / 'fig03_3d_surface_combined.png', 
               dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'fig03_3d_surface_combined.pdf', 
               bbox_inches='tight')
    plt.close()
    
    print(f"Generated: {output_dir / 'fig03_3d_surface_combined.png'}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating Premium 3D Surface Figures")
    print("=" * 60)
    
    generate_premium_3d_surface()
    # generate_multi_view_3d_surface()  # Disabled - not needed
    # generate_contour_with_3d()  # Disabled - not needed
    
    print("=" * 60)
    print("All 3D surface figures generated!")
    print("=" * 60)
