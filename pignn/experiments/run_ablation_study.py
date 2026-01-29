"""
Ablation Study for PI-GNN (Redesigned)
======================================

This script runs comprehensive ablation experiments to demonstrate the contribution 
of each component in PI-GNN, especially the value of Dynamic Learnable Prior Weighting (D-LPW).

Key Design Principles:
1. Use reduced training data (50%) to increase task difficulty and reveal component differences
2. Use SAME encoder architecture for all variants (only differ in prior combination strategy)
3. Compare progressive levels of prior integration complexity
4. Record learned weights to show D-LPW learns meaningful combinations

Variants:
1. No Prior (Base GNN) - Only uses normalized adjacency, no additional priors
2. Single Prior (Fixed) - Uses adjacency + one fixed prior with equal weights
3. Multi Prior (Equal) - Uses multiple priors with equal weights (1/K each)
4. Multi Prior (Static LPW) - Uses multiple priors with learnable static weights
5. PI-GNN (D-LPW) - Uses multiple priors with dynamic learnable weights (input-dependent)

Key Findings Expected:
- Simply adding priors may HURT performance (Single Prior < No Prior)
- Equal weighting of multiple priors is suboptimal (Multi Prior Equal < No Prior)
- Only D-LPW can learn optimal combinations to IMPROVE over No Prior baseline

Author: ICML 2026 Submission
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'pignn' / 'src'))

import time
import json
import numpy as np
from datetime import datetime
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Tuple, Any, Optional

warnings.filterwarnings('ignore')

from universal_data_loader import UniversalDataLoader
from innovations import DiffusionConvolution, DynamicLPW

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}", flush=True)


# =============================================================================
# Prior Matrix Computation Functions
# =============================================================================

def compute_feature_similarity_prior(features: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """
    Compute feature similarity prior matrix.
    Captures semantic similarity between nodes based on their features.
    For citation networks, this represents topic similarity between papers.
    """
    sim_matrix = cosine_similarity(features)
    sim_matrix[sim_matrix < threshold] = 0
    np.fill_diagonal(sim_matrix, 0)
    row_sum = sim_matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    return sim_matrix / row_sum


def compute_common_neighbors_prior(adj: np.ndarray) -> np.ndarray:
    """
    Compute Common Neighbors prior matrix.
    CN(i,j) = |N(i) ∩ N(j)| - classic link prediction heuristic.
    """
    cn_matrix = adj @ adj
    np.fill_diagonal(cn_matrix, 0)
    max_val = cn_matrix.max()
    if max_val > 0:
        cn_matrix = cn_matrix / max_val
    return cn_matrix


def compute_2hop_prior(adj: np.ndarray) -> np.ndarray:
    """
    Compute 2-hop connectivity prior.
    Captures nodes that are 2 hops away (potential future connections).
    """
    adj2 = adj @ adj
    adj2[adj2 > 0] = 1
    np.fill_diagonal(adj2, 0)
    # Remove direct connections to focus on 2-hop only
    adj2 = adj2 * (1 - adj)
    row_sum = adj2.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    return adj2 / row_sum


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalization of adjacency matrix."""
    rowsum = adj.sum(axis=1)
    d_inv_sqrt = np.power(rowsum + 1e-8, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat = np.diag(d_inv_sqrt)
    return d_mat @ adj @ d_mat


# =============================================================================
# Unified GNN Components (Same for all variants - ensures fair comparison)
# =============================================================================

class UnifiedGNNEncoder(nn.Module):
    """
    Unified GNN encoder using Diffusion Convolution.
    Same architecture for all variants - only prior combination differs.
    """
    
    def __init__(self,
                 n_nodes: int,
                 in_features: int,
                 hidden_dim: int = 128,
                 embed_dim: int = 64,
                 n_layers: int = 3,
                 max_diffusion_step: int = 2):
        super().__init__()
        
        self.n_nodes = n_nodes
        self.n_layers = n_layers
        
        self.input_proj = nn.Linear(in_features, hidden_dim)
        
        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(n_layers):
            in_dim = hidden_dim
            out_dim = hidden_dim if i < n_layers - 1 else embed_dim
            self.conv_layers.append(
                DiffusionConvolution(in_dim, out_dim, n_nodes, max_diffusion_step)
            )
            self.norms.append(nn.LayerNorm(out_dim))
        
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x: torch.Tensor, combined_adj: torch.Tensor) -> torch.Tensor:
        """Encode with given combined adjacency matrix."""
        x = x.unsqueeze(0)
        x = self.input_proj(x)
        
        for i, (conv, norm) in enumerate(zip(self.conv_layers, self.norms)):
            x_new = conv(x, combined_adj)
            x_new = norm(x_new)
            
            if i < len(self.conv_layers) - 1:
                x_new = F.relu(x_new)
                x_new = self.dropout(x_new)
                x = x + x_new  # Residual connection
            else:
                x = x_new
        
        return x.squeeze(0)


class UnifiedEdgeDecoder(nn.Module):
    """
    Unified edge decoder using multiple edge features.
    Same for all variants.
    """
    
    def __init__(self, embed_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, z: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        src, dst = edge_pairs[0], edge_pairs[1]
        z_src, z_dst = z[src], z[dst]
        
        # Multiple edge features for expressiveness
        hadamard = z_src * z_dst
        l1_dist = torch.abs(z_src - z_dst)
        concat = torch.cat([z_src, z_dst, hadamard, l1_dist], dim=-1)
        
        return self.edge_mlp(concat).squeeze(-1)


# =============================================================================
# Model Variants with Different Prior Combination Strategies
# =============================================================================

class NoPriorGNN(nn.Module):
    """
    Variant 1: Base GNN using only normalized adjacency (no additional priors).
    This is the baseline to compare against.
    """
    
    def __init__(self, n_nodes, in_features, hidden_dim=128, embed_dim=64, n_layers=3, **kwargs):
        super().__init__()
        self.encoder = UnifiedGNNEncoder(n_nodes, in_features, hidden_dim, embed_dim, n_layers)
        self.decoder = UnifiedEdgeDecoder(embed_dim, hidden_dim)
        self.variant_name = "No Prior"
    
    def forward(self, x, adj, prior_matrices, edge_pairs):
        z = self.encoder(x, adj)
        scores = self.decoder(z, edge_pairs)
        return scores, {'weights': None, 'embeddings': z}


class SinglePriorGNN(nn.Module):
    """
    Variant 2: GNN using adjacency + one fixed prior with equal weights (0.5 each).
    Tests whether simply adding a prior helps.
    """
    
    def __init__(self, n_nodes, in_features, hidden_dim=128, embed_dim=64, n_layers=3, **kwargs):
        super().__init__()
        self.encoder = UnifiedGNNEncoder(n_nodes, in_features, hidden_dim, embed_dim, n_layers)
        self.decoder = UnifiedEdgeDecoder(embed_dim, hidden_dim)
        self.variant_name = "Single Prior (Fixed)"
    
    def forward(self, x, adj, prior_matrices, edge_pairs):
        # Average adjacency with first prior (feature similarity)
        combined_adj = 0.5 * adj + 0.5 * prior_matrices[0]
        z = self.encoder(x, combined_adj)
        scores = self.decoder(z, edge_pairs)
        return scores, {'weights': torch.tensor([0.5, 0.5]), 'embeddings': z}


class MultiPriorEqualGNN(nn.Module):
    """
    Variant 3: GNN using multiple priors with equal weights (1/K each).
    Tests whether multiple priors with naive combination helps.
    """
    
    def __init__(self, n_nodes, in_features, hidden_dim=128, embed_dim=64, n_layers=3, n_priors=3, **kwargs):
        super().__init__()
        self.encoder = UnifiedGNNEncoder(n_nodes, in_features, hidden_dim, embed_dim, n_layers)
        self.decoder = UnifiedEdgeDecoder(embed_dim, hidden_dim)
        self.n_priors = n_priors
        self.variant_name = "Multi Prior (Equal)"
    
    def forward(self, x, adj, prior_matrices, edge_pairs):
        n_total = 1 + len(prior_matrices)
        weight = 1.0 / n_total
        
        combined_adj = weight * adj
        for prior in prior_matrices:
            combined_adj = combined_adj + weight * prior
        
        z = self.encoder(x, combined_adj)
        scores = self.decoder(z, edge_pairs)
        return scores, {'weights': torch.tensor([weight] * n_total), 'embeddings': z}


class MultiPriorStaticLPW(nn.Module):
    """
    Variant 4: GNN using multiple priors with learnable STATIC weights.
    Weights are learned but NOT input-dependent.
    """
    
    def __init__(self, n_nodes, in_features, hidden_dim=128, embed_dim=64, n_layers=3, n_priors=3, **kwargs):
        super().__init__()
        self.encoder = UnifiedGNNEncoder(n_nodes, in_features, hidden_dim, embed_dim, n_layers)
        self.decoder = UnifiedEdgeDecoder(embed_dim, hidden_dim)
        self.n_priors = n_priors
        
        # Static learnable weights (global, not input-dependent)
        self.weight_logits = nn.Parameter(torch.zeros(1 + n_priors))
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.variant_name = "Multi Prior (Static LPW)"
    
    def forward(self, x, adj, prior_matrices, edge_pairs):
        weights = F.softmax(self.weight_logits / self.temperature, dim=0)
        
        combined_adj = weights[0] * adj
        for i, prior in enumerate(prior_matrices):
            combined_adj = combined_adj + weights[i + 1] * prior
        
        z = self.encoder(x, combined_adj)
        scores = self.decoder(z, edge_pairs)
        return scores, {'weights': weights.detach(), 'embeddings': z}


class PIGNNDynamicLPW(nn.Module):
    """
    Variant 5: PI-GNN with Dynamic LPW (input-dependent weights).
    This is the full PI-GNN model with D-LPW innovation.
    Weights are generated dynamically based on input features.
    """
    
    def __init__(self, n_nodes, in_features, hidden_dim=128, embed_dim=64, n_layers=3, n_priors=3, **kwargs):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_priors = n_priors
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        self.input_proj = nn.Linear(in_features, hidden_dim)
        
        # D-LPW modules for each layer (input-dependent weight generation)
        self.dlpw_modules = nn.ModuleList([
            DynamicLPW(n_priors, hidden_dim, n_nodes, use_temporal=False)
            for _ in range(n_layers)
        ])
        
        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(n_layers):
            in_dim = hidden_dim
            out_dim = hidden_dim if i < n_layers - 1 else embed_dim
            self.conv_layers.append(
                DiffusionConvolution(in_dim, out_dim, n_nodes, 2)
            )
            self.norms.append(nn.LayerNorm(out_dim))
        
        self.decoder = UnifiedEdgeDecoder(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.variant_name = "PI-GNN (D-LPW)"
    
    def forward(self, x, adj, prior_matrices, edge_pairs):
        x = x.unsqueeze(0)
        x = self.input_proj(x)
        
        all_weights = []
        
        for i, (conv, dlpw, norm) in enumerate(zip(
            self.conv_layers, self.dlpw_modules, self.norms
        )):
            # Dynamic weights based on current features
            combined_adj, weights = dlpw(adj, prior_matrices, x)
            all_weights.append(weights)
            
            x_new = conv(x, combined_adj)
            x_new = norm(x_new)
            
            if i < len(self.conv_layers) - 1:
                x_new = F.relu(x_new)
                x_new = self.dropout(x_new)
                x = x + x_new
            else:
                x = x_new
        
        z = x.squeeze(0)
        scores = self.decoder(z, edge_pairs)
        
        # Average weights across layers for reporting
        avg_weights = torch.stack([w.mean(dim=0) if w.dim() > 1 else w for w in all_weights]).mean(dim=0)
        
        return scores, {'weights': avg_weights.detach(), 'all_layer_weights': all_weights, 'embeddings': z}


# =============================================================================
# Training Function
# =============================================================================

def train_model(model, x, adj, prior_matrices, data, n_epochs=50, lr=0.005, eval_every=5):
    """
    Train model and record training curves.
    Uses fixed epochs (no early stopping) for fair comparison.
    """
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    train_pos = torch.LongTensor(data['train_pos']).to(device)
    train_neg = torch.LongTensor(data['train_neg']).to(device)
    val_pos = torch.LongTensor(data['val_pos']).to(device)
    val_neg = torch.LongTensor(data['val_neg']).to(device)
    
    history = {'epochs': [], 'train_loss': [], 'val_auc': [], 'val_ap': []}
    final_weights = None
    
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        
        train_edges = torch.cat([train_pos, train_neg], dim=0).T
            scores, aux = model(x, adj, prior_matrices, train_edges)
        
            n_pos = train_pos.shape[0]
            labels = torch.cat([
                torch.ones(n_pos, device=device),
                torch.zeros(train_neg.shape[0], device=device)
            ])
        
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Record metrics at checkpoints
        if (epoch + 1) % eval_every == 0 or epoch == 0 or epoch == n_epochs - 1:
        model.eval()
        with torch.no_grad():
            val_edges = torch.cat([val_pos, val_neg], dim=0).T
                val_scores, aux = model(x, adj, prior_matrices, val_edges)
            val_probs = torch.sigmoid(val_scores).cpu().numpy()
            
            y_true = np.concatenate([
                    np.ones(val_pos.shape[0]),
                np.zeros(val_neg.shape[0])
            ])
            
            val_auc = roc_auc_score(y_true, val_probs)
            val_ap = average_precision_score(y_true, val_probs)
        
                history['epochs'].append(epoch + 1)
                history['train_loss'].append(float(loss.item()))
                history['val_auc'].append(float(val_auc))
                history['val_ap'].append(float(val_ap))
                
                if aux['weights'] is not None:
                    final_weights = aux['weights'].cpu().numpy() if torch.is_tensor(aux['weights']) else aux['weights']
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        val_edges = torch.cat([val_pos, val_neg], dim=0).T
        val_scores, _ = model(x, adj, prior_matrices, val_edges)
        val_probs = torch.sigmoid(val_scores).cpu().numpy()
        
        y_true = np.concatenate([np.ones(val_pos.shape[0]), np.zeros(val_neg.shape[0])])
            y_pred = (val_probs > 0.5).astype(int)
        
        final_metrics = {
            'AUC': float(roc_auc_score(y_true, val_probs)),
            'AP': float(average_precision_score(y_true, val_probs)),
            'F1': float(f1_score(y_true, y_pred)),
            'Accuracy': float(accuracy_score(y_true, y_pred)),
            'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'Recall': float(recall_score(y_true, y_pred, zero_division=0)),
            }
    
    return final_metrics, history, final_weights


# =============================================================================
# Main Ablation Study
# =============================================================================

def run_ablation_study():
    print("=" * 80, flush=True)
    print("PI-GNN Ablation Study", flush=True)
    print("=" * 80, flush=True)
    
    # Configuration
    datasets = ['Cora', 'Citeseer']
    n_runs = 5
    seeds = [42, 43, 44, 45, 46]
    
    # Model hyperparameters
    hidden_dim = 128
    embed_dim = 64
    n_layers = 3
    
    # Training hyperparameters
    n_epochs = 50
    lr = 0.005
    eval_every = 5
    
    # Use reduced training data to increase difficulty
    train_ratio = 0.5
    
    print(f"\nExperimental Setup:", flush=True)
    print(f"  - Training data ratio: {train_ratio*100:.0f}% (reduced to reveal component differences)", flush=True)
    print(f"  - Epochs: {n_epochs} (fixed, no early stopping)", flush=True)
    print(f"  - Number of runs: {n_runs}", flush=True)
    print(f"  - Prior matrices: Feature Similarity, Common Neighbors, 2-hop Connectivity", flush=True)
    
    # Model variants (ordered by complexity)
    variants = {
        'No Prior': NoPriorGNN,
        'Single Prior (Fixed)': SinglePriorGNN,
        'Multi Prior (Equal)': MultiPriorEqualGNN,
        'Multi Prior (Static LPW)': MultiPriorStaticLPW,
        'PI-GNN (D-LPW)': PIGNNDynamicLPW,
    }
    
    all_results = {}
    
    # Load data
    data_dir = project_root / 'data'
    loader = UniversalDataLoader(str(data_dir))
    
    for dataset in datasets:
        print(f"\n{'=' * 80}", flush=True)
        print(f"Dataset: {dataset}", flush=True)
        print(f"{'=' * 80}", flush=True)
        
        results = {}
        
        # Load data
        features, adjacency, labels = loader.load_citation_data(dataset)
        
        n_nodes = features.shape[0]
        n_features = features.shape[1]
        
        # Normalize features
        scaler = StandardScaler()
        features_norm = scaler.fit_transform(features)
        x = torch.FloatTensor(features_norm).to(device)
        
        # Prepare adjacency
        adj_dense = adjacency.toarray() if sp.issparse(adjacency) else adjacency
        norm_adj = normalize_adjacency(adj_dense)
        adj = torch.FloatTensor(norm_adj).to(device)
        
        # Compute prior matrices
        print(f"\nComputing prior matrices...", flush=True)
        
        feat_sim_prior = compute_feature_similarity_prior(features_norm, threshold=0.2)
        print(f"  - Feature similarity: density={np.mean(feat_sim_prior > 0):.4f}", flush=True)
        
        cn_prior = compute_common_neighbors_prior(adj_dense)
        print(f"  - Common neighbors: density={np.mean(cn_prior > 0):.4f}", flush=True)
        
        hop2_prior = compute_2hop_prior(adj_dense)
        print(f"  - 2-hop connectivity: density={np.mean(hop2_prior > 0):.4f}", flush=True)
        
        prior_matrices = [
            torch.FloatTensor(feat_sim_prior).to(device),
            torch.FloatTensor(cn_prior).to(device),
            torch.FloatTensor(hop2_prior).to(device),
        ]
        n_priors = len(prior_matrices)
        
        print(f"\n  Nodes: {n_nodes}, Features: {n_features}, Priors: {n_priors}", flush=True)
        
        for variant_name, model_class in variants.items():
            print(f"\n--- {variant_name} ---", flush=True)
            
            variant_results = []
            all_histories = []
            all_weights = []
            
            for run_idx, seed in enumerate(seeds):
                print(f"  Run {run_idx + 1}/{n_runs} (seed={seed})...", end=' ', flush=True)
                
                # Set seeds for reproducibility
                torch.manual_seed(seed)
                np.random.seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(seed)
                
                # Prepare link prediction data with reduced training ratio
                link_data = loader.prepare_link_prediction_data(
                    train_ratio=train_ratio,
                    neg_ratio=1.0
                )
                
                # Create model
                    model = model_class(
                        n_nodes=n_nodes,
                        in_features=n_features,
                        hidden_dim=hidden_dim,
                        embed_dim=embed_dim,
                        n_layers=n_layers,
                        n_priors=n_priors,
                    ).to(device)
                
                # Train
                metrics, history, weights = train_model(
                    model, x, adj, prior_matrices, link_data,
                    n_epochs=n_epochs, lr=lr, eval_every=eval_every
                )
                
                variant_results.append(metrics)
                all_histories.append(history)
                if weights is not None:
                    all_weights.append(weights)
                
                print(f"AUC={metrics['AUC']:.4f}", flush=True)
            
            # Compute statistics
            stats = {}
            for metric in ['AUC', 'AP', 'F1', 'Accuracy', 'Precision', 'Recall']:
                values = [r[metric] for r in variant_results]
                stats[metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'values': values
                }
            
            # Average training curves
            avg_history = {
                'epochs': all_histories[0]['epochs'],
                'val_auc_mean': [float(np.mean([h['val_auc'][i] for h in all_histories])) 
                               for i in range(len(all_histories[0]['epochs']))],
                'val_auc_std': [float(np.std([h['val_auc'][i] for h in all_histories])) 
                              for i in range(len(all_histories[0]['epochs']))],
            }
            
            # Average learned weights
            avg_weights = None
            if all_weights:
                avg_weights = np.mean(all_weights, axis=0).tolist()
            
            results[variant_name] = {
                'runs': variant_results,
                'statistics': stats,
                'training_curves': avg_history,
                'learned_weights': avg_weights,
            }
            
            print(f"  Final: AUC={stats['AUC']['mean']:.4f}±{stats['AUC']['std']:.4f}", flush=True)
            if avg_weights:
                print(f"  Learned weights: {[f'{w:.3f}' for w in avg_weights]}", flush=True)
        
        all_results[dataset] = results
    
    # Save results
    output_dir = project_root / 'results' / 'ablation_study'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f'ablation_results_{timestamp}.json'
    
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    latest_file = output_dir / 'ablation_results_latest.json'
    with open(latest_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print Summary
    print(f"\n{'=' * 80}", flush=True)
    print("ABLATION STUDY SUMMARY", flush=True)
    print(f"{'=' * 80}", flush=True)
    
    for dataset in datasets:
        print(f"\n{dataset}:", flush=True)
        print("-" * 80, flush=True)
        print(f"{'Variant':<30} {'AUC':>15} {'AP':>15} {'Learned Weights'}", flush=True)
        print("-" * 80, flush=True)
        
        results = all_results[dataset]
        base_auc = results['No Prior']['statistics']['AUC']['mean']
        
        for variant_name in variants.keys():
            stats = results[variant_name]['statistics']
            weights = results[variant_name]['learned_weights']
            auc_str = f"{stats['AUC']['mean']:.4f}±{stats['AUC']['std']:.4f}"
            ap_str = f"{stats['AP']['mean']:.4f}±{stats['AP']['std']:.4f}"
            weight_str = str([f'{w:.3f}' for w in weights]) if weights else "N/A"
            print(f"{variant_name:<30} {auc_str:>15} {ap_str:>15} {weight_str}", flush=True)
    
    # Print training curves
    print(f"\n{'=' * 80}", flush=True)
    print("TRAINING CURVES (AUC at different epochs)", flush=True)
    print(f"{'=' * 80}", flush=True)
    
    for dataset in datasets:
        print(f"\n{dataset}:", flush=True)
        results = all_results[dataset]
        epochs = results['No Prior']['training_curves']['epochs']
        
        header = f"{'Variant':<30}"
        for e in epochs:
            header += f" {'E'+str(e):>7}"
        print(header, flush=True)
        print("-" * (30 + 8 * len(epochs)), flush=True)
        
        for variant_name in variants.keys():
            curves = results[variant_name]['training_curves']
            row = f"{variant_name:<30}"
            for auc in curves['val_auc_mean']:
                row += f" {auc:>7.4f}"
            print(row, flush=True)
    
    # Print relative improvements
    print(f"\n{'=' * 80}", flush=True)
    print("RELATIVE IMPROVEMENT OVER BASE (No Prior)", flush=True)
    print(f"{'=' * 80}", flush=True)
    
    for dataset in datasets:
        print(f"\n{dataset}:", flush=True)
        results = all_results[dataset]
        base_auc = results['No Prior']['statistics']['AUC']['mean']
        
        for variant_name in variants.keys():
            if variant_name == 'No Prior':
                continue
            variant_auc = results[variant_name]['statistics']['AUC']['mean']
            improvement = (variant_auc - base_auc) / base_auc * 100
            print(f"  {variant_name}: {improvement:+.2f}%", flush=True)
    
    print(f"\nResults saved to: {output_file}", flush=True)
    
    return all_results


if __name__ == '__main__':
    results = run_ablation_study()
