"""
Hyperparameter Sensitivity Analysis for PI-GNN
==============================================

This script analyzes the sensitivity of PI-GNN to key hyperparameters:
1. Hidden dimension
2. Number of layers
3. Distillation weight
4. Learning rate

Author: ICML 2026 Submission
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'pignn' / 'src'))

import json
import numpy as np
from datetime import datetime
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple

warnings.filterwarnings('ignore')

from universal_data_loader import UniversalDataLoader
from pignn_enhanced import PIGNNEnhancedForLink

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}", flush=True)


def train_and_evaluate(model, x, adj, prior_matrices, data, n_epochs=100, lr=0.005):
    """Train and evaluate a model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    
    train_pos = torch.LongTensor(data['train_pos']).to(device)
    train_neg = torch.LongTensor(data['train_neg']).to(device)
    val_pos = torch.LongTensor(data['val_pos']).to(device)
    val_neg = torch.LongTensor(data['val_neg']).to(device)
    
    best_val_auc = 0
    best_val_ap = 0
    patience = 30
    patience_counter = 0
    
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        
        train_edges = torch.cat([train_pos, train_neg], dim=0).T
        scores, _ = model(x, adj, prior_matrices, train_edges)
        
        n_pos = train_pos.shape[0]
        labels = torch.cat([
            torch.ones(n_pos, device=device),
            torch.zeros(train_neg.shape[0], device=device)
        ])
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            val_edges = torch.cat([val_pos, val_neg], dim=0).T
            val_scores, _ = model(x, adj, prior_matrices, val_edges)
            val_probs = torch.sigmoid(val_scores).cpu().numpy()
            val_y = np.concatenate([
                np.ones(val_pos.shape[0]),
                np.zeros(val_neg.shape[0])
            ])
            val_auc = roc_auc_score(val_y, val_probs)
            val_ap = average_precision_score(val_y, val_probs)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_val_ap = val_ap
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                break
    
    return best_val_auc, best_val_ap


def run_sensitivity_analysis():
    print("=" * 70, flush=True)
    print("PI-GNN Hyperparameter Sensitivity Analysis", flush=True)
    print("=" * 70, flush=True)
    
    # Load data
    data_dir = project_root / 'data'
    loader = UniversalDataLoader(str(data_dir))
    
    datasets = ['Cora', 'Citeseer']
    results = {}
    
    for dataset in datasets:
        print(f"\n{'=' * 70}", flush=True)
        print(f"Dataset: {dataset}", flush=True)
        print(f"{'=' * 70}", flush=True)
        
        features, adjacency, labels = loader.load_citation_data(dataset)
        link_data = loader.prepare_link_prediction_data()
        
        n_nodes = features.shape[0]
        n_features = features.shape[1]
        
        # Prepare data
        scaler = StandardScaler()
        features_norm = scaler.fit_transform(features)
        x = torch.FloatTensor(features_norm).to(device)
        
        adj_dense = adjacency.toarray() if sp.issparse(adjacency) else adjacency
        rowsum = adj_dense.sum(axis=1)
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat = np.diag(d_inv_sqrt)
        norm_adj = d_mat @ adj_dense @ d_mat
        adj = torch.FloatTensor(norm_adj).to(device)
        
        prior_matrices = [adj.clone()]
        
        results[dataset] = {}
        
        # 1. Hidden Dimension Sensitivity
        print("\n--- Hidden Dimension Sensitivity ---", flush=True)
        hidden_dims = [32, 64, 128, 256]
        hidden_results = []
        
        for hidden_dim in hidden_dims:
            print(f"  hidden_dim={hidden_dim}...", end=' ', flush=True)
            
            torch.manual_seed(42)
            model = PIGNNEnhancedForLink(
                n_nodes=n_nodes,
                in_features=n_features,
                hidden_dim=hidden_dim,
                embed_dim=64,
                n_priors=1,
            ).to(device)
            
            auc, ap = train_and_evaluate(model, x, adj, prior_matrices, link_data)
            hidden_results.append({'hidden_dim': hidden_dim, 'AUC': auc, 'AP': ap})
            print(f"AUC={auc:.4f}", flush=True)
        
        results[dataset]['hidden_dim'] = hidden_results
        
        # 2. Number of Layers Sensitivity
        print("\n--- Number of Layers Sensitivity ---", flush=True)
        n_layers_list = [1, 2, 3, 4, 5]
        layer_results = []
        
        for n_layers in n_layers_list:
            print(f"  n_layers={n_layers}...", end=' ', flush=True)
            
            torch.manual_seed(42)
            model = PIGNNEnhancedForLink(
                n_nodes=n_nodes,
                in_features=n_features,
                hidden_dim=128,
                embed_dim=64,
                n_priors=1,
                n_layers=n_layers,
            ).to(device)
            
            auc, ap = train_and_evaluate(model, x, adj, prior_matrices, link_data)
            layer_results.append({'n_layers': n_layers, 'AUC': auc, 'AP': ap})
            print(f"AUC={auc:.4f}", flush=True)
        
        results[dataset]['n_layers'] = layer_results
        
        # 3. Distillation Weight Sensitivity
        print("\n--- Distillation Weight Sensitivity ---", flush=True)
        distill_weights = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
        distill_results = []
        
        for dw in distill_weights:
            print(f"  distill_weight={dw}...", end=' ', flush=True)
            
            torch.manual_seed(42)
            model = PIGNNEnhancedForLink(
                n_nodes=n_nodes,
                in_features=n_features,
                hidden_dim=128,
                embed_dim=64,
                n_priors=1,
                distill_weight=dw,
            ).to(device)
            
            auc, ap = train_and_evaluate(model, x, adj, prior_matrices, link_data)
            distill_results.append({'distill_weight': dw, 'AUC': auc, 'AP': ap})
            print(f"AUC={auc:.4f}", flush=True)
        
        results[dataset]['distill_weight'] = distill_results
        
        # 4. Learning Rate Sensitivity
        print("\n--- Learning Rate Sensitivity ---", flush=True)
        learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]
        lr_results = []
        
        for lr in learning_rates:
            print(f"  lr={lr}...", end=' ', flush=True)
            
            torch.manual_seed(42)
            model = PIGNNEnhancedForLink(
                n_nodes=n_nodes,
                in_features=n_features,
                hidden_dim=128,
                embed_dim=64,
                n_priors=1,
            ).to(device)
            
            auc, ap = train_and_evaluate(model, x, adj, prior_matrices, link_data, lr=lr)
            lr_results.append({'learning_rate': lr, 'AUC': auc, 'AP': ap})
            print(f"AUC={auc:.4f}", flush=True)
        
        results[dataset]['learning_rate'] = lr_results
    
    # Save results
    output_dir = project_root / 'results' / 'hyperparameter_sensitivity'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = output_dir / f'sensitivity_results_{timestamp}.json'
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    latest_file = output_dir / 'sensitivity_results_latest.json'
    with open(latest_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'=' * 70}", flush=True)
    print("Results saved to:", output_file, flush=True)
    
    # Print summary
    print(f"\n{'=' * 70}", flush=True)
    print("HYPERPARAMETER SENSITIVITY SUMMARY", flush=True)
    print(f"{'=' * 70}", flush=True)
    
    for dataset in datasets:
        print(f"\n{dataset}:", flush=True)
        
        # Find best for each hyperparameter
        for hp_name in ['hidden_dim', 'n_layers', 'distill_weight', 'learning_rate']:
            hp_results = results[dataset][hp_name]
            best = max(hp_results, key=lambda x: x['AUC'])
            param_key = list(best.keys())[0]
            print(f"  Best {hp_name}: {best[param_key]} (AUC={best['AUC']:.4f})", flush=True)
    
    return results


if __name__ == '__main__':
    results = run_sensitivity_analysis()

