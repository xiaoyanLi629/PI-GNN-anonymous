"""
Run All Baseline Models with Multiple Runs
==========================================

This script runs all baseline and SOTA models multiple times to compute
mean and standard deviation of metrics.

Features:
- Runs each model N times (default: 5) with different random seeds
- Computes mean ± std for all metrics
- Saves individual run results and aggregated statistics
- Supports both traffic prediction (METR-LA) and link prediction (Cora)
- Early stopping with patience=10

Author: ICML 2026 Submission
"""

import sys
import os
from pathlib import Path
from datetime import datetime
import json
import time
import argparse
from collections import defaultdict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

from universal_data_loader import UniversalDataLoader, MetricsCalculator

# Import baseline models
from baseline_models import (
    HistoricalAverage, VectorAutoRegression, SVRModel,
    LSTMModel, GRUModel,
    CommonNeighbors, AdamicAdar, JaccardCoefficient,
    Node2VecMLP, GAE, VGAE, SEAL, NCN
)

# Import official/corrected traffic prediction models
from official_baselines import (
    OfficialDCRNN, OfficialAGCRN, OfficialMTGNN, OfficialA3TGCN,
    CorrectedSTGCN, CorrectedGraphWaveNet, adj_to_edge_index, train_official_model
)

# Import SOTA 2024 models (for link prediction)
from sota_models_2024 import BUDDY, NeoGNN, NCNC


# =============================================================================
# Utility Functions
# =============================================================================

def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_model(model, name, task, output_dir, run_id, extra_info=None):
    """Save a trained model to disk."""
    if output_dir is None:
        return None
    
    models_dir = output_dir / 'models' / task
    models_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = models_dir / f'{name.lower().replace("-", "_")}_run{run_id}.pt'
    
    save_dict = {
        'model_state_dict': model.state_dict() if hasattr(model, 'state_dict') else None,
        'model_name': name,
        'task': task,
        'run_id': run_id,
    }
    
    if extra_info:
        save_dict.update(extra_info)
    
    torch.save(save_dict, model_path)
    return str(model_path)


def compute_link_metrics(y_true, y_pred_prob, threshold=0.5):
    """Compute comprehensive link prediction metrics."""
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, f1_score, 
        accuracy_score, precision_score, recall_score
    )
    
    auc = roc_auc_score(y_true, y_pred_prob)
    ap = average_precision_score(y_true, y_pred_prob)
    
    y_pred_binary = (y_pred_prob >= threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred_binary)
    f1 = f1_score(y_true, y_pred_binary)
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    
    n_pos = (y_true == 1).sum()
    sorted_indices = np.argsort(-y_pred_prob)
    sorted_labels = y_true[sorted_indices]
    
    hits_at_10 = sorted_labels[:10].sum() / min(10, n_pos) if n_pos > 0 else 0
    hits_at_20 = sorted_labels[:20].sum() / min(20, n_pos) if n_pos > 0 else 0
    hits_at_50 = sorted_labels[:50].sum() / min(50, n_pos) if n_pos > 0 else 0
    hits_at_100 = sorted_labels[:100].sum() / min(100, n_pos) if n_pos > 0 else 0
    
    pos_ranks = np.where(sorted_labels == 1)[0] + 1
    mrr = (1.0 / pos_ranks).mean() if len(pos_ranks) > 0 else 0
    
    return {
        'AUC': float(auc),
        'AP': float(ap),
        'F1': float(f1),
        'Accuracy': float(acc),
        'Precision': float(precision),
        'Recall': float(recall),
        'Hits@10': float(hits_at_10),
        'Hits@20': float(hits_at_20),
        'Hits@50': float(hits_at_50),
        'Hits@100': float(hits_at_100),
        'MRR': float(mrr)
    }


def aggregate_results(all_runs_results):
    """Aggregate results from multiple runs to compute mean and std."""
    aggregated = {}
    
    for model_name, runs in all_runs_results.items():
        if not runs or 'error' in runs[0]:
            aggregated[model_name] = runs[0] if runs else {'error': 'No results'}
            continue
        
        # Collect all metric values
        metric_values = defaultdict(list)
        for run in runs:
            for key, value in run.items():
                if isinstance(value, (int, float)) and key not in ['epochs', 'time', 'run_id']:
                    metric_values[key].append(value)
        
        # Compute mean and std
        model_stats = {}
        for metric, values in metric_values.items():
            values = np.array(values)
            model_stats[f'{metric}_mean'] = float(np.mean(values))
            model_stats[f'{metric}_std'] = float(np.std(values))
        
        # Add average epochs and time
        epochs_list = [r.get('epochs', 0) for r in runs if 'epochs' in r]
        time_list = [r.get('time', 0) for r in runs if 'time' in r]
        if epochs_list:
            model_stats['epochs_mean'] = float(np.mean(epochs_list))
        if time_list:
            model_stats['time_mean'] = float(np.mean(time_list))
        
        model_stats['n_runs'] = len(runs)
        aggregated[model_name] = model_stats
    
    return aggregated


# =============================================================================
# Training Functions
# =============================================================================

def train_traffic_model(model, X_train, y_train, X_val, y_val, adj,
                        device='cuda', epochs=200, batch_size=64, lr=0.001,
                        patience=10, needs_adj=True):
    """Train a traffic prediction model with early stopping."""
    
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)
    adj_t = torch.FloatTensor(adj).to(device)
    
    if y_train_t.dim() == 3:
        y_train_t = y_train_t[:, :, 0]
    if y_val_t.dim() == 3:
        y_val_t = y_val_t[:, :, 0]
    
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    n_batches = (len(X_train_t) + batch_size - 1) // batch_size
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train_t))
        train_loss = 0
        
        for i in range(n_batches):
            idx = perm[i*batch_size:(i+1)*batch_size]
            x_batch = X_train_t[idx]
            y_batch = y_train_t[idx]
            
            optimizer.zero_grad()
            
            if needs_adj:
                pred = model(x_batch, adj_t)
            else:
                pred = model(x_batch)
            
            if pred.shape != y_batch.shape:
                pred = pred.view_as(y_batch)
            
            loss = F.mse_loss(pred, y_batch) + 0.1 * F.l1_loss(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= n_batches
        scheduler.step()
        
        # Validation (batched)
        model.eval()
        val_preds = []
        n_val_batches = (len(X_val_t) + batch_size - 1) // batch_size
        with torch.no_grad():
            for j in range(n_val_batches):
                val_x = X_val_t[j*batch_size:(j+1)*batch_size]
                if needs_adj:
                    val_p = model(val_x, adj_t)
                else:
                    val_p = model(val_x)
                val_preds.append(val_p)
            val_pred = torch.cat(val_preds, dim=0)
            
            if val_pred.shape != y_val_t.shape:
                val_pred = val_pred.view_as(y_val_t)
            
            val_loss = F.l1_loss(val_pred, y_val_t).item()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    training_time = time.time() - start_time
    
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    return model, epoch + 1, training_time


def train_link_model(model, features, adj, train_pos, train_neg, val_pos, val_neg,
                     device='cuda', epochs=200, lr=0.01, patience=10, 
                     model_name='Model', needs_transpose=False):
    """Train a link prediction model with early stopping."""
    
    x = torch.FloatTensor(features).to(device)
    adj_t = torch.FloatTensor(adj).to(device)
    
    train_edges = np.vstack([train_pos, train_neg])
    train_labels = np.concatenate([np.ones(len(train_pos)), np.zeros(len(train_neg))])
    
    val_edges = np.vstack([val_pos, val_neg])
    val_labels = np.concatenate([np.ones(len(val_pos)), np.zeros(len(val_neg))])
    
    if needs_transpose:
        train_edges_t = torch.LongTensor(train_edges.T).to(device)
        val_edges_t = torch.LongTensor(val_edges.T).to(device)
    else:
        train_edges_t = torch.LongTensor(train_edges).to(device)
        val_edges_t = torch.LongTensor(val_edges).to(device)
    
    train_labels_t = torch.FloatTensor(train_labels).to(device)
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    best_val_auc = 0
    best_state = None
    patience_counter = 0
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        if model_name == 'VGAE':
            pred, mu, logvar = model(x, adj_t, train_edges_t)
            loss = F.binary_cross_entropy_with_logits(pred, train_labels_t)
            loss = loss + 0.01 * model.kl_loss(mu, logvar)
        else:
            pred = model(x, adj_t, train_edges_t)
            loss = F.binary_cross_entropy_with_logits(pred, train_labels_t)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            if model_name == 'VGAE':
                val_pred, _, _ = model(x, adj_t, val_edges_t)
            else:
                val_pred = model(x, adj_t, val_edges_t)
            
            val_pred_np = torch.sigmoid(val_pred).cpu().numpy()
            
            from sklearn.metrics import roc_auc_score
            val_auc = roc_auc_score(val_labels, val_pred_np)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    training_time = time.time() - start_time
    
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    return model, epoch + 1, training_time


# =============================================================================
# Experiment Functions
# =============================================================================

def run_single_traffic_experiment(data_loader, device, seed, output_dir, run_id, dataset='METR-LA'):
    """Run a single traffic prediction experiment."""
    set_seed(seed)
    torch.cuda.empty_cache()
    
    print(f"\n  [Run {run_id}] Seed={seed}")
    
    # Load data
    features, targets, adj = data_loader.load_traffic_data(dataset)
    
    mean, std = features.mean(), features.std()
    features = (features - mean) / std
    targets = (targets - mean) / std
    
    n_samples = len(features)
    train_idx = int(n_samples * 0.7)
    val_idx = int(n_samples * 0.85)
    
    X_train, y_train = features[:train_idx], targets[:train_idx, :, 0]
    X_val, y_val = features[train_idx:val_idx], targets[train_idx:val_idx, :, 0]
    X_test, y_test = features[val_idx:], targets[val_idx:, :, 0]
    
    n_nodes = adj.shape[0]
    time_steps = X_train.shape[2]
    
    results = {}
    
    # Define all models (name, model_fn, needs_adj, is_nn, batch_size, use_edge_index)
    # use_edge_index: True for official torch_geometric_temporal models
    all_models = [
        # Statistical (no training needed, same result each run)
        ('HA', None, False, False, 64, False),
        ('VAR', None, False, False, 64, False),
        # Deep Learning (no adj)
        ('LSTM', lambda: LSTMModel(n_nodes, hidden_dim=64, n_layers=2), False, True, 64, False),
        ('GRU', lambda: GRUModel(n_nodes, hidden_dim=64, n_layers=2), False, True, 64, False),
        # Official implementations from torch_geometric_temporal
        ('DCRNN', lambda: OfficialDCRNN(n_nodes, time_steps, hidden_dim=64), True, True, 32, True),
        ('AGCRN', lambda: OfficialAGCRN(n_nodes, time_steps, hidden_dim=64), True, True, 32, True),
        ('MTGNN', lambda: OfficialMTGNN(n_nodes, time_steps, hidden_dim=32), True, True, 32, True),
        ('A3TGCN', lambda: OfficialA3TGCN(n_nodes, time_steps, hidden_dim=64), True, True, 32, True),
        # Corrected implementations (following original papers)
        ('STGCN', lambda: CorrectedSTGCN(n_nodes, time_steps, hidden_dim=64, n_blocks=2), True, True, 32, False),
        ('GraphWaveNet', lambda: CorrectedGraphWaveNet(n_nodes, time_steps, hidden_dim=32, n_layers=6), True, True, 32, False),
    ]
    
    total_models = len(all_models)
    print(f"  Total models to run: {total_models}")
    
    # Prepare edge_index for official models
    adj_t = torch.FloatTensor(adj)
    edge_index, edge_weight = adj_to_edge_index(adj_t)
    
    for idx, (name, model_fn, needs_adj, is_nn, batch_size, use_edge_index) in enumerate(all_models, 1):
        print(f"    [{idx}/{total_models}] {name}...", end=" ", flush=True)
        try:
            if name == 'HA':
                ha = HistoricalAverage()
                ha.fit(X_train, y_train)
                pred = ha.predict(X_test)
                if pred.shape != y_test.shape:
                    pred = np.tile(y_train.mean(axis=0), (len(y_test), 1))
                metrics = MetricsCalculator.traffic_metrics(pred * std + mean, y_test * std + mean)
                
            elif name == 'VAR':
                var = VectorAutoRegression()
                var.fit(X_train, y_train)
                pred = var.predict(X_test)
                metrics = MetricsCalculator.traffic_metrics(pred * std + mean, y_test * std + mean)
                
            else:
                model = model_fn()
                
                if use_edge_index:
                    # Use official training function for edge_index models
                    result = train_official_model(
                        model, X_train, y_train, X_val, y_val, adj,
                        device=device, epochs=200, batch_size=batch_size, lr=0.001,
                        patience=10
                    )
                    model = result['model']
                    epochs = len(result['history']['train_loss'])
                    train_time = 0  # Not tracked in official trainer
                else:
                    model, epochs, train_time = train_traffic_model(
                        model, X_train, y_train, X_val, y_val, adj,
                        device=device, epochs=200, batch_size=batch_size, lr=0.001,
                        patience=10, needs_adj=needs_adj
                    )
                
                # Test
                model.eval()
                X_test_t = torch.FloatTensor(X_test).to(device)
                adj_t_device = torch.FloatTensor(adj).to(device)
                edge_index_device = edge_index.to(device)
                edge_weight_device = edge_weight.to(device) if edge_weight is not None else None
                
                test_preds = []
                with torch.no_grad():
                    for j in range(0, len(X_test_t), 64):
                        batch = X_test_t[j:j+64]
                        if use_edge_index:
                            test_preds.append(model(batch, edge_index_device, edge_weight_device).cpu())
                        elif needs_adj:
                            test_preds.append(model(batch, adj_t_device).cpu())
                        else:
                            test_preds.append(model(batch).cpu())
                    pred = torch.cat(test_preds, dim=0).numpy()
                
                metrics = MetricsCalculator.traffic_metrics(pred * std + mean, y_test * std + mean)
                metrics['epochs'] = epochs
                metrics['time'] = train_time
                
                # Save model
                if output_dir and is_nn:
                    save_model(model, name, 'traffic', output_dir, run_id,
                              {'n_nodes': n_nodes, 'time_steps': time_steps, 'mean': float(mean), 'std': float(std)})
                
                del model
                torch.cuda.empty_cache()
            
            metrics['run_id'] = run_id
            results[name] = metrics
            print(f"MAE={metrics['MAE']:.4f}", flush=True)
            
        except Exception as e:
            print(f"Error - {str(e)[:50]}", flush=True)
            results[name] = {'error': str(e), 'run_id': run_id}
    
    return results


def run_single_link_experiment(data_loader, device, seed, output_dir, run_id, dataset='Cora'):
    """Run a single link prediction experiment."""
    set_seed(seed)
    torch.cuda.empty_cache()
    
    print(f"\n  [Run {run_id}] Seed={seed}")
    
    # Load data
    features, adj, labels = data_loader.load_citation_data(dataset)
    link_data = data_loader.prepare_link_prediction_data()
    
    n_nodes, n_features = features.shape
    
    test_edges = np.vstack([link_data['test_pos'], link_data['test_neg']])
    test_labels = np.concatenate([np.ones(len(link_data['test_pos'])), 
                                   np.zeros(len(link_data['test_neg']))])
    
    results = {}
    
    # Heuristic models (same result each run)
    heuristic_models = [
        ('CommonNeighbors', CommonNeighbors()),
        ('AdamicAdar', AdamicAdar()),
        ('Jaccard', JaccardCoefficient()),
    ]
    
    for idx, (name, model) in enumerate(heuristic_models, 1):
        print(f"    [{idx}/10] {name}...", end=" ", flush=True)
        try:
            model.fit(adj)
            pred = model.predict(test_edges)
            metrics = compute_link_metrics(test_labels, pred)
            metrics['run_id'] = run_id
            results[name] = metrics
            print(f"AUC={metrics['AUC']:.4f}", flush=True)
        except Exception as e:
            print(f"Error - {str(e)[:50]}", flush=True)
            results[name] = {'error': str(e), 'run_id': run_id}
    
    # Neural models
    neural_models = [
        ('GAE', lambda: GAE(n_features, hidden_dim=128, embed_dim=64), False),
        ('VGAE', lambda: VGAE(n_features, hidden_dim=128, embed_dim=64), False),
        ('SEAL', lambda: SEAL(n_features, hidden_dim=128, embed_dim=64), False),
        ('NCN', lambda: NCN(n_features, hidden_dim=128, embed_dim=64), False),
        ('BUDDY', lambda: BUDDY(n_features, hidden_dim=128, embed_dim=64), True),
        ('Neo-GNN', lambda: NeoGNN(n_features, hidden_dim=128, embed_dim=64), True),
        ('NCNC', lambda: NCNC(n_features, hidden_dim=128, embed_dim=64), True),
    ]
    
    for idx, (name, model_fn, needs_transpose) in enumerate(neural_models, 4):
        print(f"    [{idx}/10] {name}...", end=" ", flush=True)
        try:
            model = model_fn()
            
            model, epochs, train_time = train_link_model(
                model, features, adj,
                link_data['train_pos'], link_data['train_neg'],
                link_data['val_pos'], link_data['val_neg'],
                device=device, epochs=200, lr=0.01, patience=10,
                model_name=name, needs_transpose=needs_transpose
            )
            
            # Test
            model.eval()
            x = torch.FloatTensor(features).to(device)
            adj_t = torch.FloatTensor(adj).to(device)
            
            if needs_transpose:
                test_edges_t = torch.LongTensor(test_edges.T).to(device)
            else:
                test_edges_t = torch.LongTensor(test_edges).to(device)
            
            with torch.no_grad():
                if name == 'VGAE':
                    pred, _, _ = model(x, adj_t, test_edges_t)
                else:
                    pred = model(x, adj_t, test_edges_t)
                pred = torch.sigmoid(pred).cpu().numpy()
            
            metrics = compute_link_metrics(test_labels, pred)
            metrics['epochs'] = epochs
            metrics['time'] = train_time
            metrics['run_id'] = run_id
            
            # Save model
            if output_dir:
                save_model(model, name, 'link', output_dir, run_id,
                          {'n_nodes': n_nodes, 'n_features': n_features})
            
            results[name] = metrics
            print(f"AUC={metrics['AUC']:.4f}", flush=True)
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Error - {str(e)[:50]}", flush=True)
            results[name] = {'error': str(e), 'run_id': run_id}
    
    return results


def run_all_experiments(n_runs=5, device='cuda', output_dir=None):
    """Run all experiments multiple times on all datasets."""
    
    # Load data loader
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data'
    data_loader = UniversalDataLoader(str(data_dir))
    
    # Seeds for reproducibility
    seeds = [42, 123, 456, 789, 1024][:n_runs]
    
    # All datasets
    traffic_datasets = ['METR-LA', 'PEMS-BAY']
    link_datasets = ['Cora', 'Citeseer']
    
    all_results = {}
    
    # Traffic Prediction on all datasets
    for dataset in traffic_datasets:
        key = f'traffic_{dataset}'
        all_results[key] = {'runs': defaultdict(list), 'aggregated': {}}
        
        print("\n" + "=" * 70)
        print(f"TRAFFIC PREDICTION ({dataset}) - {n_runs} runs")
        print("=" * 70)
        
        for run_id, seed in enumerate(seeds, 1):
            try:
                run_results = run_single_traffic_experiment(
                    data_loader, device, seed, output_dir, run_id, dataset
                )
                for model_name, metrics in run_results.items():
                    all_results[key]['runs'][model_name].append(metrics)
            except Exception as e:
                print(f"  Error on {dataset} run {run_id}: {e}")
        
        all_results[key]['aggregated'] = aggregate_results(
            dict(all_results[key]['runs'])
        )
    
    # Link Prediction on all datasets
    for dataset in link_datasets:
        key = f'link_{dataset}'
        all_results[key] = {'runs': defaultdict(list), 'aggregated': {}}
        
        print("\n" + "=" * 70)
        print(f"LINK PREDICTION ({dataset}) - {n_runs} runs")
        print("=" * 70)
        
        for run_id, seed in enumerate(seeds, 1):
            try:
                run_results = run_single_link_experiment(
                    data_loader, device, seed, output_dir, run_id, dataset
                )
                for model_name, metrics in run_results.items():
                    all_results[key]['runs'][model_name].append(metrics)
            except Exception as e:
                print(f"  Error on {dataset} run {run_id}: {e}")
        
        all_results[key]['aggregated'] = aggregate_results(
            dict(all_results[key]['runs'])
        )
    
    return all_results


def print_summary(results):
    """Print summary of results."""
    print("\n" + "=" * 70)
    print("SUMMARY (Mean ± Std)")
    print("=" * 70)
    
    # Traffic datasets
    for key in results:
        if key.startswith('traffic_'):
            dataset = key.replace('traffic_', '')
            print(f"\n--- Traffic Prediction ({dataset}) ---")
            print(f"{'Model':<15} {'MAE':>15} {'RMSE':>15} {'R2':>12}")
            print("-" * 60)
            
            traffic_agg = results[key]['aggregated']
            sorted_models = sorted(traffic_agg.items(), key=lambda x: x[1].get('MAE_mean', 999))
            
            for name, metrics in sorted_models:
                if 'error' not in metrics and 'MAE_mean' in metrics:
                    mae = f"{metrics['MAE_mean']:.3f}±{metrics['MAE_std']:.3f}"
                    rmse = f"{metrics['RMSE_mean']:.3f}±{metrics['RMSE_std']:.3f}"
                    r2 = f"{metrics['R2_mean']:.3f}±{metrics['R2_std']:.3f}"
                    print(f"{name:<15} {mae:>15} {rmse:>15} {r2:>12}")
    
    # Link datasets
    for key in results:
        if key.startswith('link_'):
            dataset = key.replace('link_', '')
            print(f"\n--- Link Prediction ({dataset}) ---")
            print(f"{'Model':<15} {'AUC':>15} {'AP':>15} {'F1':>15}")
            print("-" * 65)
            
            link_agg = results[key]['aggregated']
            sorted_models = sorted(link_agg.items(), key=lambda x: -x[1].get('AUC_mean', 0))
            
            for name, metrics in sorted_models:
                if 'error' not in metrics and 'AUC_mean' in metrics:
                    auc = f"{metrics['AUC_mean']:.4f}±{metrics['AUC_std']:.4f}"
                    ap = f"{metrics['AP_mean']:.4f}±{metrics['AP_std']:.4f}"
                    f1 = f"{metrics['F1_mean']:.4f}±{metrics['F1_std']:.4f}"
                    print(f"{name:<15} {auc:>15} {ap:>15} {f1:>15}")


def main():
    parser = argparse.ArgumentParser(description='Run Baseline Experiments')
    parser.add_argument('--n_runs', type=int, default=5, help='Number of runs')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()
    
    print("=" * 70)
    print("BASELINE MODEL EXPERIMENTS")
    print("=" * 70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Number of runs: {args.n_runs}")
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Setup output directory
    project_root = Path(__file__).parent.parent.parent
    output_dir = project_root / 'results_baselines' / datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Run experiments
    results = run_all_experiments(n_runs=args.n_runs, device=device, output_dir=output_dir)
    
    # Convert defaultdict to dict for JSON serialization
    results_serializable = {}
    for key, value in results.items():
        results_serializable[key] = {
            'runs': {k: list(v) for k, v in value['runs'].items()},
            'aggregated': value['aggregated']
        }
    
    # Save results
    results_file = output_dir / 'baseline_results.json'
    with open(results_file, 'w') as f:
        json.dump(results_serializable, f, indent=2, default=str)
    print(f"\nResults saved to: {results_file}")
    
    # Print summary
    print_summary(results)
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
