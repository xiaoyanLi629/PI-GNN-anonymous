"""
Run Enhanced PI-GNN Model Experiments
=====================================

This script runs the enhanced PI-GNN model with all innovations:
1. Dynamic LPW (D-LPW): Input-adaptive prior weighting
2. Prior Distillation (PD): Soft supervision from priors
3. Enhanced Spatio-Temporal Modeling: Diffusion conv + Multi-scale attention
4. Theoretical Analysis: Convergence and alignment verification

Runs on all 4 datasets: METR-LA, PEMS-BAY (traffic), Cora, Citeseer (link prediction)
Each experiment runs 5 times for statistical significance.

Author: ICML 2026 Submission
"""

import sys
import os
from pathlib import Path
import time
import json
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
import warnings
import argparse
warnings.filterwarnings('ignore')

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

from universal_data_loader import UniversalDataLoader, MetricsCalculator
from pignn_enhanced import PIGNNEnhanced, PIGNNEnhancedForLink
from theoretical_analysis import EmpiricalVerification


class PIGNNExperimentRunner:
    """
    Runner for PI-GNN Enhanced experiments.
    """
    
    def __init__(self, output_dir: str = None, n_runs: int = 5):
        self.n_runs = n_runs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup output directory
        project_root = Path(__file__).parent.parent.parent
        if output_dir is None:
            output_base = project_root / 'results_pignn'
        else:
            output_base = Path(output_dir)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = output_base / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.output_dir / 'models'
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Data loader
        data_dir = project_root / 'data'
        self.data_loader = UniversalDataLoader(str(data_dir))
        
        # Results storage
        self.results = {
            'traffic': {},
            'link_prediction': {},
            'theoretical_analysis': {}
        }
        
        print("\n" + "=" * 70)
        print("PI-GNN ENHANCED MODEL EXPERIMENTS")
        print("=" * 70)
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Number of runs: {n_runs}")
        print(f"Device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"Output directory: {self.output_dir}")
    
    def run_all_experiments(self):
        """Run all experiments."""
        start_time = time.time()
        
        # Traffic prediction experiments
        print("\n" + "=" * 70)
        print("TRAFFIC PREDICTION EXPERIMENTS")
        print("=" * 70)
        
        for dataset in ['METR-LA', 'PEMS-BAY']:
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset} - {self.n_runs} runs")
            print(f"{'='*70}")
            self.results['traffic'][dataset] = self._run_traffic_experiments(dataset)
        
        # Link prediction experiments
        print("\n" + "=" * 70)
        print("LINK PREDICTION EXPERIMENTS")
        print("=" * 70)
        
        for dataset in ['Cora', 'Citeseer']:
            print(f"\n{'='*70}")
            print(f"Dataset: {dataset} - {self.n_runs} runs")
            print(f"{'='*70}")
            self.results['link_prediction'][dataset] = self._run_link_prediction_experiments(dataset)
        
        # Print summary
        self._print_summary()
        
        # Save results
        self._save_results()
        
        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"All experiments completed in {total_time/3600:.2f} hours")
        print(f"Results saved to: {self.output_dir}")
        print(f"{'='*70}")
        
        return self.results
    
    def _run_traffic_experiments(self, dataset: str) -> Dict[str, Any]:
        """Run traffic prediction experiments for a dataset."""
        # Load data
        print(f"\nLoading {dataset} data...")
        features, targets, adjacency = self.data_loader.load_traffic_data(dataset)
        data = self.data_loader.prepare_traffic_prediction_data()
        
        n_nodes = adjacency.shape[0]
        print(f"  Nodes: {n_nodes}, Samples: {features.shape[0]}")
        
        # Prepare prior matrices
        prior_matrices = self._prepare_traffic_priors(adjacency)
        n_priors = len(prior_matrices)
        print(f"  Priors: {n_priors}")
        
        # Run multiple times
        all_metrics = []
        all_weights = []
        
        for run in range(1, self.n_runs + 1):
            seed = 42 + run - 1
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
            
            print(f"\n  [Run {run}/{self.n_runs}] Seed={seed}")
            
            metrics, weights = self._train_traffic_model(
                data, prior_matrices, n_nodes, dataset, run
            )
            
            all_metrics.append(metrics)
            all_weights.append(weights)
            
            print(f"    MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R²={metrics['R2']:.4f}")
        
        # Compute statistics
        stats = self._compute_statistics(all_metrics)
        
        return {
            'runs': all_metrics,
            'statistics': stats,
            'weights': all_weights,
            'n_nodes': n_nodes,
            'n_priors': n_priors
        }
    
    def _prepare_traffic_priors(self, adjacency: np.ndarray) -> List[torch.Tensor]:
        """Prepare prior matrices for traffic prediction."""
        # Compute normalized adjacency
        def compute_norm_adj(adj):
            adj = sp.coo_matrix(adj)
            rowsum = np.array(adj.sum(1)).flatten()
            d_inv_sqrt = np.power(rowsum, -0.5)
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
            norm_adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
            return norm_adj.toarray()
        
        # Graph structure prior
        graph_prior = torch.FloatTensor(compute_norm_adj(adjacency)).to(self.device)
        
        priors = [graph_prior]
        
        # Spatial distance prior if coordinates available
        if self.data_loader.coordinates is not None:
            from scipy.spatial.distance import cdist
            coords = self.data_loader.coordinates
            distances = cdist(coords, coords)
            spatial_adj = np.exp(-distances)
            np.fill_diagonal(spatial_adj, 0)
            spatial_adj = spatial_adj / (spatial_adj.max() + 1e-8)
            spatial_prior = torch.FloatTensor(spatial_adj).to(self.device)
            priors.append(spatial_prior)
        
        return priors
    
    def _train_traffic_model(self, data: Dict, prior_matrices: List[torch.Tensor],
                             n_nodes: int, dataset: str, run: int) -> Tuple[Dict, Dict]:
        """Train PI-GNN Enhanced for traffic prediction."""
        time_steps = 12
        
        # Prepare data
        X_train = data['train_features'].reshape(-1, n_nodes, time_steps)
        y_train = data['train_targets'][:, :n_nodes]
        X_val = data['val_features'].reshape(-1, n_nodes, time_steps)
        y_val = data['val_targets'][:, :n_nodes]
        X_test = data['test_features'].reshape(-1, n_nodes, time_steps)
        y_test = data['test_targets'][:, :n_nodes]
        
        # Normalize
        x_mean, x_std = X_train.mean(), X_train.std() + 1e-8
        y_mean, y_std = y_train.mean(), y_train.std() + 1e-8
        
        X_train_norm = (X_train - x_mean) / x_std
        X_val_norm = (X_val - x_mean) / x_std
        X_test_norm = (X_test - x_mean) / x_std
        y_train_norm = (y_train - y_mean) / y_std
        y_val_norm = (y_val - y_mean) / y_std
        
        # Create model
        model = PIGNNEnhanced(
            n_nodes=n_nodes,
            in_steps=time_steps,
            hidden_dim=64,
            n_priors=len(prior_matrices),
            n_layers=3,
            max_diffusion_step=2,
            distill_weight=0.1,
            temporal_scales=[1, 4, 12]
        ).to(self.device)
        
        # Get base adjacency
        adj = prior_matrices[0]
        
        # DataLoaders
        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train_norm), torch.FloatTensor(y_train_norm)),
            batch_size=64, shuffle=True, num_workers=0, pin_memory=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val_norm), torch.FloatTensor(y_val_norm)),
            batch_size=64, num_workers=0, pin_memory=True
        )
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        best_state = None
        
        model.start_recording()
        
        for epoch in range(300):
            # Training
            model.train()
            train_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                
                pred, aux = model(batch_x, adj, prior_matrices)
                loss, loss_dict = model.compute_loss(pred, batch_y, adj, prior_matrices, aux)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss_dict['task_loss']
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    pred, _ = model(batch_x, adj, prior_matrices)
                    val_loss += F.l1_loss(pred, batch_y).item()
            
            val_loss /= len(val_loader)
            val_mae = val_loss * y_std
            scheduler.step(val_loss)
            
            if epoch % 20 == 0:
                weights = model.get_all_dlpw_weights()
                w0 = weights['layer_0'].detach().cpu().numpy()
                print(f"      Epoch {epoch:3d}: MAE={val_mae:.3f}, D-LPW={w0}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"      Early stopping at epoch {epoch}")
                    break
        
        model.stop_recording()
        
        # Load best model and evaluate
        model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        model.eval()
        
        # Test evaluation
        test_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_test_norm)),
            batch_size=64, num_workers=0
        )
        
        predictions = []
        with torch.no_grad():
            for (batch_x,) in test_loader:
                batch_x = batch_x.to(self.device)
                pred, _ = model(batch_x, adj, prior_matrices)
                predictions.append(pred.cpu().numpy())
        
        pred_norm = np.concatenate(predictions, axis=0)
        pred_final = pred_norm * y_std + y_mean
        
        metrics = MetricsCalculator.traffic_metrics(pred_final, y_test)
        
        # Get final weights
        final_weights = {k: v.detach().cpu().numpy().tolist() 
                        for k, v in model.get_all_dlpw_weights().items()}
        
        # Save model
        model_path = self.models_dir / f'pignn_{dataset.lower()}_run{run}.pt'
        torch.save({
            'model_state_dict': best_state,
            'metrics': metrics,
            'final_weights': final_weights,
            'normalization': {'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std}
        }, model_path)
        
        return metrics, final_weights
    
    def _run_link_prediction_experiments(self, dataset: str) -> Dict[str, Any]:
        """Run link prediction experiments for a dataset."""
        # Load data
        print(f"\nLoading {dataset} data...")
        features, adjacency, labels = self.data_loader.load_citation_data(dataset)
        data = self.data_loader.prepare_link_prediction_data()
        
        n_nodes = features.shape[0]
        n_features = features.shape[1]
        print(f"  Nodes: {n_nodes}, Features: {n_features}")
        
        # Prepare prior
        prior_matrices = self._prepare_link_priors(adjacency)
        n_priors = len(prior_matrices)
        print(f"  Priors: {n_priors}")
        
        # Run multiple times
        all_metrics = []
        all_weights = []
        
        for run in range(1, self.n_runs + 1):
            seed = 42 + run - 1
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
            
            print(f"\n  [Run {run}/{self.n_runs}] Seed={seed}")
            
            metrics, weights = self._train_link_model(
                data, features, adjacency, prior_matrices, dataset, run
            )
            
            all_metrics.append(metrics)
            all_weights.append(weights)
            
            print(f"    AUC={metrics['AUC']:.4f}, AP={metrics['AP']:.4f}, F1={metrics['F1']:.4f}")
        
        # Compute statistics
        stats = self._compute_statistics(all_metrics)
        
        return {
            'runs': all_metrics,
            'statistics': stats,
            'weights': all_weights,
            'n_nodes': n_nodes,
            'n_features': n_features,
            'n_priors': n_priors
        }
    
    def _prepare_link_priors(self, adjacency: np.ndarray) -> List[torch.Tensor]:
        """Prepare prior matrices for link prediction."""
        # Normalized adjacency
        adj = adjacency.copy()
        rowsum = adj.sum(axis=1)
        d_inv_sqrt = np.power(rowsum, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat = np.diag(d_inv_sqrt)
        norm_adj = d_mat @ adj @ d_mat
        
        graph_prior = torch.FloatTensor(norm_adj).to(self.device)
        
        return [graph_prior]
    
    def _train_link_model(self, data: Dict, features: np.ndarray, adjacency: np.ndarray,
                          prior_matrices: List[torch.Tensor], dataset: str, run: int) -> Tuple[Dict, Dict]:
        """Train PI-GNN Enhanced for link prediction."""
        from sklearn.preprocessing import StandardScaler
        
        n_nodes = features.shape[0]
        n_features = features.shape[1]
        
        # Normalize features
        scaler = StandardScaler()
        features_norm = scaler.fit_transform(features)
        x = torch.FloatTensor(features_norm).to(self.device)
        
        # Build edge index
        edge_src, edge_dst = np.where(adjacency > 0)
        edge_index = torch.LongTensor(np.stack([edge_src, edge_dst])).to(self.device)
        
        # Create model
        model = PIGNNEnhancedForLink(
            n_nodes=n_nodes,
            in_features=n_features,
            hidden_dim=128,
            embed_dim=64,
            n_priors=len(prior_matrices),
            n_layers=3,
            max_diffusion_step=2,
            distill_weight=0.1
        ).to(self.device)
        
        adj = prior_matrices[0]
        
        # Prepare training data
        train_pos = torch.LongTensor(data['train_pos']).T.to(self.device)
        train_neg = torch.LongTensor(data['train_neg']).T.to(self.device)
        train_edges = torch.cat([train_pos, train_neg], dim=1)
        train_labels = torch.cat([
            torch.ones(train_pos.size(1)),
            torch.zeros(train_neg.size(1))
        ]).to(self.device)
        
        val_pos = torch.LongTensor(data['val_pos']).T.to(self.device)
        val_neg = torch.LongTensor(data['val_neg']).T.to(self.device)
        val_edges = torch.cat([val_pos, val_neg], dim=1)
        val_labels = torch.cat([
            torch.ones(val_pos.size(1)),
            torch.zeros(val_neg.size(1))
        ]).to(self.device)
        
        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        criterion = nn.BCEWithLogitsLoss()
        
        best_val_auc = 0
        patience_counter = 0
        max_patience = 10
        best_state = None
        
        for epoch in range(300):
            model.train()
            optimizer.zero_grad()
            
            scores, aux = model(x, adj, prior_matrices, train_edges)
            loss = criterion(scores, train_labels)
            
            # Add distillation loss
            distill_loss = model.prior_distill.compute_distillation_loss(adj, prior_matrices)
            total_loss = loss + distill_loss
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_scores, _ = model(x, adj, prior_matrices, val_edges)
                val_probs = torch.sigmoid(val_scores).cpu().numpy()
                val_auc = roc_auc_score(val_labels.cpu().numpy(), val_probs)
            
            scheduler.step(val_auc)
            
            if epoch % 20 == 0:
                print(f"      Epoch {epoch:3d}: Val AUC={val_auc:.4f}")
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"      Early stopping at epoch {epoch}")
                    break
        
        # Load best model and evaluate
        model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        model.eval()
        
        # Test evaluation
        test_pos = torch.LongTensor(data['test_pos']).T.to(self.device)
        test_neg = torch.LongTensor(data['test_neg']).T.to(self.device)
        test_edges = torch.cat([test_pos, test_neg], dim=1)
        test_labels = np.concatenate([
            np.ones(len(data['test_pos'])),
            np.zeros(len(data['test_neg']))
        ])
        
        with torch.no_grad():
            test_scores, _ = model(x, adj, prior_matrices, test_edges)
            test_probs = torch.sigmoid(test_scores).cpu().numpy()
        
        metrics = MetricsCalculator.link_prediction_metrics(test_probs, test_labels)
        
        # Get final weights
        final_weights = {}
        for i, dlpw in enumerate(model.dlpw_modules):
            w = F.softmax(dlpw.base_logits, dim=0)
            final_weights[f'layer_{i}'] = w.detach().cpu().numpy().tolist()
        
        # Save model
        model_path = self.models_dir / f'pignn_{dataset.lower()}_run{run}.pt'
        torch.save({
            'model_state_dict': best_state,
            'metrics': metrics,
            'final_weights': final_weights
        }, model_path)
        
        return metrics, final_weights
    
    def _compute_statistics(self, metrics_list: List[Dict]) -> Dict[str, Dict[str, float]]:
        """Compute mean and std for metrics."""
        stats = {}
        keys = metrics_list[0].keys()
        
        for key in keys:
            values = [m[key] for m in metrics_list if isinstance(m.get(key), (int, float))]
            if values:
                stats[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values)
                }
        
        return stats
    
    def _print_summary(self):
        """Print experiment summary."""
        print("\n" + "=" * 70)
        print("SUMMARY (Mean ± Std)")
        print("=" * 70)
        
        # Traffic prediction
        print("\n--- Traffic Prediction ---")
        print(f"{'Dataset':<15} {'MAE':<15} {'RMSE':<15} {'R²':<15}")
        print("-" * 60)
        
        for dataset, results in self.results['traffic'].items():
            stats = results['statistics']
            mae = f"{stats['MAE']['mean']:.3f}±{stats['MAE']['std']:.3f}"
            rmse = f"{stats['RMSE']['mean']:.3f}±{stats['RMSE']['std']:.3f}"
            r2 = f"{stats['R2']['mean']:.3f}±{stats['R2']['std']:.3f}"
            print(f"{dataset:<15} {mae:<15} {rmse:<15} {r2:<15}")
        
        # Link prediction
        print("\n--- Link Prediction ---")
        print(f"{'Dataset':<15} {'AUC':<15} {'AP':<15} {'F1':<15}")
        print("-" * 60)
        
        for dataset, results in self.results['link_prediction'].items():
            stats = results['statistics']
            auc = f"{stats['AUC']['mean']:.4f}±{stats['AUC']['std']:.4f}"
            ap = f"{stats['AP']['mean']:.4f}±{stats['AP']['std']:.4f}"
            f1 = f"{stats['F1']['mean']:.4f}±{stats['F1']['std']:.4f}"
            print(f"{dataset:<15} {auc:<15} {ap:<15} {f1:<15}")
    
    def _save_results(self):
        """Save all results to JSON."""
        results_path = self.output_dir / 'pignn_results.json'
        
        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        
        with open(results_path, 'w') as f:
            json.dump(convert(self.results), f, indent=2)
        
        print(f"\nResults saved to: {results_path}")


def main():
    parser = argparse.ArgumentParser(description='Run PI-GNN Enhanced experiments')
    parser.add_argument('--n_runs', type=int, default=5, help='Number of runs per experiment')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    args = parser.parse_args()
    
    runner = PIGNNExperimentRunner(
        output_dir=args.output_dir,
        n_runs=args.n_runs
    )
    
    runner.run_all_experiments()


if __name__ == '__main__':
    main()

