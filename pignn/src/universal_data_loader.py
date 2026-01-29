"""
Universal Data Loader for Multiple Domains

Supports:
1. Traffic Prediction: METR-LA, PEMS-BAY
2. Link Prediction: Cora, Citeseer, Pubmed

All datasets use REAL data, no synthetic/simulated data.

Author: ICML 2026 Submission
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import pickle


@dataclass
class DatasetInfo:
    """Information about a loaded dataset."""
    name: str
    n_nodes: int
    n_features: int
    n_edges: int
    task_type: str  # 'node_regression', 'link_prediction', 'node_classification'
    has_spatial: bool
    has_temporal: bool
    prior_available: bool


class UniversalDataLoader:
    """
    Universal data loader supporting multiple domains and datasets.
    All methods load REAL data from downloaded files.
    """
    
    SUPPORTED_DATASETS = {
        # Traffic datasets
        'METR-LA': {
            'type': 'traffic',
            'n_nodes': 207,
            'task': 'node_regression'
        },
        'PEMS-BAY': {
            'type': 'traffic',
            'n_nodes': 325,
            'task': 'node_regression'
        },
        # Citation datasets
        'Cora': {
            'type': 'citation',
            'n_nodes': 2708,
            'n_features': 1433,
            'n_classes': 7,
            'task': 'link_prediction'
        },
        'Citeseer': {
            'type': 'citation',
            'n_nodes': 3312,
            'n_features': 3703,
            'n_classes': 6,
            'task': 'link_prediction'
        }
    }
    
    def __init__(self, data_dir: str = './data'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Loaded data storage
        self.features = None
        self.targets = None
        self.adjacency = None
        self.coordinates = None
        self.dataset_info = None
    
    # =========================================================================
    # Traffic Data Loading (METR-LA, PEMS-BAY) - REAL DATA
    # =========================================================================
    
    def load_traffic_data(self, dataset_name: str = 'METR-LA',
                          seq_len: int = 12,
                          pred_len: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load REAL traffic prediction dataset.
        
        Args:
            dataset_name: 'METR-LA' or 'PEMS-BAY'
            seq_len: Input sequence length
            pred_len: Prediction horizon
            
        Returns:
            features: (n_samples, n_nodes, seq_len)
            targets: (n_samples, n_nodes, pred_len)  
            adjacency: (n_nodes, n_nodes) road network adjacency
        """
        print(f"Loading {dataset_name} traffic dataset (REAL DATA)...")
        
        data_path = self.data_dir / 'traffic' / dataset_name
        
        # Check if data exists
        traffic_file = data_path / 'traffic_data.npy'
        adj_file = data_path / 'adj_mx.npy'
        
        if not traffic_file.exists():
            raise FileNotFoundError(
                f"Traffic data not found at {traffic_file}. "
                f"Please run the data download script first."
            )
        
        # Load REAL traffic data
        traffic_data = np.load(traffic_file)  # (n_timesteps, n_nodes)
        print(f"  Loaded traffic data: {traffic_data.shape}")
        
        # Load adjacency matrix
        if adj_file.exists():
            adjacency = np.load(adj_file)
        else:
            # Try pickle format (METR-LA original format)
            pkl_file = data_path / 'adj_mx.pkl'
            if pkl_file.exists():
                with open(pkl_file, 'rb') as f:
                    sensor_ids, sensor_id_to_ind, adjacency = pickle.load(f, encoding='latin1')
            else:
                raise FileNotFoundError(f"Adjacency matrix not found for {dataset_name}")
        
        print(f"  Loaded adjacency: {adjacency.shape}")
        
        # Create sequences
        n_timesteps, n_nodes = traffic_data.shape
        n_samples = n_timesteps - seq_len - pred_len + 1
        
        features = np.zeros((n_samples, n_nodes, seq_len), dtype=np.float32)
        targets = np.zeros((n_samples, n_nodes, pred_len), dtype=np.float32)
        
        for i in range(n_samples):
            features[i] = traffic_data[i:i+seq_len].T
            targets[i] = traffic_data[i+seq_len:i+seq_len+pred_len].T
        
        # Load coordinates if available
        coord_file = data_path / 'coordinates.npy'
        if coord_file.exists():
            self.coordinates = np.load(coord_file)
        else:
            # Generate from distances if available
            dist_file = data_path / 'distances.csv'
            if dist_file.exists():
                self.coordinates = self._estimate_coordinates_from_distances(dist_file, n_nodes)
            else:
                self.coordinates = None
        
        self.features = features
        self.targets = targets
        self.adjacency = adjacency.astype(np.float32)
        
        self.dataset_info = DatasetInfo(
            name=dataset_name,
            n_nodes=n_nodes,
            n_features=seq_len,
            n_edges=int((adjacency > 0).sum()),
            task_type='node_regression',
            has_spatial=True,
            has_temporal=True,
            prior_available=True
        )
        
        print(f"  Created {n_samples} samples")
        print(f"  Feature shape: {features.shape}")
        print(f"  Adjacency edges: {self.dataset_info.n_edges}")
        
        return features, targets, self.adjacency
    
    def _estimate_coordinates_from_distances(self, dist_file: Path, 
                                             n_nodes: int) -> np.ndarray:
        """Estimate 2D coordinates from distance matrix using MDS."""
        try:
            from sklearn.manifold import MDS
            
            # Load distances
            df = pd.read_csv(dist_file)
            
            # Create distance matrix
            dist_matrix = np.full((n_nodes, n_nodes), np.inf)
            np.fill_diagonal(dist_matrix, 0)
            
            for _, row in df.iterrows():
                i, j = int(row['from']), int(row['to'])
                if i < n_nodes and j < n_nodes:
                    dist_matrix[i, j] = row['cost']
                    dist_matrix[j, i] = row['cost']
            
            # Replace inf with max distance
            max_dist = dist_matrix[dist_matrix < np.inf].max()
            dist_matrix[dist_matrix == np.inf] = max_dist * 2
            
            # Apply MDS
            mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
            coords = mds.fit_transform(dist_matrix)
            
            return coords.astype(np.float32)
            
        except Exception as e:
            print(f"  Warning: Could not estimate coordinates: {e}")
            return None
    
    # =========================================================================
    # Citation Network Loading (Cora, Citeseer) - REAL DATA
    # =========================================================================
    
    def load_citation_data(self, dataset_name: str = 'Cora',
                           train_ratio: float = 0.6,
                           val_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load REAL citation network dataset for link prediction.
        
        Args:
            dataset_name: 'Cora' or 'Citeseer'
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            
        Returns:
            features: (n_nodes, n_features) node feature matrix
            adjacency: (n_nodes, n_nodes) citation adjacency
            labels: (n_nodes,) node labels
        """
        print(f"Loading {dataset_name} citation network (REAL DATA)...")
        
        data_path = self.data_dir / 'citation' / dataset_name
        
        # Check if processed data exists
        features_file = data_path / 'features.npy'
        adj_file = data_path / 'adjacency.npy'
        labels_file = data_path / 'labels.npy'
        
        if not features_file.exists():
            raise FileNotFoundError(
                f"Citation data not found at {data_path}. "
                f"Please run the data download script first."
            )
        
        # Load REAL data
        features = np.load(features_file)
        adjacency = np.load(adj_file)
        labels = np.load(labels_file)
        
        print(f"  Loaded features: {features.shape}")
        print(f"  Loaded adjacency: {adjacency.shape}")
        print(f"  Loaded labels: {labels.shape}, {len(np.unique(labels))} classes")
        
        # Normalize features
        row_sums = features.sum(axis=1, keepdims=True)
        features = features / (row_sums + 1e-8)
        
        self.features = features.astype(np.float32)
        self.adjacency = adjacency.astype(np.float32)
        self.targets = labels
        
        self.dataset_info = DatasetInfo(
            name=dataset_name,
            n_nodes=features.shape[0],
            n_features=features.shape[1],
            n_edges=int(adjacency.sum() / 2),
            task_type='link_prediction',
            has_spatial=False,
            has_temporal=False,
            prior_available=True
        )
        
        print(f"  Edges: {self.dataset_info.n_edges}")
        
        return self.features, self.adjacency, labels
    
    # =========================================================================
    # Link Prediction Data Preparation
    # =========================================================================
    
    def prepare_link_prediction_data(self, 
                                     train_ratio: float = 0.8,
                                     neg_ratio: float = 1.0) -> Dict[str, np.ndarray]:
        """
        Prepare data for link prediction task.
        
        Args:
            train_ratio: Ratio of edges for training
            neg_ratio: Ratio of negative samples to positive
            
        Returns:
            Dictionary with train/val/test edge splits
        """
        if self.adjacency is None:
            raise ValueError("Load data first!")
        
        # Get positive edges
        pos_edges = np.array(np.where(self.adjacency > 0)).T
        n_pos = len(pos_edges)
        
        print(f"  Total positive edges: {n_pos}")
        
        # Shuffle edges
        np.random.seed(42)
        np.random.shuffle(pos_edges)
        
        # Split edges
        n_train = int(n_pos * train_ratio)
        n_val = int(n_pos * (1 - train_ratio) / 2)
        
        train_pos = pos_edges[:n_train]
        val_pos = pos_edges[n_train:n_train+n_val]
        test_pos = pos_edges[n_train+n_val:]
        
        # Generate negative samples
        n_nodes = self.adjacency.shape[0]
        
        def sample_negatives(n_samples):
            neg_edges = []
            attempts = 0
            max_attempts = n_samples * 10
            while len(neg_edges) < n_samples and attempts < max_attempts:
                i, j = np.random.randint(0, n_nodes, 2)
                if i != j and self.adjacency[i, j] == 0:
                    neg_edges.append([i, j])
                attempts += 1
            return np.array(neg_edges) if neg_edges else np.zeros((0, 2), dtype=np.int64)
        
        train_neg = sample_negatives(int(len(train_pos) * neg_ratio))
        val_neg = sample_negatives(int(len(val_pos) * neg_ratio))
        test_neg = sample_negatives(int(len(test_pos) * neg_ratio))
        
        print(f"  Train: {len(train_pos)} pos, {len(train_neg)} neg")
        print(f"  Val: {len(val_pos)} pos, {len(val_neg)} neg")
        print(f"  Test: {len(test_pos)} pos, {len(test_neg)} neg")
        
        return {
            'train_pos': train_pos,
            'train_neg': train_neg,
            'val_pos': val_pos,
            'val_neg': val_neg,
            'test_pos': test_pos,
            'test_neg': test_neg,
            'features': self.features,
            'adjacency': self.adjacency
        }
    
    # =========================================================================
    # Traffic Prediction Data Preparation
    # =========================================================================
    
    def prepare_traffic_prediction_data(self,
                                        train_ratio: float = 0.7,
                                        val_ratio: float = 0.1) -> Dict[str, np.ndarray]:
        """
        Prepare data for traffic prediction task.
        
        Returns:
            Dictionary with train/val/test splits
        """
        if self.features is None:
            raise ValueError("Load data first!")
        
        n_samples = self.features.shape[0]
        
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * val_ratio)
        
        # Flatten features for NEAT input
        # (n_samples, n_nodes, seq_len) -> (n_samples, n_nodes * seq_len)
        features_flat = self.features.reshape(n_samples, -1)
        targets_flat = self.targets.reshape(n_samples, -1)
        
        print(f"  Train: {n_train} samples")
        print(f"  Val: {n_val} samples")
        print(f"  Test: {n_samples - n_train - n_val} samples")
        
        return {
            'train_features': features_flat[:n_train],
            'train_targets': targets_flat[:n_train],
            'val_features': features_flat[n_train:n_train+n_val],
            'val_targets': targets_flat[n_train:n_train+n_val],
            'test_features': features_flat[n_train+n_val:],
            'test_targets': targets_flat[n_train+n_val:],
            'adjacency': self.adjacency,
            'coordinates': self.coordinates
        }
    
    # =========================================================================
    # Prior Knowledge Extraction
    # =========================================================================
    
    def get_graph_prior(self) -> np.ndarray:
        """Get graph structure as prior knowledge."""
        if self.adjacency is None:
            raise ValueError("Load data first!")
        return self.adjacency.copy()
    
    def get_spatial_prior(self, decay_rate: float = 1.0) -> Optional[np.ndarray]:
        """Get spatial distance-based prior."""
        if self.coordinates is None:
            return None
        
        from scipy.spatial.distance import cdist
        distances = cdist(self.coordinates, self.coordinates)
        spatial_prior = np.exp(-decay_rate * distances)
        np.fill_diagonal(spatial_prior, 0)
        
        return spatial_prior.astype(np.float32)
    
    def get_dataset_info(self) -> DatasetInfo:
        """Get information about loaded dataset."""
        return self.dataset_info


# =============================================================================
# Evaluation Metrics
# =============================================================================

class MetricsCalculator:
    """Calculate comprehensive evaluation metrics for different tasks."""
    
    @staticmethod
    def traffic_metrics(predictions: np.ndarray, 
                       targets: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive traffic prediction metrics.
        
        Returns:
            MAE, MSE, RMSE, MAPE, R2, sMAPE, MedAE
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        # Flatten for metric computation
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        
        # Basic metrics
        mae = mean_absolute_error(target_flat, pred_flat)
        mse = mean_squared_error(target_flat, pred_flat)
        rmse = np.sqrt(mse)
        
        # R-squared
        try:
            r2 = r2_score(target_flat, pred_flat)
        except:
            r2 = 0.0
        
        # MAPE (avoid division by zero)
        mask = np.abs(target_flat) > 1e-5
        if mask.sum() > 0:
            mape = np.mean(np.abs((pred_flat[mask] - target_flat[mask]) / target_flat[mask])) * 100
        else:
            mape = 0.0
        
        # Symmetric MAPE (more robust)
        denominator = (np.abs(pred_flat) + np.abs(target_flat)) / 2
        mask_smape = denominator > 1e-5
        if mask_smape.sum() > 0:
            smape = np.mean(np.abs(pred_flat[mask_smape] - target_flat[mask_smape]) / denominator[mask_smape]) * 100
        else:
            smape = 0.0
        
        # Median Absolute Error (robust to outliers)
        medae = np.median(np.abs(pred_flat - target_flat))
        
        return {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'sMAPE': float(smape),
            'R2': float(r2),
            'MedAE': float(medae)
        }
    
    @staticmethod
    def link_prediction_metrics(pred_scores: np.ndarray,
                               true_labels: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive link prediction metrics.
        
        Returns:
            AUC, AP, Precision, Recall, F1, Accuracy, MCC, Hits@K
        """
        from sklearn.metrics import (roc_auc_score, average_precision_score,
                                     precision_score, recall_score, f1_score,
                                     accuracy_score, matthews_corrcoef)
        
        # Binary predictions
        pred_binary = (pred_scores > 0.5).astype(int)
        
        try:
            auc = roc_auc_score(true_labels, pred_scores)
        except:
            auc = 0.5
            
        try:
            ap = average_precision_score(true_labels, pred_scores)
        except:
            ap = 0.5
        
        precision = precision_score(true_labels, pred_binary, zero_division=0)
        recall = recall_score(true_labels, pred_binary, zero_division=0)
        f1 = f1_score(true_labels, pred_binary, zero_division=0)
        accuracy = accuracy_score(true_labels, pred_binary)
        
        # Matthews Correlation Coefficient
        try:
            mcc = matthews_corrcoef(true_labels, pred_binary)
        except:
            mcc = 0.0
        
        # Hits@K metrics
        k_values = [10, 50, 100]
        hits_at_k = {}
        n_positive = int(true_labels.sum())
        sorted_indices = np.argsort(-pred_scores)  # Descending order
        
        for k in k_values:
            k_actual = min(k, len(sorted_indices))
            top_k_labels = true_labels[sorted_indices[:k_actual]]
            hits_at_k[f'Hits@{k}'] = float(top_k_labels.sum() / min(k_actual, n_positive)) if n_positive > 0 else 0.0
        
        result = {
            'AUC': float(auc),
            'AP': float(ap),
            'Precision': float(precision),
            'Recall': float(recall),
            'F1': float(f1),
            'Accuracy': float(accuracy),
            'MCC': float(mcc),
        }
        result.update(hits_at_k)
        
        return result


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("Testing Universal Data Loader with REAL DATA...")
    
    loader = UniversalDataLoader('./data')
    
    # Test traffic data
    print("\n1. Testing METR-LA Traffic Data (REAL):")
    try:
        features, targets, adj = loader.load_traffic_data('METR-LA')
        print(f"   Features: {features.shape}")
        print(f"   Targets: {targets.shape}")
        print(f"   Adjacency: {adj.shape}")
        
        traffic_data = loader.prepare_traffic_prediction_data()
        print(f"   Train samples: {traffic_data['train_features'].shape[0]}")
    except FileNotFoundError as e:
        print(f"   Error: {e}")
    
    # Test citation data
    print("\n2. Testing Cora Citation Data (REAL):")
    try:
        features, adj, labels = loader.load_citation_data('Cora')
        print(f"   Features: {features.shape}")
        print(f"   Adjacency: {adj.shape}")
        print(f"   Labels: {labels.shape}")
        
        link_data = loader.prepare_link_prediction_data()
        print(f"   Train positive edges: {link_data['train_pos'].shape[0]}")
    except FileNotFoundError as e:
        print(f"   Error: {e}")
    
    print("\n✅ Data loader test completed!")
