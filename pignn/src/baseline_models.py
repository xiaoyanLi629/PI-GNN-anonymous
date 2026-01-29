"""
Baseline and SOTA Models for Fair Comparison
=============================================

This module implements baseline and state-of-the-art models for comparison with PI-ETF.

Traffic Prediction Models:
- Baselines: HA, VAR, SVR, LSTM, GRU, TCN
- SOTA: STGCN, DCRNN, Graph WaveNet, AGCRN

Link Prediction Models:
- Baselines: Common Neighbors, Adamic-Adar, Jaccard, Node2Vec+MLP
- SOTA: GAE, VGAE, SEAL (simplified), NCN

All models use the SAME data splits and evaluation metrics as PI-ETF for fair comparison.

Author: ICML 2026 Submission
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Tuple, Optional, Any
import math
import warnings
from pathlib import Path
import json
import time

# Suppress warnings
warnings.filterwarnings('ignore')


# =============================================================================
# Part 1: Traffic Prediction - Baseline Models
# =============================================================================

class HistoricalAverage:
    """Historical Average baseline for traffic prediction."""
    
    def __init__(self):
        self.name = "Historical Average (HA)"
        self.mean_values = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Fit by computing mean of training targets."""
        self.mean_values = y_train.mean(axis=0)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using historical average."""
        return np.tile(self.mean_values, (X.shape[0], 1, 1))[:, :, :1].squeeze(-1)


class VectorAutoRegression:
    """Vector Auto Regression (VAR) baseline."""
    
    def __init__(self, lag: int = 3):
        self.name = "VAR"
        self.lag = lag
        self.coefficients = None
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Fit VAR model using least squares."""
        n_samples, n_nodes, seq_len = X_train.shape
        
        # Use last 'lag' time steps as features
        X_flat = X_train[:, :, -self.lag:].reshape(n_samples, -1)
        y_flat = y_train[:, :, 0] if y_train.ndim == 3 else y_train
        
        # Regularized least squares
        try:
            from sklearn.linear_model import Ridge
            self.model = Ridge(alpha=1.0)
            self.model.fit(X_flat, y_flat)
        except:
            # Fallback to simple mean
            self.mean_values = y_flat.mean(axis=0)
            self.model = None
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using VAR."""
        n_samples, n_nodes, seq_len = X.shape
        X_flat = X[:, :, -self.lag:].reshape(n_samples, -1)
        
        if self.model is not None:
            return self.model.predict(X_flat)
        else:
            return np.tile(self.mean_values, (n_samples, 1))


class SVRModel:
    """Support Vector Regression baseline (node-wise)."""
    
    def __init__(self):
        self.name = "SVR"
        self.models = []
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, max_samples: int = 2000):
        """Fit SVR for each node (with subsampling for efficiency)."""
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        
        n_samples, n_nodes, seq_len = X_train.shape
        y_flat = y_train[:, :, 0] if y_train.ndim == 3 else y_train
        
        # Subsample for efficiency
        if n_samples > max_samples:
            idx = np.random.choice(n_samples, max_samples, replace=False)
            X_sub = X_train[idx]
            y_sub = y_flat[idx]
        else:
            X_sub = X_train
            y_sub = y_flat
        
        self.scalers = []
        self.models = []
        
        for node in range(min(n_nodes, 50)):  # Limit nodes for efficiency
            scaler = StandardScaler()
            X_node = X_sub[:, node, :].reshape(-1, seq_len)
            X_scaled = scaler.fit_transform(X_node)
            
            svr = SVR(kernel='rbf', C=1.0, epsilon=0.1)
            svr.fit(X_scaled, y_sub[:, node])
            
            self.scalers.append(scaler)
            self.models.append(svr)
        
        # Store mean for remaining nodes
        self.mean_values = y_sub.mean(axis=0)
        self.n_fitted = len(self.models)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using SVR."""
        n_samples, n_nodes, seq_len = X.shape
        predictions = np.zeros((n_samples, n_nodes))
        
        for node in range(self.n_fitted):
            X_node = X[:, node, :].reshape(-1, seq_len)
            X_scaled = self.scalers[node].transform(X_node)
            predictions[:, node] = self.models[node].predict(X_scaled)
        
        # Use mean for unfitted nodes
        for node in range(self.n_fitted, n_nodes):
            predictions[:, node] = self.mean_values[node]
        
        return predictions


class LSTMModel(nn.Module):
    """LSTM baseline for traffic prediction."""
    
    def __init__(self, n_nodes: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.name = "LSTM"
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, time)
        Returns:
            out: (batch, nodes)
        """
        B, N, T = x.shape
        
        # Process each node's time series
        x = x.reshape(B * N, T, 1)  # (B*N, T, 1)
        
        lstm_out, _ = self.lstm(x)  # (B*N, T, hidden)
        
        # Take last time step
        out = self.fc(lstm_out[:, -1, :])  # (B*N, 1)
        
        return out.reshape(B, N)


class GRUModel(nn.Module):
    """GRU baseline for traffic prediction."""
    
    def __init__(self, n_nodes: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.name = "GRU"
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, T = x.shape
        x = x.reshape(B * N, T, 1)
        gru_out, _ = self.gru(x)
        out = self.fc(gru_out[:, -1, :])
        return out.reshape(B, N)


class TCNModel(nn.Module):
    """Temporal Convolutional Network baseline."""
    
    def __init__(self, n_nodes: int, hidden_dim: int = 64, n_layers: int = 4, kernel_size: int = 3):
        super().__init__()
        self.name = "TCN"
        self.n_nodes = n_nodes
        
        layers = []
        in_channels = 1
        
        for i in range(n_layers):
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            
            layers.append(nn.Conv1d(in_channels, hidden_dim, kernel_size, 
                                   dilation=dilation, padding=padding))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            
            in_channels = hidden_dim
        
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, T = x.shape
        x = x.reshape(B * N, 1, T)  # (B*N, 1, T)
        
        tcn_out = self.tcn(x)  # (B*N, hidden, T')
        
        # Take last time step
        out = self.fc(tcn_out[:, :, -1])  # (B*N, 1)
        
        return out.reshape(B, N)


# =============================================================================
# Part 2: Traffic Prediction - SOTA Models
# =============================================================================

class ChebConv(nn.Module):
    """Chebyshev spectral graph convolution."""
    
    def __init__(self, in_features: int, out_features: int, K: int = 3):
        super().__init__()
        self.K = K
        self.weight = nn.Parameter(torch.FloatTensor(K, in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, features)
            L: (nodes, nodes) normalized Laplacian
        """
        B, N, F = x.shape
        
        # Chebyshev polynomials
        Tx_0 = x
        out = torch.matmul(Tx_0, self.weight[0])
        
        if self.K > 1:
            Tx_1 = torch.bmm(L.unsqueeze(0).expand(B, -1, -1), x)
            out = out + torch.matmul(Tx_1, self.weight[1])
        
        for k in range(2, self.K):
            Tx_2 = 2 * torch.bmm(L.unsqueeze(0).expand(B, -1, -1), Tx_1) - Tx_0
            out = out + torch.matmul(Tx_2, self.weight[k])
            Tx_0, Tx_1 = Tx_1, Tx_2
        
        return out + self.bias


class STGCNBlock(nn.Module):
    """Spatial-Temporal Graph Convolutional Block (STGCN)."""
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 n_nodes: int, kernel_size: int = 3):
        super().__init__()
        
        # Temporal convolution 1
        self.temp_conv1 = nn.Conv2d(in_channels, hidden_channels, (1, kernel_size))
        
        # Spatial graph convolution
        self.graph_conv = ChebConv(hidden_channels, hidden_channels, K=3)
        
        # Temporal convolution 2
        self.temp_conv2 = nn.Conv2d(hidden_channels, out_channels, (1, kernel_size))
        
        self.norm = nn.LayerNorm([n_nodes, out_channels])
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, nodes, time)
            L: (nodes, nodes) normalized Laplacian
        """
        # Temporal conv 1
        x = F.relu(self.temp_conv1(x))
        
        # Spatial graph conv
        B, C, N, T = x.shape
        x = x.permute(0, 3, 2, 1)  # (B, T, N, C)
        x = x.reshape(B * T, N, C)
        x = self.graph_conv(x, L)
        x = x.reshape(B, T, N, -1).permute(0, 3, 2, 1)  # (B, C, N, T)
        x = F.relu(x)
        
        # Temporal conv 2
        x = self.temp_conv2(x)
        
        # Normalize
        x = x.permute(0, 3, 2, 1)  # (B, T, N, C)
        x = self.norm(x)
        x = x.permute(0, 3, 2, 1)  # (B, C, N, T)
        
        return self.dropout(x)


class STGCN(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Networks (STGCN)
    Paper: Yu et al., "Spatio-Temporal Graph Convolutional Networks: 
           A Deep Learning Framework for Traffic Forecasting", IJCAI 2018
    """
    
    def __init__(self, n_nodes: int, in_steps: int = 12, hidden_dim: int = 64, n_blocks: int = 2):
        super().__init__()
        self.name = "STGCN"
        self.n_nodes = n_nodes
        self.in_steps = in_steps
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_conv = nn.Conv2d(1, hidden_dim, (1, 1))
        
        # ST blocks
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            self.blocks.append(
                STGCNBlock(hidden_dim, hidden_dim, hidden_dim, n_nodes, kernel_size=3)
            )
        
        # Output - use adaptive pooling + MLP
        self.output_conv = nn.Conv2d(hidden_dim, hidden_dim, (1, 1))
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, time)
            adj: (nodes, nodes)
        """
        B, N, T = x.shape
        
        # Compute normalized Laplacian
        L = self._compute_laplacian(adj)
        
        # Reshape: (B, N, T) -> (B, 1, N, T)
        x = x.unsqueeze(1)
        
        # Input projection
        x = self.input_conv(x)
        
        # ST blocks
        for block in self.blocks:
            x = block(x, L)
        
        # Output
        x = self.output_conv(x)  # (B, hidden, N, T')
        
        # Global average pooling over time
        x = x.mean(dim=-1)  # (B, hidden, N)
        x = x.transpose(1, 2)  # (B, N, hidden)
        
        # Final prediction
        out = self.fc(x).squeeze(-1)  # (B, N)
        
        return out
    
    def _compute_laplacian(self, adj: torch.Tensor) -> torch.Tensor:
        """Compute normalized Laplacian."""
        adj = adj + torch.eye(adj.size(0), device=adj.device)
        deg = adj.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        L = torch.eye(adj.size(0), device=adj.device) - deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
        return L


class DiffusionConv(nn.Module):
    """Diffusion convolution for DCRNN."""
    
    def __init__(self, in_features: int, out_features: int, K: int = 2):
        super().__init__()
        self.K = K
        self.weight = nn.Linear(in_features * (2 * K + 1), out_features)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, features)
            adj: (nodes, nodes)
        """
        B, N, F = x.shape
        
        # Forward and backward transition matrices
        D_out = adj.sum(dim=1, keepdim=True).clamp(min=1e-8)
        D_in = adj.sum(dim=0, keepdim=True).clamp(min=1e-8)
        
        P_f = adj / D_out  # Forward random walk
        P_b = adj.T / D_in.T  # Backward random walk
        
        supports = [x]
        
        # Forward diffusion
        Pk = x
        for k in range(self.K):
            Pk = torch.bmm(P_f.unsqueeze(0).expand(B, -1, -1), Pk)
            supports.append(Pk)
        
        # Backward diffusion
        Pk = x
        for k in range(self.K):
            Pk = torch.bmm(P_b.unsqueeze(0).expand(B, -1, -1), Pk)
            supports.append(Pk)
        
        # Concatenate and transform
        x = torch.cat(supports, dim=-1)
        return self.weight(x)


class DCGRUCell(nn.Module):
    """Diffusion Convolutional GRU Cell."""
    
    def __init__(self, in_dim: int, hidden_dim: int, n_nodes: int, K: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.gate_conv = DiffusionConv(in_dim + hidden_dim, 2 * hidden_dim, K)
        self.update_conv = DiffusionConv(in_dim + hidden_dim, hidden_dim, K)
    
    def forward(self, x: torch.Tensor, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, features)
            h: (batch, nodes, hidden)
            adj: (nodes, nodes)
        """
        combined = torch.cat([x, h], dim=-1)
        
        gates = torch.sigmoid(self.gate_conv(combined, adj))
        r, z = gates.chunk(2, dim=-1)
        
        combined_r = torch.cat([x, r * h], dim=-1)
        h_tilde = torch.tanh(self.update_conv(combined_r, adj))
        
        h_new = z * h + (1 - z) * h_tilde
        return h_new


class DCRNN(nn.Module):
    """
    Diffusion Convolutional Recurrent Neural Network (DCRNN)
    Paper: Li et al., "Diffusion Convolutional Recurrent Neural Network: 
           Data-Driven Traffic Forecasting", ICLR 2018
    """
    
    def __init__(self, n_nodes: int, in_steps: int = 12, hidden_dim: int = 64, n_layers: int = 2):
        super().__init__()
        self.name = "DCRNN"
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        # Encoder
        self.encoder_cells = nn.ModuleList([
            DCGRUCell(1 if i == 0 else hidden_dim, hidden_dim, n_nodes)
            for i in range(n_layers)
        ])
        
        # Decoder
        self.decoder_cells = nn.ModuleList([
            DCGRUCell(hidden_dim, hidden_dim, n_nodes)
            for _ in range(n_layers)
        ])
        
        # Output
        self.fc = nn.Linear(hidden_dim, 1)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, time)
            adj: (nodes, nodes)
        """
        B, N, T = x.shape
        device = x.device
        
        # Initialize hidden states
        h = [torch.zeros(B, N, self.hidden_dim, device=device) for _ in range(self.n_layers)]
        
        # Encoder: process input sequence
        for t in range(T):
            x_t = x[:, :, t:t+1]  # (B, N, 1)
            
            for i, cell in enumerate(self.encoder_cells):
                if i == 0:
                    h[i] = cell(x_t, h[i], adj)
                else:
                    h[i] = cell(h[i-1], h[i], adj)
        
        # Decoder: single step prediction
        for i, cell in enumerate(self.decoder_cells):
            if i == 0:
                h[i] = cell(h[-1], h[i], adj)
            else:
                h[i] = cell(h[i-1], h[i], adj)
        
        # Output
        out = self.fc(h[-1]).squeeze(-1)  # (B, N)
        
        return out


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet for Deep Spatial-Temporal Graph Modeling
    Paper: Wu et al., "Graph WaveNet for Deep Spatial-Temporal Graph Modeling", IJCAI 2019
    """
    
    def __init__(self, n_nodes: int, in_steps: int = 12, hidden_dim: int = 32, 
                 n_layers: int = 8, kernel_size: int = 2):
        super().__init__()
        self.name = "Graph WaveNet"
        self.n_nodes = n_nodes
        self.n_layers = n_layers
        
        # Adaptive adjacency
        self.node_embed1 = nn.Parameter(torch.randn(n_nodes, 10))
        self.node_embed2 = nn.Parameter(torch.randn(10, n_nodes))
        
        # Input projection
        self.start_conv = nn.Conv2d(1, hidden_dim, (1, 1))
        
        # Dilated convolutions
        self.tcn_layers = nn.ModuleList()
        self.gcn_layers = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        
        receptive_field = 1
        for i in range(n_layers):
            dilation = 2 ** (i % 4)
            receptive_field += (kernel_size - 1) * dilation
            
            self.tcn_layers.append(
                nn.Conv2d(hidden_dim, 2 * hidden_dim, (1, kernel_size), dilation=(1, dilation))
            )
            self.gcn_layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.skip_convs.append(nn.Conv2d(hidden_dim, hidden_dim * 4, (1, 1)))
            self.bn.append(nn.BatchNorm2d(hidden_dim))
        
        self.receptive_field = receptive_field
        
        # Output
        self.end_conv1 = nn.Conv2d(hidden_dim * 4, hidden_dim * 2, (1, 1))
        self.end_conv2 = nn.Conv2d(hidden_dim * 2, 1, (1, 1))
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, time)
            adj: (nodes, nodes)
        """
        B, N, T = x.shape
        
        # Pad if necessary
        if T < self.receptive_field:
            x = F.pad(x, (self.receptive_field - T, 0))
            T = self.receptive_field
        
        # Reshape: (B, N, T) -> (B, 1, N, T)
        x = x.unsqueeze(1)
        
        # Adaptive adjacency
        adp = F.softmax(F.relu(self.node_embed1 @ self.node_embed2), dim=1)
        adj_combined = adj + adp
        
        # Start conv
        x = self.start_conv(x)
        
        skip = 0
        for i in range(self.n_layers):
            residual = x
            
            # Temporal conv with gated activation
            filter_gate = self.tcn_layers[i](x)
            filter_out, gate = filter_gate.chunk(2, dim=1)
            x = torch.tanh(filter_out) * torch.sigmoid(gate)
            
            # Graph conv
            B_, C_, N_, T_ = x.shape
            x_gcn = x.permute(0, 3, 2, 1).reshape(B_ * T_, N_, C_)
            x_gcn = torch.bmm(adj_combined.unsqueeze(0).expand(B_ * T_, -1, -1), x_gcn)
            x_gcn = self.gcn_layers[i](x_gcn)
            x = x_gcn.reshape(B_, T_, N_, C_).permute(0, 3, 2, 1)
            
            # Skip connection
            s = self.skip_convs[i](x)
            if isinstance(skip, int):
                skip = s[:, :, :, -1:]
            else:
                skip = skip + s[:, :, :, -1:]
            
            # Residual
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        
        # Output
        x = F.relu(skip)
        x = F.relu(self.end_conv1(x))
        x = self.end_conv2(x)
        
        return x.squeeze(1).squeeze(-1)  # (B, N)


class AGCRN(nn.Module):
    """
    Adaptive Graph Convolutional Recurrent Network (AGCRN)
    Paper: Bai et al., "Adaptive Graph Convolutional Recurrent Network 
           for Traffic Forecasting", NeurIPS 2020
    """
    
    def __init__(self, n_nodes: int, in_steps: int = 12, hidden_dim: int = 64, 
                 embed_dim: int = 10, n_layers: int = 2):
        super().__init__()
        self.name = "AGCRN"
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        
        # Node embeddings for adaptive graph
        self.node_embed = nn.Parameter(torch.randn(n_nodes, embed_dim))
        
        # GRU cells with adaptive graph
        self.gru_cells = nn.ModuleList([
            self._make_gru_cell(1 if i == 0 else hidden_dim, hidden_dim, n_nodes, embed_dim)
            for i in range(n_layers)
        ])
        
        # Output
        self.fc = nn.Linear(hidden_dim, 1)
    
    def _make_gru_cell(self, in_dim: int, hidden_dim: int, n_nodes: int, embed_dim: int):
        return nn.ModuleDict({
            'gate_fc': nn.Linear(in_dim + hidden_dim, 2 * hidden_dim),
            'update_fc': nn.Linear(in_dim + hidden_dim, hidden_dim),
            'gate_gcn': nn.Linear(hidden_dim * 2, hidden_dim * 2),
            'update_gcn': nn.Linear(hidden_dim, hidden_dim)
        })
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, nodes, time)
            adj: (nodes, nodes)
        """
        B, N, T = x.shape
        device = x.device
        
        # Adaptive adjacency from node embeddings
        adp = F.softmax(F.relu(self.node_embed @ self.node_embed.T), dim=-1)
        
        # Initialize hidden states
        h = [torch.zeros(B, N, self.hidden_dim, device=device) for _ in range(self.n_layers)]
        
        for t in range(T):
            x_t = x[:, :, t:t+1]  # (B, N, 1)
            
            for i, cell in enumerate(self.gru_cells):
                if i == 0:
                    inp = x_t
                else:
                    inp = h[i-1]
                
                combined = torch.cat([inp, h[i]], dim=-1)
                
                # Gates
                gates = torch.sigmoid(cell['gate_fc'](combined))
                gates = torch.bmm(adp.unsqueeze(0).expand(B, -1, -1), gates)
                gates = cell['gate_gcn'](gates)
                r, z = gates.chunk(2, dim=-1)
                
                # Update
                combined_r = torch.cat([inp, r * h[i]], dim=-1)
                h_tilde = torch.tanh(cell['update_fc'](combined_r))
                h_tilde = torch.bmm(adp.unsqueeze(0).expand(B, -1, -1), h_tilde)
                h_tilde = cell['update_gcn'](h_tilde)
                
                h[i] = z * h[i] + (1 - z) * h_tilde
        
        # Output
        out = self.fc(h[-1]).squeeze(-1)  # (B, N)
        
        return out


# =============================================================================
# Part 3: Link Prediction - Baseline Models
# =============================================================================

class CommonNeighbors:
    """Common Neighbors heuristic for link prediction."""
    
    def __init__(self):
        self.name = "Common Neighbors"
        self.adj = None
    
    def fit(self, adj: np.ndarray, **kwargs):
        """Store adjacency matrix."""
        self.adj = adj
        return self
    
    def predict(self, edges: np.ndarray) -> np.ndarray:
        """Predict using common neighbors count."""
        scores = []
        for i, j in edges:
            cn = np.sum(self.adj[i] * self.adj[j])
            scores.append(cn)
        
        # Normalize to [0, 1]
        scores = np.array(scores)
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores


class AdamicAdar:
    """Adamic-Adar index for link prediction."""
    
    def __init__(self):
        self.name = "Adamic-Adar"
        self.adj = None
    
    def fit(self, adj: np.ndarray, **kwargs):
        """Store adjacency and compute degrees."""
        self.adj = adj
        self.degrees = adj.sum(axis=1)
        return self
    
    def predict(self, edges: np.ndarray) -> np.ndarray:
        """Predict using Adamic-Adar index."""
        scores = []
        for i, j in edges:
            common = np.where((self.adj[i] > 0) & (self.adj[j] > 0))[0]
            aa = 0
            for k in common:
                if self.degrees[k] > 1:
                    aa += 1 / np.log(self.degrees[k])
            scores.append(aa)
        
        scores = np.array(scores)
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores


class JaccardCoefficient:
    """Jaccard Coefficient for link prediction."""
    
    def __init__(self):
        self.name = "Jaccard"
        self.adj = None
    
    def fit(self, adj: np.ndarray, **kwargs):
        """Store adjacency matrix."""
        self.adj = adj
        return self
    
    def predict(self, edges: np.ndarray) -> np.ndarray:
        """Predict using Jaccard coefficient."""
        scores = []
        for i, j in edges:
            intersection = np.sum(self.adj[i] * self.adj[j])
            union = np.sum((self.adj[i] + self.adj[j]) > 0)
            jc = intersection / union if union > 0 else 0
            scores.append(jc)
        return np.array(scores)


class Node2VecMLP(nn.Module):
    """Node2Vec embeddings + MLP for link prediction."""
    
    def __init__(self, n_nodes: int, embed_dim: int = 128, hidden_dim: int = 64):
        super().__init__()
        self.name = "Node2Vec+MLP"
        
        # Node embeddings (will be trained)
        self.node_embed = nn.Embedding(n_nodes, embed_dim)
        
        # MLP for edge scoring
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, edges: torch.Tensor) -> torch.Tensor:
        """
        Args:
            edges: (n_edges, 2) edge indices
        Returns:
            scores: (n_edges,) edge scores
        """
        src_embed = self.node_embed(edges[:, 0])
        dst_embed = self.node_embed(edges[:, 1])
        
        edge_feat = torch.cat([src_embed, dst_embed], dim=-1)
        return self.mlp(edge_feat).squeeze(-1)


# =============================================================================
# Part 4: Link Prediction - SOTA Models
# =============================================================================

class GCNLayer(nn.Module):
    """Graph Convolutional Layer."""
    
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support) if adj.is_sparse else torch.mm(adj, support)
        return output + self.bias


class GAE(nn.Module):
    """
    Graph Autoencoder (GAE)
    Paper: Kipf & Welling, "Variational Graph Auto-Encoders", NeurIPS Workshop 2016
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 128, embed_dim: int = 64):
        super().__init__()
        self.name = "GAE"
        
        self.gc1 = GCNLayer(in_features, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, embed_dim)
    
    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Encode nodes to embeddings."""
        h = F.relu(self.gc1(x, adj))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.gc2(h, adj)
    
    def decode(self, z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Decode edge probabilities using inner product."""
        src = z[edges[:, 0]]
        dst = z[edges[:, 1]]
        return (src * dst).sum(dim=-1)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, adj)
        return self.decode(z, edges)


class VGAE(nn.Module):
    """
    Variational Graph Autoencoder (VGAE)
    Paper: Kipf & Welling, "Variational Graph Auto-Encoders", NeurIPS Workshop 2016
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 128, embed_dim: int = 64):
        super().__init__()
        self.name = "VGAE"
        
        self.gc1 = GCNLayer(in_features, hidden_dim)
        self.gc_mu = GCNLayer(hidden_dim, embed_dim)
        self.gc_logvar = GCNLayer(hidden_dim, embed_dim)
    
    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode to mean and log variance."""
        h = F.relu(self.gc1(x, adj))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.gc_mu(h, adj), self.gc_logvar(h, adj)
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    
    def decode(self, z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Decode edge probabilities."""
        src = z[edges[:, 0]]
        dst = z[edges[:, 1]]
        return (src * dst).sum(dim=-1)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, edges: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, adj)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, edges), mu, logvar
    
    def kl_loss(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """KL divergence loss."""
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


class SEAL(nn.Module):
    """
    Simplified SEAL-like model for link prediction
    Paper: Zhang & Chen, "Link Prediction Based on Graph Neural Networks", NeurIPS 2018
    
    Note: This is a simplified version that doesn't extract subgraphs but uses
    similar ideas of learning from local structure.
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 128, embed_dim: int = 64):
        super().__init__()
        self.name = "SEAL (Simplified)"
        
        # GCN encoder
        self.gc1 = GCNLayer(in_features, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, embed_dim)
        
        # Edge MLP
        self.edge_mlp = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gc1(x, adj))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.gc2(h, adj)
    
    def decode(self, z: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        src = z[edges[:, 0]]
        dst = z[edges[:, 1]]
        
        # Multiple edge features like SEAL
        hadamard = src * dst
        l1_dist = torch.abs(src - dst)
        
        edge_feat = torch.cat([src, dst, hadamard, l1_dist], dim=-1)
        return self.edge_mlp(edge_feat).squeeze(-1)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, adj)
        return self.decode(z, edges)


class NCN(nn.Module):
    """
    Neural Common Neighbor (NCN)
    Paper: Wang et al., "Neural Common Neighbor with Completion for Link Prediction", 2023
    
    Simplified version focusing on learning from common neighbor patterns.
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 128, embed_dim: int = 64):
        super().__init__()
        self.name = "NCN"
        
        # Node encoder
        self.gc1 = GCNLayer(in_features, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, embed_dim)
        
        # Common neighbor aggregator
        self.cn_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim)
        )
        
        # Final predictor
        self.predictor = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 1)
        )
    
    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gc1(x, adj))
        h = F.dropout(h, p=0.5, training=self.training)
        return self.gc2(h, adj)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        z = self.encode(x, adj)
        
        src = z[edges[:, 0]]
        dst = z[edges[:, 1]]
        
        # Common neighbor features (approximated via adjacency)
        adj_dense = adj.to_dense() if adj.is_sparse else adj
        cn_mask = adj_dense[edges[:, 0]] * adj_dense[edges[:, 1]]  # (n_edges, n_nodes)
        cn_feat = torch.mm(cn_mask, z)  # (n_edges, embed_dim)
        cn_feat = self.cn_mlp(cn_feat)
        
        # Combine features
        edge_feat = torch.cat([src * dst, cn_feat, src + dst], dim=-1)
        return self.predictor(edge_feat).squeeze(-1)


# =============================================================================
# Part 5: Training Utilities
# =============================================================================

def train_nn_traffic_model(model: nn.Module,
                           X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           adj: np.ndarray,
                           device: str = 'cuda',
                           epochs: int = 200,
                           batch_size: int = 64,
                           lr: float = 0.001,
                           patience: int = 30,
                           verbose: bool = True,
                           needs_adj: bool = None) -> Dict[str, Any]:
    """
    Train neural network traffic prediction model.
    
    Args:
        needs_adj: Whether model needs adjacency matrix. If None, auto-detect.
    
    Returns:
        Dictionary with trained model, training history, and best metrics
    """
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)
    adj_t = torch.FloatTensor(adj).to(device)
    
    # Handle target shape
    if y_train_t.dim() == 3:
        y_train_t = y_train_t[:, :, 0]
    if y_val_t.dim() == 3:
        y_val_t = y_val_t[:, :, 0]
    
    model = model.to(device)
    
    # Auto-detect if model needs adjacency
    if needs_adj is None:
        model_name = getattr(model, 'name', model.__class__.__name__)
        needs_adj = model_name in ['STGCN', 'DCRNN', 'Graph WaveNet', 'AGCRN']
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}
    
    n_batches = (len(X_train_t) + batch_size - 1) // batch_size
    
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train_t))
        train_loss = 0
        
        for i in range(n_batches):
            idx = perm[i*batch_size:(i+1)*batch_size]
            x_batch = X_train_t[idx]
            y_batch = y_train_t[idx]
            
            optimizer.zero_grad()
            
            # Handle models that need adjacency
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
        
        # Validation (batched to save memory)
        model.eval()
        val_loss = 0
        n_val_batches = (len(X_val_t) + batch_size - 1) // batch_size
        with torch.no_grad():
            for j in range(n_val_batches):
                val_x = X_val_t[j*batch_size:(j+1)*batch_size]
                val_y = y_val_t[j*batch_size:(j+1)*batch_size]
                
                if needs_adj:
                    val_pred = model(val_x, adj_t)
                else:
                    val_pred = model(val_x)
                
                if val_pred.shape != val_y.shape:
                    val_pred = val_pred.view_as(val_y)
                val_loss += F.mse_loss(val_pred, val_y).item()
            val_loss /= n_val_batches
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"    Early stopping at epoch {epoch+1}")
                break
        
        if verbose and (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}: Train={train_loss:.4f}, Val={val_loss:.4f}")
    
    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    return {
        'model': model,
        'history': history,
        'best_val_loss': best_val_loss,
        'epochs_trained': epoch + 1
    }


def train_link_model(model: nn.Module,
                     features: np.ndarray,
                     adj: np.ndarray,
                     train_edges: np.ndarray,
                     train_labels: np.ndarray,
                     val_edges: np.ndarray,
                     val_labels: np.ndarray,
                     device: str = 'cuda',
                     epochs: int = 300,
                     lr: float = 0.01,
                     patience: int = 50,
                     verbose: bool = True) -> Dict[str, Any]:
    """
    Train link prediction model.
    
    Returns:
        Dictionary with trained model, training history, and best metrics
    """
    from sklearn.metrics import roc_auc_score
    
    # Normalize adjacency
    adj_norm = adj + np.eye(adj.shape[0])
    deg = adj_norm.sum(axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0
    adj_norm = deg_inv_sqrt[:, None] * adj_norm * deg_inv_sqrt[None, :]
    
    # Convert to tensors
    features_t = torch.FloatTensor(features).to(device)
    adj_t = torch.FloatTensor(adj_norm).to(device)
    train_edges_t = torch.LongTensor(train_edges).to(device)
    train_labels_t = torch.FloatTensor(train_labels).to(device)
    val_edges_t = torch.LongTensor(val_edges).to(device)
    
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20)
    
    best_val_auc = 0
    best_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_auc': []}
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # Handle VGAE differently
        if isinstance(model, VGAE):
            pred, mu, logvar = model(features_t, adj_t, train_edges_t)
            recon_loss = F.binary_cross_entropy_with_logits(pred, train_labels_t)
            kl_loss = model.kl_loss(mu, logvar)
            loss = recon_loss + 0.01 * kl_loss
        else:
            pred = model(features_t, adj_t, train_edges_t)
            loss = F.binary_cross_entropy_with_logits(pred, train_labels_t)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            if isinstance(model, VGAE):
                val_pred, _, _ = model(features_t, adj_t, val_edges_t)
            else:
                val_pred = model(features_t, adj_t, val_edges_t)
            val_pred = torch.sigmoid(val_pred).cpu().numpy()
            val_auc = roc_auc_score(val_labels, val_pred)
        
        history['train_loss'].append(loss.item())
        history['val_auc'].append(val_auc)
        
        scheduler.step(val_auc)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"    Early stopping at epoch {epoch+1}")
                break
        
        if verbose and (epoch + 1) % 50 == 0:
            print(f"    Epoch {epoch+1}: Loss={loss.item():.4f}, Val AUC={val_auc:.4f}")
    
    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    return {
        'model': model,
        'history': history,
        'best_val_auc': best_val_auc,
        'epochs_trained': epoch + 1
    }


# =============================================================================
# Part 6: Experiment Runner
# =============================================================================

class BaselineExperimentRunner:
    """
    Run baseline and SOTA experiments with the same data splits as PI-ETF.
    """
    
    def __init__(self, data_loader, output_dir: str = None):
        from datetime import datetime
        
        self.data_loader = data_loader
        
        # Setup output directory
        if output_dir is None:
            project_root = Path(__file__).parent.parent.parent
            output_base = project_root / 'results_baselines'
        else:
            output_base = Path(output_dir)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = output_base / timestamp
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create models directory
        (self.output_dir / 'models').mkdir(exist_ok=True)
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.results = {}
    
    def run_traffic_baselines(self, dataset_name: str = 'METR-LA') -> Dict[str, Dict]:
        """Run all traffic prediction baselines."""
        print(f"\n{'='*70}")
        print(f"Traffic Prediction Baselines - {dataset_name}")
        print('='*70)
        
        # Load data
        features, targets, adj = self.data_loader.load_traffic_data(dataset_name)
        
        # Split data (same as PI-ETF: 70% train, 10% val, 20% test)
        n_samples = features.shape[0]
        n_train = int(n_samples * 0.7)
        n_val = int(n_samples * 0.1)
        
        X_train, y_train = features[:n_train], targets[:n_train]
        X_val, y_val = features[n_train:n_train+n_val], targets[n_train:n_train+n_val]
        X_test, y_test = features[n_train+n_val:], targets[n_train+n_val:]
        
        print(f"  Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
        
        results = {}
        
        # ====== Statistical Baselines ======
        print("\n--- Statistical Baselines ---")
        
        # Historical Average
        print("  Training Historical Average...")
        ha = HistoricalAverage()
        ha.fit(X_train, y_train)
        ha_pred = ha.predict(X_test)
        results['HA'] = self._compute_traffic_metrics(ha_pred, y_test[:, :, 0])
        print(f"    MAE: {results['HA']['MAE']:.4f}, RMSE: {results['HA']['RMSE']:.4f}")
        
        # VAR
        print("  Training VAR...")
        var = VectorAutoRegression(lag=3)
        var.fit(X_train, y_train)
        var_pred = var.predict(X_test)
        results['VAR'] = self._compute_traffic_metrics(var_pred, y_test[:, :, 0])
        print(f"    MAE: {results['VAR']['MAE']:.4f}, RMSE: {results['VAR']['RMSE']:.4f}")
        
        # SVR (limited for efficiency)
        print("  Training SVR (limited nodes)...")
        svr = SVRModel()
        svr.fit(X_train, y_train)
        svr_pred = svr.predict(X_test)
        results['SVR'] = self._compute_traffic_metrics(svr_pred, y_test[:, :, 0])
        print(f"    MAE: {results['SVR']['MAE']:.4f}, RMSE: {results['SVR']['RMSE']:.4f}")
        
        # ====== Deep Learning Baselines ======
        print("\n--- Deep Learning Baselines ---")
        
        n_nodes = features.shape[1]
        
        # Clear GPU memory before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # LSTM
        print("  Training LSTM...")
        lstm = LSTMModel(n_nodes, hidden_dim=64, n_layers=2)
        lstm_result = train_nn_traffic_model(
            lstm, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=100, patience=20, needs_adj=False, batch_size=32
        )
        lstm_pred = self._predict_traffic(lstm_result['model'], X_test, adj, needs_adj=False)
        results['LSTM'] = self._compute_traffic_metrics(lstm_pred, y_test[:, :, 0])
        results['LSTM']['epochs'] = lstm_result['epochs_trained']
        print(f"    MAE: {results['LSTM']['MAE']:.4f}, RMSE: {results['LSTM']['RMSE']:.4f}")
        self._save_model(lstm_result['model'], f'lstm_{dataset_name.lower()}')
        del lstm, lstm_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # GRU
        print("  Training GRU...")
        gru = GRUModel(n_nodes, hidden_dim=64, n_layers=2)
        gru_result = train_nn_traffic_model(
            gru, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=100, patience=20, needs_adj=False, batch_size=32
        )
        gru_pred = self._predict_traffic(gru_result['model'], X_test, adj, needs_adj=False)
        results['GRU'] = self._compute_traffic_metrics(gru_pred, y_test[:, :, 0])
        results['GRU']['epochs'] = gru_result['epochs_trained']
        print(f"    MAE: {results['GRU']['MAE']:.4f}, RMSE: {results['GRU']['RMSE']:.4f}")
        self._save_model(gru_result['model'], f'gru_{dataset_name.lower()}')
        del gru, gru_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # TCN
        print("  Training TCN...")
        tcn = TCNModel(n_nodes, hidden_dim=64, n_layers=4)
        tcn_result = train_nn_traffic_model(
            tcn, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=100, patience=20, needs_adj=False, batch_size=32
        )
        tcn_pred = self._predict_traffic(tcn_result['model'], X_test, adj, needs_adj=False)
        results['TCN'] = self._compute_traffic_metrics(tcn_pred, y_test[:, :, 0])
        results['TCN']['epochs'] = tcn_result['epochs_trained']
        print(f"    MAE: {results['TCN']['MAE']:.4f}, RMSE: {results['TCN']['RMSE']:.4f}")
        self._save_model(tcn_result['model'], f'tcn_{dataset_name.lower()}')
        del tcn, tcn_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # ====== SOTA Models ======
        print("\n--- SOTA Models ---")
        
        # STGCN
        print("  Training STGCN...")
        stgcn = STGCN(n_nodes, in_steps=12, hidden_dim=64, n_blocks=2)
        stgcn_result = train_nn_traffic_model(
            stgcn, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=150, patience=30, batch_size=32
        )
        stgcn_pred = self._predict_traffic(stgcn_result['model'], X_test, adj)
        results['STGCN'] = self._compute_traffic_metrics(stgcn_pred, y_test[:, :, 0])
        results['STGCN']['epochs'] = stgcn_result['epochs_trained']
        print(f"    MAE: {results['STGCN']['MAE']:.4f}, RMSE: {results['STGCN']['RMSE']:.4f}")
        self._save_model(stgcn_result['model'], f'stgcn_{dataset_name.lower()}')
        del stgcn, stgcn_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # DCRNN
        print("  Training DCRNN...")
        dcrnn = DCRNN(n_nodes, in_steps=12, hidden_dim=64, n_layers=2)
        dcrnn_result = train_nn_traffic_model(
            dcrnn, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=150, patience=30, batch_size=32
        )
        dcrnn_pred = self._predict_traffic(dcrnn_result['model'], X_test, adj)
        results['DCRNN'] = self._compute_traffic_metrics(dcrnn_pred, y_test[:, :, 0])
        results['DCRNN']['epochs'] = dcrnn_result['epochs_trained']
        print(f"    MAE: {results['DCRNN']['MAE']:.4f}, RMSE: {results['DCRNN']['RMSE']:.4f}")
        self._save_model(dcrnn_result['model'], f'dcrnn_{dataset_name.lower()}')
        del dcrnn, dcrnn_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Graph WaveNet
        print("  Training Graph WaveNet...")
        gwnet = GraphWaveNet(n_nodes, in_steps=12, hidden_dim=32, n_layers=8)
        gwnet_result = train_nn_traffic_model(
            gwnet, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=150, patience=30, batch_size=32
        )
        gwnet_pred = self._predict_traffic(gwnet_result['model'], X_test, adj)
        results['Graph WaveNet'] = self._compute_traffic_metrics(gwnet_pred, y_test[:, :, 0])
        results['Graph WaveNet']['epochs'] = gwnet_result['epochs_trained']
        print(f"    MAE: {results['Graph WaveNet']['MAE']:.4f}, RMSE: {results['Graph WaveNet']['RMSE']:.4f}")
        self._save_model(gwnet_result['model'], f'gwnet_{dataset_name.lower()}')
        del gwnet, gwnet_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # AGCRN
        print("  Training AGCRN...")
        agcrn = AGCRN(n_nodes, in_steps=12, hidden_dim=64, n_layers=2)
        agcrn_result = train_nn_traffic_model(
            agcrn, X_train, y_train, X_val, y_val, adj,
            device=self.device, epochs=150, patience=30, batch_size=32
        )
        agcrn_pred = self._predict_traffic(agcrn_result['model'], X_test, adj)
        results['AGCRN'] = self._compute_traffic_metrics(agcrn_pred, y_test[:, :, 0])
        results['AGCRN']['epochs'] = agcrn_result['epochs_trained']
        print(f"    MAE: {results['AGCRN']['MAE']:.4f}, RMSE: {results['AGCRN']['RMSE']:.4f}")
        self._save_model(agcrn_result['model'], f'agcrn_{dataset_name.lower()}')
        del agcrn, agcrn_result
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.results[f'traffic_{dataset_name}'] = results
        return results
    
    def run_link_baselines(self, dataset_name: str = 'Cora') -> Dict[str, Dict]:
        """Run all link prediction baselines."""
        print(f"\n{'='*70}")
        print(f"Link Prediction Baselines - {dataset_name}")
        print('='*70)
        
        # Load data
        features, adj, labels = self.data_loader.load_citation_data(dataset_name)
        link_data = self.data_loader.prepare_link_prediction_data(train_ratio=0.8)
        
        # Prepare edges and labels
        train_edges = np.vstack([link_data['train_pos'], link_data['train_neg']])
        train_labels = np.concatenate([
            np.ones(len(link_data['train_pos'])),
            np.zeros(len(link_data['train_neg']))
        ])
        
        val_edges = np.vstack([link_data['val_pos'], link_data['val_neg']])
        val_labels = np.concatenate([
            np.ones(len(link_data['val_pos'])),
            np.zeros(len(link_data['val_neg']))
        ])
        
        test_edges = np.vstack([link_data['test_pos'], link_data['test_neg']])
        test_labels = np.concatenate([
            np.ones(len(link_data['test_pos'])),
            np.zeros(len(link_data['test_neg']))
        ])
        
        print(f"  Train: {len(train_edges)}, Val: {len(val_edges)}, Test: {len(test_edges)}")
        
        results = {}
        
        # ====== Heuristic Baselines ======
        print("\n--- Heuristic Baselines ---")
        
        # Common Neighbors
        print("  Computing Common Neighbors...")
        cn = CommonNeighbors()
        cn.fit(adj)
        cn_pred = cn.predict(test_edges)
        results['Common Neighbors'] = self._compute_link_metrics(cn_pred, test_labels)
        print(f"    AUC: {results['Common Neighbors']['AUC']:.4f}, AP: {results['Common Neighbors']['AP']:.4f}")
        
        # Adamic-Adar
        print("  Computing Adamic-Adar...")
        aa = AdamicAdar()
        aa.fit(adj)
        aa_pred = aa.predict(test_edges)
        results['Adamic-Adar'] = self._compute_link_metrics(aa_pred, test_labels)
        print(f"    AUC: {results['Adamic-Adar']['AUC']:.4f}, AP: {results['Adamic-Adar']['AP']:.4f}")
        
        # Jaccard
        print("  Computing Jaccard...")
        jc = JaccardCoefficient()
        jc.fit(adj)
        jc_pred = jc.predict(test_edges)
        results['Jaccard'] = self._compute_link_metrics(jc_pred, test_labels)
        print(f"    AUC: {results['Jaccard']['AUC']:.4f}, AP: {results['Jaccard']['AP']:.4f}")
        
        # ====== Neural Baselines ======
        print("\n--- Neural Baselines ---")
        
        n_nodes = features.shape[0]
        n_features = features.shape[1]
        
        # Node2Vec + MLP
        print("  Training Node2Vec+MLP...")
        n2v = Node2VecMLP(n_nodes, embed_dim=128, hidden_dim=64)
        n2v_result = self._train_node2vec(n2v, train_edges, train_labels, val_edges, val_labels)
        n2v_pred = self._predict_link_n2v(n2v_result['model'], test_edges)
        results['Node2Vec+MLP'] = self._compute_link_metrics(n2v_pred, test_labels)
        results['Node2Vec+MLP']['epochs'] = n2v_result['epochs_trained']
        print(f"    AUC: {results['Node2Vec+MLP']['AUC']:.4f}, AP: {results['Node2Vec+MLP']['AP']:.4f}")
        self._save_model(n2v_result['model'], f'node2vec_{dataset_name.lower()}')
        
        # ====== SOTA Models ======
        print("\n--- SOTA Models ---")
        
        # GAE
        print("  Training GAE...")
        gae = GAE(n_features, hidden_dim=128, embed_dim=64)
        gae_result = train_link_model(
            gae, features, adj, train_edges, train_labels, val_edges, val_labels,
            device=self.device, epochs=200, patience=30
        )
        gae_pred = self._predict_link(gae_result['model'], features, adj, test_edges)
        results['GAE'] = self._compute_link_metrics(gae_pred, test_labels)
        results['GAE']['epochs'] = gae_result['epochs_trained']
        print(f"    AUC: {results['GAE']['AUC']:.4f}, AP: {results['GAE']['AP']:.4f}")
        self._save_model(gae_result['model'], f'gae_{dataset_name.lower()}')
        
        # VGAE
        print("  Training VGAE...")
        vgae = VGAE(n_features, hidden_dim=128, embed_dim=64)
        vgae_result = train_link_model(
            vgae, features, adj, train_edges, train_labels, val_edges, val_labels,
            device=self.device, epochs=200, patience=30
        )
        vgae_pred = self._predict_link_vgae(vgae_result['model'], features, adj, test_edges)
        results['VGAE'] = self._compute_link_metrics(vgae_pred, test_labels)
        results['VGAE']['epochs'] = vgae_result['epochs_trained']
        print(f"    AUC: {results['VGAE']['AUC']:.4f}, AP: {results['VGAE']['AP']:.4f}")
        self._save_model(vgae_result['model'], f'vgae_{dataset_name.lower()}')
        
        # SEAL (simplified)
        print("  Training SEAL...")
        seal = SEAL(n_features, hidden_dim=128, embed_dim=64)
        seal_result = train_link_model(
            seal, features, adj, train_edges, train_labels, val_edges, val_labels,
            device=self.device, epochs=200, patience=30
        )
        seal_pred = self._predict_link(seal_result['model'], features, adj, test_edges)
        results['SEAL'] = self._compute_link_metrics(seal_pred, test_labels)
        results['SEAL']['epochs'] = seal_result['epochs_trained']
        print(f"    AUC: {results['SEAL']['AUC']:.4f}, AP: {results['SEAL']['AP']:.4f}")
        self._save_model(seal_result['model'], f'seal_{dataset_name.lower()}')
        
        # NCN
        print("  Training NCN...")
        ncn = NCN(n_features, hidden_dim=128, embed_dim=64)
        ncn_result = train_link_model(
            ncn, features, adj, train_edges, train_labels, val_edges, val_labels,
            device=self.device, epochs=200, patience=30
        )
        ncn_pred = self._predict_link(ncn_result['model'], features, adj, test_edges)
        results['NCN'] = self._compute_link_metrics(ncn_pred, test_labels)
        results['NCN']['epochs'] = ncn_result['epochs_trained']
        print(f"    AUC: {results['NCN']['AUC']:.4f}, AP: {results['NCN']['AP']:.4f}")
        self._save_model(ncn_result['model'], f'ncn_{dataset_name.lower()}')
        
        self.results[f'link_{dataset_name}'] = results
        return results
    
    def _predict_traffic(self, model: nn.Module, X: np.ndarray, adj: np.ndarray, 
                         needs_adj: bool = None, batch_size: int = 64) -> np.ndarray:
        """Make traffic predictions in batches to avoid OOM."""
        model.eval()
        adj_t = torch.FloatTensor(adj).to(self.device)
        
        # Auto-detect if model needs adjacency
        if needs_adj is None:
            model_name = getattr(model, 'name', model.__class__.__name__)
            needs_adj = model_name in ['STGCN', 'DCRNN', 'Graph WaveNet', 'AGCRN']
        
        predictions = []
        n_samples = X.shape[0]
        
        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                batch_X = torch.FloatTensor(X[i:i+batch_size]).to(self.device)
                
                if needs_adj:
                    batch_pred = model(batch_X, adj_t)
                else:
                    batch_pred = model(batch_X)
                
                predictions.append(batch_pred.cpu().numpy())
                
                # Clear intermediate tensors
                del batch_X, batch_pred
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return np.concatenate(predictions, axis=0)
    
    def _predict_link(self, model: nn.Module, features: np.ndarray, 
                      adj: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Make link predictions."""
        model.eval()
        
        # Normalize adjacency
        adj_norm = adj + np.eye(adj.shape[0])
        deg = adj_norm.sum(axis=1)
        deg_inv_sqrt = np.power(deg, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0
        adj_norm = deg_inv_sqrt[:, None] * adj_norm * deg_inv_sqrt[None, :]
        
        features_t = torch.FloatTensor(features).to(self.device)
        adj_t = torch.FloatTensor(adj_norm).to(self.device)
        edges_t = torch.LongTensor(edges).to(self.device)
        
        with torch.no_grad():
            pred = torch.sigmoid(model(features_t, adj_t, edges_t))
        
        return pred.cpu().numpy()
    
    def _predict_link_vgae(self, model: nn.Module, features: np.ndarray,
                           adj: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Make VGAE predictions."""
        model.eval()
        
        adj_norm = adj + np.eye(adj.shape[0])
        deg = adj_norm.sum(axis=1)
        deg_inv_sqrt = np.power(deg, -0.5)
        deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0
        adj_norm = deg_inv_sqrt[:, None] * adj_norm * deg_inv_sqrt[None, :]
        
        features_t = torch.FloatTensor(features).to(self.device)
        adj_t = torch.FloatTensor(adj_norm).to(self.device)
        edges_t = torch.LongTensor(edges).to(self.device)
        
        with torch.no_grad():
            pred, _, _ = model(features_t, adj_t, edges_t)
            pred = torch.sigmoid(pred)
        
        return pred.cpu().numpy()
    
    def _train_node2vec(self, model: nn.Module, train_edges: np.ndarray,
                        train_labels: np.ndarray, val_edges: np.ndarray,
                        val_labels: np.ndarray) -> Dict[str, Any]:
        """Train Node2Vec+MLP model."""
        from sklearn.metrics import roc_auc_score
        
        model = model.to(self.device)
        train_edges_t = torch.LongTensor(train_edges).to(self.device)
        train_labels_t = torch.FloatTensor(train_labels).to(self.device)
        val_edges_t = torch.LongTensor(val_edges).to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        
        best_val_auc = 0
        best_state = None
        patience_counter = 0
        
        for epoch in range(200):
            model.train()
            optimizer.zero_grad()
            
            pred = model(train_edges_t)
            loss = F.binary_cross_entropy_with_logits(pred, train_labels_t)
            loss.backward()
            optimizer.step()
            
            model.eval()
            with torch.no_grad():
                val_pred = torch.sigmoid(model(val_edges_t)).cpu().numpy()
                val_auc = roc_auc_score(val_labels, val_pred)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 30:
                    break
        
        if best_state:
            model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        
        return {'model': model, 'best_val_auc': best_val_auc, 'epochs_trained': epoch + 1}
    
    def _predict_link_n2v(self, model: nn.Module, edges: np.ndarray) -> np.ndarray:
        """Make Node2Vec predictions."""
        model.eval()
        edges_t = torch.LongTensor(edges).to(self.device)
        
        with torch.no_grad():
            pred = torch.sigmoid(model(edges_t))
        
        return pred.cpu().numpy()
    
    def _compute_traffic_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Compute traffic prediction metrics."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        
        mae = mean_absolute_error(target_flat, pred_flat)
        mse = mean_squared_error(target_flat, pred_flat)
        rmse = np.sqrt(mse)
        
        try:
            r2 = r2_score(target_flat, pred_flat)
        except:
            r2 = 0.0
        
        mask = np.abs(target_flat) > 1e-5
        if mask.sum() > 0:
            mape = np.mean(np.abs((pred_flat[mask] - target_flat[mask]) / target_flat[mask])) * 100
        else:
            mape = 0.0
        
        return {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'R2': float(r2)
        }
    
    def _compute_link_metrics(self, predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Compute link prediction metrics."""
        from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
        
        try:
            auc = roc_auc_score(labels, predictions)
        except:
            auc = 0.5
        
        try:
            ap = average_precision_score(labels, predictions)
        except:
            ap = 0.5
        
        pred_binary = (predictions > 0.5).astype(int)
        f1 = f1_score(labels, pred_binary, zero_division=0)
        acc = accuracy_score(labels, pred_binary)
        
        return {
            'AUC': float(auc),
            'AP': float(ap),
            'F1': float(f1),
            'Accuracy': float(acc)
        }
    
    def _save_model(self, model: nn.Module, name: str):
        """Save trained model."""
        model_path = self.output_dir / 'models' / f'{name}.pt'
        torch.save(model.state_dict(), model_path)
    
    def save_results(self):
        """Save all results to JSON."""
        results_path = self.output_dir / 'baseline_results.json'
        
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✅ Results saved to {results_path}")
        return results_path
    
    def run_all(self):
        """Run all baseline experiments."""
        start_time = time.time()
        
        print("\n" + "🔬" * 35)
        print("Baseline and SOTA Model Experiments")
        print("🔬" * 35)
        print(f"\n📁 Results will be saved to: {self.output_dir}")
        
        # Traffic prediction
        try:
            self.run_traffic_baselines('METR-LA')
        except Exception as e:
            print(f"  ⚠️ METR-LA failed: {e}")
        
        try:
            self.run_traffic_baselines('PEMS-BAY')
        except Exception as e:
            print(f"  ⚠️ PEMS-BAY failed: {e}")
        
        # Link prediction
        try:
            self.run_link_baselines('Cora')
        except Exception as e:
            print(f"  ⚠️ Cora failed: {e}")
        
        try:
            self.run_link_baselines('Citeseer')
        except Exception as e:
            print(f"  ⚠️ Citeseer failed: {e}")
        
        # Save results
        self.save_results()
        
        total_time = time.time() - start_time
        print(f"\n✅ All experiments completed in {total_time/60:.2f} minutes")
        print(f"📁 Results saved to: {self.output_dir}")
        
        return self.results


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    
    from universal_data_loader import UniversalDataLoader
    
    # Setup data loader
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data'
    
    data_loader = UniversalDataLoader(str(data_dir))
    
    # Run experiments
    runner = BaselineExperimentRunner(data_loader)
    results = runner.run_all()
    
    # Print summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    
    for task, task_results in results.items():
        print(f"\n{task}:")
        for model, metrics in task_results.items():
            if 'MAE' in metrics:
                print(f"  {model}: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")
            elif 'AUC' in metrics:
                print(f"  {model}: AUC={metrics['AUC']:.4f}, AP={metrics['AP']:.4f}")

