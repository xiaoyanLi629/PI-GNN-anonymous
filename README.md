# PI-GNN: Prior-Informed Graph Neural Networks for Link Prediction

[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![State-of-the-Art](https://img.shields.io/badge/SOTA-Link%20Prediction-gold.svg)]()

## Overview

**PI-GNN** (Prior-Informed Graph Neural Network) is a novel framework that achieves **state-of-the-art performance on link prediction** by effectively integrating domain knowledge priors into graph neural networks. The key insight is that graph structure priors (e.g., existing adjacency patterns, node similarity) are highly informative for predicting missing links, and learning to optimally combine these priors with data-driven representations leads to superior performance.

### Key Results

| Dataset | PI-GNN (Ours) | Best Baseline | Improvement |
|---------|---------------|---------------|-------------|
| **Cora** | AUC = **0.9957** | SEAL: 0.9822 | **+1.4%** |
| **Citeseer** | AUC = **0.9984** | NCN: 0.9628 | **+3.7%** |

PI-GNN significantly outperforms all baseline methods including SEAL, NCN, NCNC, BUDDY, Neo-GNN, GAE, and VGAE.

## Key Innovations

### 1. Learnable Prior Weighting (LPW)

LPW learns optimal weights to combine multiple prior adjacency matrices with data-driven representations:

$$A_{combined} = \sum_{k=0}^{K} \alpha_k \cdot P_k$$

where $\alpha_k = \text{softmax}(w_k / \tau)$ are learnable weights and $P_k$ are prior matrices (graph structure, feature similarity, etc.).

### 2. Dynamic LPW (D-LPW)

D-LPW extends LPW by generating weights dynamically based on input features:

$$\alpha(x) = \text{softmax}(W_\alpha \cdot h(x) / \tau)$$

This allows the model to adaptively adjust prior importance based on the specific input context.

### 3. Prior Distillation (PD)

Prior Distillation softly constrains learned representations to align with prior knowledge:

$$\mathcal{L}_{PD} = \text{KL}(P_{prior} \| P_{learned})$$

This acts as a principled regularization that incorporates domain knowledge without hard constraints.

### 4. Theoretical Guarantees

We provide rigorous theoretical analysis including:

- **Theorem 1**: D-LPW convergence rate bounds
- **Theorem 2**: PAC-Bayes generalization bounds showing priors reduce sample complexity
- **Theorem 3**: Optimality conditions for prior combination (KKT conditions)
- **Theorem 4**: Prior distillation as MAP estimation with variance reduction

## Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/PI-GNN.git
cd PI-GNN

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

**Core:**

- Python 3.10+
- PyTorch 2.0+
- PyTorch Geometric (torch-geometric, torch-scatter, torch-sparse)

**Scientific Computing:**

- NumPy >= 1.24.0
- SciPy >= 1.9.0
- Pandas >= 2.0.0
- scikit-learn >= 1.2.0

**Network Analysis:**

- NetworkX >= 3.0
- igraph >= 0.10.0

**Visualization:**

- Matplotlib >= 3.7.0
- Seaborn >= 0.12.0
- Plotly >= 5.0.0
- UMAP-learn >= 0.5.0

**Other:**

- neat-python == 0.92 (for evolutionary algorithms)
- tqdm, numba, h5py

## Project Structure

```
PI-GNN/
├── pignn/
│   ├── src/
│   │   ├── pignn_enhanced.py         # PI-GNN model implementation
│   │   ├── innovations.py            # LPW, D-LPW, Prior Distillation modules
│   │   ├── theoretical_analysis.py   # Theoretical proofs and verification
│   │   ├── universal_data_loader.py  # Data loading utilities
│   │   ├── baseline_models.py        # Baseline model implementations
│   │   ├── official_baselines.py     # Official baseline wrappers
│   │   ├── sota_models_2024.py       # Recent SOTA models
│   │   └── generate_*.py             # Publication figure generation scripts
│   ├── experiments/
│   │   ├── run_pignn_enhanced.py     # Main PI-GNN experiment script
│   │   ├── run_all_baselines.py      # Baseline experiments
│   │   ├── run_ablation_study.py     # Ablation study experiments
│   │   ├── run_hyperparameter_sensitivity.py  # Hyperparameter analysis
│   │   └── run_theoretical_verification.py    # Theoretical verification
│   ├── configs/
│   │   └── neat_config.txt           # NEAT algorithm configuration
│   └── requirements.txt              # Python dependencies
├── data/
│   ├── citation/                     # Citation network datasets
│   │   ├── Cora/
│   │   └── Citeseer/
│   └── traffic/                      # Traffic prediction datasets
│       ├── METR-LA/
│       └── PEMS-BAY/
├── docs/
│   ├── PI-GNN_Architecture_Document.md
│   └── THREE_INNOVATIONS_IMPLEMENTATION.md
├── icml2026_project_3/               # ICML 2026 paper submission
│   ├── example_paper.tex             # Main paper source
│   ├── example_paper.pdf             # Compiled paper
│   └── figures/                      # Paper figures
├── results/
│   ├── final_results.json            # All experimental results
│   ├── final_results_summary.md      # Results summary
│   ├── ablation_study/               # Ablation study results
│   ├── hyperparameter_sensitivity/   # Hyperparameter analysis results
│   └── theoretical_verification/     # Theoretical verification results
├── results_baselines/                # Baseline experiment results
├── results_pignn/                    # PI-GNN experiment results
└── README.md
```

## Datasets

### Link Prediction Benchmarks (Citation Networks)

| Dataset | Nodes | Features | Edges | Classes | Description |
|---------|-------|----------|-------|---------|-------------|
| **Cora** | 2,708 | 1,433 | 5,278 | 7 | Citation network |
| **Citeseer** | 3,312 | 3,703 | 4,598 | 6 | Citation network |

### Traffic Prediction Benchmarks

| Dataset | Sensors | Time Steps | Description |
|---------|---------|------------|-------------|
| **METR-LA** | 207 | 34,272 | Los Angeles traffic speed data |
| **PEMS-BAY** | 325 | 52,116 | San Francisco Bay Area traffic data |

## Quick Start

### Link Prediction Example

```python
import torch
from pignn.src.universal_data_loader import UniversalDataLoader
from pignn.src.pignn_enhanced import PIGNNEnhancedForLink

# Load data
loader = UniversalDataLoader('./data')
features, adjacency, labels = loader.load_citation_data('Cora')
link_data = loader.prepare_link_prediction_data()

# Create model
model = PIGNNEnhancedForLink(
    n_nodes=features.shape[0],
    in_dim=features.shape[1],
    hidden_dim=64,
    n_priors=2  # graph structure + feature similarity
)

# Prepare prior matrices
prior_matrices = [
    adjacency,  # Graph structure prior
    compute_feature_similarity(features)  # Feature similarity prior
]

# Training
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(100):
    model.train()
    pos_scores, neg_scores = model(
        features, adjacency, prior_matrices,
        link_data['train_pos'], link_data['train_neg']
    )
    loss = model.compute_loss(pos_scores, neg_scores)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Evaluation
model.eval()
auc, ap = evaluate_link_prediction(model, link_data['val_pos'], link_data['val_neg'])
print(f"AUC: {auc:.4f}, AP: {ap:.4f}")
```

## Running Experiments

### Run PI-GNN Experiments

```bash
# Run PI-GNN on all datasets (5 runs with different seeds)
python pignn/experiments/run_pignn_enhanced.py

# Results saved to results_pignn/<timestamp>/
```

### Run Baseline Experiments

```bash
# Run all baseline models
python pignn/experiments/run_all_baselines.py

# Results saved to results_baselines/<timestamp>/
```

### Run Ablation Study

```bash
# Run ablation study to evaluate D-LPW contribution
python pignn/experiments/run_ablation_study.py

# Results saved to results/ablation_study/
```

### Run Hyperparameter Sensitivity Analysis

```bash
# Analyze sensitivity to hidden_dim, n_layers, distillation_weight, learning_rate
python pignn/experiments/run_hyperparameter_sensitivity.py

# Results saved to results/hyperparameter_sensitivity/
```

### Run Theoretical Verification

```bash
# Verify theoretical claims (convergence, generalization, KKT conditions)
python pignn/experiments/run_theoretical_verification.py

# Results saved to results/theoretical_verification/
```

## Experimental Results

### Link Prediction Performance

#### Cora Dataset

| Rank | Model | AUC ↑ | AP ↑ | F1 ↑ | Accuracy ↑ |
|:---:|-------|-------|------|------|------------|
| **1** | **PI-GNN (Ours)** | **0.9957±0.0003** | **0.9941±0.0009** | **0.9697±0.0027** | **0.9689±0.0028** |
| 2 | SEAL | 0.9822±0.0016 | 0.9794±0.0013 | 0.9307±0.0064 | 0.9264±0.0073 |
| 3 | NCN | 0.9739±0.0082 | 0.9732±0.0080 | 0.9129±0.0180 | 0.9130±0.0167 |
| 4 | VGAE | 0.9515±0.0048 | 0.9498±0.0046 | 0.7927±0.0098 | 0.7386±0.0158 |
| 5 | NCNC | 0.9465±0.0142 | 0.9506±0.0105 | 0.8901±0.0139 | 0.8895±0.0146 |
| 6 | BUDDY | 0.9146±0.0470 | 0.9231±0.0312 | 0.8388±0.0595 | 0.8364±0.0581 |
| 7 | GAE | 0.9060±0.0769 | 0.9064±0.0641 | 0.7805±0.0570 | 0.7115±0.1058 |
| 8 | Neo-GNN | 0.8237±0.0098 | 0.8675±0.0113 | 0.7045±0.0000 | 0.7682±0.0000 |

#### Citeseer Dataset

| Rank | Model | AUC ↑ | AP ↑ | F1 ↑ | Accuracy ↑ |
|:---:|-------|-------|------|------|------------|
| **1** | **PI-GNN (Ours)** | **0.9984±0.0008** | **0.9983±0.0012** | **0.9711±0.0044** | **0.9704±0.0047** |
| 2 | NCN | 0.9628±0.0036 | 0.9603±0.0030 | 0.8937±0.0136 | 0.8903±0.0118 |
| 3 | SEAL | 0.9618±0.0088 | 0.9558±0.0119 | 0.9038±0.0117 | 0.8954±0.0142 |
| 4 | VGAE | 0.9426±0.0044 | 0.9446±0.0033 | 0.7732±0.0050 | 0.7071±0.0082 |
| 5 | GAE | 0.9420±0.0018 | 0.9365±0.0029 | 0.7920±0.0043 | 0.7377±0.0070 |
| 6 | NCNC | 0.8941±0.0029 | 0.9177±0.0019 | 0.8360±0.0000 | 0.8556±0.0000 |
| 7 | BUDDY | 0.8197±0.0015 | 0.8635±0.0021 | 0.6917±0.0231 | 0.7550±0.0076 |
| 8 | Neo-GNN | 0.7805±0.0069 | 0.8354±0.0068 | 0.6291±0.0000 | 0.7286±0.0000 |

### Ablation Study Summary

The ablation study demonstrates that **D-LPW is essential** for benefiting from prior knowledge:

| Variant | Cora AUC | Δ vs Base | Citeseer AUC | Δ vs Base |
|---------|----------|-----------|--------------|-----------|
| No Prior (Base) | 0.9896±0.0013 | -- | 0.9954±0.0009 | -- |
| Single Prior (Fixed) | 0.9736±0.0027 | **-1.62%** | 0.9894±0.0005 | **-0.60%** |
| Multi Prior (Equal) | 0.9852±0.0015 | -0.44% | 0.9962±0.0006 | +0.08% |
| Multi Prior (Static LPW) | 0.9854±0.0022 | -0.43% | 0.9969±0.0004 | +0.15% |
| **PI-GNN (D-LPW)** | **0.9908±0.0004** | **+0.12%** | **0.9976±0.0005** | **+0.22%** |

**Key Finding**: Simply adding priors can **hurt** performance. D-LPW is the **only** method that improves over the No Prior baseline on both datasets.

### Experimental Setup

- **Number of runs**: 5 (seeds: 42, 43, 44, 45, 46)
- **Metrics**: Mean ± Standard Deviation
- **Early stopping**: Patience = 10-50 epochs
- **Hardware**: NVIDIA GPU with 48GB memory

## Mathematical Foundation

### Theorem 1: D-LPW Convergence

Under bounded weight generator and input features, D-LPW weights converge:

$$\mathbb{E}[\|\nabla \mathcal{L}(\alpha_t)\|^2] \leq O(1/\sqrt{T})$$

### Theorem 2: Generalization Bound

The prior-informed generalization bound:

$$\mathcal{L}_{test} \leq \mathcal{L}_{train} + \sqrt{\frac{\text{KL}(Q \| P_{prior}) + \log(n/\delta)}{2n}}$$

This shows that priors reduce sample complexity by providing a better prior distribution.

### Theorem 3: Optimal Prior Combination

The learned weights satisfy the KKT conditions for the constrained optimization:

$$\min_{\alpha} \mathcal{L}(\sum_k \alpha_k P_k) \quad \text{s.t.} \quad \sum_k \alpha_k = 1, \alpha_k \geq 0$$

See `pignn/src/theoretical_analysis.py` for complete proofs and empirical verification.

## Why PI-GNN Works for Link Prediction

The key insight is that **graph structure priors are highly informative for link prediction**:

1. **Existing edges encode connectivity patterns**: Nodes that are already connected to similar neighbors are likely to be connected themselves.

2. **Feature similarity indicates potential links**: Nodes with similar features (in citation networks, similar paper topics) are more likely to cite each other.

3. **LPW learns optimal combination**: Rather than manually tuning how to combine these priors, LPW learns the optimal weights from data.

4. **Prior Distillation provides regularization**: By softly constraining the learned representations to align with priors, we prevent overfitting and improve generalization.

## Citation

If you use PI-GNN in your research, please cite:

```bibtex
@inproceedings{pignn2026,
  title={PI-GNN: Prior-Informed Graph Neural Networks for Link Prediction},
  author={Anonymous},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Documentation

For more detailed information, see the `docs/` directory:

- `PI-GNN_Architecture_Document.md` - Detailed architecture description
- `THREE_INNOVATIONS_IMPLEMENTATION.md` - Implementation details of LPW, D-LPW, and Prior Distillation

## Acknowledgments

- PyTorch Geometric for graph neural network utilities
- torch_geometric_temporal for spatio-temporal GNN implementations
- The link prediction community for benchmark datasets
