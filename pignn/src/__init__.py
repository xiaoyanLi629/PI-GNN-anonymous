"""
Spatial Gene Regulatory Network Evolution using NEAT

This package implements evolutionary algorithms for discovering optimal
neural network topologies for spatial gene regulatory network inference
from spatial transcriptomics data.
"""

__version__ = "0.1.0"
__author__ = "Spatial GRN NEAT Team"

from .data_loader import XeniumDataLoader
from .neat_grn_model import SpatialGRNEvolver
from .biological_priors import BiologicalPriorLoader
from .fitness_evaluator import SpatialGRNFitnessEvaluator
from .visualization import SpatialGRNVisualizer
from .utils import setup_logging, load_config

__all__ = [
    "XeniumDataLoader",
    "SpatialGRNEvolver", 
    "BiologicalPriorLoader",
    "SpatialGRNFitnessEvaluator",
    "SpatialGRNVisualizer",
    "setup_logging",
    "load_config"
]