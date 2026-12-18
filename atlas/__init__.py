'''
Authors: Craig Fouts, Eva Knežević, Sanja Vicković
License: MIT license
'''

try:   # 1.3.1: say what is wrong when PyTorch Geometric cannot be loaded (PyTorch 2.16 removed a function that version 2.8.1 needs)
    import torch_geometric.nn.conv
except ModuleNotFoundError:
    raise
except Exception as error:
    import torch as _torch

    raise ImportError(f'ATLAS could not load PyTorch Geometric with PyTorch {_torch.__version__}. ATLAS 1.3.1 was tested with PyTorch '
                      '2.13 to 2.15 and PyTorch Geometric 2.8.1; install one of these, for example: '
                      'python -m pip install "torch>=2.13,<2.16". See docs/installation.md') from error

from .core import *

__version__ = '1.3.1'

__all__ = [
    'ATLAS',
    'ATLASCounts',
    'decayed_learning_rate',
    'fall_rule_k',
    'grid_layout',
    'input_variance',
    'looks_like_visium_indices',
    'mixture_labels',
    'neighbourhood_size',
    'top_variable_genes',
    'warm_labels',
    'warm_scores'
]
