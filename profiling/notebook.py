"""Load the model definitions shared by the standalone profiler and tests."""
import json
from pathlib import Path


def notebook_model():
    """Load actual classes without running training, plotting or notebook reloads."""
    cells = json.loads((Path(__file__).resolve().parents[1] / 'main.ipynb').read_text())['cells']
    namespace = {}
    exec("""
import math, weakref, bisect
from collections import OrderedDict
from typing import Any, Optional
import torch
from torch import nn
import torch.nn.functional as F
import history_ops, losses
from history_ops import WindowDiffusionIndex
""", namespace)
    for cell in cells:
        src = ''.join(cell['source'])
        if src.startswith(('class BaseRelationEmbedding', 'def _as_dtype', 'class GlobalRelationDynamics',
                           'class InductiveRepresentationComposer', 'class _ChunkedFlatLogSumExp',
                           'class Model(', 'model_config =')):
            exec(src, namespace)
    return namespace
