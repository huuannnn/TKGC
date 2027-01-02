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
from datasets import history_ops
from training import losses
""", namespace)
    for cell in cells:
        src = ''.join(cell['source'])
        if src.startswith(('class BaseRelationEmbedding', 'def _as_dtype', 'class GlobalRelationDynamics',
                           'from dataclasses import dataclass', 'class QueryEncoding',
                           'class InductiveRepresentationComposer', 'class _UnifiedMultiPoleMixtureFn',
                           'class SphericalQueryDecoder', 'class Model(', 'model_config =')):
            exec(src, namespace)
    return namespace
