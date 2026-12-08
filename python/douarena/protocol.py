"""Core Python protocols for DouArena featurizers and RL algorithm adapters."""

from dataclasses import dataclass
from typing import Any, Dict, Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn

from ._douarena_ext import raw_obs_dtype

RAW_OBS_DTYPE: np.dtype = raw_obs_dtype()


@dataclass
class InferenceSpec:
    algo_mode: str  # "douzero" | "perfectdou"
    eps: float = 0.0
    deterministic: bool = False
    compute_value: bool = True


@runtime_checkable
class Featurizer(Protocol):
    device: torch.device

    def to(self, device: torch.device) -> "Featurizer": ...


@runtime_checkable
class AlgoAdapter(Protocol):
    featurizer: Featurizer

    def build_models(self) -> Dict[int, Dict[str, nn.Module]]: ...

    def inference_spec(self) -> InferenceSpec: ...

    def learn_step(self, store: Any) -> Dict[str, float]: ...
