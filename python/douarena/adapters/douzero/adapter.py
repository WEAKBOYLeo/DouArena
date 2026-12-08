"""DouZero Deep Monte-Carlo (DMC) learner & adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from douarena.inference_server import PolicyBundle, PolicyRegistry
from douarena.protocol import InferenceSpec
from .featurizer import DouZeroFeaturizer
from .models import FarmerLstmModel, LandlordLstmModel


@dataclass
class DouZeroConfig:
    objective: str = "adp"  # adp | wp | logadp
    lr: float = 1e-4
    alpha: float = 0.99
    rmsprop_eps: float = 1e-5
    max_grad_norm: float = 40.0
    batch_size: int = 1024
    exp_epsilon: float = 0.01


def compute_mc_returns(rewards: np.ndarray, terminal: np.ndarray) -> np.ndarray:
    """Computes undiscounted Monte-Carlo returns backpropagated from terminal steps."""
    n = rewards.shape[0]
    targets = np.empty(n, dtype=np.float32)
    running = 0.0
    for i in range(n - 1, -1, -1):
        if terminal[i]:
            running = float(rewards[i])
        else:
            running = float(rewards[i]) + running
        targets[i] = running
    return targets


class DMCLearner:
    def __init__(
        self,
        models: Dict[int, nn.Module],
        featurizer: DouZeroFeaturizer,
        cfg: DouZeroConfig,
        device: torch.device,
    ) -> None:
        self.models = models
        self.featurizer = featurizer
        self.cfg = cfg
        self.device = device
        self.optimizers = {
            seat: torch.optim.RMSprop(
                m.parameters(),
                lr=cfg.lr,
                alpha=cfg.alpha,
                eps=cfg.rmsprop_eps,
            )
            for seat, m in models.items()
        }
        self.versions = {0: 1, 1: 1, 2: 1}

    def update_seat(self, seat: int, batch: dict) -> Dict[str, float]:
        n = int(batch["num_steps"])
        if n == 0:
            return {"loss": 0.0, "steps": 0}

        obs_np = batch["obs"]
        aids_np = batch["chosen_action_id"]
        targets_np = compute_mc_returns(batch["reward"], batch["terminal"])

        model = self.models[seat]
        opt = self.optimizers[seat]
        model.train()

        # Shuffle indices in mini-batches
        perm = np.random.permutation(n)
        mb = self.cfg.batch_size
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, mb):
            idx = perm[start : start + mb]
            z, x = self.featurizer.encode_train_batch(obs_np[idx], aids_np[idx], seat=seat)
            tgt = torch.from_numpy(targets_np[idx]).to(self.device).unsqueeze(-1)

            pred = model(z, x)
            loss = ((pred - tgt) ** 2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.max_grad_norm)
            opt.step()

            total_loss += float(loss.item())
            n_batches += 1

        self.versions[seat] += 1
        return {"loss": total_loss / max(1, n_batches), "steps": float(n)}


class DouZeroAdapter:
    """Connects DouZero DMC models, featurizer, and learner into DouArena runtime."""

    def __init__(
        self,
        device: str | torch.device = "cpu",
        cfg: Optional[DouZeroConfig] = None,
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg or DouZeroConfig()
        self.featurizer = DouZeroFeaturizer(device=self.device)
        self.models: Dict[int, nn.Module] = self.build_models()
        self.learner = DMCLearner(self.models, self.featurizer, self.cfg, self.device)

    def build_models(self) -> Dict[int, nn.Module]:
        return {
            0: LandlordLstmModel().to(self.device),
            1: FarmerLstmModel().to(self.device),
            2: FarmerLstmModel().to(self.device),
        }

    def inference_spec(self) -> InferenceSpec:
        return InferenceSpec(
            algo_mode="douzero",
            eps=self.cfg.exp_epsilon,
            deterministic=False,
            compute_value=False,
        )

    def register_in(self, registry: PolicyRegistry, policy_id: int = 0) -> None:
        # Clone inference models so actor threads never race with optimizer.step()
        infer_actors = self.build_models()
        for s in range(3):
            infer_actors[s].load_state_dict(self.models[s].state_dict())
            infer_actors[s].eval()
        registry.register(
            policy_id,
            PolicyBundle(
                actors=infer_actors,
                critics={},
                featurizer=self.featurizer,
                spec=self.inference_spec(),
                version=1,
            ),
        )

    def learn_step(
        self,
        store,
        registry: Optional[PolicyRegistry] = None,
        policy_id: int = 0,
        max_steps_per_seat: int = 0,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        total_steps = 0.0
        total_loss = 0.0
        seats_updated = 0
        for seat in range(3):
            batch = store.consume_batch(seat, max_steps_per_seat)
            res = self.learner.update_seat(seat, batch)
            metrics[f"seat{seat}_loss"] = res["loss"]
            metrics[f"seat{seat}_steps"] = res["steps"]
            if res["steps"] > 0:
                total_steps += res["steps"]
                total_loss += res["loss"]
                seats_updated += 1
                if registry is not None:
                    registry.update_weights(
                        policy_id,
                        seat,
                        self.models[seat].state_dict(),
                        version=self.learner.versions[seat],
                    )
        metrics["mean_loss"] = total_loss / max(1, seats_updated)
        metrics["total_steps"] = total_steps
        return metrics
