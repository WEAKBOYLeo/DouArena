"""Fixed-deck duplicate evaluator, DouZero checkpoint loader, and Elo rating table."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from douarena._douarena_ext import (
    POLICY_RANDOM,
    POLICY_RULE,
    RewardMode,
    RuntimeConfig,
    WorkerPool,
)
from douarena.adapters.douzero.featurizer import DouZeroFeaturizer
from douarena.adapters.douzero.models import FarmerLstmModel, LandlordLstmModel
from douarena.inference_server import PolicyBundle, PolicyRegistry, TorchInferenceServer
from douarena.protocol import InferenceSpec


@dataclass
class DuplicateEvalResult:
    num_decks: int
    total_games: int
    landlord_wp: float
    peasant_wp: float
    overall_wp: float
    landlord_adp: float
    peasant_adp: float
    overall_adp: float
    wp_ci95: float
    wall_seconds: float


def load_douzero_ckpt_bundle(
    ckpt_dir: str | Path,
    device: str | torch.device = "cpu",
    featurizer: DouZeroFeaturizer | None = None,
) -> PolicyBundle:
    """Loads official kwai/DouZero .ckpt weights (strict=True) into DouArena models."""
    ckpt_path = Path(ckpt_dir)
    dev = torch.device(device)
    fz = featurizer or DouZeroFeaturizer(device=dev)

    models: Dict[int, torch.nn.Module] = {
        0: LandlordLstmModel().to(dev),
        1: FarmerLstmModel().to(dev),
        2: FarmerLstmModel().to(dev),
    }
    names = {0: "landlord.ckpt", 1: "landlord_down.ckpt", 2: "landlord_up.ckpt"}

    for seat, fname in names.items():
        p = ckpt_path / fname
        try:
            sd = torch.load(p, map_location=dev, weights_only=True)
        except TypeError:
            sd = torch.load(p, map_location=dev)
        models[seat].load_state_dict(sd, strict=True)
        models[seat].eval()

    return PolicyBundle(
        actors=models,
        critics={},
        featurizer=fz,
        spec=InferenceSpec(
            algo_mode="douzero", eps=0.0, deterministic=True, compute_value=False
        ),
        version=1,
    )


def duplicate_evaluate(
    registry: PolicyRegistry,
    server: TorchInferenceServer,
    policy_a: int,
    policy_b: int,
    num_decks: int = 200,
    eval_seed: int = 20260101,
    num_workers: int = 8,
    games_per_worker: int = 32,
    max_batch_states: int = 256,
) -> DuplicateEvalResult:
    """Plays `num_decks` deals twice, swapping Landlord and Peasants between A and B."""
    cfg = RuntimeConfig()
    cfg.num_workers = max(1, min(num_workers, num_decks))
    cfg.games_per_worker = max(1, min(games_per_worker, num_decks))
    cfg.max_batch_states = max_batch_states
    cfg.max_wait_us = 100
    cfg.seed = eval_seed
    cfg.compute_oracle = False
    cfg.skip_single_action_infer = True
    cfg.record_trajectories = False
    cfg.reward_mode = RewardMode.DouZeroADP
    cfg.pin_threads = False

    backend = server.make_backend()

    # Leg 1: A plays Landlord (seat 0), B plays Peasants (seats 1, 2)
    cfg.seat_policy_ids = [policy_a, policy_b, policy_b]
    pool1 = WorkerPool(cfg, backend)
    sum1 = pool1.collect_episodes(num_decks)

    # Leg 2: B plays Landlord (seat 0), A plays Peasants (seats 1, 2)
    cfg.seat_policy_ids = [policy_b, policy_a, policy_a]
    pool2 = WorkerPool(cfg, backend)
    sum2 = pool2.collect_episodes(num_decks)

    a_landlord_wins = sum1.landlord_wins
    a_peasant_wins = num_decks - sum2.landlord_wins

    landlord_wp = a_landlord_wins / float(num_decks)
    peasant_wp = a_peasant_wins / float(num_decks)
    overall_wp = 0.5 * (landlord_wp + peasant_wp)

    # Note: landlord_score_sum is in DouZeroADP units (±2^bombs from landlord POV).
    landlord_adp = sum1.landlord_score_sum / float(num_decks)
    peasant_adp = -sum2.landlord_score_sum / float(num_decks)
    overall_adp = 0.5 * (landlord_adp + peasant_adp)

    # Binomial standard error over 2 * num_decks games
    se = math.sqrt(max(1e-9, overall_wp * (1.0 - overall_wp)) / (2.0 * num_decks))
    wp_ci95 = 1.96 * se

    return DuplicateEvalResult(
        num_decks=num_decks,
        total_games=2 * num_decks,
        landlord_wp=landlord_wp,
        peasant_wp=peasant_wp,
        overall_wp=overall_wp,
        landlord_adp=landlord_adp,
        peasant_adp=peasant_adp,
        overall_adp=overall_adp,
        wp_ci95=wp_ci95,
        wall_seconds=sum1.wall_seconds + sum2.wall_seconds,
    )


def compute_elo_ratings(
    matches: Sequence[Tuple[str, str, float]],
    initial_elo: float = 1500.0,
    k_factor: float = 16.0,
    iterations: int = 50,
) -> Dict[str, float]:
    """Computes Elo ratings from (player_a, player_b, score_a_in_[0,1]) match tuples."""
    names = sorted({p for m in matches for p in (m[0], m[1])})
    elo = {n: initial_elo for n in names}
    for _ in range(iterations):
        for a, b, score_a in matches:
            ea = 1.0 / (1.0 + 10.0 ** ((elo[b] - elo[a]) / 400.0))
            delta = k_factor * (score_a - ea)
            elo[a] += delta
            elo[b] -= delta
    return elo
