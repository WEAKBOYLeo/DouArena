"""End-to-end training smoke tests for DouZero (DMC) and PerfectDou (PPO)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import douarena
from douarena.control.train import run_training


def test_e2e_douzero_smoke(tmp_path: Path):
    metrics = run_training(
        algo="douzero",
        updates=2,
        episodes_per_update=24,
        workers=2,
        games_per_worker=12,
        max_batch_states=32,
        max_wait_us=100,
        seed=101,
        device="cpu",
        use_bf16=False,
        out_dir=str(tmp_path / "dz_run"),
        save_every=2,
    )
    assert np.isfinite(metrics["mean_loss"])
    assert metrics["total_steps"] > 0
    assert (tmp_path / "dz_run" / "metrics.jsonl").exists()
    assert (tmp_path / "dz_run" / "checkpoints" / "douzero_u2.pt").exists()


def test_e2e_perfectdou_smoke(tmp_path: Path):
    metrics = run_training(
        algo="perfectdou",
        updates=2,
        episodes_per_update=24,
        workers=2,
        games_per_worker=12,
        max_batch_states=32,
        max_wait_us=100,
        seed=202,
        device="cpu",
        use_bf16=False,
        out_dir=str(tmp_path / "pd_run"),
        save_every=2,
    )
    assert np.isfinite(metrics["mean_pg_loss"])
    assert np.isfinite(metrics["mean_v_loss"])
    assert metrics["total_steps"] > 0
    assert (tmp_path / "pd_run" / "metrics.jsonl").exists()
    assert (tmp_path / "pd_run" / "checkpoints" / "perfectdou_u2.pt").exists()
