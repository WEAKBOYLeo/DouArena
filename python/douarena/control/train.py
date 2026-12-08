"""Unified CLI training loop supporting DouZero (DMC) and PerfectDou (PPO)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from douarena._douarena_ext import RewardMode, RuntimeConfig, WorkerPool
from douarena.adapters.douzero import DouZeroAdapter
from douarena.adapters.perfectdou import PerfectDouAdapter
from douarena.control.monitor import MetricsMonitor
from douarena.inference_server import PolicyRegistry, TorchInferenceServer, resolve_device


def run_training(
    algo: str = "perfectdou",
    updates: int = 5,
    episodes_per_update: int = 128,
    workers: int = 8,
    games_per_worker: int = 16,
    max_batch_states: int = 256,
    max_wait_us: int = 200,
    seed: int = 1,
    device: str = "auto",
    use_bf16: bool = True,
    pin_threads: bool = False,
    use_smt: bool = False,
    out_dir: str = "runs/exp",
    save_every: int = 50,
) -> dict:
    dev = resolve_device(device)
    registry = PolicyRegistry()
    server = TorchInferenceServer(registry, device=dev, use_bf16=use_bf16, seed=seed)
    monitor = MetricsMonitor(out_dir)

    rc = RuntimeConfig()
    rc.num_workers = workers
    rc.games_per_worker = games_per_worker
    rc.max_batch_states = max_batch_states
    rc.max_wait_us = max_wait_us
    rc.seed = seed
    rc.pin_threads = pin_threads
    rc.use_smt = use_smt
    rc.seat_policy_ids = [0, 0, 0]
    rc.record_trajectories = True

    if algo == "douzero":
        adapter = DouZeroAdapter(device=dev)
        rc.compute_oracle = False
        rc.oracle_reward_coef = 0.0
        rc.reward_mode = RewardMode.DouZeroADP
        rc.skip_single_action_infer = True
    elif algo == "perfectdou":
        adapter = PerfectDouAdapter(device=dev)
        rc.compute_oracle = True
        rc.oracle_reward_coef = adapter.cfg.oracle_coef
        rc.reward_mode = RewardMode.PerfectDouADP
        rc.skip_single_action_infer = False
    else:
        raise ValueError(f"Unknown algo '{algo}'")

    adapter.register_in(registry, policy_id=0)
    pool = WorkerPool(rc, server.make_backend())

    last_metrics = {}
    ckpt_root = Path(out_dir) / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    for upd in range(1, updates + 1):
        pool.set_seed(seed + upd * 100000)
        summary = pool.collect_episodes(episodes_per_update)
        learn_m = adapter.learn_step(pool.store(), registry=registry, policy_id=0)

        gps = summary.games_completed / max(1e-6, summary.wall_seconds)
        sps = summary.steps_total / max(1e-6, summary.wall_seconds)
        pairs_ps = summary.metrics.state_action_pairs / max(1e-6, summary.wall_seconds)

        row = {
            "games_per_s": gps,
            "steps_per_s": sps,
            "pairs_per_s": pairs_ps,
            "wall_s": summary.wall_seconds,
            "infer_ms": summary.metrics.infer_time_ms,
            "wait_ms": summary.metrics.wait_time_ms,
            "landlord_wp": summary.landlord_wins / max(1, summary.games_completed),
            **learn_m,
        }
        monitor.log(upd, row)
        last_metrics = row
        print(
            f"[{algo}] upd={upd}/{updates} games/s={gps:.1f} steps/s={sps:.1f} "
            f"pairs/s={pairs_ps:.0f} wall={summary.wall_seconds:.2f}s "
            + " ".join(f"{k}={v:.4f}" for k, v in learn_m.items() if "loss" in k)
        )

        if save_every > 0 and upd % save_every == 0:
            if algo == "douzero":
                torch.save(
                    {s: m.state_dict() for s, m in adapter.models.items()},
                    ckpt_root / f"douzero_u{upd}.pt",
                )
            else:
                torch.save(
                    {
                        "actors": {s: m.state_dict() for s, m in adapter.actors.items()},
                        "critics": {s: m.state_dict() for s, m in adapter.critics.items()},
                    },
                    ckpt_root / f"perfectdou_u{upd}.pt",
                )

    return last_metrics


def main() -> None:
    p = argparse.ArgumentParser(description="DouArena Self-Play RL Trainer")
    p.add_argument("--algo", choices=["douzero", "perfectdou"], default="perfectdou")
    p.add_argument("--updates", type=int, default=10)
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--games-per-worker", type=int, default=32)
    p.add_argument("--max-batch", type=int, default=512)
    p.add_argument("--max-wait-us", type=int, default=200)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--pin-threads", action="store_true")
    p.add_argument("--use-smt", action="store_true")
    p.add_argument("--out", default="runs/default")
    p.add_argument("--save-every", type=int, default=50)
    a = p.parse_args()

    run_training(
        algo=a.algo,
        updates=a.updates,
        episodes_per_update=a.episodes,
        workers=a.workers,
        games_per_worker=a.games_per_worker,
        max_batch_states=a.max_batch,
        max_wait_us=a.max_wait_us,
        seed=a.seed,
        device=a.device,
        use_bf16=not a.no_bf16,
        pin_threads=a.pin_threads,
        use_smt=a.use_smt,
        out_dir=a.out,
        save_every=a.save_every,
    )


if __name__ == "__main__":
    main()
