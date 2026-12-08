"""End-to-end WorkerPool + Batcher + TorchInferenceServer throughput benchmark."""

from __future__ import annotations

import argparse

from douarena._douarena_ext import RewardMode, RuntimeConfig, WorkerPool
from douarena.adapters.douzero import DouZeroAdapter
from douarena.adapters.perfectdou import PerfectDouAdapter
from douarena.inference_server import PolicyRegistry, TorchInferenceServer, resolve_device


def bench(
    algo: str,
    episodes: int,
    workers: int,
    games_per_worker: int,
    max_batch: int,
    device: str,
    pin_threads: bool,
    use_smt: bool,
) -> None:
    dev = resolve_device(device)
    registry = PolicyRegistry()
    server = TorchInferenceServer(registry, device=dev, use_bf16=(dev.type == "cuda"))

    rc = RuntimeConfig()
    rc.num_workers = workers
    rc.games_per_worker = games_per_worker
    rc.max_batch_states = max_batch
    rc.max_wait_us = 200
    rc.seed = 42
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
    else:
        adapter = PerfectDouAdapter(device=dev)
        rc.compute_oracle = True
        rc.oracle_reward_coef = 0.2
        rc.reward_mode = RewardMode.PerfectDouADP
        rc.skip_single_action_infer = False

    adapter.register_in(registry, policy_id=0)
    pool = WorkerPool(rc, server.make_backend())
    summary = pool.collect_episodes(episodes)
    m = summary.metrics
    gps = summary.games_completed / max(1e-6, summary.wall_seconds)
    sps = summary.steps_total / max(1e-6, summary.wall_seconds)
    pps = m.state_action_pairs / max(1e-6, summary.wall_seconds)
    avg_bs = m.states_inferred / max(1, m.batches_dispatched)
    print(
        f"[bench_pipeline] algo={algo} dev={dev} workers={workers} slots={workers*games_per_worker} "
        f"games={summary.games_completed} wall={summary.wall_seconds:.2f}s | "
        f"games/s={gps:.1f} steps/s={sps:.1f} pairs/s={pps:.0f} "
        f"batches={m.batches_dispatched} avg_batch={avg_bs:.1f} "
        f"infer={m.infer_time_ms:.1f}ms wait={m.wait_time_ms:.1f}ms"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["douzero", "perfectdou"], default="perfectdou")
    p.add_argument("--episodes", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--games-per-worker", type=int, default=16)
    p.add_argument("--max-batch", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--pin-threads", action="store_true")
    p.add_argument("--use-smt", action="store_true")
    a = p.parse_args()
    bench(
        a.algo, a.episodes, a.workers, a.games_per_worker, a.max_batch,
        a.device, a.pin_threads, a.use_smt,
    )
