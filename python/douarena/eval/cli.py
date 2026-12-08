"""CLI entry point for fixed-deck duplicate evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from douarena._douarena_ext import POLICY_RANDOM, POLICY_RULE
from douarena.inference_server import PolicyRegistry, TorchInferenceServer, resolve_device
from .evaluator import duplicate_evaluate, load_douzero_ckpt_bundle


def _register_agent(
    name: str, pid: int, registry: PolicyRegistry, device
) -> int:
    if name == "rule":
        return POLICY_RULE
    if name == "random":
        return POLICY_RANDOM
    p = Path(name)
    if p.is_dir() and (p / "landlord.ckpt").exists():
        bundle = load_douzero_ckpt_bundle(p, device=device)
        registry.register(pid, bundle)
        return pid
    raise ValueError(f"Unsupported agent spec '{name}' (expected rule | random | douzero_ckpt_dir)")


def main() -> None:
    parser = argparse.ArgumentParser(description="DouArena Fixed-Deck Duplicate Evaluator")
    parser.add_argument("--agent-a", required=True, help="rule | random | path/to/douzero_ckpt_dir")
    parser.add_argument("--agent-b", default="rule", help="rule | random | path/to/douzero_ckpt_dir")
    parser.add_argument("--decks", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    registry = PolicyRegistry()
    server = TorchInferenceServer(registry, device=device, use_bf16=False)

    pid_a = _register_agent(args.agent_a, 1, registry, device)
    pid_b = _register_agent(args.agent_b, 2, registry, device)

    res = duplicate_evaluate(
        registry=registry,
        server=server,
        policy_a=pid_a,
        policy_b=pid_b,
        num_decks=args.decks,
        eval_seed=args.seed,
        num_workers=args.workers,
    )
    print(
        f"[DouArena Eval] {args.agent_a} vs {args.agent_b} | "
        f"decks={res.num_decks} games={res.total_games} | "
        f"WP={res.overall_wp:.4f}±{res.wp_ci95:.4f} "
        f"(L={res.landlord_wp:.4f}, P={res.peasant_wp:.4f}) | "
        f"ADP={res.overall_adp:+.4f} (L={res.landlord_adp:+.4f}, P={res.peasant_adp:+.4f}) | "
        f"wall={res.wall_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
