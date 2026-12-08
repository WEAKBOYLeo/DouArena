"""Unified training configuration dataclasses."""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    algo: str = "perfectdou"  # douzero | perfectdou
    updates: int = 10
    episodes_per_update: int = 256
    workers: int = 16
    games_per_worker: int = 32
    max_batch_states: int = 512
    max_wait_us: int = 200
    seed: int = 1
    device: str = "auto"
    use_bf16: bool = True
    pin_threads: bool = False
    use_smt: bool = False
    out_dir: str = "runs/default"
    save_every: int = 50
