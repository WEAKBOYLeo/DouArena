"""Multi-version GPU/CPU batched inference server for DouArena."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from ._douarena_ext import make_callback_backend
from .protocol import InferenceSpec


@dataclass
class PolicyBundle:
    """Models and settings bound to a single policy_id."""

    actors: Dict[int, nn.Module]
    critics: Dict[int, nn.Module] = field(default_factory=dict)
    featurizer: Any = None
    spec: InferenceSpec = field(default_factory=lambda: InferenceSpec("perfectdou"))
    version: int = 1


class PolicyRegistry:
    """Thread-safe registry holding current policy and historical league snapshots."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._policies: Dict[int, PolicyBundle] = {}

    def register(self, policy_id: int, bundle: PolicyBundle) -> None:
        with self._lock:
            for m in bundle.actors.values():
                m.eval()
            for m in bundle.critics.values():
                m.eval()
            self._policies[int(policy_id)] = bundle

    def get(self, policy_id: int) -> Optional[PolicyBundle]:
        with self._lock:
            return self._policies.get(int(policy_id))

    def update_weights(
        self,
        policy_id: int,
        seat: int,
        actor_state: Dict[str, torch.Tensor],
        version: int,
        critic_state: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        with self._lock:
            b = self._policies[int(policy_id)]
            target_dev = next(b.actors[seat].parameters()).device
            b.actors[seat].load_state_dict(
                {k: v.to(target_dev, non_blocking=True) for k, v in actor_state.items()}
            )
            b.actors[seat].eval()
            if critic_state is not None and seat in b.critics:
                c_dev = next(b.critics[seat].parameters()).device
                b.critics[seat].load_state_dict(
                    {k: v.to(c_dev, non_blocking=True) for k, v in critic_state.items()}
                )
                b.critics[seat].eval()
            b.version = int(version)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TorchInferenceServer:
    """Batched ragged inference server consumed by C++ WorkerPool via callback."""

    def __init__(
        self,
        registry: PolicyRegistry,
        device: str | torch.device = "auto",
        use_bf16: bool = True,
        seed: int = 1,
    ) -> None:
        self.registry = registry
        self.device = resolve_device(device)
        self.is_cuda = self.device.type == "cuda"
        self.use_bf16 = bool(use_bf16 and self.is_cuda)
        self._rng_gen = torch.Generator(device="cpu")
        self._rng_gen.manual_seed(seed)
        self._lock = threading.Lock()

        # Double-buffered pinned host staging for CUDA async H2D transfers
        self._copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self._buf_idx = 0
        self._pinned_obs_cap = 0
        self._pinned_legal_cap = 0
        self._pinned_u64: list[torch.Tensor] = []
        self._pinned_u16: list[torch.Tensor] = []

    def make_backend(self):
        return make_callback_backend(self.infer_batch)

    def _to_device(self, arr: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        if self.is_cuda:
            return t.pin_memory().to(self.device, non_blocking=True)
        return t

    @staticmethod
    def _build_ragged_indices(legal_n_t: torch.Tensor, total_legal: int, device: torch.device):
        B = legal_n_t.shape[0]
        sample_idx = torch.repeat_interleave(
            torch.arange(B, device=device, dtype=torch.long), legal_n_t
        )
        ends = torch.cumsum(legal_n_t, dim=0)
        starts = ends - legal_n_t
        local_pos = torch.arange(total_legal, device=device, dtype=torch.long) - starts[sample_idx]
        return sample_idx, local_pos

    def infer_batch(
        self,
        obs_np: np.ndarray,
        legal_ids_np: np.ndarray,
        legal_oracle_np: Optional[np.ndarray],
        out_idx: np.ndarray,
        out_logp: np.ndarray,
        out_val: np.ndarray,
        out_ver: np.ndarray,
    ) -> None:
        num_states = int(obs_np.shape[0])
        if num_states == 0:
            return

        pol_arr = obs_np["policy_id"]
        seat_arr = obs_np["seat"]
        legal_n_arr = obs_np["legal_n"]
        legal_off_arr = obs_np["legal_off"]

        # Fast-path grouping by (policy_id, seat)
        buckets: Dict[tuple[int, int], list[int]] = {}
        if np.all(pol_arr == pol_arr[0]) and np.all(seat_arr == seat_arr[0]):
            buckets[(int(pol_arr[0]), int(seat_arr[0]))] = list(range(num_states))
        else:
            for i in range(num_states):
                key = (int(pol_arr[i]), int(seat_arr[i]))
                buckets.setdefault(key, []).append(i)

        with self._lock, torch.inference_mode():
            for (pol_id, seat), indices in buckets.items():
                bundle = self.registry.get(pol_id)
                if bundle is None:
                    raise KeyError(f"Unknown policy_id={pol_id} in PolicyRegistry")
                actor = bundle.actors[seat]
                spec = bundle.spec
                featurizer = bundle.featurizer

                idx_np = np.asarray(indices, dtype=np.int64)
                sub_obs = obs_np[idx_np]
                B = int(sub_obs.shape[0])

                # Slice and concatenate legal_ids (already contiguous if single bucket)
                if B == num_states:
                    sub_legal_ids = legal_ids_np
                    sub_legal_oracle = legal_oracle_np
                    sub_legal_n = legal_n_arr
                else:
                    sub_legal_n = sub_obs["legal_n"]
                    offs = legal_off_arr[idx_np]
                    slices_id = [legal_ids_np[o : o + n] for o, n in zip(offs, sub_legal_n)]
                    sub_legal_ids = np.concatenate(slices_id) if slices_id else np.empty(0, dtype=np.uint16)
                    if legal_oracle_np is not None:
                        slices_ora = [legal_oracle_np[o : o + n] for o, n in zip(offs, sub_legal_n)]
                        sub_legal_oracle = np.concatenate(slices_ora) if slices_ora else np.empty(0, dtype=np.int8)
                    else:
                        sub_legal_oracle = None

                L = int(sub_legal_ids.shape[0])
                legal_n_t = self._to_device(sub_legal_n.astype(np.int64))
                sample_idx, local_pos = self._build_ragged_indices(legal_n_t, L, self.device)
                max_n = int(sub_legal_n.max())

                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if self.use_bf16
                    else torch.no_grad()
                )

                with amp_ctx:
                    if spec.algo_mode == "douzero":
                        z_t, x_no_act_t, act_54_t = featurizer.encode_inference_batch(
                            sub_obs, sub_legal_ids, seat=seat
                        )
                        scores = actor.forward_decomposed(
                            z_t, x_no_act_t, act_54_t, sample_idx
                        )
                        dense = torch.full(
                            (B, max_n),
                            -float("inf"),
                            device=self.device,
                            dtype=torch.float32,
                        )
                        dense[sample_idx, local_pos] = scores.float()
                        best_val, chosen_t = dense.max(dim=1)

                        if spec.eps > 0.0 and not spec.deterministic:
                            rnd = torch.rand(B, generator=self._rng_gen)
                            explore = (rnd < spec.eps).to(self.device)
                            if explore.any():
                                r_idx = (
                                    torch.rand(B, generator=self._rng_gen).to(self.device)
                                    * legal_n_t.float()
                                ).long().clamp_max_(legal_n_t - 1)
                                chosen_t = torch.where(explore, r_idx, chosen_t)

                        out_idx[idx_np] = chosen_t.cpu().numpy().astype(np.uint16)
                        out_logp[idx_np] = 0.0
                        out_val[idx_np] = best_val.cpu().numpy().astype(np.float32)
                        out_ver[idx_np] = bundle.version

                    elif spec.algo_mode == "perfectdou":
                        x_imp_t, seq_t, extra_t, act_feat_t = featurizer.encode_inference_batch(
                            sub_obs,
                            sub_legal_ids,
                            sub_legal_oracle,
                            sample_idx,
                            need_extra=(spec.compute_value and seat in bundle.critics),
                        )
                        scores = actor.forward_decomposed(
                            x_imp_t, seq_t, act_feat_t, sample_idx
                        )
                        dense = torch.full(
                            (B, max_n),
                            -float("inf"),
                            device=self.device,
                            dtype=torch.float32,
                        )
                        dense[sample_idx, local_pos] = scores.float()

                        # Numerically safe masked softmax with uniform fallback
                        probs = torch.softmax(dense, dim=1)
                        bad = ~torch.isfinite(probs).all(dim=1) | (probs.sum(dim=1) <= 0.0)
                        if bad.any():
                            valid_mask = torch.arange(max_n, device=self.device).unsqueeze(0) < legal_n_t.unsqueeze(1)
                            unif = valid_mask.float() / legal_n_t.clamp_min(1).unsqueeze(1).float()
                            probs = torch.where(bad.unsqueeze(1), unif, probs)

                        if spec.deterministic:
                            chosen_t = dense.argmax(dim=1)
                        else:
                            chosen_t = torch.multinomial(probs, 1).squeeze(1)

                        p_chosen = probs.gather(1, chosen_t.unsqueeze(1)).squeeze(1)
                        logp_t = torch.log(p_chosen.clamp_min(1e-12))

                        if spec.compute_value and seat in bundle.critics:
                            val_t = bundle.critics[seat](x_imp_t, seq_t, extra_t).squeeze(-1)
                            val_t = torch.where(torch.isfinite(val_t), val_t, torch.zeros_like(val_t))
                        else:
                            val_t = torch.zeros(B, device=self.device, dtype=torch.float32)

                        out_idx[idx_np] = chosen_t.cpu().numpy().astype(np.uint16)
                        out_logp[idx_np] = logp_t.cpu().numpy().astype(np.float32)
                        out_val[idx_np] = val_t.cpu().numpy().astype(np.float32)
                        out_ver[idx_np] = bundle.version

                    else:
                        raise ValueError(f"Unsupported algo_mode: {spec.algo_mode}")
