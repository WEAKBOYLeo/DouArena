"""PerfectDou PPO + GAE + League Pool adapter."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from douarena.inference_server import PolicyBundle, PolicyRegistry
from douarena.protocol import InferenceSpec
from .featurizer import PerfectDouFeaturizer
from .models import PerfectDouActor, PerfectDouCritic, PerfectDouModelConfig


@dataclass
class PerfectDouConfig:
    lr: float = 3e-4
    clip: float = 0.2
    ent_coef: float = 0.03
    vf_coef: float = 0.5
    epochs: int = 4
    minibatch: int = 1024
    max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 5.0
    gamma: float = 1.0
    lam: float = 0.95
    target_kl: float = 0.03
    oracle_coef: float = 0.2
    max_staleness: int = 2
    model: PerfectDouModelConfig = field(default_factory=PerfectDouModelConfig)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminal: np.ndarray,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes GAE advantages & returns over a seat's episode-contiguous buffer."""
    n = rewards.shape[0]
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    next_adv = 0.0
    next_val = 0.0

    for i in range(n - 1, -1, -1):
        if terminal[i]:
            next_adv = 0.0
            next_val = 0.0
        delta = float(rewards[i]) + gamma * next_val - float(values[i])
        next_adv = delta + gamma * lam * next_adv
        adv[i] = next_adv
        ret[i] = next_adv + float(values[i])
        next_val = float(values[i])

    return adv, ret


class LeaguePool:
    """Hierarchical recent + archive historical opponent pool."""

    def __init__(self, max_recent: int = 16, base_policy_id: int = 10) -> None:
        self.max_recent = max_recent
        self.base_policy_id = base_policy_id
        self.recent_ids: List[int] = []
        self.archive_ids: List[int] = []
        self._next_pid = base_policy_id

    def push_snapshot(
        self,
        registry: PolicyRegistry,
        actors: Dict[int, nn.Module],
        featurizer: PerfectDouFeaturizer,
        model_cfg: PerfectDouModelConfig,
        version: int,
        archive: bool = False,
    ) -> int:
        pid = self._next_pid
        self._next_pid += 1
        snap_actors = {
            s: PerfectDouActor(model_cfg).to(next(actors[s].parameters()).device)
            for s in range(3)
        }
        for s in range(3):
            snap_actors[s].load_state_dict(copy.deepcopy(actors[s].state_dict()))
            snap_actors[s].eval()
        registry.register(
            pid,
            PolicyBundle(
                actors=snap_actors,
                critics={},
                featurizer=featurizer,
                spec=InferenceSpec(
                    algo_mode="perfectdou", deterministic=False, compute_value=False
                ),
                version=version,
            ),
        )
        if archive:
            self.archive_ids.append(pid)
        else:
            self.recent_ids.append(pid)
            if len(self.recent_ids) > self.max_recent:
                self.recent_ids.pop(0)
        return pid


class PPOLearner:
    def __init__(
        self,
        actors: Dict[int, PerfectDouActor],
        critics: Dict[int, PerfectDouCritic],
        featurizer: PerfectDouFeaturizer,
        cfg: PerfectDouConfig,
        device: torch.device,
    ) -> None:
        self.actors = actors
        self.critics = critics
        self.featurizer = featurizer
        self.cfg = cfg
        self.device = device

        self.actor_opts = {
            s: torch.optim.Adam(m.parameters(), lr=cfg.lr, eps=1e-5)
            for s, m in actors.items()
        }
        self.critic_opts = {
            s: torch.optim.Adam(m.parameters(), lr=cfg.lr, eps=1e-5)
            for s, m in critics.items()
        }
        self.versions = {0: 1, 1: 1, 2: 1}

    def update_seat(self, seat: int, batch: dict) -> Dict[str, float]:
        n = int(batch["num_steps"])
        if n == 0:
            return {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "steps": 0.0}

        obs_np = batch["obs"]
        chosen_local = batch["chosen_local_idx"].astype(np.int64)
        old_logp_np = batch["logp"].astype(np.float32)
        values_np = batch["value"].astype(np.float32)
        rewards_np = batch["reward"].astype(np.float32)
        terminal_np = batch["terminal"]
        versions_np = batch["model_version"].astype(np.int64)
        legal_ids_all = batch["legal_ids"]
        legal_ora_all = batch["legal_oracle"]

        adv_np, ret_np = compute_gae(
            rewards_np, values_np, terminal_np, self.cfg.gamma, self.cfg.lam
        )

        # Filter stale or non-finite samples
        cur_v = self.versions[seat]
        valid = np.isfinite(adv_np) & np.isfinite(ret_np) & np.isfinite(old_logp_np)
        if self.cfg.max_staleness > 0:
            valid &= (versions_np == 0) | ((cur_v - versions_np) <= self.cfg.max_staleness)

        valid_idx = np.nonzero(valid)[0]
        if valid_idx.size == 0:
            return {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "steps": 0.0}

        adv_valid = adv_np[valid_idx]
        if adv_valid.size > 1:
            adv_std = float(adv_valid.std())
            if adv_std > 1e-6:
                adv_np[valid_idx] = (adv_valid - float(adv_valid.mean())) / (adv_std + 1e-8)

        actor = self.actors[seat]
        critic = self.critics[seat]
        a_opt = self.actor_opts[seat]
        c_opt = self.critic_opts[seat]
        actor.train()
        critic.train()

        mb_size = self.cfg.minibatch
        pg_sum = v_sum = ent_sum = kl_sum = 0.0
        nb = 0
        early_stopped = False

        for _epoch in range(self.cfg.epochs):
            perm = valid_idx[np.random.permutation(valid_idx.size)]
            epoch_kl = 0.0
            epoch_b = 0

            for start in range(0, perm.size, mb_size):
                idx = perm[start : start + mb_size]
                sub_obs = obs_np[idx]
                B = int(sub_obs.shape[0])

                # Gather ragged legal_ids & legal_oracle for this mini-batch
                offs = sub_obs["legal_off"]
                lns = sub_obs["legal_n"]
                sub_lids = np.concatenate([legal_ids_all[o : o + ln] for o, ln in zip(offs, lns)])
                sub_lora = np.concatenate([legal_ora_all[o : o + ln] for o, ln in zip(offs, lns)])

                lns_t = torch.from_numpy(lns.astype(np.int64)).to(self.device)
                L = int(sub_lids.shape[0])
                sample_idx = torch.repeat_interleave(
                    torch.arange(B, device=self.device, dtype=torch.long), lns_t
                )
                ends = torch.cumsum(lns_t, dim=0)
                starts = ends - lns_t
                local_pos = (
                    torch.arange(L, device=self.device, dtype=torch.long) - starts[sample_idx]
                )
                max_n = int(lns.max())

                x_imp, seq, extra, act_feat = self.featurizer.encode_inference_batch(
                    sub_obs, sub_lids, sub_lora, sample_idx, need_extra=True
                )

                scores = actor.forward_decomposed(x_imp, seq, act_feat, sample_idx)
                dense = torch.full(
                    (B, max_n), -1e9, device=self.device, dtype=torch.float32
                )
                dense[sample_idx, local_pos] = scores

                valid_mask = torch.arange(max_n, device=self.device).unsqueeze(0) < lns_t.unsqueeze(1)
                log_probs = torch.log_softmax(dense, dim=1)
                probs = torch.exp(log_probs)

                chosen_t = torch.from_numpy(chosen_local[idx]).to(self.device)
                new_logp = log_probs.gather(1, chosen_t.unsqueeze(1)).squeeze(1)
                old_logp = torch.from_numpy(old_logp_np[idx]).to(self.device)
                adv_t = torch.from_numpy(adv_np[idx]).to(self.device)
                ret_t = torch.from_numpy(ret_np[idx]).to(self.device)

                # For single-action states (legal_n == 1), logp is 0 and entropy is 0
                entropy = -(probs * log_probs.masked_fill(~valid_mask, 0.0)).sum(dim=1).mean()
                ratio = torch.exp((new_logp - old_logp).clamp(-10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip, 1.0 + self.cfg.clip) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean() - self.cfg.ent_coef * entropy

                pred_v = critic(x_imp, seq, extra).squeeze(-1)
                v_loss = 0.5 * ((pred_v - ret_t) ** 2).mean()

                if not (torch.isfinite(pg_loss) and torch.isfinite(v_loss)):
                    continue

                a_opt.zero_grad(set_to_none=True)
                pg_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm)
                a_opt.step()

                c_opt.zero_grad(set_to_none=True)
                (self.cfg.vf_coef * v_loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(), self.cfg.critic_max_grad_norm
                )
                c_opt.step()

                with torch.no_grad():
                    kl = float((old_logp - new_logp).mean().item())
                pg_sum += float(pg_loss.item())
                v_sum += float(v_loss.item())
                ent_sum += float(entropy.item())
                kl_sum += kl
                nb += 1
                epoch_kl += kl
                epoch_b += 1

            if (
                self.cfg.target_kl > 0.0
                and epoch_b > 0
                and (epoch_kl / epoch_b) > 1.5 * self.cfg.target_kl
            ):
                early_stopped = True
                break

        self.versions[seat] += 1
        denom = max(1, nb)
        return {
            "pg_loss": pg_sum / denom,
            "v_loss": v_sum / denom,
            "entropy": ent_sum / denom,
            "kl": kl_sum / denom,
            "early_stopped": 1.0 if early_stopped else 0.0,
            "steps": float(valid_idx.size),
        }


class PerfectDouAdapter:
    """Connects PerfectDou Actor/Critic, GPU featurizer, and PPO learner."""

    def __init__(
        self,
        device: str | torch.device = "cpu",
        cfg: Optional[PerfectDouConfig] = None,
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg or PerfectDouConfig()
        self.featurizer = PerfectDouFeaturizer(device=self.device)
        bundles = self.build_models()
        self.actors = bundles["actors"]
        self.critics = bundles["critics"]
        self.learner = PPOLearner(
            self.actors, self.critics, self.featurizer, self.cfg, self.device
        )
        self.league = LeaguePool()

    def build_models(self) -> Dict[str, Dict[int, nn.Module]]:
        actors = {
            s: PerfectDouActor(self.cfg.model).to(self.device) for s in range(3)
        }
        critics = {
            s: PerfectDouCritic(self.cfg.model).to(self.device) for s in range(3)
        }
        return {"actors": actors, "critics": critics}

    def inference_spec(self) -> InferenceSpec:
        return InferenceSpec(
            algo_mode="perfectdou",
            eps=0.0,
            deterministic=False,
            compute_value=True,
        )

    def register_in(self, registry: PolicyRegistry, policy_id: int = 0) -> None:
        infer_actors = {
            s: PerfectDouActor(self.cfg.model).to(self.device) for s in range(3)
        }
        infer_critics = {
            s: PerfectDouCritic(self.cfg.model).to(self.device) for s in range(3)
        }
        for s in range(3):
            infer_actors[s].load_state_dict(self.actors[s].state_dict())
            infer_critics[s].load_state_dict(self.critics[s].state_dict())
        registry.register(
            policy_id,
            PolicyBundle(
                actors=infer_actors,
                critics=infer_critics,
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
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        total_steps = 0.0
        pg_acc = v_acc = ent_acc = 0.0
        seats_updated = 0
        for seat in range(3):
            batch = store.consume_batch(seat, 0)
            res = self.learner.update_seat(seat, batch)
            metrics[f"seat{seat}_pg_loss"] = res["pg_loss"]
            metrics[f"seat{seat}_v_loss"] = res["v_loss"]
            metrics[f"seat{seat}_steps"] = res["steps"]
            if res["steps"] > 0:
                total_steps += res["steps"]
                pg_acc += res["pg_loss"]
                v_acc += res["v_loss"]
                ent_acc += res["entropy"]
                seats_updated += 1
                if registry is not None:
                    registry.update_weights(
                        policy_id,
                        seat,
                        self.actors[seat].state_dict(),
                        version=self.learner.versions[seat],
                        critic_state=self.critics[seat].state_dict(),
                    )
        denom = max(1, seats_updated)
        metrics["mean_pg_loss"] = pg_acc / denom
        metrics["mean_v_loss"] = v_acc / denom
        metrics["mean_entropy"] = ent_acc / denom
        metrics["total_steps"] = total_steps
        return metrics
