"""GPU/CPU vectorized feature expander matching kwai/DouZero bit-for-bit."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from douarena._douarena_ext import action_mask54_table


def _build_action_mat54() -> torch.Tensor:
    m54 = action_mask54_table().view(np.int64)
    t = torch.from_numpy(m54.copy())  # [N_act] int64, bits 0..53
    bit_pos = torch.arange(54, dtype=torch.int64).unsqueeze(0)
    return ((t.unsqueeze(1) >> bit_pos) & 1).to(torch.float32)  # [N_act, 54]


def _unpack_packed_hand_54(packed_i64: torch.Tensor, shifts_13: torch.Tensor, cmp_4: torch.Tensor) -> torch.Tensor:
    """Converts [B] PackedHand (int64, nibbles 0..14) -> [B, 54] float32 matching DouZero _cards2array."""
    # Normal ranks 0..12
    cnts = (packed_i64.unsqueeze(-1) >> shifts_13) & 0xF  # [B, 13]
    mat52 = (cnts.unsqueeze(-1) > cmp_4).reshape(packed_i64.shape[0], 52).to(torch.float32)
    joker_b = ((packed_i64 >> 52) & 1).unsqueeze(-1).to(torch.float32)
    joker_r = ((packed_i64 >> 56) & 1).unsqueeze(-1).to(torch.float32)
    return torch.cat([mat52, joker_b, joker_r], dim=-1)


class DouZeroFeaturizer:
    """Expands compact 192-byte RawObs + uint16 action IDs into DouZero tensors."""

    def __init__(self, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.action_mat54 = _build_action_mat54().to(self.device)
        self.shifts_13 = (torch.arange(13, dtype=torch.int64, device=self.device) * 4).unsqueeze(0)
        self.cmp_4 = torch.arange(4, dtype=torch.int64, device=self.device).view(1, 1, 4)

    def to(self, device: str | torch.device) -> "DouZeroFeaturizer":
        dev = torch.device(device)
        if dev != self.device:
            self.device = dev
            self.action_mat54 = self.action_mat54.to(dev)
            self.shifts_13 = self.shifts_13.to(dev)
            self.cmp_4 = self.cmp_4.to(dev)
        return self

    def _np_i64(self, arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if self.device.type == "cuda":
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def encode_state_batch(
        self, obs_np: np.ndarray, seat: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (z [B, 5, 162], x_no_action [B, 319 or 430]) matching DouZero env.py."""
        hand = self._np_i64(obs_np["hand"].view(np.int64))        # [B, 3]
        played = self._np_i64(obs_np["played"].view(np.int64))    # [B, 3]
        to_beat = self._np_i64(obs_np["to_beat"].astype(np.int64))
        last_mv = self._np_i64(obs_np["last_move"].astype(np.int64))  # [B, 3]
        hist15 = self._np_i64(obs_np["history"][:, 15:30].astype(np.int64))  # [B, 15]
        n_left = self._np_i64(obs_np["n_left"].astype(np.int64))  # [B, 3]
        bombs = self._np_i64(obs_np["bombs"].astype(np.int64))    # [B]

        B = hand.shape[0]
        # z: [B, 15, 54] -> [B, 5, 162]
        z = F.embedding(hist15, self.action_mat54).reshape(B, 5, 162)

        bomb_oh = F.one_hot(bombs.clamp(0, 14), num_classes=15).to(torch.float32)
        last_action = F.embedding(to_beat, self.action_mat54)

        if seat == 0:
            my_hand = _unpack_packed_hand_54(hand[:, 0], self.shifts_13, self.cmp_4)
            other_hand = _unpack_packed_hand_54(
                hand[:, 1] + hand[:, 2], self.shifts_13, self.cmp_4
            )
            up_played = _unpack_packed_hand_54(played[:, 2], self.shifts_13, self.cmp_4)
            down_played = _unpack_packed_hand_54(played[:, 1], self.shifts_13, self.cmp_4)
            up_left = F.one_hot((n_left[:, 2] - 1).clamp(0, 16), num_classes=17).to(torch.float32)
            down_left = F.one_hot((n_left[:, 1] - 1).clamp(0, 16), num_classes=17).to(torch.float32)
            x_no_action = torch.cat(
                [
                    my_hand,
                    other_hand,
                    last_action,
                    up_played,
                    down_played,
                    up_left,
                    down_left,
                    bomb_oh,
                ],
                dim=-1,
            )  # [B, 319]
        elif seat in (1, 2):
            teammate = 3 - seat  # seat=1 (down) -> teammate=2 (up); seat=2 (up) -> teammate=1 (down)
            my_hand = _unpack_packed_hand_54(hand[:, seat], self.shifts_13, self.cmp_4)
            other_hand = _unpack_packed_hand_54(
                hand[:, 0] + hand[:, teammate], self.shifts_13, self.cmp_4
            )
            landlord_played = _unpack_packed_hand_54(played[:, 0], self.shifts_13, self.cmp_4)
            mate_played = _unpack_packed_hand_54(played[:, teammate], self.shifts_13, self.cmp_4)
            last_landlord = F.embedding(last_mv[:, 0], self.action_mat54)
            last_mate = F.embedding(last_mv[:, teammate], self.action_mat54)
            landlord_left = F.one_hot((n_left[:, 0] - 1).clamp(0, 19), num_classes=20).to(torch.float32)
            mate_left = F.one_hot((n_left[:, teammate] - 1).clamp(0, 16), num_classes=17).to(torch.float32)
            x_no_action = torch.cat(
                [
                    my_hand,
                    other_hand,
                    landlord_played,
                    mate_played,
                    last_action,
                    last_landlord,
                    last_mate,
                    landlord_left,
                    mate_left,
                    bomb_oh,
                ],
                dim=-1,
            )  # [B, 430]
        else:
            raise ValueError(f"Invalid seat: {seat}")

        return z, x_no_action

    def encode_inference_batch(
        self, obs_np: np.ndarray, legal_ids_np: np.ndarray, seat: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, x_no_action = self.encode_state_batch(obs_np, seat)
        lids = self._np_i64(legal_ids_np.astype(np.int64))
        act_54 = F.embedding(lids, self.action_mat54)
        return z, x_no_action, act_54

    def encode_train_batch(
        self, obs_np: np.ndarray, chosen_action_ids_np: np.ndarray, seat: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (z [B, 5, 162], x [B, 373 or 484]) for chosen actions during DMC training."""
        z, x_no_action = self.encode_state_batch(obs_np, seat)
        aids = self._np_i64(chosen_action_ids_np.astype(np.int64))
        act_54 = F.embedding(aids, self.action_mat54)
        return z, torch.cat([x_no_action, act_54], dim=-1)

    def expand_full_batch(
        self, obs_np: np.ndarray, legal_ids_np: np.ndarray, seat: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Produces naive DouZero (z_batch [L, 5, 162], x_batch [L, 373 or 484]) for parity tests."""
        z, x_no_action, act_54 = self.encode_inference_batch(obs_np, legal_ids_np, seat)
        legal_n = self._np_i64(obs_np["legal_n"].astype(np.int64))
        sample_idx = torch.repeat_interleave(
            torch.arange(obs_np.shape[0], device=self.device, dtype=torch.long), legal_n
        )
        z_batch = z.index_select(0, sample_idx)
        x_batch = torch.cat([x_no_action.index_select(0, sample_idx), act_54], dim=-1)
        return z_batch, x_batch
