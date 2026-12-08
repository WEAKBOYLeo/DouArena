"""GPU/CPU vectorized feature expander matching PerfectDouCPP bit-for-bit."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from douarena._douarena_ext import (
    action_flags_table,
    action_hand_bits_table,
    action_num_cards_table,
)


def _build_chain_lut(compat_perfectdoucpp: bool = True) -> torch.Tensor:
    """Precomputes [3, 4096, 15] uint8 chain membership table for ranks 0..11.

    When compat_perfectdoucpp=True, matches PerfectDouCPP::inChain bit-for-bit
    (where lo/hi expand left/right from r even if cnt[r] < need).
    """
    lut = np.zeros((3, 4096, 15), dtype=np.uint8)
    min_lens = (5, 3, 2)
    for k, min_len in enumerate(min_lens):
        for mask in range(4096):
            if compat_perfectdoucpp:
                for r in range(12):
                    lo, hi = r, r
                    while lo - 1 >= 0 and ((mask >> (lo - 1)) & 1):
                        lo -= 1
                    while hi + 1 < 12 and ((mask >> (hi + 1)) & 1):
                        hi += 1
                    if hi - lo + 1 >= min_len:
                        lut[k, mask, r] = 1
            else:
                r = 0
                while r < 12:
                    if not ((mask >> r) & 1):
                        r += 1
                        continue
                    end = r
                    while end + 1 < 12 and ((mask >> (end + 1)) & 1):
                        end += 1
                    if end - r + 1 >= min_len:
                        lut[k, mask, r : end + 1] = 1
                    r = end + 1
    return torch.from_numpy(lut)


def packed_hand_to_card_matrix(
    packed_i64: torch.Tensor,
    chain_lut: torch.Tensor,
    shifts_15: torch.Tensor,
    cmp_4: torch.Tensor,
    pow2_12: torch.Tensor,
) -> torch.Tensor:
    """Converts [N] PackedHand int64 -> [N, 180] float32 matching PerfectDouCPP::cardMatrix."""
    N = packed_i64.shape[0]
    cnt = (packed_i64.unsqueeze(-1) >> shifts_15) & 0xF  # [N, 15]

    # Rows 0..3: multiplicity indicators (cnt > k)
    r0_3 = (cnt.unsqueeze(1) > cmp_4).to(torch.float32)  # [N, 4, 15]
    r_solo = (cnt >= 1).unsqueeze(1).to(torch.float32)    # [N, 1, 15]
    r_pair = (cnt >= 2).unsqueeze(1).to(torch.float32)    # [N, 1, 15]
    r_trio = (cnt >= 3).unsqueeze(1).to(torch.float32)    # [N, 1, 15]

    # Row 7: bomb (ranks 0..12 only)
    r_bomb = (cnt == 4).to(torch.float32)
    r_bomb[:, 13:] = 0.0
    r_bomb = r_bomb.unsqueeze(1)

    # Row 8: rocket (both jokers 13 and 14)
    has_rocket = ((cnt[:, 13] > 0) & (cnt[:, 14] > 0)).to(torch.float32)
    r_rocket = torch.zeros((N, 1, 15), device=packed_i64.device, dtype=torch.float32)
    r_rocket[:, 0, 13] = has_rocket
    r_rocket[:, 0, 14] = has_rocket

    # Rows 9..11: solo/pair/trio chains via 12-bit LUT gather
    c12 = cnt[:, :12]
    m1 = ((c12 >= 1).to(torch.long) * pow2_12).sum(dim=-1)
    m2 = ((c12 >= 2).to(torch.long) * pow2_12).sum(dim=-1)
    m3 = ((c12 >= 3).to(torch.long) * pow2_12).sum(dim=-1)

    r_sc = chain_lut[0, m1].to(torch.float32).unsqueeze(1)
    r_pc = chain_lut[1, m2].to(torch.float32).unsqueeze(1)
    r_tc = chain_lut[2, m3].to(torch.float32).unsqueeze(1)

    mat = torch.cat(
        [r0_3, r_solo, r_pair, r_trio, r_bomb, r_rocket, r_sc, r_pc, r_tc], dim=1
    )  # [N, 12, 15]
    return mat.reshape(N, 180)


class PerfectDouFeaturizer:
    """Expands compact 192-byte RawObs + uint16 action IDs into PerfectDou tensors."""

    def __init__(
        self,
        device: str | torch.device = "cpu",
        compat_perfectdoucpp: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.compat_perfectdoucpp = compat_perfectdoucpp
        self.chain_lut = _build_chain_lut(compat_perfectdoucpp=compat_perfectdoucpp)
        self.shifts_15 = (torch.arange(15, dtype=torch.int64) * 4).unsqueeze(0)
        self.cmp_4 = torch.arange(4, dtype=torch.int64).view(1, 4, 1)
        self.pow2_12 = (1 << torch.arange(12, dtype=torch.long)).unsqueeze(0)

        hand_bits = torch.from_numpy(action_hand_bits_table().view(np.int64).copy())
        self.action_card_mat = packed_hand_to_card_matrix(
            hand_bits, self.chain_lut, self.shifts_15, self.cmp_4, self.pow2_12
        )  # [N_act, 180]
        flags_t = torch.from_numpy(action_flags_table().astype(np.int64).copy())
        self.action_is_bomb = (flags_t & 1).to(torch.float32)
        self.action_is_largest = ((flags_t >> 1) & 1).to(torch.float32)
        self.action_num_cards = torch.from_numpy(
            action_num_cards_table().astype(np.int64).copy()
        )
        self.to(self.device)

    def to(self, device: str | torch.device) -> "PerfectDouFeaturizer":
        dev = torch.device(device)
        self.device = dev
        self.chain_lut = self.chain_lut.to(dev)
        self.shifts_15 = self.shifts_15.to(dev)
        self.cmp_4 = self.cmp_4.to(dev)
        self.pow2_12 = self.pow2_12.to(dev)
        self.action_card_mat = self.action_card_mat.to(dev)
        self.action_is_bomb = self.action_is_bomb.to(dev)
        self.action_is_largest = self.action_is_largest.to(dev)
        self.action_num_cards = self.action_num_cards.to(dev)
        return self

    def _np_to_dev(self, arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if self.device.type == "cuda":
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def _card_mat(self, packed_i64: torch.Tensor) -> torch.Tensor:
        return packed_hand_to_card_matrix(
            packed_i64, self.chain_lut, self.shifts_15, self.cmp_4, self.pow2_12
        )

    def encode_state_batch(
        self, obs_np: np.ndarray, need_extra: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Returns (x_imp [B,1676], seq [B,10,540], extra [B,362]|None, prev_left, nxt_left)."""
        hand = self._np_to_dev(obs_np["hand"].view(np.int64))             # [B, 3]
        played = self._np_to_dev(obs_np["played"].view(np.int64))         # [B, 3]
        bottom = self._np_to_dev(obs_np["bottom"].view(np.int64))         # [B]
        last_mv = self._np_to_dev(obs_np["last_move"].astype(np.int64))   # [B, 3]
        hist30 = self._np_to_dev(obs_np["history"].astype(np.int64))      # [B, 30]
        seat = self._np_to_dev(obs_np["seat"].astype(np.int64))           # [B]
        last_player = self._np_to_dev(obs_np["last_player"].astype(np.int64))
        bombs = self._np_to_dev(obs_np["bombs"].astype(np.int64))
        n_left = self._np_to_dev(obs_np["n_left"].astype(np.int64))       # [B, 3]

        B = hand.shape[0]
        b_idx = torch.arange(B, device=self.device, dtype=torch.long)
        prev_s = (seat + 2) % 3
        nxt_s = (seat + 1) % 3

        h_self = hand[b_idx, seat]
        h_prev = hand[b_idx, prev_s]
        h_nxt = hand[b_idx, nxt_s]
        h_others = h_prev + h_nxt

        p_self = played[b_idx, seat]
        p_prev = played[b_idx, prev_s]
        p_nxt = played[b_idx, nxt_s]

        # Batch the 6 hand/played/bottom cardMatrix calls into one call [6*B]
        packed_all = torch.cat([h_self, h_others, p_self, p_prev, p_nxt, bottom], dim=0)
        mats_all = self._card_mat(packed_all).view(6, B, 180)

        m_last_self = F.embedding(last_mv[b_idx, seat], self.action_card_mat)
        m_last_prev = F.embedding(last_mv[b_idx, prev_s], self.action_card_mat)
        m_last_nxt = F.embedding(last_mv[b_idx, nxt_s], self.action_card_mat)

        prev_left = n_left[b_idx, prev_s]
        nxt_left = n_left[b_idx, nxt_s]

        prev_oh = F.one_hot((prev_left - 1).clamp(0, 19), num_classes=20).to(torch.float32)
        nxt_oh = F.one_hot((nxt_left - 1).clamp(0, 19), num_classes=20).to(torch.float32)
        bomb_oh = F.one_hot(bombs.clamp(0, 14), num_classes=15).to(torch.float32)
        free_flag = (last_player == seat).to(torch.float32).unsqueeze(-1)

        x_imp = torch.cat(
            [
                mats_all[0],
                mats_all[1],
                mats_all[2],
                mats_all[3],
                mats_all[4],
                mats_all[5],
                m_last_self,
                m_last_prev,
                m_last_nxt,
                prev_oh,
                nxt_oh,
                bomb_oh,
                free_flag,
            ],
            dim=-1,
        )  # [B, 1676]

        seq = F.embedding(hist30, self.action_card_mat).view(B, 10, 540)

        extra = None
        if need_extra:
            oracle_steps = self._np_to_dev(obs_np["oracle_steps"].astype(np.float32))
            extra_mats = self._card_mat(torch.cat([h_prev, h_nxt], dim=0)).view(2, B, 180)
            o_prev = (oracle_steps[b_idx, prev_s] / 20.0).unsqueeze(-1)
            o_nxt = (oracle_steps[b_idx, nxt_s] / 20.0).unsqueeze(-1)
            extra = torch.cat([extra_mats[0], extra_mats[1], o_prev, o_nxt], dim=-1)  # [B, 362]

        return x_imp, seq, extra, prev_left, nxt_left

    def encode_actions(
        self,
        legal_ids_np: np.ndarray,
        legal_oracle_np: Optional[np.ndarray],
        sample_idx: torch.Tensor,
        prev_left: torch.Tensor,
        nxt_left: torch.Tensor,
    ) -> torch.Tensor:
        """Encodes [L] legal actions -> [L, 186] float32 matching PerfectDouCPP."""
        lids = self._np_to_dev(legal_ids_np.astype(np.int64))
        L = lids.shape[0]

        act_mat = F.embedding(lids, self.action_card_mat)  # [L, 180]
        ex0 = self.action_is_bomb[lids].unsqueeze(-1)
        ex1 = self.action_is_largest[lids].unsqueeze(-1)
        nc = self.action_num_cards[lids]
        ex2 = ((nc > 0) & (nc == nxt_left[sample_idx])).to(torch.float32).unsqueeze(-1)
        ex3 = ((nc > 0) & (nc == prev_left[sample_idx])).to(torch.float32).unsqueeze(-1)

        if legal_oracle_np is not None:
            ex4 = (
                self._np_to_dev(legal_oracle_np.astype(np.float32)).unsqueeze(-1) / 20.0
            )
        else:
            ex4 = torch.zeros((L, 1), device=self.device, dtype=torch.float32)

        ex5 = torch.ones((L, 1), device=self.device, dtype=torch.float32)
        return torch.cat([act_mat, ex0, ex1, ex2, ex3, ex4, ex5], dim=-1)  # [L, 186]

    def encode_inference_batch(
        self,
        obs_np: np.ndarray,
        legal_ids_np: np.ndarray,
        legal_oracle_np: Optional[np.ndarray],
        sample_idx: torch.Tensor,
        need_extra: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        x_imp, seq, extra, prev_left, nxt_left = self.encode_state_batch(
            obs_np, need_extra=need_extra
        )
        act_feat = self.encode_actions(
            legal_ids_np, legal_oracle_np, sample_idx, prev_left, nxt_left
        )
        return x_imp, seq, extra, act_feat
