"""Bit-for-bit parity tests against kwai/DouZero env.py and models.py."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

import douarena
from douarena.adapters.douzero import DouZeroFeaturizer, FarmerLstmModel, LandlordLstmModel
from douarena.eval import duplicate_evaluate, load_douzero_ckpt_bundle
from douarena.inference_server import PolicyRegistry, TorchInferenceServer

# ---- Exact reference functions from kwai/DouZero/douzero/env/env.py ----
_CARD2COL = {
    3: 0, 4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7,
    11: 8, 12: 9, 13: 10, 14: 11, 17: 12,
}
_NUM_ONES = {
    0: np.array([0, 0, 0, 0], dtype=np.int8),
    1: np.array([1, 0, 0, 0], dtype=np.int8),
    2: np.array([1, 1, 0, 0], dtype=np.int8),
    3: np.array([1, 1, 1, 0], dtype=np.int8),
    4: np.array([1, 1, 1, 1], dtype=np.int8),
}


def _ref_cards2array(list_cards):
    if len(list_cards) == 0:
        return np.zeros(54, dtype=np.int8)
    matrix = np.zeros([4, 13], dtype=np.int8)
    jokers = np.zeros(2, dtype=np.int8)
    for card, num_times in Counter(list_cards).items():
        if card < 20:
            matrix[:, _CARD2COL[card]] = _NUM_ONES[num_times]
        elif card == 20:
            jokers[0] = 1
        elif card == 30:
            jokers[1] = 1
    return np.concatenate((matrix.flatten("F"), jokers))


def _ref_one_hot(num_left, max_num):
    oh = np.zeros(max_num, dtype=np.float32)
    oh[num_left - 1] = 1.0
    return oh


def _ref_one_hot_bomb(bomb_num):
    oh = np.zeros(15, dtype=np.float32)
    oh[bomb_num] = 1.0
    return oh


def _ref_action_seq(seq_list):
    seq = seq_list[-15:].copy()
    if len(seq) < 15:
        seq = [[] for _ in range(15 - len(seq))] + seq
    arr = np.zeros((15, 54), dtype=np.float32)
    for r, cards in enumerate(seq):
        arr[r, :] = _ref_cards2array(cards)
    return arr.reshape(5, 162)


def _ref_get_obs(g: douarena.GameState, seq_vals: list[list[int]], legal_ids: list[int]):
    seat = g.turn
    seat_names = {0: "landlord", 1: "landlord_down", 2: "landlord_up"}
    legal_vals = [douarena.action_to_douzero_values(aid) for aid in legal_ids]
    n_legal = len(legal_vals)

    my_hand = _ref_cards2array(g.hand(seat).to_douzero_values())
    other_cards = []
    for s in range(3):
        if s != seat:
            other_cards.extend(g.hand(s).to_douzero_values())
    other_hand = _ref_cards2array(other_cards)
    last_action = _ref_cards2array(douarena.action_to_douzero_values(g.to_beat))

    my_act_batch = np.zeros((n_legal, 54), dtype=np.float32)
    for j, act in enumerate(legal_vals):
        my_act_batch[j, :] = _ref_cards2array(act)

    bomb_oh = _ref_one_hot_bomb(g.bomb_count)
    z = _ref_action_seq(seq_vals)
    z_batch = np.repeat(z[np.newaxis, :, :], n_legal, axis=0)

    def rep(v):
        return np.repeat(v[np.newaxis, :].astype(np.float32), n_legal, axis=0)

    if seat == 0:
        up_left = _ref_one_hot(g.hand(2).total(), 17)
        down_left = _ref_one_hot(g.hand(1).total(), 17)
        up_played = _ref_cards2array(g.played(2).to_douzero_values())
        down_played = _ref_cards2array(g.played(1).to_douzero_values())
        x_batch = np.hstack((
            rep(my_hand), rep(other_hand), rep(last_action),
            rep(up_played), rep(down_played), rep(up_left), rep(down_left),
            rep(bomb_oh), my_act_batch,
        ))
    else:
        mate = 3 - seat
        last_l = _ref_cards2array(
            last_seat_move(seq_vals, seat_names[seat], "landlord")
        )
        last_m = _ref_cards2array(
            last_seat_move(seq_vals, seat_names[seat], seat_names[mate])
        )
        l_left = _ref_one_hot(g.hand(0).total(), 20)
        m_left = _ref_one_hot(g.hand(mate).total(), 17)
        l_played = _ref_cards2array(g.played(0).to_douzero_values())
        m_played = _ref_cards2array(g.played(mate).to_douzero_values())
        x_batch = np.hstack((
            rep(my_hand), rep(other_hand), rep(l_played), rep(m_played),
            rep(last_action), rep(last_l), rep(last_m),
            rep(l_left), rep(m_left), rep(bomb_oh), my_act_batch,
        ))
    return z_batch.astype(np.float32), x_batch.astype(np.float32)


def last_seat_move(seq_vals, cur_name, target_name):
    # seq_vals has landlord at index 0, down at 1, up at 2 mod 3
    target_mod = {"landlord": 0, "landlord_down": 1, "landlord_up": 2}[target_name]
    for idx in range(len(seq_vals) - 1, -1, -1):
        if idx % 3 == target_mod:
            return seq_vals[idx]
    return []


def test_douzero_features_bit_exact():
    fz = DouZeroFeaturizer(device="cpu")
    rng = np.random.default_rng(1234)
    checked_steps = 0

    for gid in range(80):
        g = douarena.GameState()
        g.deal(777, gid)
        seq_vals: list[list[int]] = []
        while not g.over():
            seat = g.turn
            ro_np, lids_list, _ = g.to_raw_obs(0, False)
            lids_np = np.asarray(lids_list, dtype=np.uint16)

            z_got, x_got = fz.expand_full_batch(ro_np, lids_np, seat=seat)
            z_ref, x_ref = _ref_get_obs(g, seq_vals, lids_list)

            assert np.array_equal(z_got.numpy(), z_ref), f"z mismatch at gid={gid} seat={seat}"
            assert np.array_equal(x_got.numpy(), x_ref), f"x mismatch at gid={gid} seat={seat}"

            pick = int(rng.integers(0, len(lids_list)))
            aid = lids_list[pick]
            seq_vals.append(douarena.action_to_douzero_values(aid))
            g.step(aid)
            checked_steps += 1

    assert checked_steps > 3000


def test_douzero_decomposed_forward_parity():
    fz = DouZeroFeaturizer(device="cpu")
    models = {0: LandlordLstmModel(), 1: FarmerLstmModel(), 2: FarmerLstmModel()}
    for m in models.values():
        m.eval()

    g = douarena.GameState()
    g.deal(99, 0)
    rng = np.random.default_rng(42)

    for _ in range(15):
        if g.over():
            break
        seat = g.turn
        ro_np, lids_list, _ = g.to_raw_obs(0, False)
        lids_np = np.asarray(lids_list, dtype=np.uint16)
        L = len(lids_list)
        sample_idx = torch.zeros(L, dtype=torch.long)

        with torch.inference_mode():
            z_t, x_no_act_t, act_54_t = fz.encode_inference_batch(ro_np, lids_np, seat=seat)
            dec = models[seat].forward_decomposed(z_t, x_no_act_t, act_54_t, sample_idx)

            z_full, x_full = fz.expand_full_batch(ro_np, lids_np, seat=seat)
            naive = models[seat].forward(z_full, x_full).squeeze(-1)

            max_err = float((dec - naive).abs().max().item())
            assert max_err < 1e-5, f"seat={seat} max_err={max_err}"

        g.step(lids_list[int(rng.integers(0, L))])


def test_official_douzero_adp_ckpt_eval():
    ckpt_dir = Path("/home/lrt/project/Neoplayer/upstream/PerfectDouCPP/baselines/douzero_ADP")
    if not ckpt_dir.exists():
        pytest.skip("Official DouZero-ADP ckpts not present on disk")

    registry = PolicyRegistry()
    server = TorchInferenceServer(registry, device="cpu", use_bf16=False)
    bundle = load_douzero_ckpt_bundle(ckpt_dir, device="cpu")
    registry.register(1, bundle)

    res = duplicate_evaluate(
        registry=registry,
        server=server,
        policy_a=1,
        policy_b=douarena.POLICY_RULE,
        num_decks=20,
        eval_seed=2026,
        num_workers=4,
        games_per_worker=10,
    )
    assert res.total_games == 40
    assert res.overall_wp > 0.65, f"Expected DouZero-ADP to beat RuleAgent, got WP={res.overall_wp:.3f}"
