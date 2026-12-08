"""Parity tests against PerfectDouCPP (C++ engine, oracle, features) and decomposed Actor."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import douarena
from douarena.adapters.perfectdou import (
    PerfectDouActor,
    PerfectDouCritic,
    PerfectDouFeaturizer,
)

UPSTREAM_DDZ = Path("/home/lrt/project/Neoplayer/upstream/PerfectDouCPP/src/ddz")


def test_perfectdou_decomposed_actor_parity():
    fz = PerfectDouFeaturizer(device="cpu")
    actor = PerfectDouActor()
    critic = PerfectDouCritic()
    actor.eval()
    critic.eval()

    g = douarena.GameState()
    g.deal(31415, 0)
    rng = np.random.default_rng(314)

    for _ in range(20):
        if g.over():
            break
        ro_np, lids_list, lora_list = g.to_raw_obs(0, True)
        lids_np = np.asarray(lids_list, dtype=np.uint16)
        lora_np = np.asarray(lora_list, dtype=np.int8)
        L = len(lids_list)
        sample_idx = torch.zeros(L, dtype=torch.long)

        with torch.inference_mode():
            x_imp, seq, extra, act_feat = fz.encode_inference_batch(
                ro_np, lids_np, lora_np, sample_idx, need_extra=True
            )
            assert x_imp.shape == (1, 1676)
            assert seq.shape == (1, 10, 540)
            assert extra.shape == (1, 362)
            assert act_feat.shape == (L, 186)

            dec = actor.forward_decomposed(x_imp, seq, act_feat, sample_idx)
            naive = actor.forward_naive(x_imp, seq, act_feat, sample_idx)
            assert float((dec - naive).abs().max().item()) < 1e-5

            val = critic(x_imp, seq, extra)
            assert val.shape == (1, 1) and torch.isfinite(val).all()

        g.step(lids_list[int(rng.integers(0, L))])


def test_perfectdou_cpp_exact_parity(tmp_path: Path):
    if not UPSTREAM_DDZ.exists():
        pytest.skip("PerfectDouCPP upstream source not present on disk")

    probe_cpp = tmp_path / "pd_probe.cpp"
    probe_bin = tmp_path / "pd_probe"
    probe_cpp.write_text(
        r"""
#include <cstdio>
#include <vector>
#include "ddz/cards.h"
#include "ddz/moves.h"
#include "ddz/game.h"
#include "ddz/features.h"
#include "ddz/oracle.h"
#include "ddz/action_space.h"

static const char* s_or_pass(const ddz::CardSet& cs) {
    static thread_local std::string buf;
    buf = cs.str();
    return buf.empty() ? "-" : buf.c_str();
}

int main() {
    ddz::Rng rng(424242);
    for (int gi = 0; gi < 30; ++gi) {
        ddz::Game g;
        g.deal(rng);
        while (!g.over) {
            auto e = ddz::encodeState(g);
            auto opts = ddz::legalOptions(g);
            printf("S %d %d %d %s|%s|%s|%s|%s\n",
                   gi, g.turn, g.bombCount,
                   g.hand[0].str().c_str(), g.hand[1].str().c_str(),
                   g.hand[2].str().c_str(),
                   g.bottom.empty() ? "-" : g.bottom.str().c_str(),
                   g.toBeat().empty() ? "-" : g.toBeat().str().c_str());
            printf("O %d %d %d\n",
                   ddz::minSteps(g.hand[0]),
                   ddz::minSteps(g.hand[1]),
                   ddz::minSteps(g.hand[2]));
            printf("X");
            for (uint8_t b : e.imp) printf(" %u", b);
            printf("\n");
            printf("F");
            for (float v : e.scalar) printf(" %.1f", v);
            printf("\n");
            printf("E");
            for (uint8_t b : e.extra) printf(" %u", b);
            for (float v : e.extraScalar) printf(" %.4f", v);
            printf("\n");
            printf("L %zu", opts.size());
            for (const auto& o : opts) {
                printf(" %s", s_or_pass(o.concrete));
            }
            printf("\n");
            for (size_t k : {size_t(0), opts.size() - 1}) {
                printf("A");
                for (float v : opts[k].feature) printf(" %.4f", v);
                printf("\n");
            }
            int pick = rng.below(static_cast<int>(opts.size()));
            printf("M %s\n", s_or_pass(opts[pick].concrete));
            g.step(opts[pick].concrete);
        }
    }
    return 0;
}
""",
        encoding="utf-8",
    )

    cmd = [
        "g++", "-O3", "-std=c++17",
        f"-I{UPSTREAM_DDZ.parent}",
        str(probe_cpp),
        str(UPSTREAM_DDZ / "cards.cpp"),
        str(UPSTREAM_DDZ / "moves.cpp"),
        str(UPSTREAM_DDZ / "game.cpp"),
        str(UPSTREAM_DDZ / "oracle.cpp"),
        str(UPSTREAM_DDZ / "features.cpp"),
        str(UPSTREAM_DDZ / "action_space.cpp"),
        "-o", str(probe_bin),
    ]
    subprocess.run(cmd, check=True)
    out = subprocess.run([str(probe_bin)], check=True, capture_output=True, text=True).stdout

    fz = PerfectDouFeaturizer(device="cpu")
    abs_tbl = douarena.action_abstract_id_table()

    lines = iter(out.splitlines())
    prev_gi = -1
    checked_steps = 0

    for line in lines:
        assert line.startswith("S ")
        parts = line[2:].split(" ", 3)
        gi, turn, bombs = int(parts[0]), int(parts[1]), int(parts[2])
        h0, h1, h2, bot_s, to_beat_s = parts[3].split("|")
        bot_s = "" if bot_s == "-" else bot_s
        to_beat_s = "" if to_beat_s == "-" else to_beat_s

        o0, o1, o2 = [int(x) for x in next(lines)[2:].split()]
        ref_imp = np.fromstring(next(lines)[2:], dtype=np.float32, sep=" ")
        ref_scalar = np.fromstring(next(lines)[2:], dtype=np.float32, sep=" ")
        ref_extra = np.fromstring(next(lines)[2:], dtype=np.float32, sep=" ")

        l_parts = next(lines).split(" ")
        n_legal = int(l_parts[1])
        ref_legal_strs = ["" if tok == "-" else tok for tok in l_parts[2:]]
        assert len(ref_legal_strs) == n_legal

        a_first = np.fromstring(next(lines)[2:], dtype=np.float32, sep=" ")
        a_last = np.fromstring(next(lines)[2:], dtype=np.float32, sep=" ")
        move_tok = next(lines)[2:].strip()
        move_s = "" if move_tok == "-" else move_tok

        ph = [douarena.PackedHand.parse(h0), douarena.PackedHand.parse(h1), douarena.PackedHand.parse(h2)]
        assert douarena.min_steps(ph[0]) == o0
        assert douarena.min_steps(ph[1]) == o1
        assert douarena.min_steps(ph[2]) == o2

        if gi != prev_gi:
            prev_gi = gi
            seq_ids: list[int] = []
            last_mv = [0, 0, 0]
            played = [0, 0, 0]
            last_player = 0

        ro = np.zeros(1, dtype=douarena.raw_obs_dtype())
        ro[0]["hand"] = [ph[0].bits, ph[1].bits, ph[2].bits]
        ro[0]["played"] = played
        ro[0]["bottom"] = douarena.PackedHand.parse(bot_s).bits
        ro[0]["last_move"] = last_mv
        ro[0]["to_beat"] = douarena.lookup_action(to_beat_s)
        ro[0]["history"] = ([0] * 30 + seq_ids)[-30:]
        ro[0]["seat"] = turn
        ro[0]["last_player"] = last_player
        ro[0]["bombs"] = bombs
        ro[0]["n_left"] = [ph[0].total(), ph[1].total(), ph[2].total()]
        ro[0]["oracle_steps"] = [o0, o1, o2]

        ref_ids = np.array([douarena.lookup_action(s) for s in ref_legal_strs], dtype=np.uint16)
        assert np.all(ref_ids != douarena.INVALID_ACTION)
        assert np.all((abs_tbl[ref_ids] >= 0) & (abs_tbl[ref_ids] < 621))
        got_legal = set(douarena.gen_legal_action_ids(ph[turn].bits, int(ro[0]["to_beat"])))
        assert got_legal == set(ref_ids.tolist()), f"legal set mismatch gi={gi} step={len(seq_ids)}"

        ref_x_imp = np.concatenate([ref_imp[:1620], ref_scalar])
        ref_seq = ref_imp[1620:].reshape(10, 540)

        sample_idx = torch.zeros(n_legal, dtype=torch.long)
        lora = np.array(
            [
                douarena.min_steps(
                    douarena.PackedHand(ph[turn].bits - douarena.action_hand_bits_table()[aid])
                )
                for aid in ref_ids
            ],
            dtype=np.int8,
        )
        with torch.inference_mode():
            x_imp, seq, extra, act_feat = fz.encode_inference_batch(
                ro, ref_ids, lora, sample_idx, need_extra=True
            )

        assert np.array_equal(x_imp[0].numpy(), ref_x_imp), f"x_imp mismatch gi={gi} step={len(seq_ids)}"
        assert np.array_equal(seq[0].numpy(), ref_seq), f"seq mismatch gi={gi} step={len(seq_ids)}"
        assert np.allclose(extra[0].numpy(), ref_extra, atol=1e-4), f"extra mismatch gi={gi}"
        assert np.allclose(act_feat[0].numpy(), a_first, atol=1e-4), f"act_first mismatch gi={gi}"
        assert np.allclose(act_feat[-1].numpy(), a_last, atol=1e-4), f"act_last mismatch gi={gi}"

        aid = douarena.lookup_action(move_s)
        assert aid != douarena.INVALID_ACTION
        if aid != douarena.ACTION_PASS:
            last_player = turn
            played[turn] += int(douarena.action_hand_bits_table()[aid])
        last_mv[turn] = aid
        seq_ids.append(aid)
        checked_steps += 1

    assert checked_steps > 1000
