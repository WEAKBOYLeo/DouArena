#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(cond) do { if (!(cond)) { std::fprintf(stderr, "FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)

#include "douarena/action_table.hpp"
#include "douarena/cards.hpp"
#include "douarena/game.hpp"
#include "douarena/oracle.hpp"
#include "douarena/raw_obs.hpp"
#include "douarena/rng.hpp"
#include "douarena/rule_agent.hpp"
#include "douarena/rules.hpp"

using namespace douarena;

void test_packed_hand() {
    PackedHand h1 = PackedHand::parse("33344BR");
    REQUIRE(h1.total() == 7);
    REQUIRE(h1.count(0) == 3);
    REQUIRE(h1.count(1) == 2);
    REQUIRE(h1.count(13) == 1);
    REQUIRE(h1.count(14) == 1);
    REQUIRE(h1.str() == "33344BR");

    PackedHand sub1 = PackedHand::parse("334B");
    PackedHand sub2 = PackedHand::parse("3333");
    REQUIRE(h1.contains(sub1));
    REQUIRE(!h1.contains(sub2));

    PackedHand rem = h1;
    rem.sub(sub1);
    REQUIRE(rem.str() == "34R");
    rem.add(sub1);
    REQUIRE(rem == h1);

    // Exhaustive nibble containment test across boundary counts 0..4
    for (int a = 0; a <= 4; ++a) {
        for (int b = 0; b <= 4; ++b) {
            PackedHand ha, hb;
            ha.add_rank(0, a);
            ha.add_rank(12, 4 - a);
            hb.add_rank(0, b);
            hb.add_rank(12, 2);
            bool expected = (a >= b) && ((4 - a) >= 2);
            REQUIRE(ha.contains(hb) == expected);
        }
    }

    // Mask54 test
    PackedHand m = PackedHand::parse("33444BR");
    uint64_t m54 = m.to_mask54();
    REQUIRE((m54 & 0xFULL) == 0b0011ULL);          // two 3s
    REQUIRE(((m54 >> 4) & 0xFULL) == 0b0111ULL);   // three 4s
    REQUIRE((m54 >> 52) == 0b11ULL);               // B and R
}

void test_philox_determinism() {
    PhiloxRng r1(42, 7);
    PhiloxRng r2(42, 7);
    PhiloxRng r3(42, 8);
    auto d1 = deal_deck(r1);
    auto d2 = deal_deck(r2);
    auto d3 = deal_deck(r3);
    REQUIRE(d1 == d2);
    REQUIRE(d1 != d3);
}

void test_action_table_and_rules() {
    const auto& tbl = ActionTable::instance();
    printf("[test_core] ActionTable size = %zu, abstract = %zu\n",
           tbl.size(), tbl.abstract_actions().size());
    REQUIRE(tbl.size() > 25000 && tbl.size() < kInvalidAction);
    REQUIRE(tbl.abstract_actions().size() == kNumAbstractActions);
    REQUIRE(tbl.lookup(PackedHand{}) == kActionPass);

    // Every generated move from 2,000 random hands must exist in ActionTable
    PhiloxRng rng(123, 0);
    std::vector<PackedHand> moves;
    for (int g = 0; g < 2000; ++g) {
        GameState gs;
        gs.deal(999, static_cast<uint32_t>(g));
        for (int s = 0; s < 3; ++s) {
            gen_all_moves(gs.hand[s], moves);
            for (PackedHand mv : moves) {
                uint16_t id = tbl.lookup(mv);
                REQUIRE(id != kInvalidAction);
                REQUIRE(tbl.entry(id).hand == mv);
                REQUIRE(tbl.entry(id).abstract_id >= 0 &&
                       tbl.entry(id).abstract_id < kNumAbstractActions);
            }
        }
    }

    // Edge cases: 4 consecutive triples -> MT_PLANE(len=4); 3 consecutive + 1 non-adjacent triple -> MT_PLANE_SOLO(len=3)
    MoveInfo mi_plane = detect_move(PackedHand::parse("333444555666"));
    REQUIRE(mi_plane.type == MT_PLANE && mi_plane.len == 4);
    MoveInfo mi = detect_move(PackedHand::parse("333444555777"));
    REQUIRE(mi.type == MT_PLANE_SOLO && mi.len == 3);
}

void test_oracle_and_game() {
    REQUIRE(min_steps(PackedHand::parse("34567")) == 1);
    REQUIRE(min_steps(PackedHand::parse("33345556")) == 2);
    REQUIRE(min_steps(PackedHand::parse("BR")) == 1);
    REQUIRE(min_steps(PackedHand::parse("333344")) == 1);

    // Play 500 full games with RuleAgent and verify zero-sum ADP invariant
    std::vector<uint16_t> lids;
    for (uint32_t gid = 0; gid < 500; ++gid) {
        GameState g;
        g.deal(777, gid);
        while (!g.over()) {
            g.legal_action_ids(lids);
            REQUIRE(!lids.empty());
            uint16_t idx = rule_agent_select_index(g, lids);
            g.step(lids[idx]);
        }
        double sum_adp = g.payoff_adp(0) + g.payoff_adp(1) + g.payoff_adp(2);
        REQUIRE(sum_adp == 0.0);
        REQUIRE(g.hand[0].empty() || g.hand[1].empty() || g.hand[2].empty());
        REQUIRE(g.played[0].total() + g.played[1].total() + g.played[2].total() +
                g.unplayed().total() == 54);
    }
    clear_oracle_cache();
}

int main() {
    test_packed_hand();
    test_philox_determinism();
    test_action_table_and_rules();
    test_oracle_and_game();
    printf("[test_core] ALL PASSED\n");
    return 0;
}
