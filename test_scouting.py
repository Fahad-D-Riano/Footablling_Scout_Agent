import unittest
from dataclasses import replace

from feeds import Result
from reports import match_insights
from scouting import Player, evaluate, player_report


def forward(uid, goals, minutes=900, club="Home", **kwargs):
    stats = {} if goals is None else {"goals": goals}
    return Player(uid, uid, club, "North", "FWD", minutes, stats, **kwargs)


def pool():
    return [
        *(forward(f"S{i}", 2) for i in range(4)),
        forward("A", 4, club="Away", fee_m=12),
        forward("B", 5, club="Town", fee_m=25),
        forward("C", 7, club="City", fee_m=40),
    ]


def attack(players, **kwargs):
    return evaluate(players, "Home", **kwargs)["FWD"]


class SquadTests(unittest.TestCase):
    def test_unit_rate_weights_minutes_and_peers_ignore_small_samples_and_reserves(self):
        players = pool()
        players[0] = forward("S0", 4, 1800)
        players.extend([forward("Flash", 2, 10, "Away"), forward("R", 9, reserve=True)])
        unit = attack(players)
        self.assertAlmostEqual(unit.focus.actual, 0.2)
        self.assertAlmostEqual(unit.focus.target, 0.5)
        self.assertEqual(unit.focus.peers, 3)
        self.assertEqual((unit.action, unit.pick.uid), ("Trial reserve", "R"))
        gap = player_report(unit, players[0])[0].shortfall
        assert gap is not None
        self.assertAlmostEqual(gap, 0.6)

    def test_rebalance_before_promoting_or_buying(self):
        players = pool() + [forward("R", 7, reserve=True)]
        players[0] = forward("S0", 5)
        self.assertEqual(attack(players).action, "Rotate")
        players[0] = forward("S0", 9, 90)
        self.assertEqual(attack(players).pick.uid, "R")

    def test_budget_is_per_player_and_unknown_prices_are_not_free(self):
        players = pool()
        self.assertEqual(attack(players, budget=25).pick.uid, "B")
        self.assertEqual(attack(players, budget=10).action, "Extend search")
        players.append(forward("Unknown fee", 8, club="South"))
        self.assertEqual(attack(players, budget=10).action, "Verify fee")
        players.append(forward("Affordable", 7, club="Stars", fee_m=10))
        self.assertEqual(attack(players, budget=10).pick.uid, "Affordable")

    def test_do_not_buy_on_partial_stats_or_small_benchmarks(self):
        players = pool()
        self.assertEqual(attack(players[:-1]).action, "More data")
        self.assertEqual(attack(players, minimum=1000).action, "More data")
        players[0] = forward("S0", None, 2000)
        self.assertIsNone(attack(players).focus.actual)
        self.assertIsNone(attack(players).pick)
        self.assertEqual(evaluate(players, "Home")["GK"].action, "More data")

    def test_same_league_when_possible_and_coach_close_gaps(self):
        players = [forward(f"S{i}", 17, 3600) for i in range(4)] + pool()[4:]
        players.append(replace(forward("X", 12, club="West"), league="West"))
        unit = attack(players)
        self.assertFalse(unit.focus.mixed)
        self.assertEqual(unit.action, "Coach")
        self.assertAlmostEqual(unit.focus.shortfall, 0.15)
        self.assertTrue(attack(players[:6] + players[7:]).focus.mixed)

    def test_surplus_review_requires_sufficient_proven_cover_and_low_use(self):
        players = [forward(f"S{i}", 11, 1800) for i in range(4)] + pool()[4:]
        players.append(forward("Backup", 1, 600))
        unit = attack(players)
        self.assertEqual(unit.action, "Hold")
        self.assertEqual([p.uid for p in unit.surplus], ["Backup"])
        self.assertFalse(attack(players, minimum=720).surplus)
        self.assertFalse(attack(players[1:]).surplus)
        self.assertEqual(attack(players[2:]).action, "Check cover")
        self.assertEqual(attack(players[2:], formation="4-4-2").action, "Hold")

    def test_goalkeeper_rates_pool_shots_not_percentages_and_ignore_cards(self):
        def keeper(uid, saves, conceded, club):
            return Player(uid, uid, club, "North", "GK", 900,
                          {"saves": saves, "conceded": conceded, "red": 4})

        players = [keeper("K1", 50, 30, "Home"), keeper("K2", 8, 12, "Home")]
        players.extend(keeper(club, 15, 5, club) for club in ("A", "B", "C"))
        unit = evaluate(players, "Home")["GK"]
        self.assertEqual(unit.focus.actual, 58.0)
        self.assertEqual(unit.focus.target, 75.0)
        self.assertEqual(unit.action, "Verify fee")
        self.assertIsNone(player_report(unit, keeper("Tiny", 1, 0, "Home"))[0].actual)

    def test_a_player_cannot_be_their_own_reserve_or_transfer_target(self):
        players = pool() + [forward("S0", 8, reserve=True), forward("S1", 9, club="Town")]
        unit = attack(players)
        self.assertEqual(unit.focus.peers, 3)
        self.assertEqual(unit.pick.uid, "B")
        self.assertFalse(unit.reserves)

    def test_reject_invalid_analysis_settings(self):
        with self.assertRaises(ValueError):
            attack(pool(), minimum=0)
        with self.assertRaises(ValueError):
            attack(pool(), budget=float("nan"))
        with self.assertRaises(ValueError):
            evaluate(pool(), "Unknown club")

    def test_team_evidence_separates_scoring_and_prevention_without_overreading_short_runs(self):
        game = Result("2024-11-02", "Away", "Home", 0, 3)
        self.assertIn("Fewer", match_insights([game], 1.5)[0])
        checks = match_insights([game] * 5, 1.5)
        self.assertEqual(len(checks), 2)
        self.assertIn("Scoring", checks[0])
        self.assertIn("conceded", checks[1])
        self.assertIn("Neither", match_insights([replace(game, scored=2, conceded=1)] * 6, 1.5)[0])
