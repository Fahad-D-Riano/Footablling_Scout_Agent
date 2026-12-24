import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date, timedelta
from itertools import permutations
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import train_forecast
from feeds import DataError
from forecast import (
    Match, Model, Team, backtest, build_history, calibration, features, load_forecast, metrics,
    outcomes, score_grids,
)
from train_forecast import fit_model, season_matches


def fixture(year, home="North", away="South", goals=(2, 0), league="Premier League", day=1):
    return Match(year, league, f"{year}-09-{day:02}", home, away, *goals)


class HistoryTests(unittest.TestCase):
    def test_unplayed_games_are_skipped_and_renamed_clubs_keep_their_history(self):
        game = {"date": "2019-08-01", "team1": "Liverpool FC", "team2": "Aston Villa",
                "score": {"ft": [2, 1]}}
        games = season_matches("Premier League", 2019, {"matches": [game, dict(game, score={})]})
        self.assertEqual(len(games), 1)
        updated = dict(game, date="2020-09-01", team2="Aston Villa FC")
        following = season_matches("Premier League", 2020, {"matches": [updated]})
        self.assertEqual(games[0].away, following[0].away)
        with self.assertRaises(DataError):
            season_matches("Premier League", 2019, {"matches": [dict(game, score=[-1, 0])]})

    def test_team_inputs_precede_kickoff_and_do_not_cross_leagues(self):
        first = fixture(2024)
        second = fixture(2024, "South", "North", day=8)
        other = fixture(2024, league="La Liga")
        history, _ = build_history([second, first, other])
        start = next(r for r in history if r.match == first)
        later = next(r for r in history if r.match == second)
        self.assertEqual(start.home, start.away)
        self.assertEqual(next(r for r in history if r.match == other).home, start.home)
        self.assertGreater(later.away.elo, later.home.elo)
        self.assertGreater(later.away.scored, later.home.scored)
        self.assertLess(later.away.conceded, later.home.conceded)
        self.assertGreater(later.away.form, later.home.form)
        changed, _ = build_history([first, replace(second, hg=9)])
        self.assertEqual((later.home, later.away), (changed[-1].home, changed[-1].away))

    def test_ambiguous_or_invalid_fixtures_cannot_contaminate_history(self):
        game = fixture(2024)
        for bad in (game, replace(game, away="West"), replace(game, home="South"),
                    replace(game, hg=-1), replace(game, day="2021-08-01")):
            with self.subTest(game=bad), self.assertRaises(DataError):
                build_history([game, bad])


class ProbabilityTests(unittest.TestCase):
    def test_low_score_correction_preserves_goal_marginals_and_favors_draws(self):
        rates = np.array([[1.0, 1.0], [3.1, 0.6]])
        independent = score_grids(rates, 0.0)
        adjusted = score_grids(rates, -0.08)
        self.assertAlmostEqual(independent[0, 0, 0], exp(-2))
        self.assertTrue(np.all(adjusted >= 0))
        for axis in (1, 2):
            np.testing.assert_allclose(independent.sum(axis=axis), adjusted.sum(axis=axis))
        probs = outcomes(adjusted)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        self.assertAlmostEqual(probs[0, 0], probs[0, 2])
        self.assertGreater(probs[1, 0], probs[1, 2])
        self.assertTrue(np.all(probs[:, 1] > outcomes(independent)[:, 1]))
        with self.assertRaises(DataError):
            score_grids(np.array([[np.nan, 1.0]]), 0.0)

    def test_metrics_penalize_confident_errors_and_bins_keep_all_fixtures(self):
        actual = np.array([0, 2])
        good = np.array([[0.8, 0.1, 0.1], [0.2, 0.2, 0.6]])
        score = metrics(actual, good)
        self.assertAlmostEqual(score["accuracy"], 1.0)
        self.assertAlmostEqual(score["log_loss"], -np.log(0.8 * 0.6) / 2)
        self.assertAlmostEqual(score["brier"], 0.15)
        self.assertGreater(metrics(actual, good[::-1])["log_loss"], score["log_loss"])
        bins = calibration(actual, good)
        self.assertEqual(sum(row["matches"] for row in bins), len(good))
        self.assertTrue(all(row["observed"] == 1 for row in bins))


class TrainingTests(unittest.TestCase):
    def test_backtest_uses_frozen_training_priors_and_pre_match_features(self):
        games = [fixture(y, goals=(y % 3, 1)) for y in range(2014, 2026)]
        games.append(fixture(2025, "South", "North", goals=(1, 0), day=8))
        history, _ = build_history(games)
        model, trials = fit_model(history)
        changed, _ = build_history([*games[:-2], replace(games[-2], ag=6), games[-1]])
        self.assertEqual(fit_model(changed), (model, trials))
        self.assertEqual(model, Model(**json.loads(json.dumps(vars(model)))))
        self.assertEqual(len(trials[0]["losses"]), 3)
        forecasts = backtest(model, history)
        revised = backtest(model, changed)
        self.assertEqual(len(forecasts.games), 2)
        np.testing.assert_allclose(forecasts.baseline, [[4 / 11, 4 / 11, 3 / 11]] * 2)
        np.testing.assert_allclose(forecasts.probabilities[0], revised.probabilities[0])
        self.assertFalse(np.allclose(forecasts.probabilities[1], revised.probabilities[1]))
        x = features("Premier League", Team(), Team())
        self.assertEqual(model.rates(x).shape, (2,))

    @patch("train_forecast.requests.get")
    def test_archive_to_offline_demo_and_rejection_of_mismatched_data(self, fetch):
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            for year in range(2021, 2026):
                games = [
                    {"date": (date(year, 8, 1) + timedelta(days=i)).isoformat(),
                     "team1": f"Club {home}", "team2": f"Club {away}", "score": {"ft": [i % 3, 1]}}
                    for i, (home, away) in enumerate(permutations(range(18), 2))
                ]
                path = f"football.json-{train_forecast.REVISION}/{year}-{year - 1999}/de.1.json"
                z.writestr(path, json.dumps({"matches": games}))
        fetch.return_value.status_code = 200
        fetch.return_value.content = archive.getvalue()
        with TemporaryDirectory() as folder, patch("train_forecast.DATA", Path(folder)), \
             patch("forecast.DATA", Path(folder)), patch("train_forecast.FIRST_SEASON", 2021), \
             patch("train_forecast.LEAGUES", {"Bundesliga": (78, "de.1")}), \
             patch("sys.argv", ["train_forecast.py", "--download"]), redirect_stdout(io.StringIO()):
            train_forecast.main()
            lab = load_forecast()
            fetch.assert_called_once()
            self.assertEqual(lab.training_size, 4 * len(games))
            self.assertEqual(len(lab.test.games), len(games))
            self.assertEqual(lab.test.games[0].match.day, "2025-08-01")
            with (Path(folder) / "matches.csv").open("a", encoding="utf-8") as file:
                file.write("incomplete")
            with self.assertRaisesRegex(DataError, "do not match"):
                load_forecast()

    @patch("train_forecast.requests.get")
    def test_failed_download_never_publishes_a_partial_snapshot(self, fetch):
        fetch.return_value.status_code = 200
        fetch.return_value.content = b"not a zip"
        with self.assertRaisesRegex(DataError, "archive"):
            train_forecast.download_history()
        fetch.return_value.status_code = 503
        with self.assertRaisesRegex(DataError, "503"):
            train_forecast.download_history()
