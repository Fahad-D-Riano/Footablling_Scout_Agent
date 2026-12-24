"""Pre-match team state, score probabilities and out-of-time evaluation."""

import csv
import hashlib
import io
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from feeds import LEAGUES, DataError


DATA = Path(__file__).with_name("data")
FIRST_SEASON = 2014
TEST_SEASON = 2025
FEATURES = ("Venue", "Elo gap", "Attack", "Opponent defence", "Form gap", *LEAGUES)
OUTCOMES = ("Home win", "Draw", "Away win")
Floats = NDArray[np.float64]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Match:
    season: int
    league: str
    day: str
    home: str
    away: str
    hg: int
    ag: int

    @property
    def outcome(self) -> int:
        return 0 if self.hg > self.ag else 1 if self.hg == self.ag else 2


@dataclass(frozen=True)
class Team:
    elo: float = 1500
    scored: float = 1.35
    conceded: float = 1.35
    form: float = 1.35

    def offseason(self) -> "Team":
        return Team(1500 + 0.8 * (self.elo - 1500), 1.35 + 0.8 * (self.scored - 1.35),
                    1.35 + 0.8 * (self.conceded - 1.35))

    def after(self, scored: int, conceded: int, change: float) -> "Team":
        points = 3 if scored > conceded else 1 if scored == conceded else 0
        return Team(self.elo + change, 0.92 * self.scored + 0.08 * scored,
                    0.92 * self.conceded + 0.08 * conceded, 0.75 * self.form + 0.25 * points)


@dataclass(frozen=True)
class Fixture:
    match: Match
    home: Team
    away: Team


Squads = dict[str, dict[str, Team]]


def build_history(matches: Iterable[Match]) -> tuple[list[Fixture], Squads]:
    ordered = sorted(matches, key=lambda m: (m.season, m.league, m.day, m.home))
    history: list[Fixture] = []
    latest: Squads = {}
    for (season, league), games in groupby(ordered, lambda m: (m.season, m.league)):
        previous = latest.get(league, {})
        teams: dict[str, Team] = {}
        newcomer = Team(elo=1425 if previous else 1500)
        played: set[tuple[str, str]] = set()
        pairs: set[tuple[str, str]] = set()
        for m in games:
            try:
                day = date.fromisoformat(m.day)
            except ValueError:
                raise DataError("Invalid match date.") from None
            if (league not in LEAGUES or not m.home or not m.away or m.home == m.away
                    or min(m.hg, m.ag) < 0 or day.year not in (season, season + 1)
                    or m.day != day.isoformat() or (m.home, m.away) in pairs
                    or (m.day, m.home) in played or (m.day, m.away) in played):
                raise DataError(f"Invalid or duplicate fixture in {league}, {season}.")
            pairs.add((m.home, m.away))
            for club in (m.home, m.away):
                played.add((m.day, club))
                if club not in teams:
                    teams[club] = previous[club].offseason() if club in previous else newcomer
            # Only the two participating clubs change. Freeze both before seeing the score.
            home, away = teams[m.home], teams[m.away]
            history.append(Fixture(m, home, away))
            expected = 1 / (1 + 10 ** ((away.elo - home.elo - 60) / 400))
            change = 20 * sqrt(max(1, abs(m.hg - m.ag))) * (1 - m.outcome / 2 - expected)
            teams[m.home] = home.after(m.hg, m.ag, change)
            teams[m.away] = away.after(m.ag, m.hg, -change)
        latest[league] = teams
    history.sort(key=lambda row: row.match.day)
    if not history or any(a.match.season > b.match.season for a, b in zip(history, history[1:])):
        raise DataError("Expected non-overlapping seasons of results.")
    return history, latest


def features(league: str, home: Team, away: Team) -> Floats:
    if league not in LEAGUES:
        raise DataError("Choose a supported competition.")
    competition = [float(league == name) for name in LEAGUES]
    return np.array([
        [venue, (team.elo - rival.elo) / 100, team.scored - 1.35, rival.conceded - 1.35,
         team.form - rival.form, *competition]
        for team, rival, venue in ((home, away, 0.5), (away, home, -0.5))
    ])


@dataclass(frozen=True)
class Model:
    intercept: float
    weights: dict[str, float]
    rho: float

    def __post_init__(self) -> None:
        if (set(self.weights) != set(FEATURES) or not -0.1 <= self.rho <= 0
                or not all(isfinite(n) for n in (self.intercept, *self.weights.values()))):
            raise DataError("Invalid forecast coefficients. Rebuild the model.")

    def effects(self, inputs: Floats) -> Floats:
        return inputs * np.array([self.weights[name] for name in FEATURES])

    def rates(self, inputs: Floats) -> Floats:
        return np.exp(self.intercept + self.effects(inputs).sum(axis=-1))


def score_grids(rates: Floats, rho: float) -> Floats:
    """One joint score distribution per fixture; rows are home goals, columns away."""
    if (rates.ndim != 2 or rates.shape[1] != 2 or not np.all((rates > 0) & (rates <= 8))
            or not -0.1 <= rho <= 0):
        raise DataError("Goal rates or low-score adjustment outside the model's supported range.")
    # At the rate limit of 8, less than one part in a billion lies beyond 30 goals.
    terms = np.empty((*rates.shape, 31))
    terms[:, :, 0] = np.exp(-rates)
    terms[:, :, 1:] = rates[:, :, None] / np.arange(1, 31)
    pmf = np.cumprod(terms, axis=2)
    grid = pmf[:, 0, :, None] * pmf[:, 1, None, :]
    # Dixon-Coles adjustment: redistribute mass without changing either team's marginal.
    shift = rho * grid[:, 1, 1]
    grid[:, 0, 0] -= shift
    grid[:, 1, 1] -= shift
    grid[:, 1, 0] += shift
    grid[:, 0, 1] += shift
    return grid / grid.sum(axis=(1, 2), keepdims=True)


def outcomes(grids: Floats) -> Floats:
    return np.column_stack((np.tril(grids, -1).sum(axis=(1, 2)), np.trace(grids, axis1=1, axis2=2),
                            np.triu(grids, 1).sum(axis=(1, 2))))


def log_losses(actual: Labels, probabilities: Floats) -> Floats:
    return -np.log(probabilities[np.arange(len(actual)), actual])


def metrics(actual: Labels, probabilities: Floats) -> dict[str, float]:
    return {
        "accuracy": float(np.mean(actual == probabilities.argmax(axis=1))),
        "log_loss": float(log_losses(actual, probabilities).mean()),
        "brier": float(np.square(probabilities - np.eye(3)[actual]).sum(axis=1).mean()),
    }


def calibration(actual: Labels, probabilities: Floats) -> list[dict[str, float]]:
    confidence = probabilities.max(axis=1)
    correct = actual == probabilities.argmax(axis=1)
    bands = np.minimum((confidence * 10).astype(int), 9)
    rows = []
    for band in np.unique(bands):
        mask = bands == band
        rows.append({"matches": int(mask.sum()), "confidence": float(confidence[mask].mean()),
                     "observed": float(correct[mask].mean())})
    return rows


@dataclass(frozen=True)
class Backtest:
    games: list[Fixture]
    actual: Labels
    probabilities: Floats
    baseline: Floats

    def loss_reduction_interval(self) -> tuple[float, float]:
        """Paired resampling of calendar weeks keeps same-week results together."""
        weeks = [(date.fromisoformat(row.match.day).toordinal() - 1) // 7 for row in self.games]
        _, indices = np.unique(weeks, return_inverse=True)
        model = np.bincount(indices, weights=log_losses(self.actual, self.probabilities))
        prior = np.bincount(indices, weights=log_losses(self.actual, self.baseline))
        draws = np.random.default_rng(42).integers(len(prior), size=(2000, len(prior)))
        reductions = 1 - model[draws].sum(axis=1) / prior[draws].sum(axis=1)
        low, high = np.quantile(reductions, [0.025, 0.975])
        return float(low), float(high)


def backtest(model: Model, history: list[Fixture]) -> Backtest:
    counts = {league: np.zeros(3) for league in LEAGUES}
    games = []
    for row in history:
        m = row.match
        if m.season < TEST_SEASON:
            counts[m.league][m.outcome] += 1
        elif m.season == TEST_SEASON:
            games.append(row)
    if not games or any(np.any(counts[row.match.league] == 0) for row in games):
        raise DataError("Need a test season and examples of all outcomes in prior seasons.")
    baseline = np.stack([counts[row.match.league] for row in games])
    baseline /= baseline.sum(axis=1, keepdims=True)
    inputs = np.stack([features(row.match.league, row.home, row.away) for row in games])
    probabilities = outcomes(score_grids(model.rates(inputs), model.rho))
    return Backtest(games, np.array([r.match.outcome for r in games], dtype=np.int64), probabilities, baseline)


def read_matches(text: str) -> list[Match]:
    reader = csv.reader(io.StringIO(text), strict=True)
    try:
        if next(reader, []) != list(Match.__annotations__):
            raise DataError("Unexpected historical results header.")
        return [Match(int(y), league, day, home, away, int(hg), int(ag))
                for y, league, day, home, away, hg, ag in reader]
    except (csv.Error, ValueError):
        raise DataError("Invalid historical results file. Rebuild with --download.") from None


@dataclass(frozen=True)
class ForecastLab:
    model: Model
    squads: Squads
    test: Backtest
    training_size: int
    elo_scores: dict[str, float]


def load_forecast() -> ForecastLab:
    try:
        text = (DATA / "matches.csv").read_text(encoding="utf-8")
        artifact = json.loads((DATA / "forecast.json").read_text(encoding="utf-8"))
        if hashlib.sha256(text.encode()).hexdigest() != artifact["matches_sha256"]:
            raise DataError("Results do not match the fitted model. Rebuild the forecast.")
        model = Model(**artifact["model"])
        benchmark = artifact["holdout"]["elo_logistic"]
        elo_scores = {name: float(benchmark[name]) for name in ("log_loss", "accuracy", "brier")}
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
        raise DataError("Cannot load forecast files. Run train_forecast.py --download.") from None
    history, latest = build_history(read_matches(text))
    test = backtest(model, history)
    return ForecastLab(model, latest, test, len(history) - len(test.games), elo_scores)
