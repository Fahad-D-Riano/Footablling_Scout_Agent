"""Reproduce the offline Touchline model. Only --download contacts OpenFootball."""

import argparse
import csv
import hashlib
import io
import json
from dataclasses import asdict, astuple, replace
from typing import TypedDict
from zipfile import BadZipFile, ZipFile

import numpy as np
import requests
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from feeds import LEAGUES, DataError, parse_results
from forecast import (
    DATA, FEATURES, FIRST_SEASON, TEST_SEASON, Fixture, Floats, Match, Model, backtest,
    build_history, features, log_losses, metrics, outcomes, read_matches, score_grids,
)


REVISION = "d2e7f3a19cc33c927bc094a6206e6251475cfa20"
ARCHIVE = f"https://codeload.github.com/openfootball/football.json/zip/{REVISION}"
VALIDATION = range(TEST_SEASON - 3, TEST_SEASON)
MISSING = {("Ligue 1", 2019): 101, ("Serie A", 2024): 10, ("Ligue 1", 2025): 1}

# OpenFootball changed club labels in 2020 and 2023. Avoid fuzzy matches between rivals.
RENAMED = {
    "Atlético Madrid": "Club Atlético de Madrid", "CD Alavés": "Deportivo Alavés",
    "Espanyol Barcelona": "RCD Espanyol de Barcelona", "RC Celta": "RC Celta de Vigo",
    "Real Madrid": "Real Madrid CF", "Real Valladolid": "Real Valladolid CF",
    "Real Betis": "Real Betis Balompié", "Real Sociedad": "Real Sociedad de Fútbol",
    "Rayo Vallecano": "Rayo Vallecano de Madrid",
    "1899 Hoffenheim": "TSG 1899 Hoffenheim", "Bayer Leverkusen": "Bayer 04 Leverkusen",
    "Bayern München": "FC Bayern München", "Bor. Mönchengladbach": "Borussia Mönchengladbach",
    "Werder Bremen": "SV Werder Bremen", "Atalanta": "Atalanta BC",
    "Bologna FC": "Bologna FC 1909", "Hellas Verona": "Hellas Verona FC",
    "Inter": "FC Internazionale Milano", "Juventus": "Juventus FC", "Lazio Roma": "SS Lazio",
    "Sampdoria": "UC Sampdoria", "Sassuolo Calcio": "US Sassuolo Calcio",
    "Olympique Marseille": "Olympique de Marseille", "AS Monaco": "AS Monaco FC",
    "Paris Saint-Germain": "Paris Saint-Germain FC", "RC Lens": "Racing Club de Lens",
    "RC Strasbourg": "RC Strasbourg Alsace", "Stade Rennais": "Stade Rennais FC 1901",
}


def season_matches(league: str, year: int, data: object) -> list[Match]:
    def name(club: str) -> str:
        return club.removesuffix(" FC") if league == "Premier League" else RENAMED.get(club, club)

    return [Match(year, league, game.date, name(home), name(game.opponent), game.scored, game.conceded)
            for home, games in parse_results(data).items() for game in games if game.venue == "Home"]


def download_history() -> str:
    try:
        response = requests.get(ARCHIVE, allow_redirects=False, timeout=45)
    except requests.RequestException:
        raise DataError("Could not reach OpenFootball. Retry or use the bundled CSV.") from None
    if response.status_code != 200:
        raise DataError(f"OpenFootball archive: HTTP {response.status_code}.")
    matches: list[Match] = []
    try:
        with ZipFile(io.BytesIO(response.content)) as archive:
            for year in range(FIRST_SEASON, TEST_SEASON + 1):
                folder = f"football.json-{REVISION}/{year}-{(year + 1) % 100:02d}"
                for league, (_, code) in LEAGUES.items():
                    data = json.loads(archive.read(f"{folder}/{code}.json"))
                    games = season_matches(league, year, data)
                    clubs = 18 if league == "Bundesliga" or (league == "Ligue 1" and year >= 2023) else 20
                    if len(games) != clubs * (clubs - 1) - MISSING.get((league, year), 0):
                        raise DataError(f"Unexpected coverage for {league}, {year}.")
                    matches.extend(games)
    except (KeyError, BadZipFile, UnicodeError, json.JSONDecodeError):
        raise DataError("Invalid or incomplete OpenFootball archive.") from None
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(Match.__annotations__)
    writer.writerows(astuple(m) for m in sorted(matches, key=lambda m: (m.day, m.league, m.home)))
    return text.getvalue()


class Trial(TypedDict):
    alpha: float
    rho: float
    losses: list[float]


def _fit(inputs: Floats, goals: Floats, alpha: float) -> Model:
    estimator = PoissonRegressor(alpha=alpha, solver="newton-cholesky", tol=1e-8)
    estimator.fit(inputs.reshape(-1, len(FEATURES)), goals.ravel())
    weights = dict(zip(FEATURES, estimator.coef_.tolist(), strict=True))
    return Model(float(estimator.intercept_), weights, 0.0)


def fit_model(history: list[Fixture]) -> tuple[Model, list[Trial]]:
    development = [row for row in history if row.match.season < TEST_SEASON]
    years = np.array([r.match.season for r in development])
    if not (years < VALIDATION.start).any() or not set(VALIDATION).issubset(years):
        raise DataError("Need training history and three complete validation windows.")
    inputs = np.stack([features(r.match.league, r.home, r.away) for r in development])
    goals = np.array([(r.match.hg, r.match.ag) for r in development], dtype=float)
    actual = np.array([r.match.outcome for r in development], dtype=np.int64)
    trials: list[Trial] = []
    for alpha in (0.001, 0.01, 0.1):
        candidates = [Trial(alpha=alpha, rho=rho, losses=[]) for rho in (0.0, -0.05, -0.1)]
        for year in VALIDATION:
            earlier, validation = years < year, years == year
            model = _fit(inputs[earlier], goals[earlier], alpha)
            rates = model.rates(inputs[validation])
            for trial in candidates:
                probabilities = outcomes(score_grids(rates, trial["rho"]))
                trial["losses"].append(float(log_losses(actual[validation], probabilities).mean()))
        trials.extend(candidates)
    trials.sort(key=lambda trial: sum(trial["losses"]))
    best = trials[0]
    return replace(_fit(inputs, goals, best["alpha"]), rho=best["rho"]), trials


def train(text: str) -> dict:
    history, _ = build_history(read_matches(text))
    model, trials = fit_model(history)
    test = backtest(model, history)
    train_rows = [r for r in history if r.match.season < TEST_SEASON]

    def elo_gap(rows: list[Fixture]) -> Floats:
        return np.array([[(r.home.elo - r.away.elo) / 100] for r in rows])

    benchmark = LogisticRegression().fit(elo_gap(train_rows), [r.match.outcome for r in train_rows])
    elo_probabilities = benchmark.predict_proba(elo_gap(test.games))
    return {
        "source": ARCHIVE, "matches_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "train_matches": len(train_rows), "train_through": train_rows[-1].match.day,
        "validation_seasons": list(VALIDATION), "trials_best_first": trials, "model": asdict(model),
        "holdout": {
            "season": TEST_SEASON, "matches": len(test.games),
            "start": test.games[0].match.day, "end": test.games[-1].match.day,
            "league_frequencies": metrics(test.actual, test.baseline),
            "elo_logistic": metrics(test.actual, elo_probabilities),
            "touchline": metrics(test.actual, test.probabilities),
            "relative_log_loss_reduction_vs_frequencies_95pct": test.loss_reduction_interval(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Rebuild the CSV from the pinned public archive.")
    args = parser.parse_args()
    try:
        path = DATA / "matches.csv"
        text = download_history() if args.download else path.read_text(encoding="utf-8")
        artifact = train(text)
        payload = json.dumps(artifact, indent=2, allow_nan=False) + "\n"
        DATA.mkdir(exist_ok=True)
        if args.download:
            path.write_text(text, encoding="utf-8", newline="\n")
        (DATA / "forecast.json").write_text(payload, encoding="utf-8", newline="\n")
    except (OSError, DataError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(f"Fitted on {artifact['train_matches']:,} matches. Selected: {artifact['trials_best_first'][0]}")
    print(json.dumps(artifact["holdout"], indent=2))


if __name__ == "__main__":
    main()
