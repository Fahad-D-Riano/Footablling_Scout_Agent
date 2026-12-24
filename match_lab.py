"""Streamlit views for the bundled model. No network or training at serving time."""

from dataclasses import asdict
from math import exp, expm1

import numpy as np
import pandas as pd
import streamlit as st

from feeds import LEAGUES
from forecast import (
    FEATURES, OUTCOMES, Backtest, Floats, ForecastLab, calibration, features, load_forecast,
    metrics, outcomes, score_grids,
)


get_lab = st.cache_resource(max_entries=1, show_spinner=False)(load_forecast)


def _swap() -> None:
    state = st.session_state
    state.lab_home, state.lab_away = state.lab_away, state.lab_home


def _scorelines(grid: Floats, rates: Floats) -> None:
    st.subheader("Most likely scores", anchor=False)
    st.caption(f"Mean goals: {rates[0]:.2f} home / {rates[1]:.2f} away. Home score first.")
    best = np.argsort(-grid.ravel())[:6]
    scores = pd.DataFrame([
        {"Score": f"{i} - {j}", "Chance": round(100 * grid[i, j], 1)}
        for i, j in zip(*np.unravel_index(best, grid.shape))
    ])
    st.echarts_chart({
        "dataset": {"source": scores}, "tooltip": {"trigger": "axis"},
        "grid": {"left": 46, "right": 60, "top": 4, "bottom": 4},
        "xAxis": {"type": "value", "show": False},
        "yAxis": {"type": "category", "inverse": True},
        "series": [{"type": "bar", "encode": {"x": "Chance", "y": "Score"}, "barMaxWidth": 21,
                    "label": {"show": True, "position": "right", "formatter": "{@Chance}%"}}],
    }, height=215, alt=f"Most likely score: {scores.at[0, 'Score']} with {scores.at[0, 'Chance']} percent probability.")


def _matchup(lab: ForecastLab, replay: bool) -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        league = st.selectbox("Competition", list(LEAGUES), key="lab_league")
        pool = lab.squads[league]
        clubs = sorted(pool)
        home = st.selectbox("Home club", clubs, index=clubs.index("Arsenal") if "Arsenal" in clubs else 0,
                            key="lab_home")
        rivals = [club for club in clubs if club != home]
        away = st.selectbox("Away club", rivals, index=rivals.index("Liverpool") if "Liverpool" in rivals else 0,
                            key="lab_away")
        st.button("Swap", icon=":material/swap_horiz:", key="swap_venue", on_click=_swap)

    test = lab.test
    fixtures = {(r.match.home, r.match.away): i for i, r in enumerate(test.games) if r.match.league == league}
    last = next(reversed(fixtures.values()))
    match = None
    if replay:
        if (home, away) not in fixtures:
            st.warning("No recorded result for this fixture. Swap the venue or choose another pair.")
            return
        row = test.games[fixtures[home, away]]
        match, host, visitor = row.match, row.home, row.away
        st.caption(f"Before kick-off on {match.day} | Only earlier league results inform this replay.")
    else:
        host, visitor = pool[home], pool[away]
        st.caption(f"Hypothetical rematch using results through {test.games[last].match.day}. "
                   "Not a live fixture or a shot-based xG model.")

    inputs = features(league, host, visitor)
    rates = lab.model.rates(inputs)
    grids = score_grids(rates[None, :], lab.model.rho)
    chances = outcomes(grids)[0]
    with st.grid(3, min_column_width=155, gap="xsmall"):
        for label, chance, prior in zip(OUTCOMES, chances, test.baseline[last]):
            st.metric(label, f"{chance:.1%}", f"{100 * (chance - prior):+z.1f} pp", delta_color="off",
                      delta_arrow="off", delta_description="vs league", border=True, height="stretch",
                      help="Percentage points above or below the league's 2014-15 to 2024-25 rate.")
    if match and st.button("Reveal result", key="reveal", icon=":material/visibility:"):
        st.info(f"Full time: {home} {match.hg} - {match.ag} {away}. "
                f"{OUTCOMES[match.outcome]} probability before kick-off: {chances[match.outcome]:.1%}.")

    left, right = st.columns(2, border=True)
    with left:
        _scorelines(grids[0], rates)
    with right:
        st.subheader("What moves the goal rates?", anchor=False)
        neutral = exp(lab.model.intercept + lab.model.weights[league])
        st.caption(f"Start at {neutral:.2f} goals per side. Apply each percentage change in turn.")
        effects = lab.model.effects(inputs)
        st.table([{"Factor": name, "Home": f"{expm1(effects[0, i]):+z.1%}",
                   "Away": f"{expm1(effects[1, i]):+z.1%}"}
                  for i, name in enumerate(FEATURES) if name not in LEAGUES],
                 hide_index=True, border="horizontal",
                 alt="Multiplicative effects on each club's predicted goal rate, not changes in win probability.")
    with st.expander("Inspect team inputs", icon=":material/query_stats:"):
        st.table([{"Club": club, "Elo": round(team.elo), "Goals for": f"{team.scored:.2f}",
                   "Goals against": f"{team.conceded:.2f}", "Points": f"{team.form:.2f}"}
                  for club, team in ((home, host), (away, visitor))],
                 hide_index=True, alt="Team strength and weighted per-game form before this matchup.")
        st.caption("Recent league games carry more weight. The model does not see lineups, injuries or cup results. "
                   "Model effects describe associations, not causes.")


def _reliability(test: Backtest) -> None:
    st.subheader("Confidence vs results", anchor=False)
    bands = calibration(test.actual, test.probabilities)
    table = pd.DataFrame([{
        "Band": f"{int(row['confidence'] * 10) * 10}%", "Matches": row["matches"],
        "Forecast": round(row["confidence"] * 100, 1), "Correct": round(row["observed"] * 100, 1),
    } for row in bands])
    st.echarts_chart({
        "dataset": {"source": table}, "legend": {}, "tooltip": {"trigger": "axis"},
        "grid": {"left": 46, "right": 14, "top": 38, "bottom": 28},
        "xAxis": {"type": "category"}, "yAxis": {"type": "value", "max": 100, "axisLabel": {"formatter": "{value}%"}},
        "series": [
            {"name": "Correct", "type": "bar", "barMaxWidth": 25,
             "encode": {"x": "Band", "y": "Correct", "tooltip": ["Correct", "Matches"]}},
            {"name": "Forecast", "type": "line", "encode": {"x": "Band", "y": "Forecast"}},
        ],
    }, height=220, alt=f"Top-pick confidence vs accuracy in ten-point bands. "
       f"The highest band has only {bands[-1]['matches']} matches.")
    st.caption(f"Each label starts a ten-point confidence band. The highest band contains "
               f"{bands[-1]['matches']} games: {bands[-1]['confidence']:.1%} mean confidence, "
               f"{bands[-1]['observed']:.1%} correct.")


def _predictions_csv(test: Backtest) -> str:
    table = pd.DataFrame([asdict(r.match) for r in test.games])
    for i, name in enumerate(("home", "draw", "away")):
        table[f"p_{name}"] = test.probabilities[:, i]
        table[f"prior_{name}"] = test.baseline[:, i]
    return table.to_csv(index=False)


def _report(lab: ForecastLab) -> None:
    test = lab.test
    model = metrics(test.actual, test.probabilities)
    prior = metrics(test.actual, test.baseline)
    reduction = 1 - model["log_loss"] / prior["log_loss"]
    low, high = test.loss_reduction_interval()
    st.caption(f"2025-26 holdout | Fitted on {lab.training_size:,} earlier games. "
               "Coefficients stayed fixed; team form updated after each result.")
    with st.grid(3, min_column_width=155, gap="xsmall"):
        st.metric("Test matches", f"{len(test.games):,}", border=True)
        st.metric("Outcome accuracy", f"{model['accuracy']:.1%}", border=True)
        st.metric("Log loss drop", f"{reduction:.1%}", border=True,
                  help="Relative reduction compared with historical league outcome rates.")
    left, right = st.columns(2, border=True)
    with left:
        st.subheader("Benchmark results", anchor=False)
        rows = (("Touchline", model), ("Elo logistic", lab.elo_scores), ("League rates", prior))
        st.table([{"Model": label, "Accuracy": f"{scores['accuracy']:.1%}",
                   "Log loss": f"{scores['log_loss']:.4f}", "Brier": f"{scores['brier']:.4f}"}
                  for label, scores in rows], hide_index=True, border="horizontal",
                 alt="Touchline and two baselines on the same season. Lower log loss and Brier are better.")
        st.caption("Log loss penalizes confident errors. Brier measures squared probability error. Lower is better.")
        st.caption(f"95% interval for log-loss reduction vs league rates: {low:.1%} to {high:.1%} "
                   "(2,000 paired weekly bootstrap samples).")
    with right:
        _reliability(test)
    draws = int((test.actual == 1).sum())
    picked = int((test.probabilities.argmax(axis=1) == 1).sum())
    st.markdown(f"**Draws are a blind spot.** {draws} matches ended level; a draw was the model's "
                f"top pick {picked} times. Read all three probabilities, not just the favourite.")
    st.download_button("Download test predictions", _predictions_csv(test), "touchline-backtest.csv",
                       "text/csv", icon=":material/download:", on_click="ignore", key="download_backtest")


def match_lab() -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("Match lab", icon=":material/model_training:", anchor=False)
        st.badge("Offline model", color="green", icon=":material/check_circle:")
    mode = st.segmented_control("Analysis", ["Matchup", "Replay", "Model report"], default="Matchup",
                                required=True, key="lab_mode", label_visibility="collapsed")
    with st.skeleton(height=370):
        lab = get_lab()
        if mode == "Model report":
            _report(lab)
        else:
            _matchup(lab, mode == "Replay")
    st.sidebar.subheader("Match forecasting", anchor=False)
    st.sidebar.caption("Poisson regression with Elo ratings and a low-score adjustment. "
                       "Independent of player reports and hosted AI.")
    st.sidebar.caption(f"OpenFootball | {lab.training_size + len(lab.test.games):,} recorded matches "
                       "across five leagues, 2014-15 to 2025-26.")
