import os
from dataclasses import replace
from datetime import date
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

import agent
import feeds
import openai_key
from match_lab import match_lab
from reports import GUIDANCE, candidate, evidence, match_insights, number, staff_report
from scouting import FORMATIONS, POSITIONS, Comparison, Player, Unit, evaluate, player_report


st.set_page_config(page_title="Touchline | Football scouting", page_icon=":material/sports_soccer:",
                   layout="wide")
DEMO = Path(__file__).with_name("demo.csv")
TODAY = date.today()
CURRENT_SEASON = TODAY.year - int(TODAY.month < 7)
state = st.session_state
state.setdefault("squads", {})
state.setdefault("catalogue", {})
state.setdefault("results", {})
state.setdefault("citations", {})
state.setdefault("quotes", {})


def season_picker() -> int:
    return st.sidebar.number_input("Season start year", 2015, CURRENT_SEASON, CURRENT_SEASON - 1,
                                   key="season")


def league_view() -> None:
    league = st.sidebar.selectbox("Competition", list(feeds.LEAGUES), key="results_league")
    year = season_picker()
    st.title("League results", icon=":material/scoreboard:", anchor=False)
    st.caption("OpenFootball | Public full-time scores, independent of the player database. No key needed.")
    context = (league, year)
    if st.sidebar.button("Load results", key="load_results", icon=":material/download:", width="stretch"):
        with st.spinner("Checking published results..."):
            state.results[context] = feeds.load_results(league, year)
    if context not in state.results:
        st.info("Choose a competition and season in the sidebar, then load results to compare a club with its league.")
        return

    teams = state.results[context]
    team = st.selectbox("Club", sorted(teams), key="results_club")
    games = teams[team]
    total = sum(len(rows) for rows in teams.values())
    average = sum(m.scored for rows in teams.values() for m in rows) / total
    n = len(games)
    latest = games[-5:]
    points = sum(3 if m.scored > m.conceded else int(m.scored == m.conceded) for m in latest)
    with st.grid(4):
        st.metric("Recorded games", n, border=True)
        st.metric("Scored / game", number(sum(m.scored for m in games) / n), border=True)
        st.metric("Conceded / game", number(sum(m.conceded for m in games) / n), border=True)
        st.metric(f"Last {len(latest)} games", f"{points} / {3 * len(latest)} pts", border=True)
    st.caption(f"{league} | {year}-{year + 1} | League average: {average:.2f} goals per team per game. "
               f"Last recorded game: {games[-1].date}.")
    expected = len(teams) * (len(teams) - 1)
    if total // 2 != expected:
        st.warning(f"{total // 2} of {expected} expected fixtures have scores. "
                   "The season may be in progress or the source may be incomplete.")
    for note in match_insights(games, average):
        st.markdown(note)
    table = pd.DataFrame([{"Date": g.date, "Opponent": g.opponent, "Venue": g.venue,
                           "Scored": g.scored, "Conceded": g.conceded} for g in games])
    st.echarts_chart({
        "dataset": {"source": table}, "tooltip": {"trigger": "axis"}, "legend": {},
        "grid": {"bottom": 40, "top": 40, "left": 35, "right": 20},
        "xAxis": {"type": "category"}, "yAxis": {"type": "value", "minInterval": 1},
        "series": [{"name": field, "type": "line", "encode": {"x": "Date", "y": field}}
                   for field in ("Scored", "Conceded")],
    }, height=270, alt=f"{team} goals scored and conceded by match, ordered by date.")
    st.dataframe(table.iloc[::-1], hide_index=True, alt="Completed fixtures, most recent first.")
    st.link_button("Open source results", feeds.results_url(league, year))
    st.caption("For player-level causes and options, load the same season through API-Football or CSV.")


def live_squads() -> tuple[int, list[Player]]:
    key = os.getenv("API_FOOTBALL_KEY", "")
    year = season_picker()
    if not key:
        st.title("Connect API-Football", icon=":material/database:", anchor=False)
        st.info("Set API_FOOTBALL_KEY in your environment and restart the app. "
                "For real results without a key, choose League results in the sidebar.")
        st.link_button("API-Football account", "https://dashboard.api-football.com/")
        st.stop()
    pool = state.squads.setdefault(year, {})
    with st.expander("Build the comparison pool", expanded=not pool, icon=":material/group_add:"):
        st.caption("Add the first team, then rivals from any league. For a B team, select its own "
                   "competition and link it to a loaded parent club. Each import uses API quota.")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            competition = st.selectbox("Competition", [*feeds.LEAGUES, "Other league ID"], key="competition")
            league = (feeds.LEAGUES[competition][0] if competition in feeds.LEAGUES else
                      st.number_input("API-Football league ID", 1, 99999, key="league_id"))
            if st.button("Find clubs", key="list_clubs"):
                state.catalogue[year, league] = feeds.load_clubs(league, year, key)
        clubs = state.catalogue.get((year, league))
        if clubs:
            names = {name: team_id for team_id, name in clubs.items()}
            parents = sorted({p.club for rows in pool.values() for p in rows if not p.reserve})
            with st.container(horizontal=True, vertical_alignment="bottom"):
                choice = st.selectbox("Team", list(names), key="team")
                affiliated = st.toggle("Reserve team", key="as_reserve", disabled=not parents)
                parent = st.selectbox("Parent club", parents, key="parent") if affiliated and parents else None
                team_id = names[choice]
                if st.button("Add squad", key="add_squad", icon=":material/group_add:", disabled=team_id in pool):
                    with st.spinner("Loading all squad pages..."):
                        pool[team_id] = feeds.load_squad(team_id, league, year, key, parent=parent)
                        st.rerun()
        if pool:
            st.text("Loaded: " + ", ".join(
                f"{rows[0].club}{' reserves' if rows[0].reserve else ''} (ID {team_id})"
                for team_id, rows in pool.items()))
            if st.button("Clear this season", key="clear_pool"):
                pool.clear()
                st.rerun()
    if not pool:
        st.info("Add at least two clubs. A position needs three eligible external players for a benchmark.")
        st.stop()
    st.caption("Season records with minutes and position only. Check current registrations separately. "
               "API-Football does not provide asking prices here.")
    return year, [p for rows in pool.values() for p in rows]


def squad_input(source: str) -> tuple[int, list[Player]]:
    if source == "API-Football":
        return live_squads()
    if source == "CSV upload":
        upload = st.sidebar.file_uploader("Club and comparison players", type="csv", max_upload_size=2,
                                         key="upload")
        st.sidebar.download_button("Example CSV", DEMO.read_bytes(), "squad-example.csv", "text/csv",
                                   icon=":material/download:", on_click="ignore")
        if not upload:
            st.title("Load scouting data", icon=":material/upload_file:", anchor=False)
            st.info("Use one season per file. Include your first team, its reserves under the same club "
                    "and at least one rival. Leave unknown counts and fees blank.")
            st.stop()
        return feeds.parse_csv(upload.getvalue())
    return feeds.parse_csv(DEMO.read_bytes())


def comparison_table(measures: list[Comparison] | tuple[Comparison, ...]) -> None:
    st.dataframe([{
        "Indicator": c.metric.label, "Observed": number(c.actual), "Peer median": number(c.target),
        "Shortfall": "N/A" if c.shortfall is None else f"{c.shortfall:.0%}",
        "Peers": c.peers, "Benchmark": "Pooled leagues" if c.mixed else "Same league",
    } for c in measures], hide_index=True, alt="Recorded rates and shortfalls against positional peers.")


def action_card(unit: Unit) -> None:
    st.badge(unit.action, icon=":material/flag:", color="green")
    st.subheader(f"{POSITIONS[unit.role]}  /  {unit.focus.metric.label}", anchor=False)
    st.text(evidence(unit.focus))
    if unit.pick:
        st.text(candidate(unit))
    st.markdown(GUIDANCE[unit.action])
    if not unit.reserves and unit.action in ("Scout transfer", "Verify fee", "Extend search"):
        st.warning("No reserves loaded for this position. Check the academy before pursuing a signing.")


def overview(units: dict[str, Unit], priority: Unit) -> None:
    with st.grid(4):
        st.metric("First team", sum(len(u.first) for u in units.values()), border=True)
        st.metric("Reserves", sum(len(u.reserves) for u in units.values()), border=True)
        st.metric("External players", sum(len(u.market) for u in units.values()), border=True)
        st.metric("Depth reviews", sum(len(u.surplus) for u in units.values()), border=True)
    left, right = st.columns([1, 1.15], border=True)
    with left:
        action_card(priority)
    with right:
        st.subheader("Output vs peer median", anchor=False)
        st.caption("100 = peer median. Each unit uses its most limiting measured indicator.")
        chart = [{"Unit": POSITIONS[u.role], "Index": round(100 * u.focus.actual / u.focus.target)}
                 for u in units.values() if u.focus.actual is not None and u.focus.target]
        if chart:
            st.echarts_chart({
                "dataset": {"source": pd.DataFrame(chart)}, "tooltip": {"trigger": "axis"},
                "grid": {"left": 100, "top": 6, "right": 40, "bottom": 24},
                "yAxis": {"type": "category", "inverse": True}, "xAxis": {"type": "value"},
                "series": [{"type": "bar", "encode": {"x": "Index", "y": "Unit"}, "barMaxWidth": 22,
                            "label": {"show": True, "position": "right", "formatter": "{@Index}"},
                            "markLine": {"symbol": "none", "label": {"show": False},
                                         "data": [{"xAxis": 100}]}}],
            }, height=175, alt="Positional output indexed to 100. " +
               "; ".join(f"{row['Unit']}: {row['Index']}" for row in chart))
        else:
            st.info("No reliable comparison yet. Load more clubs or check recorded minutes.")

    st.subheader("Squad decisions", anchor=False)
    st.dataframe([{
        "Unit": POSITIONS[u.role], "Depth / target": f"{len(u.first)} / {u.cover}",
        "Indicator": u.focus.metric.label, "Actual": number(u.focus.actual),
        "Median": number(u.focus.target), "Peers": u.focus.peers,
        "Action": u.action, "Candidate": u.pick.name if u.pick else "-",
    } for u in units.values()], hide_index=True, alt="Cover, key performance gap and proposed next step for each unit.")
    st.caption("Use Pathways to compare all options. N/A means missing or insufficient evidence. "
               "Cross-league and reserve output is not adjusted for competition strength.")
    reviews = [(u, p) for u in units.values() for p in u.surplus]
    if reviews:
        with st.container(border=True):
            st.subheader("Potential surplus: playing-time review", anchor=False)
            for u, p in reviews:
                st.text(f"{p.name} | {POSITIONS[u.role]} | {p.minutes:,} min | "
                        f"{number(u.value(p))} {u.focus.metric.label.lower()} vs {number(u.focus.target)}")
            st.caption("Low use with cover remaining. Ask about role, injuries, registration and loan options "
                       "before considering a move. No release decision is automated.")


def pathways(units: dict[str, Unit], priority: Unit) -> None:
    role = st.segmented_control("Unit", list(POSITIONS), format_func=POSITIONS.__getitem__,
                                default=priority.role, required=True, key="role")
    unit = units[role]
    with st.container(border=True):
        action_card(unit)
        comparison_table(unit.measures)
        if unit.focus.shortfall:
            st.markdown(f"**Training focus:** {unit.focus.metric.drill}")
    st.caption("Ranked by the focus indicator, not overall ability. Blank fees are unknown. "
               "Confirm role, competition strength and current availability on video and with staff.")
    for section, group in (("First team", unit.first), ("Reserves", unit.reserves), ("Market", unit.market)):
        st.subheader(section, anchor=False)
        if not group:
            st.caption(f"No {section.lower()} records loaded for this unit.")
            continue
        rows = []
        for p in group:
            row = {"Player": p.name, "Club": p.club, "League": p.league, "Min": p.minutes,
                   **{c.metric.label: number(c.actual) for c in player_report(unit, p)}, "Screen": unit.fit(p)}
            if section == "Market":
                row["EUR m"] = p.fee_m
            rows.append(row)
        st.dataframe(rows, hide_index=True, alt=f"{section} options ranked by {unit.focus.metric.label}.")
    missing = {f"{p.name} | {p.club} | {p.uid}": p.uid for p in unit.market if p.fee_m is None}
    if missing:
        with st.form("fee_scenario", clear_on_submit=True):
            st.markdown("**Test an unknown fee**")
            st.caption("This scenario changes the shortlist for this session only. It is not a verified price.")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                target = st.selectbox("Unpriced player", list(missing), key="unpriced")
                quote = st.number_input("Estimate (EUR m)", 0.0, 500.0, value=None, step=0.5, key="quote")
                if st.form_submit_button("Apply estimate", key="apply_quote"):
                    if quote is None or not isfinite(quote) or not 0 <= quote <= 500:
                        st.error("Enter a fee between 0 and 500 million euros.")
                    else:
                        state.quotes[missing[target]] = quote
                        st.rerun()


def source_desk(player: Player, year: int) -> None:
    st.subheader("Public source review", anchor=False)
    st.caption("Check dates, identity, context and official decisions. A mention is not verification. "
               "These links never feed player rankings, squad decisions or the hosted analyst.")
    query = st.text_input("Public player name", player.name, max_chars=100, key=f"name_{player.uid}")
    key = os.getenv("GUARDIAN_API_KEY", "")
    press, social = st.columns(2, border=True)
    for provider, panel in (("Guardian", press), ("Bluesky", social)):
        with panel:
            st.markdown(f"**{provider}**")
            if provider == "Guardian":
                handle = ""
                st.caption("Sends the name to The Guardian. Returns bylined football articles.")
                if not key:
                    st.caption("Set GUARDIAN_API_KEY to enable.")
                clicked = st.button("Find articles", key="check_press", disabled=not key)
            else:
                handle = st.text_input("Club or journalist handle", placeholder="reporter.bsky.social", key="handle")
                st.caption("Looks for the name locally in the latest 50 feed items. Original posts only.")
                clicked = st.button("Find mentions", key="check_posts")
            context = (year, player.uid, player.club, query, provider, handle)
            if clicked:
                with st.spinner("Checking public sources..."):
                    state.citations[context] = (feeds.guardian(query, key) if provider == "Guardian"
                                                else feeds.bluesky(query, handle))
            if context in state.citations:
                links = state.citations[context]
                if not links:
                    st.caption("No matching source in this search. This is not evidence of absence.")
                for link in links:
                    st.link_button(f"{link.date} | {link.author}", link.url)


def individual(units: dict[str, Unit], year: int, demo: bool) -> None:
    players = [p for u in units.values() for p in (*u.first, *u.reserves, *u.market)]
    labels = {f"{p.name} | {p.role} | {p.club}{' B' if p.reserve else ''} | {p.uid}": p
              for p in sorted(players, key=lambda p: p.name)}
    selection = st.selectbox("Search players across all loaded squads", list(labels), key="player")
    player = labels[selection]
    unit = units[player.role]
    st.text(f"{player.league} | {player.minutes:,} minutes | {'Fictional demo' if demo else player.source}")
    measures = player_report(unit, player)
    comparison_table(measures)
    if player.minutes < unit.minimum:
        st.info("Too few minutes for a recommendation. Watch more matches before judging this player.")
    else:
        gaps = [item for item in measures if item.shortfall]
        if gaps:
            focus = max(gaps, key=lambda c: c.shortfall or 0)
            st.subheader(f"Development plan: {focus.metric.label}", anchor=False)
            st.markdown(focus.metric.drill)
            st.caption(f"Recheck after six comparable matches. Reference rate: {number(focus.target)}.")
        else:
            st.caption("No measured shortfall. Unavailable indicators cannot be assessed.")
    st.subheader("Match cards", anchor=False)
    with st.grid(3):
        for label, field in (("Yellow", "yellow"), ("Second yellow", "second_yellow"), ("Red", "red")):
            st.metric(label, player.stats.get(field, "N/A"), border=True)
    st.caption("Card counts describe match events, not character or off-field conduct. Verify sanctions with the competition.")
    if demo:
        st.caption("Public source searches are disabled for fictional players.")
    else:
        source_desk(player, year)


def analyst(units: dict[str, Unit], context: tuple) -> agent.Brief | None:
    st.subheader("Hosted analyst", icon=":material/auto_awesome:", anchor=False)
    task = st.segmented_control("Assignment", agent.TASKS, required=True, default=agent.TASKS[0],
                                key="assignment")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        try:
            key = openai_key.read_saved_key()
        except openai_key.KeyStoreError as error:
            st.error(str(error))
            return None
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    st.caption("Run sends positional performance, minutes, coverage and screening outcomes to OpenAI. "
               "Names, club identifiers, exact fees, cards and reporting stay local. Up to five paid requests.")
    if key:
        st.caption("OpenAI key loaded. No API request is made until you select Run analyst.")
    elif os.name == "nt":
        st.info("Create an OpenAI API key, then double-click Set up OpenAI.cmd in the Football-Scout folder. "
                "Paste the key only in the private console. API billing is separate from ChatGPT.")
        with st.container(horizontal=True):
            st.link_button("Open OpenAI API keys", "https://platform.openai.com/api-keys")
            st.button("Recheck saved key", key="recheck_key")
    else:
        st.info("Set OPENAI_API_KEY and restart to enable the hosted analyst.")
    identity = (context, task, model)
    if st.button("Run analyst", icon=":material/play_arrow:", key="analyse", disabled=not key):
        state.pop("brief", None)
        with st.spinner("Reviewing the squad and testing alternatives..."):
            state.brief = (identity, agent.run_agent(units, task, key, model))
    if "brief" not in state or state.brief[0] != identity:
        return None
    brief: agent.Brief = state.brief[1]
    with st.expander("Tools consulted"):
        for step in brief.steps:
            st.text(step)
    with st.container(border=True):
        action_card(units[brief.role])
        for label, body in (("AI hypothesis", brief.rationale), ("Pitch session", brief.exercise),
                            ("What to verify", brief.verify)):
            st.markdown(f"**{label}**")
            st.text(body)
    st.caption("Check AI suggestions against the figures and match footage before acting.")
    return brief


with st.sidebar:
    st.title("Touchline", icon=":material/sports_soccer:", anchor=False)
    st.caption("Squad planning & recruitment")
    source = st.selectbox("Data source", ["Demo squads", "Match lab", "League results", "API-Football", "CSV upload"],
                          key="source", bind="query-params")
try:
    if source == "Match lab":
        match_lab()
        st.stop()
    if source == "League results":
        league_view()
        st.stop()
    season, squad = squad_input(source)
    with st.sidebar:
        clubs = list(dict.fromkeys(p.club for p in squad if not p.reserve))
        club = st.selectbox("Club", clubs, key="club")
        formation = st.segmented_control("Formation", list(FORMATIONS), default="4-3-3",
                                         required=True, key="formation")
        minimum = st.slider("Minimum minutes", 180, 1350, 540, 90, key="minimum")
        budget = st.number_input("Max fee per signing (EUR m)", 0, 500, 30, key="budget")
        with st.expander("How decisions work"):
            st.markdown("Compare pooled first-team rates with at least three external players in the same "
                        "position. Prefer same-league peers; otherwise pool leagues. Require 75% minutes coverage.")
            st.markdown("For a gap of 10% or more, try senior rotation, then reserves. Coach smaller gaps "
                        "before scouting externally at 20%. Missing fees never count as affordable.")
            st.caption("Formation sets cover targets. No automated purchases or removals.")
    scope = (source, season, club, squad)
    if state.get("quote_scope") != scope:
        state.quote_scope = scope
        state.quotes.clear()
    if state.quotes:
        st.sidebar.caption(f"Simulated fees: {len(state.quotes)}")
        if st.sidebar.button("Reset estimates", key="clear_quotes"):
            state.quotes.clear()
            st.rerun()
        squad = [
            replace(p, fee_m=state.quotes[p.uid], source=f"{p.source} | simulated fee for {p.name}")
            if p.uid in state.quotes and p.club != club else p
            for p in squad
        ]
    units = evaluate(squad, club, formation, minimum, budget)
    priority = max(units.values(), key=lambda u: u.focus.shortfall if u.focus.shortfall is not None else -1)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(club, anchor=False)
        st.badge("Fictional demo" if source == "Demo squads" else source, icon=":material/database:", color="gray")
    st.caption(f"{season}-{season + 1} | {formation} | {len(clubs)} clubs in the comparison pool")
    view = st.segmented_control("Workspace", ["Squad overview", "Pathways", "Player report", "AI brief"],
                               default="Squad overview", required=True, key="view", label_visibility="collapsed")
    brief = None
    if view == "Squad overview":
        overview(units, priority)
    elif view == "Pathways":
        pathways(units, priority)
    elif view == "Player report":
        individual(units, season, source == "Demo squads")
    else:
        brief = analyst(units, (source, season, club, units))
    st.sidebar.download_button("Download staff report", staff_report(club, season, source, formation, units, brief),
                               "touchline-report.txt", "text/plain", icon=":material/download:",
                               width="stretch", on_click="ignore")
except feeds.DataError as error:
    st.error(str(error))
