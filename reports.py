"""Shared evidence and wording for the dashboard and downloadable staff report."""

from agent import Brief
from feeds import Result
from scouting import POSITIONS, Comparison, Unit


GUIDANCE = {
    "Hold": "Keep the current group. No measured shortfall reaches the review threshold.",
    "Check cover": "Verify the roster and who covers absences before changing the squad.",
    "More data": "Check minutes and event coverage. Add comparable clubs before deciding.",
    "Rotate": "Test a change of responsibilities in the first team before recruiting.",
    "Trial reserve": "Start with a senior training block. Check the output against stronger opponents.",
    "Coach": "Run a targeted training block, then remeasure after six comparable matches.",
    "Scout transfer": "Watch three full matches. Verify role, availability, wages and asking price.",
    "Verify fee": "Confirm the asking price first. No affordable match is confirmed.",
    "Extend search": "No qualifying option in this pool. Widen the search before committing funds.",
}


def number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def evidence(item: Comparison) -> str:
    group = "pooled" if item.mixed else "same league"
    return (f"{item.metric.label}: {number(item.actual)} vs {number(item.target)} "
            f"peer median ({item.peers} players, {group}).")


def candidate(unit: Unit) -> str:
    player = unit.pick
    if not player:
        return GUIDANCE[unit.action]
    details = [player.name, player.league, f"{player.minutes:,} min",
               f"{number(unit.value(player))} {unit.focus.metric.label.lower()}"]
    if player in unit.market:
        details.insert(1, player.club)
        details.append("fee unknown" if player.fee_m is None else f"EUR {player.fee_m:g}m estimate")
    return " | ".join(details)


def staff_report(club: str, season: int, source: str, formation: str, units: dict[str, Unit],
                 brief: Brief | None = None) -> str:
    settings = units["GK"]
    lines = [
        f"TOUCHLINE  /  {club}  /  {season}-{str(season + 1)[-2:]}  /  {source}",
        f"{formation} | Minimum {settings.minimum} minutes | EUR {settings.budget:g}m per signing",
        "Screening only. Benchmarks use selected clubs, not the entire league.",
        "Rates are not adjusted for competition level, tactics or player responsibilities.",
    ]
    for unit in units.values():
        lines += ["", f"{POSITIONS[unit.role]}: {unit.action}",
                  f"First team {len(unit.first)}/{unit.cover} cover target | Reserves loaded: {len(unit.reserves)}",
                  *(evidence(c) for c in unit.measures), candidate(unit)]
        if unit.pick:
            lines.append(GUIDANCE[unit.action])
        if unit.focus.shortfall:
            lines.append(unit.focus.metric.drill)
        for p in unit.surplus:
            lines.append(f"Review playing time: {p.name} ({p.minutes} min). Confirm cover and role with staff.")
    if brief:
        lines += ["", f"Hosted analyst hypothesis: {POSITIONS[brief.role]}", brief.rationale,
                  brief.exercise, brief.verify, *brief.steps]
    sources = {p.source for unit in units.values() for p in (*unit.first, *unit.reserves, *unit.market)}
    lines += ["", "Sources", *sorted(sources)]
    return "\n".join(lines)


def match_insights(games: list[Result], average: float) -> list[str]:
    if len(games) < 5:
        return ["Fewer than five recorded matches. Wait for more results before drawing conclusions."]
    scored = sum(g.scored for g in games) / len(games)
    conceded = sum(g.conceded for g in games) / len(games)
    checks = []
    if scored < average * 0.9:
        checks.append("Scoring trails the league. Compare shots on target and key passes before blaming finishing.")
    if conceded > average * 1.1:
        checks.append("Goals conceded are high. Review shot quality allowed, defensive duels and goalkeeper saves.")
    if not checks:
        checks.append("Neither goal rate is more than 10% worse than league average. Check individual roles next.")
    return checks
