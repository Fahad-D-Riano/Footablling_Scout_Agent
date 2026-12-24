"""Position-specific comparisons. Money is in millions of euros."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median


POSITIONS = {"GK": "Goalkeepers", "DEF": "Defence", "MID": "Midfield", "FWD": "Attack"}
FORMATIONS = {
    "4-3-3": {"GK": 2, "DEF": 6, "MID": 5, "FWD": 4},
    "4-4-2": {"GK": 2, "DEF": 6, "MID": 6, "FWD": 3},
    "3-5-2": {"GK": 2, "DEF": 5, "MID": 7, "FWD": 3},
}
MIN_PEERS = 3


@dataclass(frozen=True)
class Player:
    uid: str
    name: str
    club: str
    league: str
    role: str
    minutes: int
    stats: dict[str, int]
    reserve: bool = False
    fee_m: float | None = None
    source: str = "CSV"


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    drill: str

    def counts(self, player: Player) -> tuple[int, int] | None:
        value = player.stats.get(self.key)
        if value is None:
            return None
        if self.key == "saves":
            conceded = player.stats.get("conceded")
            return None if conceded is None else (value, value + conceded)
        if self.key == "duels_won":
            duels = player.stats.get("duels")
            return None if duels is None else (value, duels)
        return value, player.minutes

    def rate(self, players: Sequence[Player], minimum: int) -> float | None:
        numerator = denominator = covered = 0
        for player in players:
            counts = self.counts(player)
            if player.minutes >= minimum and counts is not None:
                numerator += counts[0]
                denominator += counts[1]
                covered += player.minutes
        # Don't let a partially recorded unit stand in for the whole line.
        if not denominator or covered < 0.75 * sum(p.minutes for p in players):
            return None
        if self.key in ("saves", "duels_won"):
            if denominator < (15 if self.key == "saves" else 20):
                return None
            return 100 * numerator / denominator
        return 90 * numerator / denominator


METRICS = {
    "GK": (
        Metric("saves", "Save %", "Review shot difficulty first. Train set position and near-post coverage."),
    ),
    "DEF": (
        Metric("duels_won", "Duels won %", "Split aerial and ground duels on video. Rehearse body angle and timing."),
        Metric("interceptions", "Interceptions / 90", "Check the team's block height. Rehearse stepping into passing lanes with cover."),
    ),
    "MID": (
        Metric("key_passes", "Key passes / 90", "Review final-third receptions. Practise scanning and third-player runs against a low block."),
        Metric("tackles", "Tackles / 90", "Check possession and pressing duties before changing the press. Rehearse recovery angles."),
    ),
    "FWD": (
        Metric("goals", "Goals / 90", "Separate chance supply from finishing on video. Rehearse blind-side runs and cutback finishes."),
        Metric("on_target", "Shots on target / 90", "Review shot locations. Train first-touch finishing from central areas."),
    ),
}


@dataclass(frozen=True)
class Comparison:
    metric: Metric
    actual: float | None
    target: float | None
    peers: int
    mixed: bool

    @property
    def shortfall(self) -> float | None:
        if self.actual is None or self.target is None or self.target == 0:
            return None
        return max(0.0, 1 - self.actual / self.target)


@dataclass(frozen=True)
class Unit:
    role: str
    club: str
    first: tuple[Player, ...]
    reserves: tuple[Player, ...]
    market: tuple[Player, ...]
    measures: tuple[Comparison, ...]
    focus: Comparison
    cover: int
    minimum: int
    budget: float
    action: str
    pick: Player | None
    surplus: tuple[Player, ...]

    def value(self, player: Player) -> float | None:
        return self.focus.metric.rate([player], self.minimum)

    def fit(self, player: Player) -> str:
        rate = self.value(player)
        if rate is None or not self.focus.target:
            return "Insufficient data"
        if rate < self.focus.target:
            return "Below target"
        if player.club != self.club:
            if player.fee_m is None:
                return "Fee unknown"
            if player.fee_m > self.budget:
                return "Over budget"
        return "Meets target"


def player_report(unit: Unit, player: Player) -> list[Comparison]:
    return [
        replace(item, actual=item.metric.rate([player], unit.minimum))
        for item in unit.measures
    ]


def _compare(metric: Metric, first: Sequence[Player], market: Sequence[Player],
             league: str, minimum: int) -> Comparison:
    peers = [(p.league, value) for p in market if (value := metric.rate([p], minimum)) is not None]
    local = [v for competition, v in peers if competition == league]
    use_local = len(local) >= MIN_PEERS
    values = local if use_local else [v for _, v in peers]
    target = median(values) if len(values) >= MIN_PEERS else None
    return Comparison(metric, metric.rate(first, minimum), target, len(values), len(local) < len(values))


def _decide(unit: Unit) -> tuple[str, Player | None]:
    gap = unit.focus.shortfall
    if gap is None:
        return "More data", None
    if gap < 0.10 - 1e-9:
        return ("Check cover" if len(unit.first) < unit.cover else "Hold"), None
    for group, action in ((unit.first, "Rotate"), (unit.reserves, "Trial reserve")):
        for player in group:
            if unit.fit(player) == "Meets target":
                return action, player
    if gap < 0.20 - 1e-9:
        return "Coach", None
    for status, action in (("Meets target", "Scout transfer"), ("Fee unknown", "Verify fee")):
        for player in unit.market:
            if unit.fit(player) == status:
                return action, player
    return "Extend search", None


def _review_depth(unit: Unit) -> tuple[Player, ...]:
    established = [p for p in unit.first if unit.value(p) is not None]
    extra = len(established) - unit.cover
    if extra <= 0:
        return ()
    half = max(p.minutes for p in established) / 2
    candidates = sorted(
        (p for p in established if p.minutes < half and unit.fit(p) == "Below target"),
        key=lambda p: p.minutes,
    )
    return tuple(candidates[:extra])


def evaluate(players: Iterable[Player], club: str, formation: str = "4-3-3",
             minimum: int = 540, budget: float = 30) -> dict[str, Unit]:
    if formation not in FORMATIONS or minimum <= 0 or not isfinite(budget) or budget < 0:
        raise ValueError("Use a listed formation, positive minutes and a non-negative finite budget.")
    # Players can appear in both squads or move clubs during the season.
    by_id: dict[str, Player] = {}
    for player in sorted(players, key=lambda p: (p.club == club, not p.reserve, p.minutes)):
        if player.club == club or not player.reserve:
            by_id[player.uid] = player
    seniors = [p for p in by_id.values() if p.club == club and not p.reserve]
    if not seniors:
        raise ValueError("Select a club with first-team records.")
    league = seniors[0].league
    result = {}
    for role, metrics in METRICS.items():
        group = [p for p in by_id.values() if p.role == role]
        first = [p for p in group if p.club == club and not p.reserve]
        market = [p for p in group if p.club != club]
        measures = tuple(_compare(m, first, market, league, minimum) for m in metrics)
        focus = max(measures, key=lambda c: c.shortfall if c.shortfall is not None else -1)

        def ranked(pool: Iterable[Player]) -> tuple[Player, ...]:
            def order(p: Player) -> tuple[float, int]:
                rate = focus.metric.rate([p], minimum)
                return (rate if rate is not None else -1, p.minutes)

            return tuple(sorted(pool, key=order, reverse=True))

        unit = Unit(role, club, ranked(first), ranked(p for p in group if p.reserve), ranked(market),
                    measures, focus, FORMATIONS[formation][role], minimum, budget, "", None, ())
        action, pick = _decide(unit)
        result[role] = replace(unit, action=action, pick=pick, surplus=_review_depth(unit))
    return result
