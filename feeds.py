"""Read-only inputs for the scouting desk. No automatic network calls."""

import csv
import io
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

import requests

from scouting import POSITIONS, Player


LEAGUES = {
    "Premier League": (39, "en.1"),
    "La Liga": (140, "es.1"),
    "Bundesliga": (78, "de.1"),
    "Serie A": (135, "it.1"),
    "Ligue 1": (61, "fr.1"),
}
ROLE_CODES = {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID", "Attacker": "FWD"}
FIELDS = {
    "goals": ("goals", "total"), "on_target": ("shots", "on"),
    "key_passes": ("passes", "key"), "tackles": ("tackles", "total"),
    "interceptions": ("tackles", "interceptions"), "duels": ("duels", "total"),
    "duels_won": ("duels", "won"), "saves": ("goals", "saves"),
    "conceded": ("goals", "conceded"), "yellow": ("cards", "yellow"),
    "red": ("cards", "red"), "second_yellow": ("cards", "yellowred"),
}
REQUIRED = {"uid", "name", "club", "league", "season", "squad", "role", "minutes"}


class DataError(ValueError):
    """A safe message for the operator, without credentials or response bodies."""


def request_json(service: str, url: str, *, params: dict | None = None,
                 headers: dict | None = None, body: dict | None = None,
                 timeout: float = 15) -> dict[str, Any]:
    try:
        response = requests.request(
            "GET" if body is None else "POST", url, params=params, headers=headers,
            json=body, timeout=timeout, allow_redirects=False,
        )
    except requests.RequestException:
        raise DataError(f"{service} could not be reached. Check connectivity and retry.") from None
    if response.status_code != 200:
        hints = {401: "Check the API key.", 403: "Check access for this request.",
                 429: "Rate limit reached. Try later.", 404: "Check the selected source or season."}
        hint = hints.get(response.status_code, "Check the request and try again.")
        raise DataError(f"{service}: HTTP {response.status_code}. {hint}")
    try:
        payload = response.json()
    except ValueError:
        raise DataError(f"{service} returned invalid JSON.") from None
    return _object(payload)


def _object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DataError("Unexpected provider data. Expected a JSON object.")
    return value


def _rows(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise DataError("The provider did not return a list of results.")
    return [_object(row) for row in value]


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or len(value) > 150:
        raise DataError("Expected a non-empty, single-line name or identifier.")
    return value.strip()


def _count(value: object) -> int:
    if isinstance(value, str) and re.fullmatch(r"\d{1,9}", value.strip()):
        return int(value)
    if type(value) is int and value >= 0:
        return value
    raise DataError("Counts, IDs and minutes must be non-negative whole numbers.")


def _stats(values: dict) -> dict[str, int]:
    stats = {k: _count(v) for k, v in values.items() if k in FIELDS and v not in (None, "")}
    if "duels" in stats and stats.get("duels_won", 0) > stats["duels"]:
        raise DataError("Duels won cannot exceed duels attempted.")
    return stats


def _fee(value: str) -> float | None:
    if not value.strip():
        return None
    try:
        fee = float(value)
    except ValueError:
        raise DataError("Use an estimated fee in EUR millions or leave the field blank.") from None
    if not math.isfinite(fee) or fee < 0:
        raise DataError("Estimated fees must be finite and non-negative.")
    return fee


def parse_csv(content: bytes) -> tuple[int, list[Player]]:
    if len(content) > 2_000_000:
        raise DataError("Upload a CSV smaller than 2 MB.")
    players: list[Player] = []
    seen = set()
    first_leagues: dict[str, str] = {}
    season = 0
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")), strict=True)
        fields = reader.fieldnames or []
        if not REQUIRED.issubset(fields) or len(set(fields)) != len(fields):
            raise DataError("Missing or duplicate column names. Use the example CSV header.")
        for line, row in enumerate(reader, 2):
            try:
                if None in row or None in row.values():
                    raise DataError("Row length does not match the CSV header.")
                year = _count(row["season"])
                if not 1900 <= year <= 2100 or season not in (0, year):
                    raise DataError("Use one season start year per file.")
                season = year
                uid, name, club, league = (_text(row[k]) for k in ("uid", "name", "club", "league"))
                if row["role"] not in POSITIONS or row["squad"] not in ("first", "reserve"):
                    raise DataError("Use GK, DEF, MID or FWD and first or reserve.")
                reserve = row["squad"] == "reserve"
                if not reserve and first_leagues.setdefault(club, league) != league:
                    raise DataError("Use one competition per first team.")
                identity = (uid, club, reserve)
                if identity in seen:
                    raise DataError("Duplicate player ID in the same squad.")
                seen.add(identity)
                players.append(Player(uid, name, club, league, row["role"], _count(row["minutes"]),
                                      _stats(row), reserve, _fee(row.get("fee_m", ""))))
            except DataError as exc:
                raise DataError(f"CSV row {line}: {exc}") from None
    except (UnicodeDecodeError, csv.Error):
        raise DataError("Use a well-formed UTF-8 CSV.") from None
    if not first_leagues or any(p.club not in first_leagues for p in players):
        raise DataError("Each club needs a first team, including the parent of every reserve.")
    return season, players


def _football(endpoint: str, key: str, **params: int) -> dict[str, Any]:
    if not key.strip():
        raise DataError("Set API_FOOTBALL_KEY before loading clubs or players.")
    data = request_json("API-Football", f"https://v3.football.api-sports.io/{endpoint}",
                        params=params, headers={"x-apisports-key": key})
    if data.get("errors"):
        raise DataError("API-Football rejected this query. Check key, season access and quota.")
    return data


def load_clubs(league: int, season: int, key: str) -> dict[int, str]:
    data = _football("teams", key, league=league, season=season)
    clubs = {}
    for row in _rows(data.get("response")):
        team = _object(row.get("team"))
        clubs[_count(team.get("id"))] = _text(team.get("name"))
    if not clubs:
        raise DataError("No clubs available for this competition and season.")
    return clubs


def load_squad(team: int, league: int, season: int, key: str,
               parent: str | None = None) -> list[Player]:
    players: dict[str, Player] = {}
    page = total = 1
    while page <= total:
        data = _football("players", key, league=league, team=team, season=season, page=page)
        paging = _object(data.get("paging"))
        pages = _count(paging.get("total"))
        if paging.get("current") != page or not 1 <= pages <= 5 or (page > 1 and pages != total):
            raise DataError("Invalid or excessive squad pagination. No partial import was used.")
        total = pages
        for item in _rows(data.get("response")):
            info = _object(item.get("player"))
            uid = str(_count(info.get("id")))
            for line in _rows(item.get("statistics")):
                comp = _object(line.get("league"))
                if comp.get("id") != league or comp.get("season") != season:
                    continue
                side = _object(line.get("team"))
                if side.get("id") != team:
                    continue
                games = _object(line.get("games"))
                if games.get("minutes") is None or games.get("position") is None:
                    continue
                role = ROLE_CODES.get(games["position"])
                if not role or uid in players:
                    raise DataError("Unknown position or duplicate player in the returned squad.")
                values = {k: _object(line[section]).get(field) for k, (section, field) in FIELDS.items()
                          if line.get(section) is not None}
                source = f"API-Football /players | team {team}, league {league}, season {season}"
                players[uid] = Player(
                    uid, _text(info.get("name")), parent or _text(side.get("name")),
                    _text(comp.get("name")), role, _count(games["minutes"]), _stats(values),
                    reserve=parent is not None, source=source,
                )
        page += 1
    if not players:
        raise DataError("No player minutes and positions for this team, season and league.")
    return list(players.values())


@dataclass(frozen=True)
class Result:
    date: str
    opponent: str
    venue: str
    scored: int
    conceded: int


def results_url(league: str, season: int) -> str:
    folder = f"{season}-{(season + 1) % 100:02d}"
    return f"https://raw.githubusercontent.com/openfootball/football.json/master/{folder}/{LEAGUES[league][1]}.json"


def _date(value: object) -> str:
    try:
        return date.fromisoformat(_text(value)[:10]).isoformat()
    except ValueError:
        raise DataError("The source returned an invalid date.") from None


def load_results(league: str, season: int) -> dict[str, list[Result]]:
    return parse_results(request_json("OpenFootball", results_url(league, season)))


def parse_results(data: object) -> dict[str, list[Result]]:
    results: dict[str, list[Result]] = defaultdict(list)
    for match in _rows(_object(data).get("matches")):
        score = match.get("score")
        if isinstance(score, dict):
            score = score.get("ft")
        if score is None:
            continue
        if not isinstance(score, list) or len(score) != 2:
            raise DataError("Invalid full-time score in the match feed.")
        home, away = _text(match.get("team1")), _text(match.get("team2"))
        a, b = map(_count, score)
        day = _date(match.get("date"))
        results[home].append(Result(day, away, "Home", a, b))
        results[away].append(Result(day, home, "Away", b, a))
    if not results:
        raise DataError("No completed fixtures yet. Try an earlier season.")
    return {club: sorted(games, key=lambda m: m.date) for club, games in results.items()}


@dataclass(frozen=True)
class Citation:
    date: str
    author: str
    url: str


def guardian(name: str, key: str) -> list[Citation]:
    if not key.strip():
        raise DataError("Set GUARDIAN_API_KEY to look up published reporting.")
    data = request_json("The Guardian", "https://content.guardianapis.com/search", params={
        "q": f'"{_text(name)}"', "section": "football", "order-by": "newest",
        "show-fields": "byline", "page-size": 10, "api-key": key,
    })
    articles = []
    for item in _rows(_object(data.get("response")).get("results")):
        author = _object(item.get("fields", {})).get("byline")
        url = item.get("webUrl")
        if (author and isinstance(url, str) and url.isprintable() and len(url) <= 2048
                and url.startswith("https://www.theguardian.com/")):
            articles.append(Citation(_date(item.get("webPublicationDate")), _text(author), url))
    return articles


def bluesky(name: str, handle: str) -> list[Citation]:
    actor = handle.strip().lower().removeprefix("@")
    if not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", actor) or len(actor) > 253:
        raise DataError("Enter a public handle such as reporter.bsky.social.")
    needle = _text(name).casefold()
    data = request_json("Bluesky", "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed",
                        params={"actor": actor, "limit": 50})
    citations = []
    for item in _rows(data.get("feed")):
        post = _object(item.get("post"))
        author = _object(post.get("author"))
        record = _object(post.get("record"))
        if item.get("reason") or author.get("handle") != actor:
            continue
        text = record.get("text")
        if not isinstance(text, str) or needle not in text.casefold():
            continue
        prefix = f"at://{author.get('did')}/app.bsky.feed.post/"
        uri = _text(post.get("uri"))
        code = uri.removeprefix(prefix)
        if uri.startswith(prefix) and re.fullmatch(r"[a-zA-Z0-9_-]+", code):
            citations.append(Citation(_date(record.get("createdAt")), actor,
                                      f"https://bsky.app/profile/{actor}/post/{code}"))
    return citations
