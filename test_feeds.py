import unittest
from unittest.mock import Mock, patch

import requests

from feeds import (
    DataError, bluesky, guardian, load_clubs, load_results, load_squad, parse_csv,
    request_json, results_url,
)


HEADER = "uid,name,club,league,season,squad,role,minutes,goals,duels,duels_won,fee_m\n"
ROW = "x,Alex,North,Test,2024,first,FWD,900,0,,,\n"


class CsvTests(unittest.TestCase):
    def test_preserves_real_zero_missing_fees_and_separate_reserve_league(self):
        rows = ROW + "y,Sam,North,Second,2024,reserve,DEF,645,,50,35,\n"
        season, players = parse_csv((HEADER + rows).encode())
        self.assertEqual(season, 2024)
        self.assertEqual(players[0].stats, {"goals": 0})
        self.assertIsNone(players[0].fee_m)
        self.assertTrue(players[1].reserve)
        self.assertEqual(players[1].stats["duels_won"], 35)

    def test_malformed_data_is_not_silently_ranked(self):
        for rows in (
            "", ROW + ROW, ROW.replace("900", "-1"), ROW.replace("first", "loan"),
            ROW.replace("FWD", "ALL"), ROW.replace("0,,,", "0,5,6,10"),
            ROW.replace("0,,,", "0,,,nan"), ROW.replace(",Alex,", ",,"),
            ROW + ROW.replace("x,", "z,").replace("2024", "2023"),
        ):
            with self.subTest(rows=rows), self.assertRaises(DataError):
                parse_csv((HEADER + rows).encode())
        with self.assertRaises(DataError):
            parse_csv(b"bad,columns\n")


def page(index, uid):
    stat = {
        "team": {"id": 10, "name": "North B"},
        "league": {"id": 33, "name": "Second", "season": 2024},
        "games": {"position": "Midfielder", "minutes": 835},
        "passes": {"key": 17}, "tackles": {"total": None},
        "goals": {"total": 2}, "cards": {"yellow": 1, "red": 0},
    }
    return {
        "errors": [], "paging": {"current": index, "total": 2},
        "response": [{"player": {"id": uid, "name": "Test"},
                      "statistics": [dict(stat, league={"id": 99}), stat]}],
    }


@patch("feeds.request_json")
class ProviderTests(unittest.TestCase):
    def test_club_list_and_all_player_pages_filter_out_other_competitions(self, fetch):
        fetch.side_effect = [
            {"errors": [], "response": [{"team": {"id": 10, "name": "North B"}}]},
            page(1, 11), page(2, 12),
        ]
        self.assertEqual(load_clubs(33, 2024, "test"), {10: "North B"})
        players = load_squad(10, 33, 2024, "test", parent="North")
        self.assertEqual([p.uid for p in players], ["11", "12"])
        self.assertEqual(players[0].stats, {"key_passes": 17, "goals": 2, "yellow": 1, "red": 0})
        self.assertTrue(players[0].reserve)
        self.assertEqual(players[0].club, "North")
        self.assertEqual(fetch.call_args.kwargs["params"]["page"], 2)

    def test_no_partial_pool_on_access_or_pagination_errors(self, fetch):
        for second in ({"errors": {"plan": "not available"}}, page(1, 12), page(2, 11)):
            fetch.side_effect = [page(1, 11), second]
            with self.assertRaises(DataError):
                load_squad(10, 33, 2024, "test")
        with self.assertRaises(DataError):
            load_clubs(33, 2024, "")

    def test_results_are_chronological_mirrored_and_omit_unplayed_fixtures(self, fetch):
        match = {"date": "2024-09-08", "team1": "A", "team2": "B"}
        fetch.return_value = {"matches": [
            match, dict(match, score={"ft": [2, 0]}),
            dict(match, date="2024-08-01", score=[0, 0]),
        ]}
        teams = load_results("La Liga", 2024)
        self.assertEqual([m.scored for m in teams["A"]], [0, 2])
        self.assertEqual(teams["B"][-1].conceded, 2)
        self.assertTrue(results_url("La Liga", 2024).endswith("2024-25/es.1.json"))
        fetch.return_value = {"matches": [match]}
        with self.assertRaises(DataError):
            load_results("La Liga", 2024)

    def test_only_named_articles_and_original_social_posts_become_citations(self, fetch):
        article = {"webPublicationDate": "2025-01-02T12:00:00Z", "fields": {"byline": "Reporter"},
                   "webUrl": "https://www.theguardian.com/football/2025/jan/02/" + "article-" * 15}
        fetch.return_value = {"response": {"results": [
            article, dict(article, fields={}), dict(article, webUrl="https://example.org"),
        ]}}
        articles = guardian("Test Player", "test")
        self.assertEqual([(a.author, a.date) for a in articles], [("Reporter", "2025-01-02")])
        post = {"author": {"handle": "news.test", "did": "did:plc:123"},
                "record": {"text": "Test Player at training", "createdAt": "2025-01-03T12:00:00Z"},
                "uri": "at://did:plc:123/app.bsky.feed.post/key1"}
        fetch.return_value = {"feed": [
            {"post": post}, {"post": post, "reason": {"$type": "repost"}},
            {"post": dict(post, author={"handle": "other.test"})},
            {"post": dict(post, record={"text": "Unrelated"})},
        ]}
        posts = bluesky("test player", "@news.test")
        self.assertEqual([p.url for p in posts], ["https://bsky.app/profile/news.test/post/key1"])
        self.assertNotIn("training", str(posts))
        with self.assertRaises(DataError):
            bluesky("test player", "bad/handle")


class TransportTests(unittest.TestCase):
    @patch("feeds.requests.request")
    def test_transport_rejects_redirects_and_never_echoes_keys_or_raw_failed_responses(self, send):
        for response in (Mock(status_code=302), Mock(status_code=429), Mock(status_code=403),
                         requests.Timeout("secret"), Mock(status_code=200, json=Mock(return_value=[]))):
            send.side_effect = [response]
            with self.assertRaises(DataError) as caught:
                request_json("Fixture", "https://example.test", params={"api-key": "secret"})
            self.assertNotIn("secret", str(caught.exception))
            self.assertFalse(send.call_args.kwargs["allow_redirects"])
        send.side_effect = [Mock(status_code=200, json=Mock(return_value={"ok": True}))]
        self.assertEqual(request_json("Fixture", "https://example.test"), {"ok": True})
