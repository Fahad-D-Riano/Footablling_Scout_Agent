import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from agent import Brief
from feeds import Citation, Result
from scouting import Player


ROOT = Path(__file__).resolve().parent


@patch.dict(os.environ, {"API_FOOTBALL_KEY": "", "OPENAI_API_KEY": "", "GUARDIAN_API_KEY": ""})
class DeskTests(unittest.TestCase):
    def setUp(self):
        self.saved_key = self.enterContext(patch("openai_key.read_saved_key", return_value=""))
        self.app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=12)

    def run_app(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        return self.app

    def test_budget_changes_the_scouting_board_not_the_reserve_trial(self):
        with patch("feeds.requests.request", side_effect=AssertionError("Unexpected network request")):
            app = self.run_app()
            board = app.dataframe[0].value.set_index("Unit")
            self.assertEqual(board.at["Attack", "Candidate"], "Rui Navas")
            self.assertEqual(board.at["Midfield", "Candidate"], "Noel Idris")
            app.number_input(key="budget").set_value(10)
            board = self.run_app().dataframe[0].value.set_index("Unit")
            self.assertEqual(board.at["Attack", "Action"], "Verify fee")
            self.assertEqual(board.at["Midfield", "Action"], "Trial reserve")
            app.segmented_control(key="view").set_value("Pathways")
            self.run_app().segmented_control(key="role").set_value("FWD")
            candidates = self.run_app().dataframe[-1].value.set_index("Player")
            self.assertEqual(candidates.at["Rui Navas", "Screen"], "Over budget")
            app.segmented_control(key="view").set_value("AI brief")
            self.assertTrue(self.run_app().button(key="analyse").disabled)

    def test_failed_import_does_not_display_previous_club_or_fake_citations(self):
        app = self.run_app()
        app.selectbox(key="source").select("CSV upload")
        self.run_app().file_uploader(key="upload").upload("bad.csv", b"x\nnot a player")
        self.assertTrue(self.run_app().error)
        self.assertFalse(app.dataframe)
        app.file_uploader(key="upload").clear().upload("good.csv", (ROOT / "demo.csv").read_bytes())
        self.run_app().segmented_control(key="view").set_value("Player report")
        self.run_app()
        self.assertFalse(app.link_button)
        with patch("feeds.bluesky", return_value=[Citation("2025-04-04", "news.test",
                                                          "https://bsky.app/profile/news.test/post/key")]):
            app.text_input(key="handle").set_value("news.test")
            app.button(key="check_posts").click()
            self.assertEqual(len(self.run_app().link_button), 1)
        app.selectbox(key="player").select(app.selectbox(key="player").options[1])
        self.assertFalse(self.run_app().link_button)

    def test_keyless_league_view_uses_supplied_results_and_reacts_to_club(self):
        sample = {
            "East": [Result("2025-01-01", "West", "Home", 2, 0)],
            "West": [Result("2025-01-01", "East", "Away", 0, 2)],
        }
        with patch("feeds.load_results", return_value=sample) as fetch:
            app = self.run_app()
            app.selectbox(key="source").select("League results")
            self.run_app().button(key="load_results").click()
            self.assertEqual(self.run_app().metric[1].value, "2.00")
            app.selectbox(key="results_club").select("West")
            self.assertEqual(self.run_app().metric[1].value, "0.00")
            fetch.assert_called_once()

    @patch("requests.sessions.Session.request", side_effect=AssertionError("Forecast must be offline"))
    def test_match_lab_swaps_venue_replays_and_switches_leagues(self, _request):
        app = self.run_app()
        app.selectbox(key="source").select("Match lab")
        self.run_app()
        home, away = app.selectbox(key="lab_home").value, app.selectbox(key="lab_away").value
        self.assertNotIn(home, app.selectbox(key="lab_away").options)
        chances = [float(m.value.rstrip("%")) for m in app.main.metric]
        self.assertAlmostEqual(sum(chances), 100, delta=0.16)
        app.button(key="swap_venue").click()
        self.assertEqual(self.run_app().selectbox(key="lab_home").value, away)
        self.assertEqual(app.selectbox(key="lab_away").value, home)
        self.assertLess(float(app.main.metric[2].value.rstrip("%")), chances[0])
        app.segmented_control(key="lab_mode").set_value("Replay")
        self.run_app()
        self.assertFalse(app.info)
        app.button(key="reveal").click()
        self.assertIn("Full time", self.run_app().info[0].value)
        app.selectbox(key="lab_league").select("La Liga")
        self.assertNotIn(home, self.run_app().selectbox(key="lab_home").options)
        self.assertFalse(app.info)
        self.assertEqual(len(app.main.metric), 3)
        self.saved_key.assert_not_called()

    def test_missing_result_is_not_presented_as_a_replay(self):
        self.app.query_params["source"] = "Match lab"
        app = self.run_app()
        app.selectbox(key="lab_league").select("Ligue 1")
        app.segmented_control(key="lab_mode").set_value("Replay")
        self.run_app().selectbox(key="lab_home").select("FC Nantes")
        self.run_app().selectbox(key="lab_away").select("Toulouse FC")
        self.assertIn("No recorded result", self.run_app().warning[0].value)
        self.assertFalse(app.main.metric)
        app.button(key="swap_venue").click()
        self.assertEqual(len(self.run_app().main.metric), 3)

    def test_model_report_opens_directly_and_agrees_with_backtest(self):
        self.app.query_params["source"] = "Match lab"
        app = self.run_app()
        app.segmented_control(key="lab_mode").set_value("Model report")
        self.run_app()
        self.assertFalse(app.error)
        self.assertEqual(app.main.metric[0].value, "1,751")
        self.assertEqual(app.main.metric[1].value, "51.8%")
        chart = app.echarts_chart[0]
        reliability = chart.datasets[chart.spec["dataset"]["source"]["name"]]
        self.assertEqual(reliability["Matches"].sum(), 1751)
        self.assertIn("Elo logistic", app.table[0].value["Model"].tolist())

    def test_live_pool_can_add_and_clear_a_reserve_affiliate(self):
        first = Player("1", "Sam", "Senior FC", "North", "DEF", 700, {"interceptions": 12})
        reserve = Player("2", "Alex", "Senior FC", "Second", "MID", 800, {}, reserve=True)
        with patch.dict(os.environ, {"API_FOOTBALL_KEY": "test"}), \
             patch("feeds.load_clubs", return_value={1: "Senior FC", 2: "Second FC"}), \
             patch("feeds.load_squad", side_effect=[[first], [reserve]]) as fetch:
            app = self.run_app()
            app.selectbox(key="source").select("API-Football")
            self.run_app().button(key="list_clubs").click()
            self.run_app().button(key="add_squad").click()
            self.run_app().selectbox(key="team").select("Second FC")
            app.toggle(key="as_reserve").set_value(True)
            self.run_app().button(key="add_squad").click()
            self.assertEqual(self.run_app().metric[1].value, "1")
            self.assertEqual(fetch.call_args.kwargs["parent"], "Senior FC")
            app.button(key="clear_pool").click()
            self.assertFalse(self.run_app().dataframe)

    def test_hosted_brief_is_opt_in_and_never_reused_after_filter_changes(self):
        brief = Brief("MID", "Test priority", "Drill", "Check video", ("Checked unit",))
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), \
             patch("agent.run_agent", return_value=brief) as call:
            app = self.run_app()
            app.segmented_control(key="view").set_value("AI brief")
            self.run_app().button(key="analyse").click()
            self.assertIn("Test priority", [t.value for t in self.run_app().text])
            app.slider(key="minimum").set_value(900)
            self.assertNotIn("Test priority", [t.value for t in self.run_app().text])
            call.assert_called_once()
            self.saved_key.assert_not_called()

    def test_key_setup_can_be_rechecked_without_a_paid_request_or_a_restart(self):
        app = self.run_app()
        app.segmented_control(key="view").set_value("AI brief")
        brief = Brief("MID", "Priority", "Drill", "Check", ())
        with patch("agent.run_agent", return_value=brief) as call:
            self.assertTrue(self.run_app().button(key="analyse").disabled)
            self.assertEqual(app.link_button[0].url, "https://platform.openai.com/api-keys")
            self.saved_key.return_value = "local-test-value"
            app.button(key="recheck_key").click()
            self.assertFalse(self.run_app().button(key="analyse").disabled)
            call.assert_not_called()
            app.button(key="analyse").click()
            self.run_app()
            self.assertEqual(call.call_args.args[2], "local-test-value")
            self.assertNotIn("local-test-value", str(app.session_state.to_dict()))

    def test_fee_scenario_turns_unpriced_market_into_a_budget_checked_shortlist(self):
        app = self.run_app()
        app.number_input(key="budget").set_value(10)
        app.segmented_control(key="view").set_value("Pathways")
        self.run_app().segmented_control(key="role").set_value("FWD")
        self.run_app().number_input(key="quote").set_value(9.0)
        app.button(key="apply_quote").click()
        self.run_app().segmented_control(key="view").set_value("Squad overview")
        board = self.run_app().dataframe[0].value.set_index("Unit")
        self.assertEqual(board.at["Attack", "Action"], "Scout transfer")
        self.assertEqual(board.at["Attack", "Candidate"], "Karl Sommer")
        app.button(key="clear_quotes").click()
        board = self.run_app().dataframe[0].value.set_index("Unit")
        self.assertEqual(board.at["Attack", "Action"], "Verify fee")
