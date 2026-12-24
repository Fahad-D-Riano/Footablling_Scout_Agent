import json
import unittest
from unittest.mock import patch

from agent import TASKS, run_agent
from feeds import DataError
from scouting import Player, evaluate


def report():
    players = [
        Player(str(i), f"Person {i}", club, "Private League", "MID", 900,
               {"key_passes": i * 5, "yellow": 5}, reserve=i == 4)
        for i, club in enumerate(["Private FC", "A", "B", "C", "Private FC"])
    ]
    return evaluate(players, "Private FC")


def call(name, role="MID", **fields):
    return {"status": "completed", "output": [
        {"type": "function_call", "call_id": name + role, "name": name,
         "arguments": json.dumps({"role": role, **fields})}
    ]}


def finish(role="MID"):
    return call("file_brief", role, rationale="Prioritise creation.", exercise="Test third-player runs.",
                verify="Review passes into the box on film.")


@patch("agent.request_json")
class AgentTests(unittest.TestCase):
    def test_calls_tools_before_submitting_and_keeps_identifiers_and_cards_local(self, fetch):
        fetch.side_effect = [call("inspect_unit"), call("compare_paths"), finish()]
        brief = run_agent(report(), TASKS[0], "test")
        self.assertEqual(brief.role, "MID")
        self.assertEqual(brief.exercise, "Test third-player runs.")
        self.assertEqual(len(brief.steps), 2)
        payload = fetch.call_args.kwargs["body"]
        self.assertFalse(payload["store"])
        observations = [item for item in payload["input"] if item.get("type") == "function_call_output"]
        self.assertEqual(len(observations), 2)
        self.assertIn("Trial reserve", str(observations))
        for private in ("Person", "Private", "yellow", "Bearer"):
            self.assertNotIn(private, json.dumps(payload))

    def test_no_unverified_submissions_or_unknown_tools(self, fetch):
        for steps in (
            [finish()], [call("browse")], [call("inspect_unit", "OTHER")],
            [call("inspect_unit"), call("compare_paths"), finish("DEF")],
            [call("inspect_unit"), call("inspect_unit")],
            [{"status": "incomplete"}], [{"status": "completed", "output": []}],
        ):
            with self.subTest(steps=steps), self.assertRaises(DataError):
                fetch.side_effect = steps
                run_agent(report(), TASKS[0], "test")

    def test_no_call_without_key_or_measurable_peer_group(self, fetch):
        with self.assertRaises(DataError):
            run_agent(report(), TASKS[0], "")
        with self.assertRaises(DataError):
            run_agent({"GK": report()["GK"]}, TASKS[0], "test")
        fetch.assert_not_called()

    def test_second_position_can_be_compared_within_five_requests(self, fetch):
        players = [
            Player(f"{role}-{i}", "Name", club, "League", role, 900, {stat: i + 1})
            for role, stat in (("MID", "key_passes"), ("FWD", "goals"))
            for i, club in enumerate(("Home", "A", "B", "C"))
        ]
        fetch.side_effect = [call("inspect_unit"), call("compare_paths"),
                             call("inspect_unit", "FWD"), call("compare_paths", "FWD"), finish("FWD")]
        brief = run_agent(evaluate(players, "Home"), TASKS[1], "test")
        self.assertEqual(brief.role, "FWD")
        choices = fetch.call_args_list[1].kwargs["body"]["tools"]
        paths = next(t for t in choices if t["name"] == "compare_paths")
        self.assertEqual(paths["parameters"]["properties"]["role"]["enum"], ["MID"])
        self.assertEqual([t["name"] for t in fetch.call_args.kwargs["body"]["tools"]], ["file_brief"])
