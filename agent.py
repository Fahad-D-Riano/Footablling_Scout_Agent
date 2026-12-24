"""Bounded OpenAI Responses loop over read-only, de-identified football tools."""

import json
from dataclasses import dataclass
from time import monotonic

from feeds import DataError, request_json
from scouting import POSITIONS, Player, Unit


TASKS = ("Prioritise the transfer window", "Find an in-house solution", "Plan the training week")
MAX_CALLS = 5
INSTRUCTIONS = """
You are a football analyst preparing one practical, testable priority for the coaching staff.
Choose a position based on the assignment and the measured shortfalls. Call inspect_unit
and compare_paths for that position before file_brief. You have at most five calls including
file_brief. You may compare two positions. Use only tool evidence. A rate is not a cause.
Respect the calculated screening action; no assumed fees, availability, transfers or releases.
Different competitions and reserve rates need video and first-team trials. If asked for an
in-house fix, focus on coaching or a trial, not buying. Describe one tactical hypothesis, a
specific drill or field trial, and a follow-up observation that could falsify the hypothesis.
Keep each field to two short sentences. Never identify people, discuss conduct or introduce
new facts. The app adds the actual numbers, player names and source labels locally.
"""


@dataclass(frozen=True)
class Brief:
    role: str
    rationale: str
    exercise: str
    verify: str
    steps: tuple[str, ...]


def _inspect(unit: Unit) -> dict:
    return {
        "minimum_minutes": unit.minimum,
        "measures": [
            {"indicator": c.metric.label, "unit": c.actual, "peer_median": c.target,
             "peer_count": c.peers, "includes_other_leagues": c.mixed}
            for c in unit.measures
        ],
        "suggested_check": unit.focus.metric.drill,
    }


def _paths(unit: Unit) -> dict:
    def group(players: tuple[Player, ...]) -> dict:
        candidates = [p for p in players if unit.fit(p) == "Meets target"]
        best = next(iter(candidates or players), None)
        return {
            "observed": len(players), "meets_target_and_constraints": len(candidates),
            "example": None if best is None else {
                "rate": unit.value(best), "minutes": best.minutes, "status": unit.fit(best),
            },
        }

    return {
        "screening_action": unit.action, "indicator": unit.focus.metric.label,
        "cover_target": unit.cover, "depth_reviews": len(unit.surplus),
        "first": group(unit.first), "reserve": group(unit.reserves), "external": group(unit.market),
        "proposed_rate": unit.value(unit.pick) if unit.pick else None,
    }


TOOLS = {
    "inspect_unit": ("Inspect performance and peer evidence", _inspect),
    "compare_paths": ("Compare first team, reserves, budget and market", _paths),
}
BRIEF_FIELDS = ("rationale", "exercise", "verify")


def _tool(name: str, description: str, roles: list[str]) -> dict:
    fields: dict[str, dict] = {"role": {"type": "string", "enum": roles}}
    if name == "file_brief":
        fields.update({field: {"type": "string"} for field in BRIEF_FIELDS})
    return {
        "type": "function", "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": fields, "required": list(fields),
                       "additionalProperties": False},
    }


def run_agent(units: dict[str, Unit], task: str, key: str, model: str = "gpt-5.4-mini") -> Brief:
    if not key.strip() or not model.strip():
        raise DataError("Set OPENAI_API_KEY and a tool-capable model for the hosted analyst.")
    eligible = {r: u for r, u in units.items() if u.focus.shortfall is not None}
    if task not in TASKS or not eligible:
        raise DataError("Choose a listed assignment and load enough peers to measure a position.")
    summary = {r: {"relative_gap": u.focus.shortfall, "reserve_count": len(u.reserves),
                   "screening_action": u.action} for r, u in eligible.items()}
    messages: list[dict] = [{"role": "user", "content": json.dumps({"task": task, "units": summary})}]
    consulted: set[tuple[str, str]] = set()
    steps: list[str] = []
    deadline = monotonic() + 90
    for turn in range(MAX_CALLS):
        tools = []
        if turn < MAX_CALLS - 1:
            for name, (label, _) in TOOLS.items():
                remaining = [r for r in eligible if (name, r) not in consulted]
                if name == "compare_paths":
                    remaining = [r for r in remaining if ("inspect_unit", r) in consulted]
                elif any(("inspect_unit", r) in consulted and ("compare_paths", r) not in consulted
                         for r in eligible):
                    continue
                if remaining:
                    tools.append(_tool(name, label, remaining))
        reviewed = [r for r in eligible if all((name, r) in consulted for name in TOOLS)]
        if reviewed:
            tools.append(_tool("file_brief", "Submit a coaching brief for one reviewed position", reviewed))
        seconds = deadline - monotonic()
        if not tools or seconds <= 0:
            break
        response = request_json(
            "OpenAI", "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {key}"}, timeout=min(30, seconds),
            body={
                "model": model, "instructions": INSTRUCTIONS, "store": False,
                "include": ["reasoning.encrypted_content"], "input": list(messages),
                "tools": tools, "tool_choice": "required", "parallel_tool_calls": False,
                "max_output_tokens": 1200,
            },
        )
        output = response.get("output")
        if response.get("status") != "completed" or not isinstance(output, list):
            raise DataError("The hosted analyst did not complete the request.")
        if any(not isinstance(item, dict) or item.get("type") not in ("function_call", "reasoning")
               for item in output):
            raise DataError("The analyst declined or returned an unsupported response.")
        calls = [item for item in output if item["type"] == "function_call"]
        if len(calls) != 1 or not calls[0].get("call_id"):
            raise DataError("Expected exactly one analyst tool call.")
        call = calls[0]
        try:
            args = json.loads(call.get("arguments", ""))
        except (ValueError, TypeError):
            raise DataError("The analyst returned invalid tool arguments.") from None
        tool = next((t for t in tools if t["name"] == call.get("name")), None)
        if not tool or not isinstance(args, dict) or set(args) != set(tool["parameters"]["required"]):
            raise DataError("Unrecognised or out-of-sequence analyst request.")
        role = args["role"]
        if role not in tool["parameters"]["properties"]["role"]["enum"]:
            raise DataError("The analyst selected an unreviewed or unavailable position.")
        name = tool["name"]
        if name == "file_brief":
            if any(not isinstance(v, str) or not v.strip() or len(v) > 750 for v in args.values()):
                raise DataError("Invalid analyst brief. No recommendation was saved.")
            return Brief(**args, steps=tuple(steps))
        label, execute = TOOLS[name]
        observation = execute(eligible[role])
        consulted.add((name, role))
        steps.append(f"{POSITIONS[role]}: {label}")
        messages.extend(output)
        messages.append({"type": "function_call_output", "call_id": call["call_id"],
                         "output": json.dumps(observation)})
    raise DataError("Analyst reached the time or call limit before filing a brief.")
