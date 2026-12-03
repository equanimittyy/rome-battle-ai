"""Playbooks: named tactics the model can call in a few tokens instead of writing a full Plan.

A quick model answers with a QuickPlan (a handful of PlaybookCalls, ~50 tokens each); `expand` turns it into the
same Plan the executor already understands. `repair_plan` is the no-model tier: it keeps the current plan valid
after casualties. Both are plain code, so they cost no tokens and add no latency.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from .geometry import alive, bearing, centroid, dist
from .plan import GroupOrder, Lookahead, Plan
from .protocol import BattleStart, State, Unit

LOOKAHEAD = [Lookahead(in_s=t, expect="(playbook: no look-ahead)") for t in (2, 5, 10)]

Play = Literal["hold_line", "charge", "flank", "screen", "fall_back", "withdraw"]

CATALOG = """\
PLAYBOOKS (call these instead of writing orders; every call = one group of your units):
- hold_line: units form a closed line at point [x, y], front toward the nearest enemy, and meet any charge \
(infantry; also a reserve).
- charge: units run into enemy unit `target` and fight hand to hand (when it dies each unit takes the nearest enemy).
- flank: like charge, but first goes round to `side` ("left" / "right" / "rear" of the target as it faces) - \
cavalry against a phalanx, missile troops or an engaged line.
- screen: missile units shoot at `target` (default the nearest enemy) and back off from enemies closer than 60 m.
- fall_back: units run to point [x, y] (default: 80 m away from the nearest enemy).
- withdraw: units leave the battlefield.
Cover every unit of yours; a unit you leave out keeps its current order."""


class PlaybookCall(BaseModel):
    play: Play
    units: list[int] = Field(description="ids of your units that run this play")
    target: int | None = Field(default=None, description="charge / flank / screen: enemy unit id")
    point: list[float] | None = Field(default=None, description="hold_line / fall_back: [x, y]")
    side: Literal["left", "right", "rear"] | None = Field(default=None, description="flank: side of the target")


class QuickPlan(BaseModel):
    intent: str = Field(description="One short sentence")
    note: str = Field(description="One short note to yourself for the next plans")
    calls: list[PlaybookCall]


def _mine(start: BattleStart, state: State) -> dict[int, Unit]:
    return {u.id: u for u in alive(state.units) if u.alliance == start.ai_alliance and u.on_field}


def _foes(start: BattleStart, state: State) -> list[Unit]:
    return [u for u in alive(state.units) if u.alliance != start.ai_alliance and u.on_field]


def _nearest(xy: tuple[float, float], units: list[Unit]) -> Unit | None:
    return min(units, key=lambda f: math.hypot(f.x - xy[0], f.y - xy[1]), default=None)


def _group(name: str, ids: list[int], **kw) -> GroupOrder:
    kw.setdefault("attack_type", None)
    return GroupOrder(name=name, unit_ids=ids, lookahead=LOOKAHEAD, **kw)


def _one(i: int, call: PlaybookCall, ids: list[int], units: list[Unit], foes: list[Unit]) -> GroupOrder | None:
    name = f"{call.play} {i + 1}"
    c = centroid(units)
    if call.play == "withdraw":
        return _group(name, ids, task="withdraw")
    near = _nearest(c, foes)
    if call.play == "hold_line":
        if call.point is None:
            call = call.model_copy(update={"point": [c[0], c[1]]})
        facing = bearing(near.x - call.point[0], near.y - call.point[1]) if near else None
        ns = facing is None or not (45 < facing < 135 or 225 < facing < 315)  # facing north/south: order west to east
        ordered = sorted(units, key=lambda u: u.x if ns else u.y)
        return _group(name, [u.id for u in ordered], task="move", target_point=call.point, shape="line",
                      spacing_m=3.0, facing_deg=facing, engage_within_m=40.0)
    if call.play == "fall_back":
        pt = call.point
        if pt is None:
            dx, dy = (c[0] - near.x, c[1] - near.y) if near else (0.0, 0.0)
            n = math.hypot(dx, dy) or 1.0
            pt = [c[0] + dx / n * 80, c[1] + dy / n * 80]
        return _group(name, ids, task="move", target_point=pt, shape="none", run=True)
    tgt = next((f for f in foes if f.id == call.target), None) or near  # dead / wrong target: nearest enemy
    if tgt is None:
        return None
    if call.play == "screen":
        return _group(name, ids, task="attack", target_unit=tgt.id, attack_type="shoot", fire_at_will=True,
                      skirmish=True, keep_range_m=60.0)
    return _group(name, ids, task="attack", target_unit=tgt.id, attack_type="melee", run=True,
                  attack_from=(call.side or "front") if call.play == "flank" else "front")


def repair_plan(plan: Plan, state: State, start: BattleStart) -> Plan:
    """The plan without units that died, routed or left; a group left empty is dropped. No model call."""
    ok = set(_mine(start, state))
    groups = []
    for g in plan.groups:
        keep = [k for k, uid in enumerate(g.unit_ids) if uid in ok]
        if not keep:
            continue
        if len(keep) == len(g.unit_ids):
            groups.append(g)
            continue
        upd: dict = {"unit_ids": [g.unit_ids[k] for k in keep]}
        if g.positions is not None and len(g.positions) == len(g.unit_ids):
            upd["positions"] = [g.positions[k] for k in keep]
        groups.append(g.model_copy(update=upd))
    return plan.model_copy(update={"groups": groups})


def expand(quick: QuickPlan, start: BattleStart, state: State, previous: Plan | None = None) -> Plan:
    """QuickPlan -> Plan. Unknown / dead / duplicate unit ids are dropped; units no call covers keep the
    order they had in `previous`."""
    mine, foes = _mine(start, state), _foes(start, state)
    used: set[int] = set()
    groups: list[GroupOrder] = []
    for i, call in enumerate(quick.calls):
        ids = [u for u in dict.fromkeys(call.units) if u in mine and u not in used]
        if not ids:
            continue
        g = _one(i, call, ids, [mine[u] for u in ids], foes)
        if g is not None:
            groups.append(g)
            used.update(ids)
    if previous is not None:
        for g in repair_plan(previous, state, start).groups:
            rest = [k for k, uid in enumerate(g.unit_ids) if uid not in used]
            if not rest:
                continue
            upd: dict = {"unit_ids": [g.unit_ids[k] for k in rest]}
            if g.positions is not None and len(g.positions) == len(g.unit_ids):
                upd["positions"] = [g.positions[k] for k in rest]
            groups.append(g.model_copy(update=upd))
            used.update(upd["unit_ids"])
    return Plan(intent=quick.intent, note=quick.note, groups=groups)
