import asyncio

from rome_ai.general import TieredGeneral
from rome_ai.plan import GroupOrder, Lookahead, Plan
from rome_ai.playbooks import PlaybookCall, QuickPlan, expand, repair_plan
from rome_ai.protocol import BattleStart, State, Unit

LA = [Lookahead(in_s=t, expect="x") for t in (2, 5, 10)]


def unit(i, ali, x, y, cat="infantry", soldiers=100, action="idle"):
    return Unit(id=i, alliance=ali, name="u", category=cat, **{"class": "heavy"}, x=x, y=y, heading=0,
                soldiers=soldiers, max_soldiers=100, morale=1, fatigue=0, action=action)


def world():
    start = BattleStart(ai_alliance=1)
    units = [unit(1, 1, -50, 300), unit(2, 1, 50, 300), unit(3, 1, 0, 350, "missile"),
             unit(4, 1, 200, 300, "cavalry"), unit(10, 0, 0, -300), unit(11, 0, 80, -300, "missile")]
    return start, State(t=10, units=units)


def test_expand_plays():
    start, state = world()
    q = QuickPlan(intent="i", note="n", calls=[
        PlaybookCall(play="hold_line", units=[2, 1], point=[0, 250]),
        PlaybookCall(play="flank", units=[4], target=10, side="right"),
        PlaybookCall(play="screen", units=[3], target=999),  # unknown target -> nearest enemy
    ])
    plan = expand(q, start, state)
    names = {g.name: g for g in plan.groups}
    hold = names["hold_line 1"]
    assert hold.unit_ids == [1, 2] and hold.shape == "line" and hold.facing_deg == 180  # west to east, faces south
    fl = names["flank 2"]
    assert fl.task == "attack" and fl.attack_from == "right" and fl.attack_type == "melee" and fl.target_unit == 10
    sc = names["screen 3"]
    assert sc.target_unit in (10, 11) and sc.attack_type == "shoot" and sc.keep_range_m == 60


def test_expand_drops_bad_units_and_keeps_previous():
    start, state = world()
    prev = Plan(intent="", note="", groups=[GroupOrder(name="old", unit_ids=[1, 2, 3], task="halt",
                                                       attack_type=None, lookahead=LA)])
    q = QuickPlan(intent="i", note="n", calls=[PlaybookCall(play="charge", units=[1, 1, 77, 10], target=10)])
    plan = expand(q, start, state, prev)
    assert plan.groups[0].unit_ids == [1]  # dup, unknown and enemy ids dropped
    assert plan.groups[1].unit_ids == [2, 3]  # uncovered units keep the old order


def test_repair_drops_dead():
    start, state = world()
    state.units[1] = unit(2, 1, 50, 300, soldiers=0, action="dead")
    g = GroupOrder(name="g", unit_ids=[1, 2], task="move", target_point=[0, 0], positions=[[0, 0, 0], [5, 0, 0]],
                   attack_type=None, lookahead=LA)
    gone = GroupOrder(name="gone", unit_ids=[2], task="halt", attack_type=None, lookahead=LA)
    plan = repair_plan(Plan(intent="", note="", groups=[g, gone]), state, start)
    assert len(plan.groups) == 1 and plan.groups[0].unit_ids == [1] and plan.groups[0].positions == [[0, 0, 0]]


class Fake:
    rules = strategy = ""

    def __init__(self, delay=0.0):
        self.calls, self.delay = 0, delay

    async def plan(self, start, state, previous):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return Plan(intent="p", note="", groups=[GroupOrder(name="g", unit_ids=[1], task="halt",
                                                            attack_type=None, lookahead=LA)])


def test_tiered_deep_is_background():
    async def go():
        start, state = world()
        deep, quick = Fake(delay=0.2), Fake()
        t = TieredGeneral(deep, quick)
        first = await t.plan(start, state, None)  # opening plan blocks on the deep model
        assert deep.calls == 1
        state.t = 120  # deep plan due; contact (units 300 m+ apart: none) -> repair, no wait
        started = asyncio.get_event_loop().time()
        again = await t.plan(start, state, first)
        assert asyncio.get_event_loop().time() - started < 0.1 and quick.calls == 0
        assert again.groups[0].unit_ids == [1]
        await asyncio.sleep(0.3)  # deep finished in the background: applied on the next call
        await t.plan(start, state, first)
        assert deep.calls == 2

    asyncio.run(go())


def test_tiered_quick_in_contact():
    async def go():
        start, state = world()
        deep, quick = Fake(), Fake()
        t = TieredGeneral(deep, quick)
        first = await t.plan(start, state, None)
        state.units.append(unit(12, 0, 0, 380))  # enemy 30 m from unit 3: contact
        state.t = 20
        await t.plan(start, state, first)
        assert quick.calls == 1 and deep.calls == 2  # opening + a background deep plan (contact began)
        await t.close()

    asyncio.run(go())
