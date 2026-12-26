import numpy as np
import pytest

from hove import Decision, Gate
from hove.cyberwave import AlertFeed, command_from_update, update_from_decision
from tests.test_gate import SQUEEZE, Arm, at

REF = np.arange(6) / 10


def test_reads_the_three_absolute_formats_by_name_or_motor_id():
    flat = command_from_update({"source_type": "tele", "_1": 0.5}, REF, 1.0)
    nested = command_from_update({"source_type": "tele", "positions": {"shoulder_pan": 0.5}, "timestamp": 9}, REF, 1.0)
    single = command_from_update({"source_type": "tele", "joint_name": "_1", "joint_state": {"position": 0.5}}, REF, 1.0)
    for c in (flat, nested, single):
        assert c.t == 1.0 and np.allclose(c.q, [0.5, *REF[1:]])


def test_ignores_messages_that_are_not_commands():
    assert command_from_update({"source_type": "edge_follower", "_1": 0.5}, REF, 1.0) is None


@pytest.mark.parametrize("extra", [
    {}, {"_1": "0.5"}, {"_1": None}, {"_1": True}, {"positions": {"_1": 0.1, "elbow": 2}},
    {"update_mode": "delta", "deltas": {"_1": 0.1}}, {"joint_name": "_1", "joint_state": 3},
])
def test_unreadable_commands_are_refused_not_skipped(extra):
    c = command_from_update({"source_type": "tele", **extra}, at(0.0), 0.0)
    assert Arm(at(0.0)).tick(c.q).verdict == "block"


def test_a_decision_survives_the_round_trip():
    d = Decision(2.0, REF, "pass")
    assert np.allclose(command_from_update(update_from_decision(d), REF * 0, 2.0).q, REF)


def test_a_whole_failed_run_makes_only_a_handful_of_alerts():
    a, feed = Arm(at(0.0, grip=SQUEEZE), Gate(trust_map=True)), AlertFeed()
    alerts = [x for d in a.run(1300) for x in feed(d)]
    assert [x["alert_type"] for x in alerts] == ["gate_block", "gate_ending", "gate_finished"]
    assert set(alerts[1]["metadata"]["harm_by_option"]) >= {"hold", "set_down:left mat"}


def test_holding_still_is_not_reported_as_finishing_safely():
    feed, q = AlertFeed(), np.zeros(6)
    feed(Decision(0.0, q, "ending", ("no_command",), "hold"))
    name = feed(Decision(0.1, q, "finished"))[0]["name"]
    assert "holding still" in name and "safely" not in name
