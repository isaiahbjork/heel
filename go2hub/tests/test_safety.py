"""Safety logic, unit level (fake clock, recorded commands)."""
from go2hub.config import Caps, HUB_COMMANDS, sport_table
from go2hub.safety import Safety


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def make():
    sent, clk = [], Clock()
    s = Safety(lambda n, p: sent.append((n, p)), clk, Caps(vx=0.5, vy=0.3, wz=1.0))
    s.set_link(True)
    sent.clear()
    for cid, role in (("phone", "pilot"), ("dimos", "viewer"), ("dbg", "viewer")):
        s.connect(cid)
        s.hello(cid, cid, role)
    return s, sent, clk


def names(sent):
    return [n for n, _ in sent if n != "ApiControl"]


def test_lease_expiry_sends_stopmove_once():
    s, sent, clk = make()
    assert s.take_control("phone")
    assert s.move("phone", 0.2, 0, 0)
    clk.t += 0.29
    s.tick()
    assert names(sent) == ["Move"]
    clk.t += 0.02
    s.tick()
    s.tick()
    assert names(sent) == ["Move", "StopMove"]


def test_lease_renewed_by_moves():
    s, sent, clk = make()
    s.take_control("phone")
    for _ in range(10):
        s.move("phone", 0.1, 0, 0)
        clk.t += 0.1
        s.tick()
    assert "StopMove" not in names(sent)


def test_caps_clamp_and_garbage():
    s, sent, _ = make()
    s.take_control("phone")
    s.move("phone", 9, -9, 99)
    assert sent[-1] == ("Move", {"x": 0.5, "y": -0.3, "z": 1.0})
    assert ("ApiControl", {"on": True}) in sent
    s.move("phone", float("nan"), "x", None)
    assert sent[-1] == ("Move", {"x": 0.0, "y": 0.0, "z": 0.0})


def test_only_controller_moves():
    s, sent, _ = make()
    assert not s.move("phone", 0.1, 0, 0)  # nobody has control yet
    s.take_control("dimos")
    assert not s.move("phone", 0.1, 0, 0)
    assert s.move("dimos", 0.1, 0, 0)


def test_controller_handoff_rules():
    s, sent, _ = make()
    assert s.take_control("dimos")  # free control goes to anyone
    assert not s.take_control("dbg")  # a viewer cannot take it from a holder
    s.move("dimos", 0.3, 0, 0)
    assert s.take_control("phone")  # the pilot can always take it
    assert names(sent)[-1] == "StopMove"  # handoff stops the old controller's motion
    assert s.controller_name() == "phone"
    assert not s.move("dimos", 0.3, 0, 0)
    assert not s.take_control("dimos")


def test_controller_leaving_stops_and_frees():
    s, sent, _ = make()
    s.take_control("phone")
    s.move("phone", 0.2, 0, 0)
    s.disconnect("phone")
    assert names(sent)[-1] == "StopMove" and s.controller is None
    assert s.take_control("dbg")


def test_estop_latch():
    s, sent, _ = make()
    s.take_control("phone")
    s.move("phone", 0.2, 0, 0)
    s.do_estop("dbg")  # any client
    assert names(sent)[-2:] == ["StopMove", "Damp"]
    assert s.estop
    assert not s.move("phone", 0.2, 0, 0)
    assert not s.action("phone", "stand")
    assert not s.clear_estop("dbg")  # only the controller clears
    assert s.estop
    assert s.clear_estop("phone")
    assert s.move("phone", 0.2, 0, 0)


def test_link_loss_stops_and_blocks():
    s, sent, clk = make()
    s.take_control("phone")
    s.move("phone", 0.2, 0, 0)
    s.set_link(False)
    assert not s.moving
    assert not s.move("phone", 0.2, 0, 0)
    sent.clear()
    s.set_link(True)
    assert names(sent) == ["StopMove"]  # first thing on a new link


def test_estop_during_link_loss_redamps_on_reconnect():
    s, sent, _ = make()
    s.set_link(False)
    s.do_estop("phone")
    assert sent == []  # nothing can be sent
    s.set_link(True)
    assert names(sent) == ["StopMove", "Damp"]


def test_actions_map():
    s, sent, _ = make()
    s.take_control("phone")
    for a, cmd in (("stand", "StandUp"), ("sit", "StandDown"), ("recovery", "RecoveryStand"), ("balance", "BalanceStand")):
        assert s.action("phone", a)
        assert sent[-1] == (cmd, None)
    assert not s.action("phone", "backflip")


def test_hub_commands_same_id_in_both_tables():
    n, m = sport_table("normal"), sport_table("mcf")
    for c in HUB_COMMANDS:
        assert n[c] == m[c], c
