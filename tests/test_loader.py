"""The YAML loader (theories + mappings)."""

from pathlib import Path

import pytest

from sitkit.io.loader import load_theory, load_mapping, LoadError
from sitkit.sitcalc.terms import Var, Const, SituationVar, S0, Sort
from sitkit.sitcalc.formulas import PredicateFluent
from sitkit.golog.programs import Seq, Choice


YAML_DIR = Path(__file__).resolve().parent.parent / "examples" / "yaml"
OBJ = Sort("Object")

DOOR = {
    "theory": "door",
    "sorts": ["Object"],
    "constants": [{"name": "door1", "sort": "Object"}],
    "actions": [{"name": "unlock", "params": ["x"]}, {"name": "push", "params": ["x"]}],
    "fluents": [
        {"name": "HasKey", "params": ["x"]},
        {"name": "Unlocked", "params": ["x"]},
        {"name": "Open", "params": ["x"]},
    ],
    "preconditions": {"unlock": "HasKey(x)", "push": "Unlocked(x)"},
    "effects": [
        {"action": "unlock", "fluent": "Unlocked(x)"},
        {"action": "push", "fluent": "Open(x)"},
    ],
    "initial": ["HasKey(door1)"],
}


def test_load_door_signature():
    th = load_theory(DOOR)
    assert set(th.actions) == {"unlock", "push"}
    assert set(th.fluents) == {"HasKey", "Unlocked", "Open"}
    assert th.validate() == []


def test_precondition_restored_at_s():
    th = load_theory(DOOR)
    x, s = Var("x", OBJ), SituationVar("s")
    assert th.precondition_axioms["unlock"].rhs == PredicateFluent("HasKey", (x,), s)


def test_initial_axiom_restored_at_S0():
    th = load_theory(DOOR)
    # door1 resolves to a constant (declared), restored at S0
    assert th.initial_axioms == [PredicateFluent("HasKey", (Const("door1", OBJ),), S0())]


def test_ssas_derived_and_simplified():
    th = load_theory(DOOR)
    # the inertial HasKey SSA and the two effect-driven SSAs are all present
    assert set(th.successor_state_axioms) == {"HasKey", "Unlocked", "Open"}


def test_unknown_action_in_precondition_rejected():
    bad = {**DOOR, "preconditions": {"fly": "HasKey(x)"}}
    with pytest.raises(LoadError):
        load_theory(bad)


def test_default_sort_inferred_from_single_sort():
    th = load_theory(DOOR)  # only 'Object' declared, no explicit default_sort
    assert th.actions["unlock"].arg_sorts == (OBJ,)


def test_door_yaml_file_loads():
    th = load_theory(YAML_DIR / "door.yaml")
    assert th.name == "door" and th.validate() == []


def test_travel_yaml_file_loads_with_functional_fluent():
    th = load_theory(YAML_DIR / "travel.yaml")
    assert "rewardPointsBalance" in th.functional_fluents
    assert th.validate() == []
    # the monotone reward effect + its functional SSA were derived
    assert any(e.fluent.name == "rewardPointsBalance" for e in th.functional_effect_axioms)
    assert "rewardPointsBalance" in th.functional_ssas


def test_load_action_mapping_program():
    th = load_theory(YAML_DIR / "travel.yaml")
    block = {"actions": {"bookHotelRoom(c,r,h)":
                         "selectHotelRoom(c,r,h); if HasRewardPlan(c,h) then applyHotelReward(c,r,h) endif; payHotelRoom(c,r,h)"}}
    m = load_mapping(block, th)
    entry = m.actions["bookHotelRoom"]
    assert entry.params == (Var("c", OBJ), Var("r", OBJ), Var("h", OBJ))
    assert isinstance(entry.program, Seq)


def test_load_fluent_mapping_formula():
    th = load_theory(YAML_DIR / "travel.yaml")
    block = {"fluents": {"BookedHotelRoom(c,r,h)": "SelectedHotelRoom(c,r,h) & PaidHotelRoom(c,r,h)"}}
    m = load_mapping(block, th)
    assert "BookedHotelRoom" in m.fluents


def test_load_nondeterministic_action_mapping():
    # A mapping whose body is a *nondeterministic* program (choice + pick) loads
    # without changes -- the parser already handles `|` and `pi` -- and can be
    # determinized.
    from sitkit.golog.determinize import determinize
    th = load_theory(YAML_DIR / "travel.yaml")
    # `pi` extends maximally (low precedence), so the choice arms are parenthesized.
    block = {"actions": {"bookAccommodation(c,ac)":
                         "(Hotel(ac)?; pi r. selectHotelRoom(c,r,ac)) "
                         "| (AirBnb(ac)?; pi r. bookAirBnbRoom(c,r,ac))"}}
    m = load_mapping(block, th)
    entry = m.actions["bookAccommodation"]
    assert isinstance(entry.program, Choice)
    det = determinize(entry.program, avoid={p.name for p in entry.params})
    assert [p.name for p in det.pick_params] == ["y1", "y2"]
    assert [p.name for p in det.branch_params] == ["z1"]
