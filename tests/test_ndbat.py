"""Nondeterministic theories (NDBATs) and mappings with agent and system actions:
loading, errors with their position, printing, dumping and reloading, mapping
application, regression through system actions."""

from pathlib import Path

import pytest
import yaml

from sitkit.abstraction.mapping import RefinementMapping, compose
from sitkit.golog.programs import Choice, PrimAction, Seq, TestFormula, Pick
from sitkit.io.loader import LoadError, load_mapping, load_theory
from sitkit.io.located import read_yaml
from sitkit.io.parsing.signature import Signature
from sitkit.io.printing import pp_bat, pp_mapping, pp_program
from sitkit.io.serialize import mapping_to_dict, theory_to_dict
from sitkit.sitcalc.formulas import And, Eq, Not, Or, PredicateFluent, SuppressedPredicateFluent
from sitkit.sitcalc.ndbat import REACTION, NondeterministicActionTheory
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.terms import ActionConst, Const, DoTerm, S0, Sort, Var

YAML_DIR = Path(__file__).resolve().parent.parent / "examples" / "yaml"
DOOR = Sort("Door")
d = Var("d", DOOR)
door1 = Const("door1", DOOR)
ok, jam = Const("ok", REACTION), Const("jam", REACTION)


def jam_theories():
    low = load_theory(YAML_DIR / "jam_ll.yaml", strict=True)
    high = load_theory(YAML_DIR / "jam_hl.yaml", strict=True)
    return low, high


def jam_mapping():
    low, high = jam_theories()
    return load_mapping(YAML_DIR / "jam_mapping.yaml", low, high=high, strict=True), low, high


# -- loading -----------------------------------------------------------------

def test_reactions_make_a_nondeterministic_theory():
    low, _ = jam_theories()
    assert type(low) is NondeterministicActionTheory
    assert low.reactions == {"push": (ok, jam)}
    assert low.actions["push"].arg_sorts == (DOOR, REACTION)
    assert low.agent_arg_sorts("push") == (DOOR,)
    assert low.is_nondeterministic("push") and not low.is_nondeterministic("kick")
    assert low.validate() == []


def test_the_loader_adds_the_guard_on_the_reactions():
    low, _ = jam_theories()
    e = Var("e", REACTION)
    rhs = low.precondition_axioms["push"].rhs
    assert isinstance(rhs, And) and rhs.parts[0] == Or((Eq(e, ok), Eq(e, jam)))
    assert low.agent_precondition_axioms["push"].action.params == (d,)


def test_a_theory_without_reactions_is_a_plain_bat():
    th = load_theory(YAML_DIR / "door.yaml")
    assert type(th) is BasicActionTheory
    assert not hasattr(th, "reactions")


def test_regression_through_a_reaction():
    """push(d, jam) never opens the door; push(d, ok) does."""
    low, _ = jam_theories()
    def after(reaction):
        return DoTerm(ActionConst("push", (door1, reaction)), S0())
    assert low.entails(Not(PredicateFluent("Open", (door1,), after(jam))))
    assert low.entails(PredicateFluent("Jammed", (door1,), after(jam)))
    assert low.entails(PredicateFluent("Open", (door1,), after(ok)))


def test_agent_signature_drops_the_reaction():
    low, _ = jam_theories()
    full, agent = Signature.from_theory(low), Signature.from_theory(low, agent=True)
    assert full.actions["push"].arg_sorts == (DOOR, REACTION)
    assert agent.actions["push"].arg_sorts == (DOOR,)
    assert full.constants["ok"] == ok and "ok" not in agent.constants
    assert "Reaction" in full.sorts and "Reaction" not in agent.sorts


def test_unknown_keys_are_kept_out_only_when_strict():
    data = yaml.safe_load((YAML_DIR / "door.yaml").read_text()) | {"colour": "red"}
    load_theory(data)
    with pytest.raises(LoadError, match="unknown key 'colour'"):
        load_theory(data, strict=True)


# -- printing, dumping, reloading --------------------------------------------

def test_show_prints_the_full_axioms():
    low, _ = jam_theories()
    text = pp_bat(low)
    assert "Poss(push(d, e), s) <-> ((e = ok | e = jam) & ~(Open(d, s)) & ~(Jammed(d, s)))" not in text
    assert "Poss(push(d, e), s) <-> ((e = ok | e = jam) & (~(Open(d, s)) & ~(Jammed(d, s))))" in text
    assert "Poss_ag(push(d), s) <-> (~(Open(d, s)) & ~(Jammed(d, s)))" in text
    assert "push: ok, jam" in text


def test_the_dump_leaves_the_guard_out():
    low, _ = jam_theories()
    data = theory_to_dict(low)
    assert data["preconditions"]["push"] == "(~(Open(d)) & ~(Jammed(d)))"
    assert data["agent_preconditions"]["push"] == "(~(Open(d)) & ~(Jammed(d)))"
    assert data["actions"][0] == {"name": "push", "params": ["d", "e:Reaction"], "reactions": ["ok", "jam"]}
    assert "Reaction" not in data["sorts"]
    assert [c["name"] for c in data["constants"]] == ["door1"]


def _text(data) -> str:
    return yaml.safe_dump(data, sort_keys=False, width=100)


@pytest.mark.parametrize("name", ["jam_ll.yaml", "jam_hl.yaml", "door.yaml"])
def test_theory_load_dump_reload(name, tmp_path):
    first = load_theory(YAML_DIR / name, strict=True)
    text = _text(theory_to_dict(first))
    (tmp_path / name).write_text(text)
    again = load_theory(tmp_path / name, strict=True)
    assert again == first
    assert _text(theory_to_dict(again)) == text
    assert pp_bat(again) == pp_bat(first)


@pytest.mark.parametrize("name", ["travel.yaml", "nondet.yaml"])
def test_dump_is_stable(name):
    first = _text(theory_to_dict(load_theory(YAML_DIR / name)))
    assert _text(theory_to_dict(load_theory(yaml.safe_load(first)))) == first


def test_mapping_load_dump_reload(tmp_path):
    mapping, low, high = jam_mapping()
    text = _text(mapping_to_dict(mapping, low, high))
    (tmp_path / "m.yaml").write_text(text)
    again = load_mapping(tmp_path / "m.yaml", low, high=high, strict=True)
    assert again == mapping
    assert _text(mapping_to_dict(again, low, high)) == text


def test_show_lists_implicit_identities():
    mapping, _, high = jam_mapping()
    text = pp_mapping(mapping, high)
    assert "m_s(try(d, jam)) = push(d, jam)" in text
    assert "m(Open(x1)) = Open(x1)   (implicit)" in text
    assert "implicit" not in pp_mapping(mapping)


def test_a_pick_before_a_sequence_is_parenthesized():
    program = Seq(Pick((d,), PrimAction("kick", (d,))), PrimAction("kick", (door1,)))
    assert pp_program(program) == "(pi d. kick(d)) ; kick(door1)"


def test_a_pick_that_ends_the_left_side_of_a_choice_or_sequence_is_parenthesized():
    # Printed without parentheses, the pick would swallow the right side.
    kick = PrimAction("kick", (d,))
    pick = Pick((d,), kick)
    choice = Choice(pick, PrimAction("kick", (door1,)))
    assert pp_program(choice) == "((pi d. kick(d)) | kick(door1))"
    nested = Seq(Seq(PrimAction("kick", (door1,)), pick), PrimAction("kick", (door1,)))
    assert pp_program(nested) == "(kick(door1) ; pi d. kick(d)) ; kick(door1)"
    assert pp_program(Choice(Seq(PrimAction("kick", (door1,)), pick), kick)) \
        == "((kick(door1) ; pi d. kick(d)) | kick(d))"


# -- mapping application -------------------------------------------------------

def test_agent_and_system_images():
    mapping, _, _ = jam_mapping()
    agent = mapping.map_agent_action(ActionConst("open", (door1,)))
    assert agent.first == PrimAction("push", (door1,))
    system = mapping.map_system_action(ActionConst("open", (door1,)))
    assert isinstance(system, Pick) and system.body.first == PrimAction("push", (door1, system.vars[0]))
    assert mapping.map_system_action(ActionConst("try", (door1, jam))) == PrimAction("push", (door1, jam))


def test_a_reaction_variable_gives_a_choice_over_the_reactions():
    mapping, _, _ = jam_mapping()
    e = Var("e", REACTION)
    program = mapping.map_system_action(ActionConst("try", (door1, e)))
    assert program == Choice(
        Seq(TestFormula(Eq(e, ok)), PrimAction("push", (door1, ok))),
        Seq(TestFormula(Eq(e, jam)), PrimAction("push", (door1, jam))),
    )


def test_mapping_is_simultaneous_with_shared_names():
    """HL Open is mapped to a formula over LL Open: the image is not mapped again."""
    m = RefinementMapping()
    m.map_fluent_to("Open", (d,), And((SuppressedPredicateFluent("Open", (d,)),
                                       Not(SuppressedPredicateFluent("Jammed", (d,))))))
    image = m.map_formula(Not(SuppressedPredicateFluent("Open", (door1,))))
    assert image == Not(And((SuppressedPredicateFluent("Open", (door1,)),
                             Not(SuppressedPredicateFluent("Jammed", (door1,))))))


def test_compose_refuses_agent_and_system_images():
    mapping, _, _ = jam_mapping()
    with pytest.raises(ValueError, match="agent_actions or system_actions"):
        compose(mapping, RefinementMapping())


# -- errors with their position ----------------------------------------------

def position(text: str, marker: str, nth: int = 1):
    """1-based line and column of the nth occurrence of ``marker`` in ``text``."""
    index = -1
    for _ in range(nth):
        index = text.index(marker, index + 1)
    line = text.count("\n", 0, index) + 1
    return line, index - (text.rfind("\n", 0, index) + 1) + 1


def edited(name: str, old: str, new: str) -> str:
    text = (YAML_DIR / name).read_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


THEORY_ERRORS = [
    # (old, new, marker, nth, message)
    ("initial:", "colour: red\ninitial:", "colour", 1, "unknown key 'colour'"),
    ("{ name: kick, params: [d] }", "{ name: push, params: [d] }", "push, params: [d] }", 1, "already registered"),
    ("[d, e:Reaction]", "[d:Dor, e:Reaction]", "d:Dor", 1, "Unknown sort 'Dor'"),
    ("params: [d, e:Reaction], reactions", "params: [d], reactions", "[d], reactions", 1,
     "needs a last parameter of sort Reaction"),
    ("{ name: kick, params: [d] }", "{ name: kick, params: [d, e:Reaction] }", "e:Reaction", 3,
     "only an action with reactions"),
    ("reactions: [ok, jam]", "reactions: []", "[]", 1, "non-empty list of reactions"),
    ("reactions: [ok, jam]", "reactions: [ok, ok]", "ok]", 1, "listed twice"),
    ("{ name: door1, sort: Door }", "{ name: ok, sort: Door }", "ok, sort", 1, "name of a reaction"),
    ("sorts: [Door]", "sorts: [Door, Reaction]", "Reaction]", 1, "reserved"),
    ("agent_preconditions:\n  push: ~Open(d) & ~Jammed(d)\n", "", "{ name: push", 1,
     "has reactions but no agent precondition"),
    ("agent_preconditions:\n  push:", "agent_preconditions:\n  kick: Jammed(d)\n  push:",
     "kick: Jammed(d)", 2, "has no reactions"),
    ("  push: ~Open(d) & ~Jammed(d)\n\neffects", "  push: ~Open(d) & e = ok\n\neffects",
     "~Open(d) & e = ok", 1, "cannot mention the reaction 'e'"),
    ("push: ~Open(d) & ~Jammed(d)\n  kick", "push: (e = ok | e = jam) & ~Open(d)\n  kick",
     "(e = ok", 1, "do not write it"),
    ("  - ~Open(door1)", "  - ~Open(x)", "x)", 1, "Unknown symbol 'x'"),
    ("push: ~Open(d) & ~Jammed(d)\n  kick", "push: ~Open(d) & & ~Jammed(d)\n  kick",
     "& ~Jammed(d)\n  kick", 1, "Unexpected token"),
    ("initial:", "theory: again\ninitial:", "theory: again", 1, "duplicate key 'theory'"),
    ("fluent: Open(d),   condition", "fluent: Shut(d),   condition", "Shut(d)", 1,
     "unknown fluent 'Shut'"),
]


@pytest.mark.parametrize("old, new, marker, nth, message", THEORY_ERRORS)
def test_theory_errors_have_a_position(old, new, marker, nth, message, tmp_path):
    text = edited("jam_ll.yaml", old, new)
    path = tmp_path / "theory.yaml"
    path.write_text(text)
    with pytest.raises(LoadError, match=message) as info:
        load_theory(path, strict=True)
    err = info.value
    assert err.file == str(path)
    assert (err.line, err.column) == position(text, marker, nth)
    assert str(err).startswith(f"{path}:{err.line}:{err.column}: ")


MAPPING_ERRORS = [
    ("  try(d): push(d)\nsystem", "  tri(d): push(d)\nsystem", "tri(d)", 1, "not an HL action"),
    ("  try(d): push(d)\nsystem", "  try(d, e): push(d)\nsystem", "try(d, e)", 1,
     "takes 1 parameters, got 2"),
    ("agent_actions:", "actions:\n  try(d): push(d, ok)\nagent_actions:", "try(d)", 1,
     "has reactions: map it with agent_actions"),
    ("agent_actions:", "actions:\n  open(d): pi e:Reaction. push(d, e)\nagent_actions:",
     "pi e:Reaction. push(d, e)\n", 1, "uses 'push', which has reactions"),
    ("    jam: push(d, jam)", "    stuck: push(d, jam)", "ok: push(d, ok)", 1, "reactions of 'try' are ok, jam"),
    ("  try(d): push(d)\nsystem", "  try(d): push(d, d)\nsystem", "push(d, d)", 1,
     "agent action 'push' takes 1 arguments, got 2"),
    ("    ok: push(d, ok)", "    ok: push(d)", "push(d)\n    jam", 1, "system action 'push' takes 2 arguments"),
    ("  try(d): push(d)\nsystem", "  try(d): push(d); while\nsystem", "while", 1, "iteration"),
    ("  try(d): push(d)\nsystem", "  try(d): push(x)\nsystem", "x)", 1, "Unknown symbol 'x'"),
    ("  try(d):\n    ok: push(d, ok)\n    jam: push(d, jam)\n", "", "try(d): push(d)", 1,
     "in agent_actions but not in system_actions"),
    ("agent_actions:", "colour: red\nagent_actions:", "colour", 1, "unknown key"),
]


@pytest.mark.parametrize("old, new, marker, nth, message", MAPPING_ERRORS)
def test_mapping_errors_have_a_position(old, new, marker, nth, message, tmp_path):
    low, high = jam_theories()
    text = edited("jam_mapping.yaml", old, new)
    path = tmp_path / "mapping.yaml"
    path.write_text(text)
    with pytest.raises(LoadError, match=message) as info:
        load_mapping(path, low, high=high, strict=True)
    assert (info.value.line, info.value.column) == position(text, marker, nth)


def test_a_missing_entry_is_an_error_when_strict():
    low, high = jam_theories()
    block = {"agent_actions": {"open(d)": "push(d)"},
             "system_actions": {"open(d)": "pi e:Reaction. push(d, e)"}}
    load_mapping(block, low, high=high)
    with pytest.raises(LoadError, match="no entry for HL action 'try'"):
        load_mapping(block, low, high=high, strict=True)


SHOP_LL = {
    "theory": "shop_ll", "sorts": ["Board", "Memory"], "default_sort": "Board",
    "predicates": [{"name": "Compat", "params": ["b", "n:Memory"]}],
    "actions": [{"name": "chooseBoard", "params": ["b"]},
                {"name": "chooseMem", "params": ["n:Memory", "b"]}],
    "fluents": [{"name": "AvailB", "params": ["b"]}, {"name": "AvailM", "params": ["n:Memory"]},
                {"name": "ChosenB", "params": ["b"]}],
    "preconditions": {"chooseBoard": "AvailB(b) & ~ChosenB(b)",
                      "chooseMem": "AvailM(n) & ChosenB(b) & Compat(b, n)"},
    "effects": [{"action": "chooseBoard", "fluent": "ChosenB(b)"},
                {"action": "chooseBoard", "fluent": "AvailB(b)", "sign": "-"},
                {"action": "chooseMem", "fluent": "AvailM(n)", "sign": "-"}],
}
SHOP_HL = {
    "theory": "shop_hl", "sorts": ["Board", "Memory"], "default_sort": "Board",
    "actions": [{"name": "chooseParts", "params": ["b", "n:Memory"]}],
    "fluents": [{"name": "AvailPair", "params": ["b", "n:Memory"]}],
    "preconditions": {"chooseParts": "AvailPair(b, n)"},
    "effects": [{"action": "chooseParts", "fluent": "AvailPair(b, n)", "sign": "-"}],
}


def test_heads_take_their_sorts_from_the_hl_theory():
    low, high = load_theory(SHOP_LL), load_theory(SHOP_HL)
    block = {"fluents": {"AvailPair(b, n)": "AvailB(b) & AvailM(n) & Compat(b, n)"},
             "actions": {"chooseParts(b, n)": "chooseBoard(b); chooseMem(n, b)"}}
    mapping = load_mapping(block, low, high=high, strict=True)
    assert mapping.actions["chooseParts"].params == (Var("b", Sort("Board")), Var("n", Sort("Memory")))
    assert "Compat" in pp_mapping(mapping)


@pytest.mark.parametrize("block, message", [
    ({"actions": {"chooseParts(b, n)": "chooseBoard(b); chooseMem(b, n)"}},
     "argument 1 of 'chooseMem' has sort Board, expected Memory"),
    ({"fluents": {"AvailPair(b, n)": "AvailB(n)"}},
     "argument 1 of 'AvailB' has sort Memory, expected Board"),
    ({"fluents": {"AvailPair(b, n)": "Compat(n, b)"}}, "argument 1 of 'Compat'"),
    ({"actions": {"chooseParts(b, n:Board)": "chooseBoard(b)"}}, "has sort Memory, not Board"),
])
def test_sort_errors_in_mappings(block, message):
    low, high = load_theory(SHOP_LL), load_theory(SHOP_HL)
    with pytest.raises(LoadError, match=message):
        load_mapping(block, low, high=high)


# -- positions inside YAML values ----------------------------------------------

def test_position_inside_a_folded_block(tmp_path):
    path = tmp_path / "f.yaml"
    path.write_text("key: >-\n  first line\n  second Q here\n")
    loc = read_yaml(path)
    text = loc.data["key"]
    assert loc.where(("key",), text.index("Q")) == position(path.read_text(), "Q")
    assert loc.where(("key",), 0) == position(path.read_text(), "first")
