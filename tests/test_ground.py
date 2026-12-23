"""Theories and programs over the objects of one instance (sitkit.ground)."""
import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from sitkit.abstraction.warnings import mapping_warnings
from sitkit.golog.programs import PrimAction, Star
from sitkit.ground import (
    GroundingError, Instance, dump_instance, execute, expand_bindings, expand_program, ground_theory,
    instance_to_dict, load_instance, violated_axioms,
)
from sitkit.ground.props import atom, atoms_of, conj, disj, evaluate, neg, substitute
from sitkit.io.loader import LoadError, load_mapping, load_theory
from sitkit.io.parsing.formula_parser import parse_formula
from sitkit.io.parsing.signature import Signature
from sitkit.pddl.lifted import read_domain, read_problem
from sitkit.pddl.theory import domain_to_theory, problem_to_instance_data

YAML_DIR = Path(__file__).resolve().parent.parent / "examples" / "yaml"

SHOP_LL = """
theory: shop_ll
sorts: [Board, Memory]
default_sort: Board
predicates:
  - { name: Compat, params: [b, n:Memory] }
actions:
  - { name: chooseBoard, params: [b] }
  - { name: chooseMem,   params: [n:Memory, b] }
fluents:
  - { name: AvailB,  params: [b] }
  - { name: AvailM,  params: [n:Memory] }
  - { name: ChosenB, params: [b] }
preconditions:
  chooseBoard: AvailB(b) & ~ChosenB(b)
  chooseMem:   AvailM(n) & ChosenB(b) & Compat(b, n)
effects:
  - { action: chooseBoard, fluent: "ChosenB(b)" }
  - { action: chooseBoard, fluent: "AvailB(b)", sign: "-" }
  - { action: chooseMem, fluent: "AvailM(n)", sign: "-" }
initial:
  - forall b. ~ChosenB(b)
"""

SHOP_HL = """
theory: shop_hl
sorts: [Board, Memory]
default_sort: Board
actions:
  - { name: chooseParts, params: [b, n:Memory] }
fluents:
  - { name: AvailPair, params: [b, n:Memory] }
preconditions:
  chooseParts: AvailPair(b, n)
effects:
  - { action: chooseParts, fluent: "AvailPair(b2, n2)", sign: "-", condition: "b2 = b | n2 = n" }
"""

SHOP_INSTANCE = """
objects: {Board: [b1], Memory: [n1, n2]}
init:
  - AvailB(b1)
  - AvailM(n1)
  - AvailM(n2)
  - Compat(b1, n1)
  - Compat(b1, n2)
goal: ~AvailM(n1)
"""


def theory(text, tmp_path, name="t.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return load_theory(path, strict=True)


def instance(text, th, tmp_path, high=None, name="i.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return load_instance(path, th, high=high)


@pytest.fixture
def shop(tmp_path):
    low = theory(SHOP_LL, tmp_path, "ll.yaml")
    high = theory(SHOP_HL, tmp_path, "hl.yaml")
    return low, high, instance(SHOP_INSTANCE, low, tmp_path)


# --- propositional formulas -------------------------------------------------

def test_the_constructors_simplify():
    p, q = atom(("p",)), atom(("q",))
    assert conj([True, p, p, True]) == p
    assert conj([p, False]) is False and disj([p, True]) is True
    assert conj([]) is True and disj([]) is False
    assert conj([conj([p, q]), p]) == ("and", (p, q))
    assert neg(neg(p)) == p and neg(True) is False


def test_substitution_replaces_atoms_by_formulas():
    p, q, r = atom(("p",)), atom(("q",)), atom(("r",))
    f = conj([p, neg(q)])
    g = substitute(f, {("p",): disj([q, r]), ("q",): False})
    assert g == disj([q, r])
    assert atoms_of(g) == {("q",), ("r",)}
    assert evaluate(g, {("r",)}) and not evaluate(g, set())


def test_rigids_and_equality_are_decided_by_the_instance(shop):
    low, _, inst = shop
    ground = ground_theory(low, inst)
    from sitkit.ground.instance import _signature, instance_objects
    sig = _signature(low, instance_objects(low, inst))
    f = parse_formula("forall n:Memory. (Compat(b1, n) & ~(n = n2)) -> AvailM(n)", sig, {})
    assert ground.formula(f) == atom(("AvailM", "n1"))


# --- instances ----------------------------------------------------------------

def test_an_instance_is_read_and_written_back(shop, tmp_path):
    low, high, inst = shop
    assert inst.objects == {"Board": ("b1",), "Memory": ("n1", "n2")}
    assert ("Compat", "b1", "n1") in inst.atoms and ("AvailB", "b1") in inst.atoms
    path = tmp_path / "again.yaml"
    dump_instance(inst, path)
    again = load_instance(path, low)
    assert again == inst and instance_to_dict(again)["goal"] == "~AvailM(n1)"


@pytest.mark.parametrize("text, message, line", [
    ("objects: {Bord: [b1]}\n", "unknown sort 'Bord'", 1),
    ("objects: {Board: [b1]}\ninit:\n  - AvailB(b2)\n", "unknown object 'b2'", 3),
    ("objects: {Board: [b1], Memory: [n1]}\ninit:\n  - AvailM(b1)\n", "b1 is a Board, AvailM expects a Memory", 3),
    ("objects: {Board: [b1]}\ninit:\n  - AvailB(b1, b1)\n", "AvailB takes 1 arguments, got 2", 3),
    ("objects: {Board: [b1]}\ninit:\n  - Avail(b1)\n", "unknown fluent or predicate 'Avail'", 3),
    ("objects: {Board: [b1, b1]}\n", "declared twice", 1),
    ("objects: {Board: [b1]}\ngoal: AvailB(b1) &\n", "end of input", 2),
    ("objects: {Board: [b1]}\ntrue: [AvailB(b1)]\n", "YAML reads this key as a boolean", 2),
    ("objects: {Board: [b1]}\nhl_goal: AvailB(b1)\n", "needs the high-level theory", 2),
])
def test_instance_errors_have_their_position(shop, tmp_path, text, message, line):
    low = shop[0]
    with pytest.raises(LoadError, match=message) as info:
        instance(text, low, tmp_path, name="bad.yaml")
    assert info.value.file == str(tmp_path / "bad.yaml") and info.value.line == line


def test_violated_initial_axioms_are_named(shop, tmp_path):
    low = shop[0]
    inst = instance("objects: {Board: [b1]}\ninit:\n  - ChosenB(b1)\n", low, tmp_path)
    assert [kind for kind, _ in violated_axioms(low, inst)] == ["initial"]
    assert violated_axioms(low, shop[2]) == []


# --- ground theories -----------------------------------------------------------

def test_quantified_conditional_effects(shop, tmp_path):
    low, high, inst = shop
    hl_inst = Instance({"Board": ("b1", "b2"), "Memory": ("n1", "n2")}, frozenset())
    ground = ground_theory(high, hl_inst)
    state = frozenset(("AvailPair", b, n) for b in ("b1", "b2") for n in ("n1", "n2"))
    after = ground.successor(("chooseParts", "b1", "n1"), state)
    assert after == {("AvailPair", "b2", "n2")}


def test_an_atom_added_and_deleted_is_added(tmp_path):
    th = theory("""
theory: t
sorts: [Thing]
actions:
  - { name: flip, params: [x] }
fluents:
  - { name: Lit, params: [x] }
preconditions:
  flip: "true"
effects:
  - { action: flip, fluent: Lit(x) }
  - { action: flip, fluent: Lit(x), sign: "-" }
""", tmp_path)
    ground = ground_theory(th, Instance({"Thing": ("a",)}, frozenset()))
    assert ground.successor(("flip", "a"), frozenset({("Lit", "a")})) == {("Lit", "a")}
    assert ground.successor(("flip", "a"), frozenset()) == {("Lit", "a")}


def test_an_ndbat_has_one_system_action_per_reaction():
    low = load_theory(YAML_DIR / "jam_ll.yaml", strict=True)
    ground = ground_theory(low, Instance({"Door": ()}, frozenset()))
    assert sorted(k for k in ground.actions if k[0] == "push") == [("push", "door1", "jam"), ("push", "door1", "ok")]
    assert set(ground.agent) == {("push", "door1")}
    assert ground.successor(("push", "door1", "jam"), frozenset()) == {("Jammed", "door1")}
    assert ground.reactions("push") == ("ok", "jam")


def test_pruning_keeps_the_actions_whose_rigid_conjuncts_hold(shop, typed_domain):
    low, _, inst = shop
    full = ground_theory(low, inst)
    pruned = ground_theory(low, inst, prune=True)
    # chooseMem(n, b) needs Compat(b, n): not a unary conjunct, nothing is pruned here
    assert set(pruned.actions) == set(full.actions)
    th = domain_to_theory(read_domain(typed_domain))
    objects = {"Object": ("a", "b", "c")}
    rigid = frozenset({("small", "a")})
    pruned = ground_theory(th, Instance(objects, rigid), prune=True)
    assert sorted(pruned.actions) == [("lift", "a")]
    assert pruned.add_action(("lift", "b")).precondition is False
    assert ("lift", "b") in pruned.actions


@pytest.fixture
def typed_domain(tmp_path):
    path = tmp_path / "typed.pddl"
    path.write_text("""(define (domain typed) (:requirements :typing)
  (:types small big - object)
  (:predicates (up ?x - object))
  (:action lift :parameters (?x - small) :precondition (and) :effect (up ?x)))""")
    return path


def test_the_limit_is_an_error(shop):
    low, _, inst = shop
    with pytest.raises(GroundingError, match="more than 3"):
        ground_theory(low, inst, limit=3)


# --- programs ------------------------------------------------------------------

def _shop_mapping(tmp_path, low, high):
    path = tmp_path / "m.yaml"
    path.write_text("fluents:\n  AvailPair(b, n): AvailB(b) & AvailM(n) & Compat(b, n)\n"
                    "actions:\n  chooseParts(b, n): chooseBoard(b); chooseMem(n, b)\n")
    return load_mapping(path, low, high=high, strict=True)


def test_steps_with_a_rigidly_false_precondition_cut_the_branch(shop, tmp_path):
    low, high, inst = shop
    inst2 = Instance(inst.objects, inst.atoms - {("Compat", "b1", "n2")})
    ground = ground_theory(low, inst2)
    entry = _shop_mapping(tmp_path, low, high).actions["chooseParts"]
    b, n = entry.params
    assert len(expand_program(entry.program, ground, {b: "b1", n: "n1"})) == 1
    assert expand_program(entry.program, ground, {b: "b1", n: "n2"}) == []
    found = expand_bindings(entry.params, entry.program, ground)
    assert set(found) == {("b1", "n1")}


def test_bindings_agree_with_one_expansion_per_value(shop, tmp_path):
    low, high, inst = shop
    ground = ground_theory(low, inst)
    entry = _shop_mapping(tmp_path, low, high).actions["chooseParts"]
    found = expand_bindings(entry.params, entry.program, ground)
    for args in [("b1", "n1"), ("b1", "n2")]:
        assert found[args] == expand_program(entry.program, ground, dict(zip(entry.params, args)))


def test_an_agent_action_is_the_choice_of_its_reactions():
    low = load_theory(YAML_DIR / "jam_ll.yaml", strict=True)
    high = load_theory(YAML_DIR / "jam_hl.yaml", strict=True)
    mapping = load_mapping(YAML_DIR / "jam_mapping.yaml", low, high=high, strict=True)
    ground = ground_theory(low, Instance({"Door": ()}, frozenset()))
    entry = mapping.agent_actions["try"]
    branches = expand_program(entry.program, ground, {entry.params[0]: "door1"})
    assert sorted(b.actions() for b in branches) == [[("push", "door1", "jam")], [("push", "door1", "ok")]]
    system = mapping.system_actions["open"]
    branches = expand_program(system.program, ground, {system.params[0]: "door1"})
    assert sorted(b.actions() for b in branches) == [[("push", "door1", "jam"), ("kick", "door1")],
                                                    [("push", "door1", "ok")]]
    assert execute(branches[0], ground, frozenset()) in ({("Open", "door1")},)


def test_iteration_is_not_supported(shop):
    low, _, inst = shop
    ground = ground_theory(low, inst)
    with pytest.raises(GroundingError, match="iteration"):
        expand_program(Star(PrimAction("chooseBoard", ())), ground)


def test_random_executions_follow_the_successor_state_axioms(shop):
    low, _, inst = shop
    ground = ground_theory(low, inst)
    rnd = random.Random(0)
    for _ in range(50):
        state = frozenset(a for a in ground.atoms if rnd.random() < 0.5)
        key = rnd.choice(list(ground.actions))
        after = ground.effects(key, state)
        name, args = key[0], key[1:]
        if name == "chooseBoard":
            assert after == (state - {("AvailB", *args)}) | {("ChosenB", *args)}
        else:
            assert after == state - {("AvailM", args[0])}


# --- PDDL problems as instances --------------------------------------------------

def test_a_pddl_problem_becomes_an_instance(tmp_path):
    domain = tmp_path / "d.pddl"
    domain.write_text("""(define (domain move) (:requirements :typing)
  (:types room ball - object)
  (:predicates (at ?b - ball ?r - room))
  (:action move :parameters (?b - ball ?from ?to - room)
    :precondition (at ?b ?from) :effect (and (at ?b ?to) (not (at ?b ?from)))))""")
    problem = tmp_path / "p.pddl"
    problem.write_text("""(define (problem p) (:domain move)
  (:objects room-a room-b - room b1 - ball) (:init (at b1 room-a)) (:goal (at b1 room-b)))""")
    d = read_domain(domain)
    th = domain_to_theory(d)
    data, names = problem_to_instance_data(d, read_problem(problem, d))
    assert names == {"room-a": "room_a", "room-b": "room_b", "b1": "b1"}
    inst = load_instance(data, th)
    assert ("at", "b1", "room_a") in inst.atoms
    assert inst.objects == {"Room": ("room_a", "room_b"), "Ball": ("b1",)}
    assert data["goal"] == "at(b1, room_b)"
    fixed, _ = problem_to_instance_data(d, read_problem(problem, d), object_names={"b1": "ball1"})
    assert "at(ball1, room_a)" in fixed["init"]


# --- warnings ----------------------------------------------------------------------

LOGISTICS_LL = """
theory: ll
sorts: [Physobj, Location]
default_sort: Physobj
predicates:
  - { name: package, params: [p] }
  - { name: truck, params: [p] }
actions:
  - { name: drive, params: [t, from:Location, to:Location] }
fluents:
  - { name: at, params: [p, l:Location] }
typing:
  - "forall p, l:Location. at(p, l) -> package(p) | truck(p)"
preconditions:
  drive: truck(t) & at(t, from)
effects:
  - { action: drive, fluent: "at(t, to)" }
  - { action: drive, fluent: "at(t, from)", sign: "-" }
"""

LOGISTICS_HL = """
theory: hl
sorts: [Physobj, Location]
default_sort: Physobj
predicates:
  - { name: package, params: [p] }
actions:
  - { name: wait, params: [] }
fluents:
  - { name: at, params: [p, l:Location] }
typing:
  - "forall p, l:Location. at(p, l) -> package(p)"
preconditions:
  wait: "true"
"""


@pytest.mark.parametrize("image, warned", [
    ("at(p, l): package(p) & at(p, l)\n", False),
    ("at(p, l): at(p, l)\n", True),
    (None, True),                      # the implicit identity
])
def test_an_image_outside_the_hl_type_is_warned(tmp_path, image, warned):
    low = theory(LOGISTICS_LL, tmp_path, "ll.yaml")
    high = theory(LOGISTICS_HL, tmp_path, "hl.yaml")
    path = tmp_path / "m.yaml"
    path.write_text(("fluents:\n  " + image if image else "")
                    + "actions:\n  wait: pi t, l:Location. drive(t, l, l)\n")
    mapping = load_mapping(path, low, high=high, strict=True)
    found = mapping_warnings(mapping, low, high)
    if warned:
        assert len(found) == 1 and "write at(p, l): package(p) & at(p, l)" in found[0]
    else:
        assert found == []


def test_the_ground_package_uses_no_solver():
    code = ("import sys; import sitkit.ground; "
            "print([m for m in sys.modules if m == 'z3' or m.startswith(('z3.', 'sitkit.smt'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
