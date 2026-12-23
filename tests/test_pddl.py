"""Reading typed STRIPS PDDL and grounding it into a propositional BAT."""
from itertools import product

import pytest

from sitkit.pddl.grounding import ground
from sitkit.pddl.reader import PDDLError, parse_domain, parse_problem
from sitkit.pddl.grounding import apply
from sitkit.pddl.reader import tokenize
from sitkit.sitcalc.formulas import PredicateFluent
from sitkit.sitcalc.regression import regress
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.sitcalc.terms import ActionConst, DoTerm, SituationVar

DOMAIN = """(define (domain move)
 (:requirements :strips :typing)
 (:types place)
 (:predicates (at ?p - place) (visited ?p - place))
 (:action go :parameters (?from - place ?to - place)
  :precondition (at ?from)
  :effect (and (not (at ?from)) (at ?to) (visited ?to))))"""
PROBLEM = """(define (problem move-p) (:domain move)
 (:objects a b - place)
 (:init (at a)) (:goal (visited b)))"""


def test_tokenizer_separates_variables_and_type_hyphens():
    assert tokenize("(p?x ?y)") == ["(", "p", "?x", "?y", ")"]
    assert tokenize("?r -room ?s - seat") == ["?r", "-", "room", "?s", "-", "seat"]
    assert tokenize("(pick-up ?x) ; comment") == ["(", "pick-up", "?x", ")"]


def test_attached_variable_and_type_hyphen_are_read():
    d = parse_domain("""(define (domain t) (:requirements :strips :typing)
     (:types room seat)
     (:predicates (free?r -room) (taken ?s -seat))
     (:action sit :parameters (?r -room ?s - seat)
      :precondition (free?r) :effect (taken ?s)))""")
    assert d.predicates["free"] == (("?r", "room"),)
    assert d.actions["sit"].parameters == (("?r", "room"), ("?s", "seat"))


def test_add_and_delete_of_the_same_atom_add_wins():
    d = parse_domain(DOMAIN)
    g = ground(d, parse_problem(PROBLEM, d))
    stay = g.actions["go", "a", "a"]
    assert g.add_delete_overlaps == {("go", "a", "a"): frozenset({("at", "a")}),
                                     ("go", "b", "b"): frozenset({("at", "b")})}
    assert ("at", "a") in stay.add and ("at", "a") not in stay.delete
    assert apply(stay, frozenset({("at", "a")})) == frozenset({("at", "a"), ("visited", "a")})


def test_grounded_bat_agrees_with_the_strips_interpreter_in_every_state():
    d = parse_domain(DOMAIN)
    g = ground(d, parse_problem(PROBLEM, d))
    s = SituationVar("s")
    atoms = list(g.atoms)
    for mask in product([False, True], repeat=len(atoms)):
        state = frozenset(a for a, bit in zip(atoms, mask) if bit)
        facts = {name: key in state for key, name in g.atoms.items()}
        for key, action in g.actions.items():
            after = apply(action, state)
            pre = suppress_situation(g.theory.precondition_axioms[action.name].rhs)
            assert _value(simplify(pre), facts) == (after is not None), key
            if after is None:
                continue
            for atom, name in g.atoms.items():
                post = simplify(suppress_situation(regress(
                    PredicateFluent(name, (), DoTerm(ActionConst(action.name, ()), s)), g.theory)))
                assert _value(post, facts) == (atom in after), (key, atom)


def _value(formula, facts):
    from sitkit.sitcalc.formulas import And, Bottom, Not, Or, SuppressedPredicateFluent, Top
    if isinstance(formula, Top):
        return True
    if isinstance(formula, Bottom):
        return False
    if isinstance(formula, SuppressedPredicateFluent):
        return facts[formula.name]
    if isinstance(formula, Not):
        return not _value(formula.body, facts)
    if isinstance(formula, And):
        return all(_value(x, facts) for x in formula.parts)
    if isinstance(formula, Or):
        return any(_value(x, facts) for x in formula.parts)
    raise AssertionError(formula)


@pytest.mark.parametrize("change", [
    lambda d: d.replace(":typing)", ":typing :adl)"),
    lambda d: d.replace("(at ?from)\n", "(at ?from ?to)\n"),
    lambda d: d.replace("(at ?from)\n", "(at ?nowhere)\n"),
    lambda d: d.replace("(at ?from)\n", "(near ?from)\n"),
    lambda d: d + ")",
])
def test_unsupported_or_malformed_domains_are_rejected(change):
    with pytest.raises(PDDLError):
        parse_domain(change(DOMAIN))


def test_bundled_example_loads_and_grounds():
    from pathlib import Path
    from sitkit.pddl.grounding import load
    examples = Path(__file__).resolve().parent.parent / "examples" / "pddl"
    task = load(examples / "move_domain.pddl", examples / "move_problem.pddl")
    assert task.theory.validate() == []
    assert set(task.atoms) == {("at", "a"), ("at", "b"), ("visited", "a"), ("visited", "b")}
    assert apply(task.actions["go", "a", "b"], task.initial) == \
        frozenset({("at", "b"), ("visited", "b")})


# A domain with a subtype, to check that objects of a subtype are grounded too.
TINY_DOMAIN = """(define (domain tiny)
 (:requirements :strips :typing)
 (:types item - object special - item)
 (:predicates (available ?x - item) (done ?x - item))
 (:action use :parameters (?x - item)
  :precondition (available ?x)
  :effect (and (done ?x) (not (available ?x)))))"""
TINY_PROBLEM = """(define (problem tiny-p) (:domain tiny)
 (:objects a b - item c - special)
 (:init (available a)) (:goal (done a)))"""


def _tiny(tmp_path, domain=TINY_DOMAIN, problem=TINY_PROBLEM, **options):
    from sitkit.pddl.grounding import load
    dp, pp = tmp_path / "domain.pddl", tmp_path / "problem.pddl"
    dp.write_text(domain)
    pp.write_text(problem)
    return load(dp, pp, **options)


def _agrees_with_interpreter(g, states):
    s = SituationVar("s")
    for state in states:
        facts = {name: key in state for key, name in g.atoms.items()}
        for key, action in g.actions.items():
            after = apply(action, state)
            pre = suppress_situation(g.theory.precondition_axioms[action.name].rhs)
            assert _value(simplify(pre), facts) == (after is not None), key
            if after is None:
                continue
            for atom, name in g.atoms.items():
                post = simplify(suppress_situation(regress(
                    PredicateFluent(name, (), DoTerm(ActionConst(action.name, ()), s)), g.theory)))
                assert _value(post, facts) == (atom in after), (key, atom)


def test_objects_of_a_subtype_are_grounded(tmp_path):
    g = _tiny(tmp_path)
    assert len(g.atoms) == 6
    assert len(g.actions) == 3
    atoms = list(g.atoms)
    _agrees_with_interpreter(g, [frozenset(a for a, bit in zip(atoms, mask) if bit)
                                 for mask in product([False, True], repeat=len(atoms))])


def test_initial_database_is_closed_world_and_case_insensitive(tmp_path):
    from sitkit.sitcalc.formulas import Not, SuppressedPredicateFluent
    from sitkit.smt.verifier import Verifier
    g = _tiny(tmp_path, TINY_DOMAIN.upper(), TINY_PROBLEM.upper())
    premises = [suppress_situation(x) for x in g.theory.initial_axioms]
    assert len(premises) == len(g.atoms)
    missing = SuppressedPredicateFluent(g.atoms[("available", "b")], ())
    assert Verifier(g.theory).entails(premises, Not(missing))


def test_ground_names_are_readable_and_can_have_a_prefix(tmp_path):
    from sitkit.pddl.grounding import load
    g = _tiny(tmp_path)
    assert g.atoms[("available", "a")] == "available_a"
    assert g.actions[("use", "a")].name == "use_a"
    assert g.data["preconditions"]["use_a"] == "available_a()"
    assert g.labels()["goal_formula"] == "done_a()"
    prefixed = load(tmp_path / "domain.pddl", tmp_path / "problem.pddl", prefix="hl")
    assert prefixed.atoms[("available", "a")] == "hl__available_a"
    assert prefixed.actions[("use", "a")].name == "hl__use_a"


def test_flattened_names_keep_distinct_tuples_and_roles_apart():
    from sitkit.pddl.grounding import ground_names
    entries = [
        ("fluent", ("p_a", "b")), ("fluent", ("p", "a_b")),
        ("fluent", ("p-a", "b")), ("action", ("p_a", "b")),
        ("fluent", ("true",)), ("fluent", ("availablememory", "mem1")),
    ]
    names = ground_names(entries)
    assert len(set(names.values())) == len(entries)
    assert names == ground_names(reversed(entries))
    assert names["fluent", ("availablememory", "mem1")] == "availablememory_mem1"
    assert names["fluent", ("true",)] == "symbol__true"
    assert all(n.startswith("p_a_b__") for key, n in names.items() if key[1][0] in {"p", "p_a", "p-a"})


def test_colliding_names_and_keywords_give_a_valid_theory(tmp_path):
    domain = """(define (domain names) (:requirements :strips :typing)
    (:types item) (:predicates (mark-item ?x - item) (mark_item ?x - item) (true))
    (:action mark-item :parameters (?x - item) :precondition (true)
      :effect (and (mark-item ?x) (mark_item ?x))))"""
    problem = """(define (problem names-p) (:domain names) (:objects a - item)
    (:init (true)) (:goal (mark_item a)))"""
    g = _tiny(tmp_path, domain, problem)
    g.theory.assert_valid()
    names = list(g.atoms.values()) + [a.name for a in g.actions.values()]
    assert len(names) == len(set(names))
    _agrees_with_interpreter(g, [g.initial])


@pytest.mark.parametrize("change", [
    lambda d: d.replace(":typing)", ":typing :hierarchy)"),
    lambda d: d.replace(":effect", ":unexpected () :effect"),
])
def test_unknown_requirements_and_fields_are_rejected(change):
    with pytest.raises(PDDLError):
        parse_domain(change(DOMAIN))


def test_contradictory_initial_state_and_unknown_types_are_rejected(tmp_path):
    with pytest.raises(PDDLError):
        _tiny(tmp_path, problem=TINY_PROBLEM.replace("(available a)", "(available a) (not (available a))"))
    with pytest.raises(PDDLError):
        _tiny(tmp_path, problem=TINY_PROBLEM.replace("c - special", "c - missingtype"))


def test_grounding_limit_is_enforced(tmp_path):
    _tiny(tmp_path)
    with pytest.raises(PDDLError, match="limit"):
        _tiny(tmp_path, limit=2)
