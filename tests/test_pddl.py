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
