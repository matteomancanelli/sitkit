"""Tools for the decidable fragment and for turning countermodels into instances:
quantifier prefixes up to the one-point rule and the bound they give, the
sampling of initial states, the minimization of a structure, and the SMT-LIB of
a query, which must not depend on what Z3 built before."""

import random
import pytest

from sitkit.io.loader import load_theory
from sitkit.io.parsing.formula_parser import parse_formula
from sitkit.io.parsing.signature import Signature
from sitkit.ground.sample import atoms_over, initial_states
from sitkit.sitcalc.finite import holds
from sitkit.sitcalc.prefix import analyse, one_point
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.terms import Sort, Var
from sitkit.smt.session import Session, Structure, canonical_smtlib, minimize

SHOP = """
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
  - forall b. AvailB(b) -> exists n:Memory. Compat(b, n)
"""


@pytest.fixture
def shop(tmp_path):
    path = tmp_path / "ll.yaml"
    path.write_text(SHOP)
    return load_theory(path, strict=True)


FREE = {"b": Var("b", Sort("Board")), "b1": Var("b1", Sort("Board")), "n": Var("n", Sort("Memory"))}


def formula(text, theory):
    """``text`` with free variables b, b1 (boards) and n (a memory)."""
    return parse_formula(text, Signature.from_theory(theory, agent=True), dict(FREE))


# --- prefixes -----------------------------------------------------------------

@pytest.mark.parametrize("text, qf, existential, ef, fe, boolean", [
    ("AvailB(b1) & ~ChosenB(b1)",                         True,  True,  True,  True,  True),
    ("exists b. AvailB(b)",                               False, True,  True,  True,  True),
    ("~(forall b. AvailB(b))",                            False, True,  True,  True,  True),
    ("forall b. ~ChosenB(b)",                             False, False, True,  True,  True),
    ("(exists b. AvailB(b)) | (forall n:Memory. AvailM(n))", False, False, True, True, True),
    ("exists b. forall n:Memory. Compat(b, n)",           False, False, True,  False, False),
    ("forall b. exists n:Memory. Compat(b, n)",           False, False, False, True,  False),
    ("~(exists b. forall n:Memory. Compat(b, n))",        False, False, False, True,  False),
    ("(forall b. AvailB(b)) <-> ChosenB(b1)",             False, False, True,  True,  True),
])
def test_the_prefix_is_read_through_negations(shop, text, qf, existential, ef, fe, boolean):
    p = analyse([formula(text, shop)])
    assert (p.quantifier_free, p.is_existential, p.exists_forall, p.forall_exists,
            p.boolean_existential) == (qf, existential, ef, fe, boolean)


def test_an_equivalence_puts_its_quantifiers_under_both_signs(shop):
    p = analyse([formula("(exists n:Memory. AvailM(n)) <-> ChosenB(b)", shop)])
    assert not p.is_existential and not p.is_universal and p.boolean_existential


def test_alternations_between_sorts_and_their_cycles(shop):
    one_way = analyse([formula("forall b. exists n:Memory. Compat(b, n)", shop)])
    assert one_way.edges == {("Board", "Memory")} and one_way.acyclic
    both = analyse([formula("forall b. exists n:Memory. Compat(b, n)", shop),
                    formula("forall n:Memory. exists b. Compat(b, n)", shop)])
    assert both.edges == {("Board", "Memory"), ("Memory", "Board")}
    assert not both.acyclic and both.bound() is None
    same_sort = analyse([formula("forall b. exists b2. ~(b = b2)", shop)])
    assert not same_sort.acyclic


def test_the_bound_counts_constants_witnesses_and_skolem_terms(shop):
    epr = analyse([formula("exists b, b2. ~(b = b2) & (forall n:Memory. Compat(b, n))", shop)])
    assert epr.epr and epr.bound() == {"Board": 2, "Memory": 1}
    # a free variable counts as a constant; forall b. exists n gives one memory per board
    skolem = analyse([formula("AvailB(b) & ~ChosenB(b)", shop),
                      formula("exists b2. ~(b2 = b)", shop),
                      formula("forall b3. exists n:Memory. Compat(b3, n)", shop)])
    assert not skolem.epr and skolem.acyclic and skolem.bound() == {"Board": 2, "Memory": 2}


def test_the_one_point_rule_removes_fixed_variables(shop):
    f = formula("exists b2. b2 = b & AvailB(b2)", shop)
    assert simplify(one_point(f)) == formula("AvailB(b)", shop)
    g = formula("forall b2. ~(b2 = b) | ChosenB(b2)", shop)
    assert simplify(one_point(g)) == formula("ChosenB(b)", shop)
    # up to equivalence an instantiated successor state axiom is quantifier-free
    ssa = formula("ChosenB(b) | (exists b2. b2 = b & AvailB(b2) & ~ChosenB(b2))", shop)
    assert analyse([ssa]).quantifier_free


# --- sampling initial states --------------------------------------------------

def _holds_all(theory, objects, state):
    from sitkit.sitcalc.situation_ops import suppress_situation
    return all(holds(suppress_situation(a), objects, state) for a in (*theory.initial_axioms, *theory.typing_axioms))


def test_initial_states_satisfy_the_axioms_and_are_distinct(shop):
    objects = {"Board": ["b1", "b2"], "Memory": ["n1"]}
    states = list(initial_states(shop, objects, limit=50))
    assert len(states) == len(set(states)) > 1
    assert all(_holds_all(shop, objects, s) for s in states)
    assert all(a in atoms_over(shop, objects) for s in states for a in s)


def test_random_initial_states_go_on_until_the_limit(shop):
    # regression: the random choices were left on the solver, so the second
    # state could not be found
    objects = {"Board": ["b1", "b2"], "Memory": ["n1", "n2"]}
    states = list(initial_states(shop, objects, limit=10, rng=random.Random(0)))
    assert len(states) == len(set(states)) == 10
    assert all(_holds_all(shop, objects, s) for s in states)


def test_fixed_atoms_are_respected(shop):
    objects = {"Board": ["b1"], "Memory": ["n1", "n2"]}
    fixed = {("Compat", "b1", "n1"): True, ("Compat", "b1", "n2"): False, ("AvailB", "b1"): True}
    states = list(initial_states(shop, objects, fixed=fixed, limit=100))
    assert states and all(("Compat", "b1", "n1") in s and ("Compat", "b1", "n2") not in s
                          and ("AvailB", "b1") in s for s in states)
    # AvailB(b1) needs a compatible memory: with none, no state
    none = {("Compat", "b1", "n1"): False, ("Compat", "b1", "n2"): False, ("AvailB", "b1"): True}
    assert list(initial_states(shop, objects, fixed=none)) == []


# --- minimization -------------------------------------------------------------

def test_minimization_goes_on_until_no_object_can_be_removed(shop):
    # Boards come first, and each is needed by a memory: in one pass no board
    # goes; once a memory is gone, its board can go too.
    structure = Structure(
        {"Board": ("Board#0", "Board#1"), "Memory": ("Memory#0", "Memory#1")},
        frozenset({("Compat", "Board#0", "Memory#0"), ("Compat", "Board#1", "Memory#1")}), {})
    axiom = formula("forall n:Memory. exists b. Compat(b, n)", shop)
    small = minimize(structure, [axiom])
    assert {s: len(v) for s, v in small.objects.items()} == {"Board": 1, "Memory": 1}
    assert small.holds(axiom)


def test_minimization_keeps_the_values_of_free_variables(shop):
    b = formula("AvailB(b)", shop)
    structure = Structure({"Board": ("Board#0", "Board#1"), "Memory": ("Memory#0",)},
                          frozenset({("AvailB", "Board#1")}), {FREE["b"]: "Board#1"})
    assert minimize(structure, [b]).objects == {"Board": ("Board#1",), "Memory": ("Memory#0",)}


# --- SMT-LIB ------------------------------------------------------------------

def test_the_smtlib_of_a_query_does_not_depend_on_the_session_history(shop):
    query = [formula("exists b. AvailB(b) & ~ChosenB(b)", shop),
             formula("forall b. AvailB(b) -> exists n:Memory. Compat(b, n) & AvailM(n)", shop)]
    fresh = Session(shop).smtlib(*query)
    busy = Session(shop)
    for text in ("exists b, b2. Compat(b, n) & ~(b = b2)", "forall n:Memory. AvailM(n) | ChosenB(b)",
                 "exists n:Memory. ~AvailM(n) & ~(exists b. Compat(b, n) & AvailB(b))"):
        busy.check(formula(text, shop))
    assert busy.smtlib(*query) == fresh
    assert busy.smtlib(*query).startswith("(set-logic ALL)")


def test_canonical_names_are_renamed_in_order_and_one_to_one():
    text = "(let (($x41 (p a!7))) (and $x41 (q b_1!3) (r a!7) $x41))"
    assert canonical_smtlib(text) == "(let (($x0 (p a!1))) (and $x0 (q b_1!2) (r a!1) $x0))"
    assert canonical_smtlib(canonical_smtlib(text)) == canonical_smtlib(text)
