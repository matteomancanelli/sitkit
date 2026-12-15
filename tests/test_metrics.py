"""Size metrics: node counts of terms, formulas, programs and BATs (hand-counted)."""

import copy

from sitkit.sitcalc.terms import (
    Sort, Var, Const, IntLiteral, Plus, SituationVar, ActionConst, DoTerm, S0,
    FunctionalFluentTerm, NUMBER,
)
from sitkit.sitcalc.formulas import (
    Top, Predicate, PredicateFluent, Not, And, Exists, Eq, Comparison,
)
from sitkit.sitcalc.axioms import (
    ActionPattern, PredicateFluentPattern, FunctionalFluentPattern, EffectAxiom,
    FunctionalEffectAxiom,
)
from sitkit.golog.programs import Nil, PrimAction, TestFormula, Seq, Pick, IfThenElse
from sitkit.sitcalc.metrics import (
    term_size, formula_size, bat_size, bat_size_breakdown,
    effect_axiom_formula, functional_effect_axiom_formula,
)
from sitkit.golog.metrics import program_size

OBJ = Sort("Object")
x, y, p = Var("x", OBJ), Var("y", OBJ), Var("p", NUMBER)
c = Const("c", OBJ)
s = SituationVar("s")


def test_term_size_counts_every_node():
    assert term_size(x) == 1
    assert term_size(S0()) == 1
    assert term_size(ActionConst("unlock", (x,))) == 2
    assert term_size(DoTerm(ActionConst("unlock", (x,)), s)) == 4
    assert term_size(Plus(IntLiteral(1), p)) == 3
    # f(x, s): node, argument, situation
    assert term_size(FunctionalFluentTerm("f", (x,), s, NUMBER)) == 3


def test_formula_size_counts_connectives_atoms_and_bound_variables():
    assert formula_size(Top()) == 1
    assert formula_size(Predicate("P", (x, c))) == 3
    assert formula_size(PredicateFluent("F", (x,), s)) == 3
    # And(P(x), Not(Q(x, c))): And + P(x) [2] + Not + Q(x, c) [3]
    assert formula_size(And((Predicate("P", (x,)), Not(Predicate("Q", (x, c)))))) == 7
    # n-ary And is a single node
    assert formula_size(And((Top(), Top(), Top()))) == 4
    # Exists x, y. P(x, y): quantifier + 2 bound variables + P(x, y) [3]
    assert formula_size(Exists((x, y), Predicate("P", (x, y)))) == 6
    assert formula_size(Eq(x, c)) == 3
    assert formula_size(Comparison(">=", p, IntLiteral(100))) == 3


def test_program_size():
    assert program_size(Nil()) == 1
    # unlock(x); P(x)?
    assert program_size(Seq(PrimAction("unlock", (x,)), TestFormula(Predicate("P", (x,))))) == 6
    # pi x. push(x)
    assert program_size(Pick((x,), PrimAction("push", (x,)))) == 4
    # if P(x) then nil else nil endif
    assert program_size(IfThenElse(Predicate("P", (x,)), Nil(), Nil())) == 5


def test_effect_axioms_are_counted_with_their_head():
    # HasKey(x, s) -> ~Open(x, do(push(x), s)):
    # Implies + HasKey(x, s) [3] + Not + Open(x, do(push(x), s)) [6]
    eff = EffectAxiom(False, ActionPattern("push", (x,)), PredicateFluentPattern("Open", (x,)),
                      s, PredicateFluent("HasKey", (x,), s))
    assert formula_size(effect_axiom_formula(eff)) == 11

    # Top -> f(x, do(push(x), s)) = p + 1:
    # Implies + Top + Eq + f(x, do(push(x), s)) [6] + (p + 1) [3]
    feff = FunctionalEffectAxiom(
        ActionPattern("push", (x,)),
        FunctionalFluentPattern("f", (x,), Var("v", NUMBER), NUMBER),
        s, Top(), Plus(p, IntLiteral(1)))
    assert formula_size(functional_effect_axiom_formula(feff)) == 12


def test_bat_size_of_the_door_theory(door_theory):
    breakdown = bat_size_breakdown(door_theory)
    assert breakdown == {
        # HasKey(door1, S0)
        "initial": 3,
        "state_constraints": 0,
        # Poss(unlock(x), s) <-> HasKey(x, s): Iff + Poss(unlock(x), s) [4] + 3
        "preconditions": 8 + 8,
        "effects": 0,
        # Unlocked(x, do(a, s)) <-> a = unlock(x) | Unlocked(x, s): 1 + 5 + 8;
        # the same for Open; HasKey(x, do(a, s)) <-> HasKey(x, s): 1 + 5 + 3
        "ssas": 14 + 14 + 9,
        "total": 56,
    }
    assert bat_size(door_theory) == 56


def test_effect_axioms_are_reported_but_not_in_the_total(door_theory):
    theory = copy.deepcopy(door_theory)
    theory.add_effect_axiom(EffectAxiom(
        False, ActionPattern("push", (x,)), PredicateFluentPattern("Open", (x,)),
        s, PredicateFluent("HasKey", (x,), s)))
    breakdown = bat_size_breakdown(theory)
    assert breakdown["effects"] == 11
    assert breakdown["total"] == 56
    assert bat_size(theory) == 56
