"""The LHS situation of an SSA / effect axiom is derived, not stored."""

from sitkit.sitcalc.terms import Sort, Var, SituationVar, ActionVar, ActionConst, DoTerm
from sitkit.sitcalc.formulas import PredicateFluent, Top
from sitkit.sitcalc.axioms import (
    PredicateFluentPattern, SuccessorStateAxiom, EffectAxiom, ActionPattern,
)

OBJ = Sort("Object")
x = Var("x", OBJ)
s = SituationVar("s")
a = ActionVar("a")


def test_ssa_lhs_is_derived():
    ssa = SuccessorStateAxiom(PredicateFluentPattern("Open", (x,)), a, s, Top())
    assert ssa.lhs() == PredicateFluent("Open", (x,), DoTerm(a, s))


def test_effect_axiom_lhs_is_derived():
    eff = EffectAxiom(True, ActionPattern("push", (x,)), PredicateFluentPattern("Open", (x,)), s, Top())
    assert eff.lhs() == PredicateFluent("Open", (x,), DoTerm(ActionConst("push", (x,)), s))
