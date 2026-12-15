"""Regression of functional fluents (Reiter lifting) through actions
and programs."""

from sitkit.sitcalc.terms import (
    Sort, Var, NUMBER, IntLiteral, Plus, FunctionalFluentTerm,
    SuppressedFunctionalFluent, SituationVar, DoTerm, ActionConst,
)
from sitkit.sitcalc.formulas import (
    PredicateFluent, SuppressedPredicateFluent, Comparison, Eq, And, Not, Top, Exists,
)
from sitkit.sitcalc.axioms import (
    ActionPattern, ActionPreconditionAxiom, FunctionalFluentPattern, FunctionalEffectAxiom,
)
from sitkit.sitcalc.symbols import ActionSymbol, FunctionalFluentSymbol, PredicateFluentSymbol
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.ssa import from_functional_effect_to_ssa
from sitkit.sitcalc.regression import regress, regress_through_program
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.golog.programs import PrimAction, Seq, if_then
from sitkit.smt.verifier import Verifier

OBJ = Sort("Object")
s = SituationVar("s")
c, r, h = Var("c", OBJ), Var("r", OBJ), Var("h", OBJ)
p, y = Var("p", NUMBER), Var("y", NUMBER)


def apply_reward_theory():
    th = BasicActionTheory("t")
    th.register_action(ActionSymbol("applyHotelReward", (OBJ, OBJ, OBJ)))
    th.register_functional_fluent(FunctionalFluentSymbol("rb", (OBJ, OBJ), NUMBER))
    th.register_fluent(PredicateFluentSymbol("HasRewardPlan", (OBJ, OBJ)))
    th.add_precondition_axiom(
        ActionPreconditionAxiom(ActionPattern("applyHotelReward", (c, r, h)), s, Top())
    )
    patt = FunctionalFluentPattern("rb", (c, h), y, NUMBER)
    cond = Eq(FunctionalFluentTerm("rb", (c, h), s, NUMBER), p)
    eff = FunctionalEffectAxiom(
        ActionPattern("applyHotelReward", (c, r, h)), patt, s, cond, Plus(p, IntLiteral(100))
    )
    th.add_functional_successor_state_axiom(from_functional_effect_to_ssa((eff,))[0])
    return th


def test_regress_functional_eq_removes_do_fluent():
    th = apply_reward_theory()
    do = DoTerm(ActionConst("applyHotelReward", (c, r, h)), s)
    out = regress(Eq(FunctionalFluentTerm("rb", (c, h), do, NUMBER), y), th)
    # the do-situation functional fluent is gone (regressed via the functional SSA),
    # leaving only the value at the predecessor situation s
    assert _no_functional_at_do(out)
    assert out != Eq(FunctionalFluentTerm("rb", (c, h), do, NUMBER), y)


def test_regress_through_action_equiv_to_clean_increase():
    th = apply_reward_theory()
    goal = Eq(SuppressedFunctionalFluent("rb", (c, h), NUMBER), y)
    res = regress_through_program(goal, PrimAction("applyHotelReward", (c, r, h)), s, th)
    current = Eq(FunctionalFluentTerm("rb", (c, h), s, NUMBER), y)
    changed = simplify(And((Not(current), res)))
    clean = Eq(y, Plus(SuppressedFunctionalFluent("rb", (c, h), NUMBER), IntLiteral(100)))
    assert Verifier(th).equivalent(suppress_situation(changed), clean)


def test_regress_comparison_through_action():
    """R[rb >= 100, applyHotelReward]  ==  rb + 100 >= 100  (i.e. rb >= 0)."""
    th = apply_reward_theory()
    goal = Comparison(">=", SuppressedFunctionalFluent("rb", (c, h), NUMBER), IntLiteral(100))
    res = regress_through_program(goal, PrimAction("applyHotelReward", (c, r, h)), s, th)
    expected = Comparison(">=", SuppressedFunctionalFluent("rb", (c, h), NUMBER), IntLiteral(0))
    assert Verifier(th).equivalent(suppress_situation(simplify(res)), expected)


def test_regress_conditional_program_increase():
    """Through `if HasRewardPlan then applyHotelReward`: the value rises by 100
    when the plan holds, and is unchanged otherwise."""
    th = apply_reward_theory()
    prog = if_then(SuppressedPredicateFluent("HasRewardPlan", (c, h)),
                   PrimAction("applyHotelReward", (c, r, h)))
    goal = Eq(SuppressedFunctionalFluent("rb", (c, h), NUMBER), y)
    res = regress_through_program(goal, prog, s, th)
    rb = SuppressedFunctionalFluent("rb", (c, h), NUMBER)
    hrp = SuppressedPredicateFluent("HasRewardPlan", (c, h))
    expected = Or_((
        And((hrp, Eq(y, Plus(rb, IntLiteral(100))))),
        And((Not(hrp), Eq(y, rb))),
    ))
    assert Verifier(th).equivalent(suppress_situation(simplify(res)), expected)


def Or_(parts):
    from sitkit.sitcalc.formulas import Or
    return Or(parts)


def _no_functional_at_do(formula):
    from sitkit.sitcalc.regression import _find_ff_at_do
    from sitkit.sitcalc.traversal import immediate_subformulas
    if isinstance(formula, (Eq, Comparison, PredicateFluent)):
        return _find_ff_at_do(formula) is None
    return all(_no_functional_at_do(sub) for sub in immediate_subformulas(formula))
