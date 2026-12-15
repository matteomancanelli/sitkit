"""Reiter successor state axioms for functional fluents."""

from sitkit.sitcalc.terms import (
    Sort, Var, NUMBER, IntLiteral, Plus, FunctionalFluentTerm,
    SituationVar, ActionVar, ActionConst, DoTerm,
)
from sitkit.sitcalc.formulas import (
    PredicateFluent, And, Or, Not, Eq, Exists, Top,
)
from sitkit.sitcalc.axioms import (
    ActionPattern, FunctionalFluentPattern, FunctionalEffectAxiom,
    FunctionalSuccessorStateAxiom,
)
from sitkit.sitcalc.ssa import (
    from_functional_effect_to_ssa, gen_functional_reiter_ssas, inertial_functional_ssa,
)
from sitkit.sitcalc.instantiate import instantiate_functional_ssa
from sitkit.smt.verifier import Verifier
from sitkit.sitcalc.theory import BasicActionTheory

OBJ = Sort("Object")
s = SituationVar("s")
a = ActionVar("a")
c, r, h = Var("c", OBJ), Var("r", OBJ), Var("h", OBJ)
p, y = Var("p", NUMBER), Var("y", NUMBER)


def rb_effect():
    patt = FunctionalFluentPattern("rb", (c, h), y, NUMBER)
    cond = And((
        PredicateFluent("HasRewardPlan", (c, h), s),
        Eq(FunctionalFluentTerm("rb", (c, h), s, NUMBER), p),
    ))
    return FunctionalEffectAxiom(
        ActionPattern("bookHotelRoom", (c, r, h)), patt, s, cond, Plus(p, IntLiteral(100))
    )


def test_functional_ssa_structure():
    ssa = from_functional_effect_to_ssa((rb_effect(),))[0]
    assert isinstance(ssa, FunctionalSuccessorStateAxiom)
    # LHS is f(c,h,do(a,s)) = y
    assert ssa.lhs() == Eq(
        FunctionalFluentTerm("rb", (c, h), DoTerm(a, s), NUMBER), y
    )
    # RHS is gamma | inertia
    assert isinstance(ssa.rhs, Or)
    gamma, inertia = ssa.rhs.parts
    # gamma binds the old value p (and the action arg r), with y = p + 100
    assert isinstance(gamma, Exists)
    assert set(gamma.vars) == {p, r}
    # inertia is f(c,h,s)=y & ~exists y'. gamma
    assert isinstance(inertia, And)
    assert inertia.parts[0] == Eq(FunctionalFluentTerm("rb", (c, h), s, NUMBER), y)
    assert isinstance(inertia.parts[1], Not)


def test_inertial_functional_ssa():
    patt = FunctionalFluentPattern("balance", (c,), y, NUMBER)
    ssa = inertial_functional_ssa(patt, a, s)
    assert ssa.rhs == Eq(FunctionalFluentTerm("balance", (c,), s, NUMBER), y)


def test_gen_functional_reiter_ssas_mixes_affected_and_inertial():
    patt_rb = FunctionalFluentPattern("rb", (c, h), y, NUMBER)
    patt_other = FunctionalFluentPattern("other", (c,), y, NUMBER)
    ssas = gen_functional_reiter_ssas((patt_rb, patt_other), (rb_effect(),), a, s)
    by_name = {ax.fluent.name: ax for ax in ssas}
    assert isinstance(by_name["rb"].rhs, Or)          # affected
    assert isinstance(by_name["other"].rhs, Eq)       # inertial


def test_instantiate_functional_ssa_substitutes_value():
    ssa = from_functional_effect_to_ssa((rb_effect(),))[0]
    do = DoTerm(ActionConst("bookHotelRoom", (c, r, h)), s)
    ff = FunctionalFluentTerm("rb", (c, h), do, NUMBER)
    out = instantiate_functional_ssa(ssa, ff, IntLiteral(250))
    # the value variable y has been replaced by 250 everywhere it was free
    assert y not in _free_objs(out)


def test_functional_ssa_is_functional_under_monotone_increase():
    """The synthesized SSA defines a function: given old value and inputs, the
    successor value is unique (the abstraction's monotonicity assumption)."""
    ssa = from_functional_effect_to_ssa((rb_effect(),))[0]
    do = DoTerm(ActionConst("bookHotelRoom", (c, r, h)), s)
    ff = lambda val: instantiate_functional_ssa(
        ssa, FunctionalFluentTerm("rb", (c, h), do, NUMBER), val
    )
    y1, y2 = Var("y1", NUMBER), Var("y2", NUMBER)
    from sitkit.sitcalc.symbols import ActionSymbol
    from sitkit.sitcalc.situation_ops import suppress_situation
    th = BasicActionTheory("t")
    th.register_action(ActionSymbol("bookHotelRoom", (OBJ, OBJ, OBJ)))
    v = Verifier(th)
    # rb(do)=y1 & rb(do)=y2  =>  y1 = y2  (suppress the residual situation s)
    assert v.entails(
        [suppress_situation(ff(y1)), suppress_situation(ff(y2))], Eq(y1, y2)
    )


def _free_objs(formula):
    from sitkit.sitcalc.substitution import free_object_vars
    return free_object_vars(formula)
