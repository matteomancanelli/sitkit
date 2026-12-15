"""Regression tests for SSA synthesis, in particular the existential-capture bug:
the variables shared between the affected fluent and the effect's action must stay
universally quantified (free) on the SSA, not be captured by the existential."""

from sitkit.sitcalc.terms import Sort, Var
from sitkit.sitcalc.formulas import Top
from sitkit.sitcalc.axioms import EffectAxiom, ActionPattern, PredicateFluentPattern
from sitkit.sitcalc.substitution import free_object_vars
from sitkit.sitcalc.ssa import from_effect_to_ssa

OBJ = Sort("Object")
S = Var  # alias for brevity


def _ssa_for(effects, name):
    ssas = { s.fluent.name: s for s in from_effect_to_ssa(effects)}
    return ssas[name]


def test_shared_param_is_not_existentially_captured():
    x = Var("x", OBJ)
    from sitkit.sitcalc.terms import SituationVar
    s = SituationVar("s")
    # unlock(x) makes Unlocked(x) true -- x is shared, must remain free.
    eff = EffectAxiom(
        positive=True,
        action=ActionPattern("unlock", (x,)),
        fluent=PredicateFluentPattern("Unlocked", (x,)),
        situation=s,
        condition=Top(),
    )
    ssa = _ssa_for((eff,), "Unlocked")
    assert x in free_object_vars(ssa.rhs), \
        "fluent parameter x was wrongly captured by an existential"


def test_extra_action_var_is_existentially_quantified():
    x = Var("x", OBJ)
    y = Var("y", OBJ)
    from sitkit.sitcalc.terms import SituationVar
    s = SituationVar("s")
    # give(x, y) makes Has(y) true -- y is shared (free), x is extra (bound).
    eff = EffectAxiom(
        positive=True,
        action=ActionPattern("give", (x, y)),
        fluent=PredicateFluentPattern("Has", (y,)),
        situation=s,
        condition=Top(),
    )
    ssa = _ssa_for((eff,), "Has")
    free = free_object_vars(ssa.rhs)
    assert y in free, "fluent parameter y should remain free"
    assert x not in free, "extra action variable x should be existentially bound"
