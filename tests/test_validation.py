"""Validation is opt-in: add_* methods do not validate; theory.validate() does."""

from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)
from sitkit.sitcalc.terms import (
    Sort, Var, SituationVar, NUMBER, IntLiteral, Plus, SuppressedFunctionalFluent,
)
from sitkit.sitcalc.formulas import PredicateFluent, Eq, Top
from sitkit.sitcalc.axioms import (
    ActionPattern, ActionPreconditionAxiom, PredicateFluentPattern, EffectAxiom,
    FunctionalFluentPattern, FunctionalEffectAxiom,
)
from sitkit.sitcalc.theory import BasicActionTheory

OBJ = Sort("Object")


def test_valid_theory_passes(door_theory):
    assert door_theory.validate() == []


def test_add_does_not_validate_but_validate_catches_it():
    th = BasicActionTheory("bad")
    th.register_action(ActionSymbol("act", (OBJ,)))
    th.register_fluent(PredicateFluentSymbol("F", (OBJ,)))
    x, y, s = Var("x", OBJ), Var("y", OBJ), SituationVar("s")

    # Wrong arity precondition (2 params for a 1-ary action): accepted silently...
    th.add_precondition_axiom(
        ActionPreconditionAxiom(ActionPattern("act", (x, y)), s, PredicateFluent("F", (x,), s))
    )
    # ...but reported by an explicit validate().
    errors = th.validate()
    assert any(e.kind == "arity" for e in errors)


def test_validate_bat_checks_effect_axioms(door_theory):
    """Effect axioms are the abstraction operations' intermediate representation,
    so validate_bat validates them too (not only the derived SSAs)."""
    x, s = Var("x", OBJ), SituationVar("s")

    door_theory.add_effect_axiom(
        EffectAxiom(
            positive=True,
            action=ActionPattern("push", (x,)),
            fluent=PredicateFluentPattern("NoSuchFluent", (x,)),
            situation=s,
            condition=PredicateFluent("Unlocked", (x,), s),
        )
    )

    errors = door_theory.validate()
    assert any(
        e.kind == "unknown-fluent" and e.location.startswith("effect_axioms[")
        for e in errors
    )


def test_effect_condition_may_carry_extra_free_variables(door_theory):
    """An effect condition may mention object variables outside the action and
    fluent parameters -- from_effect_to_ssa existentially closes exactly those."""
    x, y, s = Var("x", OBJ), Var("y", OBJ), SituationVar("s")

    door_theory.add_effect_axiom(
        EffectAxiom(
            positive=True,
            action=ActionPattern("push", (x,)),
            fluent=PredicateFluentPattern("Open", (x,)),
            situation=s,
            condition=PredicateFluent("HasKey", (y,), s),  # y is neither an x nor a param
        )
    )

    assert door_theory.validate() == []


def _reward_theory():
    """Minimal functional-fluent theory: applyReward(c) sets rb(c) to rb(c) + 100."""
    from sitkit.sitcalc.terms import FunctionalFluentTerm

    c, s = Var("c", OBJ), SituationVar("s")
    p = Var("p", NUMBER)
    y = Var("y", NUMBER)

    th = BasicActionTheory("reward")
    th.register_action(ActionSymbol("applyReward", (OBJ,)))
    th.register_functional_fluent(FunctionalFluentSymbol("rb", (OBJ,), NUMBER))
    th.add_precondition_axiom(
        ActionPreconditionAxiom(ActionPattern("applyReward", (c,)), s, Top())
    )
    rb_at_s = FunctionalFluentTerm("rb", (c,), s, NUMBER)
    th.add_functional_effect_axiom(
        FunctionalEffectAxiom(
            action=ActionPattern("applyReward", (c,)),
            fluent=FunctionalFluentPattern("rb", (c,), y, NUMBER),
            situation=s,
            condition=Eq(rb_at_s, p),          # binds the old value p ...
            value=Plus(p, IntLiteral(100, NUMBER), NUMBER),  # ... reused in the value
        )
    )
    return th


def test_functional_effect_axiom_validated_and_old_value_allowed():
    th = _reward_theory()
    # `p` is free in both the condition and the value; the derivation closes it.
    errors = [
        e for e in th.validate() if e.location.startswith("functional_effect_axioms[")
    ]
    assert errors == []


def test_functional_effect_axiom_arity_is_checked():
    th = _reward_theory()
    bad = th.functional_effect_axioms[0]
    th.functional_effect_axioms[0] = FunctionalEffectAxiom(
        action=bad.action,
        fluent=FunctionalFluentPattern("rb", (), bad.fluent.result_var, NUMBER),
        situation=bad.situation,
        condition=bad.condition,
        value=bad.value,
    )
    errors = th.validate()
    assert any(
        e.kind == "arity" and e.location.startswith("functional_effect_axioms[")
        for e in errors
    )
