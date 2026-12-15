from sitkit.sitcalc.terms import Sort, Var, Const, SituationVar, ActionVar, ActionConst, DoTerm, S0
from sitkit.sitcalc.formulas import PredicateFluent, SuppressedPredicateFluent, Poss, Eq
from sitkit.sitcalc.situation_ops import (
    is_uniform_in,
    is_situation_suppressed,
    suppress_situation,
    restore_situation,
)

OBJ = Sort("Object")
x = Var("x", OBJ)
d1 = Const("door1", OBJ)
s = SituationVar("s")
a = ActionVar("a")


def test_poss_is_neither_uniform_nor_suppressed():
    p = Poss(ActionConst("unlock", (d1,)), s)
    assert not is_uniform_in(p, s)
    assert not is_situation_suppressed(p)


def test_fluent_uniform_only_at_its_situation():
    assert is_uniform_in(PredicateFluent("F", (d1,), s), s)
    assert not is_uniform_in(PredicateFluent("F", (d1,), DoTerm(a, s)), s)


def test_suppressed_vs_explicit_fluent():
    assert is_situation_suppressed(SuppressedPredicateFluent("F", (d1,)))
    assert not is_situation_suppressed(PredicateFluent("F", (d1,), s))
    # A suppressed fluent carries no situation, so it is not uniform in any s.
    assert not is_uniform_in(SuppressedPredicateFluent("F", (d1,)), s)


def test_suppress_restore_roundtrip():
    s2 = SituationVar("s2")
    f = PredicateFluent("F", (x,), s)
    assert restore_situation(suppress_situation(f), s2) == PredicateFluent("F", (x,), s2)


def test_action_equality_is_suppressed_and_uniform():
    eq = Eq(a, ActionConst("unlock", (d1,)))
    assert is_situation_suppressed(eq)
    assert is_uniform_in(eq, s)
