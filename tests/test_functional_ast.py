"""Functional fluents + arithmetic in the AST / core traversals."""

from sitkit.sitcalc.terms import (
    Sort, Var, NUMBER, IntLiteral, Plus, Minus,
    FunctionalFluentTerm, SuppressedFunctionalFluent, SituationVar, S0,
)
from sitkit.sitcalc.formulas import (
    Comparison, Eq, Predicate, And, Not, Top, Bottom,
)
from sitkit.sitcalc.situation_ops import (
    suppress_situation, restore_situation, suppress_situation_term,
    is_situation_suppressed, is_uniform_in,
)
from sitkit.sitcalc.substitution import subst_formula, subst_term, free_object_vars
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.validation.common import ValidationContext
from sitkit.sitcalc.validation.expressions import validate_formula

OBJ = Sort("Object")
s = SituationVar("s")
c, h, p = Var("c", OBJ), Var("h", OBJ), Var("p", NUMBER)


def rb(situation):
    return FunctionalFluentTerm("rb", (c, h), situation, NUMBER)


def test_suppress_restore_functional_fluent():
    f = Comparison(">=", rb(s), IntLiteral(100))
    sup = suppress_situation(f)
    assert sup == Comparison(">=", SuppressedFunctionalFluent("rb", (c, h), NUMBER), IntLiteral(100))
    assert is_situation_suppressed(sup)
    assert not is_situation_suppressed(f)
    res = restore_situation(sup, S0())
    assert res == Comparison(">=", rb(S0()), IntLiteral(100))
    assert is_uniform_in(res, S0())
    assert not is_uniform_in(sup, S0())


def test_suppress_restore_roundtrip():
    f = And((Predicate("HasRewardPlan", (c, h)), Comparison(">=", rb(s), IntLiteral(100))))
    assert restore_situation(suppress_situation(f), s) == f


def test_arithmetic_constant_folding():
    assert simplify(Eq(Plus(IntLiteral(20), IntLiteral(30)), IntLiteral(50))) == Top()
    assert simplify(Eq(IntLiteral(20), IntLiteral(30))) == Bottom()
    # nested fold inside a kept comparison
    folded = simplify(Comparison(">=", rb(s), Plus(IntLiteral(99), IntLiteral(1))))
    assert folded == Comparison(">=", rb(s), IntLiteral(100))


def test_comparison_literal_folding():
    assert simplify(Comparison(">=", IntLiteral(100), IntLiteral(100))) == Top()
    assert simplify(Comparison(">", IntLiteral(100), IntLiteral(100))) == Bottom()
    assert simplify(Comparison("<", IntLiteral(50), IntLiteral(100))) == Top()


def test_complementary_comparison_literals():
    atom = Comparison(">=", rb(s), IntLiteral(100))
    assert simplify(And((atom, Not(atom)))) == Bottom()


def test_substitution_into_functional_fluent():
    f = Comparison(">=", rb(s), p)
    out = subst_formula(f, {c: Var("c2", OBJ), p: IntLiteral(0)})
    assert out == Comparison(">=", FunctionalFluentTerm("rb", (Var("c2", OBJ), h), s, NUMBER), IntLiteral(0))


def test_free_vars_through_functional_fluent():
    f = Comparison(">=", rb(s), p)
    assert free_object_vars(f) == {c, h, p}


def test_minus_fold_and_term_subst():
    t = Minus(p, IntLiteral(100))
    assert subst_term(t, {p: IntLiteral(150)}) == Minus(IntLiteral(150), IntLiteral(100))
    assert simplify(Eq(Minus(IntLiteral(150), IntLiteral(100)), IntLiteral(50))) == Top()


def test_validate_comparison_sort():
    # rb is Number-sorted, 100 is Number-sorted: ok.
    ctx = ValidationContext(object_vars={c: OBJ, h: OBJ}, situation_vars={s})
    assert validate_formula(Comparison(">=", rb(s), IntLiteral(100)), None, ctx) == []
    # comparing an Object var against a number: sort error.
    bad = Comparison(">=", Var("x", OBJ), IntLiteral(100))
    errs = validate_formula(bad, None, ValidationContext(object_vars={Var("x", OBJ): OBJ}))
    assert any(e.kind == "sort" for e in errs)
