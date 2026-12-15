from sitkit.sitcalc.terms import Sort, Var, Const
from sitkit.sitcalc.formulas import Predicate, Forall
from sitkit.sitcalc.substitution import subst_term, subst_formula, free_object_vars

OBJ = Sort("Object")
x = Var("x", OBJ)
y = Var("y", OBJ)
d1 = Const("door1", OBJ)


def test_subst_term_basic():
    assert subst_term(x, {x: d1}) == d1
    assert subst_term(y, {x: d1}) == y


def test_subst_avoids_capture():
    # (forall y. P(x))[x := y] must rename the bound y so that the substituted
    # y stays free rather than being captured.
    f = Forall((y,), Predicate("P", (x,)))
    result = subst_formula(f, {x: y})
    assert isinstance(result, Forall)
    assert result.vars != (y,), "bound variable should have been renamed"
    assert y in free_object_vars(result), "substituted y must remain free"


def test_subst_without_capture_keeps_bound_var():
    f = Forall((y,), Predicate("P", (x,)))
    result = subst_formula(f, {x: d1})
    assert result == Forall((y,), Predicate("P", (d1,)))
