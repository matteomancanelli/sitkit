from sitkit.sitcalc.terms import Sort, Var, Const, ActionConst, SituationVar
from sitkit.sitcalc.formulas import (
    Eq, Top, Bottom, And, Or, Not, SuppressedPredicateFluent, PredicateFluent,
)
from sitkit.sitcalc.simplification import simplify

OBJ = Sort("Object")
x = Var("x", OBJ)
y = Var("y", OBJ)
d1 = Const("door1", OBJ)
d2 = Const("door2", OBJ)
s = SituationVar("s")


def P(name, *args):
    return PredicateFluent(name, tuple(args), s)


def test_action_una_reduces_to_argument_equality():
    assert simplify(Eq(ActionConst("unlock", (x,)), ActionConst("unlock", (y,)))) == Eq(x, y)


def test_action_una_distinct_functors_is_false():
    assert simplify(Eq(ActionConst("unlock", (x,)), ActionConst("push", (x,)))) == Bottom()


def test_action_una_distinct_constants_is_false():
    assert simplify(Eq(ActionConst("unlock", (d1,)), ActionConst("unlock", (d2,)))) == Bottom()


def test_object_constant_una():
    assert simplify(Eq(d1, d2)) == Bottom()
    assert simplify(Eq(d1, d1)) == Top()


def test_and_dedup():
    assert simplify(And((P("F", x), P("F", x)))) == P("F", x)


def test_or_dedup():
    assert simplify(Or((P("F", x), P("F", x)))) == P("F", x)


def test_complementary_literals_in_and_is_false():
    assert simplify(And((P("F", x), Not(P("F", x))))) == Bottom()


def test_complementary_literals_in_or_is_true():
    assert simplify(Or((P("F", x), Not(P("F", x))))) == Top()


def test_unit_propagation_collapses_nested_disjunction():
    # ~F & (F | G) -> ~F & G ;  here ~F & (F | F) collapses to False.
    F, G = P("F", x), P("G", x)
    assert simplify(And((Not(F), Or((And((F, G)), F))))) == Bottom()


def test_unit_propagation_simplifies_but_keeps_residual():
    # ~F & (F | G)  ->  ~F & G
    F, G = P("F", x), P("G", x)
    assert simplify(And((Not(F), Or((F, G))))) == And((Not(F), G))


def test_no_spurious_collapse_across_disjunction():
    # F | G must not be touched by complementary/unit rules.
    F, G = P("F", x), P("G", y)
    assert simplify(Or((F, G))) == Or((F, G))
