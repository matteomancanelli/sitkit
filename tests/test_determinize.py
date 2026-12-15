"""Determinize: pick -> y_i, choice -> if z_i = 0."""

import pytest

from sitkit.sitcalc.terms import Sort, Var, IntLiteral, NUMBER
from sitkit.sitcalc.formulas import SuppressedPredicateFluent, Eq
from sitkit.golog.programs import (
    PrimAction, TestFormula, Seq, Choice, Pick, Star, Nil, IfThenElse, if_then_else,
)
from sitkit.golog.determinize import determinize, DeterminizeResult

OBJ = Sort("Object")
c, r, ac = Var("c", OBJ), Var("r", OBJ), Var("ac", OBJ)
y1, y2 = Var("y1", OBJ), Var("y2", OBJ)
z1 = Var("z1", NUMBER)


def supp(name, *args):
    return SuppressedPredicateFluent(name, tuple(args))


def _delta_BA():
    """A nondeterministic bookAccommodation program:

        Hotel(ac)?; pi r.bookHotelRoom(c,r,ac)  |  AirBnb(ac)?; pi r.bookAirBnbRoom(c,r,ac)
    """
    return Choice(
        Seq(TestFormula(supp("Hotel", ac)), Pick((r,), PrimAction("bookHotelRoom", (c, r, ac)))),
        Seq(TestFormula(supp("AirBnb", ac)), Pick((r,), PrimAction("bookAirBnbRoom", (c, r, ac)))),
    )


def test_determinize_book_accommodation():
    result = determinize(_delta_BA())
    assert result == DeterminizeResult(
        program=IfThenElse(
            Eq(z1, IntLiteral(0)),
            Seq(TestFormula(supp("Hotel", ac)), PrimAction("bookHotelRoom", (c, y1, ac))),
            Seq(TestFormula(supp("AirBnb", ac)), PrimAction("bookAirBnbRoom", (c, y2, ac))),
        ),
        pick_params=(y1, y2),
        branch_params=(z1,),
    )


def test_branch_param_is_number_sorted():
    result = determinize(_delta_BA())
    (z,) = result.branch_params
    assert z.sort == NUMBER
    # Pick params inherit the original pick variable's sort.
    assert all(y.sort == OBJ for y in result.pick_params)


def test_primitive_and_test_unchanged():
    prog = Seq(TestFormula(supp("P", c)), PrimAction("act", (c,)))
    result = determinize(prog)
    assert result.program == prog
    assert result.pick_params == ()
    assert result.branch_params == ()


def test_if_then_else_is_not_a_choice():
    # A deterministic conditional must be left alone: no resolution parameter.
    prog = if_then_else(supp("P", c), PrimAction("a", (c,)), PrimAction("b", (c,)))
    result = determinize(prog)
    assert result.program == prog
    assert result.branch_params == ()
    assert result.pick_params == ()


def test_nested_choices_number_in_preorder():
    # (a | b) | c  ->  z1 outermost, z2 for the inner left choice.
    prog = Choice(
        Choice(PrimAction("a", ()), PrimAction("b", ())),
        PrimAction("c", ()),
    )
    result = determinize(prog)
    z1n, z2n = Var("z1", NUMBER), Var("z2", NUMBER)
    assert result.branch_params == (z1n, z2n)
    assert result.program == IfThenElse(
        Eq(z1n, IntLiteral(0)),
        IfThenElse(Eq(z2n, IntLiteral(0)), PrimAction("a", ()), PrimAction("b", ())),
        PrimAction("c", ()),
    )


def test_multiple_pick_vars_each_get_a_param():
    prog = Pick((Var("u", OBJ), Var("v", OBJ)), PrimAction("act", (Var("u", OBJ), Var("v", OBJ))))
    result = determinize(prog)
    assert result.pick_params == (y1, y2)
    assert result.program == PrimAction("act", (y1, y2))


def test_pick_var_renamed_apart_from_program_parameter():
    # y1 is already a free (program) parameter: the pick variable must not be
    # renamed onto it -- the fresh name skips to y2.
    prog = Pick((r,), PrimAction("act", (r, y1)))
    result = determinize(prog)
    assert result.pick_params == (y2,)
    assert result.program == PrimAction("act", (y2, y1))


def test_avoid_names_are_respected():
    prog = Pick((r,), PrimAction("act", (r,)))
    result = determinize(prog, avoid={"y1"})
    assert result.pick_params == (y2,)
    assert result.program == PrimAction("act", (y2,))


def test_star_rejected():
    with pytest.raises(NotImplementedError):
        determinize(Star(PrimAction("a", ())))
    with pytest.raises(NotImplementedError):
        determinize(Seq(PrimAction("a", ()), Star(PrimAction("b", ()))))


def test_star_is_rejected_explicitly_by_printing_and_regression(door_theory):
    from sitkit.io.printing import pp_program
    from sitkit.sitcalc.formulas import Top
    from sitkit.sitcalc.regression import regress_through_program
    from sitkit.sitcalc.terms import SituationVar
    with pytest.raises(NotImplementedError):
        pp_program(Star(PrimAction("a", ())))
    with pytest.raises(NotImplementedError):
        regress_through_program(Top(), Star(PrimAction("unlock", ())), SituationVar("s"),
                                door_theory)
