"""Refinement mapping: homomorphic application (m_f / m) and composition."""

from sitkit.sitcalc.terms import Sort, Var, Const, S0
from sitkit.sitcalc.formulas import (
    SuppressedPredicateFluent, PredicateFluent, And, Or, Not,
)
from sitkit.golog.programs import PrimAction, TestFormula, Seq, Choice, Star, if_then, IfThenElse
from sitkit.abstraction.mapping import RefinementMapping, compose

OBJ = Sort("Object")
c, r, h, x = Var("c", OBJ), Var("r", OBJ), Var("h", OBJ), Var("x", OBJ)
C, R, H = Const("C", OBJ), Const("R", OBJ), Const("H", OBJ)


def supp(name, *args):
    return SuppressedPredicateFluent(name, tuple(args))


def _booked_mapping():
    m = RefinementMapping()
    # m(BookedHotelRoom(c,r,h)) = SelectedHotelRoom(c,r,h) & PaidHotelRoom(c,r,h)
    m.map_fluent_to("BookedHotelRoom", (c, r, h),
                    And((supp("SelectedHotelRoom", c, r, h), supp("PaidHotelRoom", c, r, h))))
    return m


def test_map_suppressed_fluent_atom():
    m = _booked_mapping()
    result = m.map_formula(supp("BookedHotelRoom", C, R, H))
    assert result == And((supp("SelectedHotelRoom", C, R, H), supp("PaidHotelRoom", C, R, H)))


def test_map_formula_is_homomorphic_and_keeps_unmapped_fluents():
    m = _booked_mapping()
    # AirBnb is not in the mapping -> kept as-is.
    formula = And((supp("BookedHotelRoom", C, R, H), supp("AirBnb", R)))
    assert m.map_formula(formula) == And((
        And((supp("SelectedHotelRoom", C, R, H), supp("PaidHotelRoom", C, R, H))),
        supp("AirBnb", R),
    ))


def test_map_explicit_situation_fluent_restores_situation():
    m = _booked_mapping()
    atom = PredicateFluent("BookedHotelRoom", (C, R, H), S0())
    assert m.map_formula(atom) == And((
        PredicateFluent("SelectedHotelRoom", (C, R, H), S0()),
        PredicateFluent("PaidHotelRoom", (C, R, H), S0()),
    ))


def test_kept_fluent_is_identity():
    m = _booked_mapping()
    assert m.map_fluent(supp("AirBnb", R)) == supp("AirBnb", R)
    assert m.map_formula(supp("AirBnb", R)) == supp("AirBnb", R)
    atom = PredicateFluent("AirBnb", (R,), S0())
    assert m.map_formula(atom) == atom


def _book_program(cc, rr, hh):
    # selectHotelRoom; if HasRewardPlan then applyHotelReward endif; payHotelRoom
    return Seq(
        PrimAction("selectHotelRoom", (cc, rr, hh)),
        Seq(
            if_then(supp("HasRewardPlan", cc, hh), PrimAction("applyHotelReward", (cc, rr, hh))),
            PrimAction("payHotelRoom", (cc, rr, hh)),
        ),
    )


def _book_mapping():
    m = RefinementMapping()
    m.map_action_to("bookHotelRoom", (c, r, h), _book_program(c, r, h))
    return m


def test_map_action_substitutes_parameters():
    m = _book_mapping()
    result = m.map_action(PrimAction("bookHotelRoom", (C, R, H)))
    assert result == _book_program(C, R, H)


def test_map_program_expands_hl_action_and_keeps_others():
    m = _book_mapping()
    program = Seq(
        PrimAction("bookHotelRoom", (C, R, H)),
        PrimAction("bookAirBnbRoom", (C, R, H)),   # kept LL action
    )
    assert m.map_program(program) == Seq(
        _book_program(C, R, H),
        PrimAction("bookAirBnbRoom", (C, R, H)),
    )


def test_kept_action_is_identity():
    m = _book_mapping()
    assert m.map_action(PrimAction("bookAirBnbRoom", (C, R, H))) == \
        PrimAction("bookAirBnbRoom", (C, R, H))


def test_compose_fluents():
    m1 = RefinementMapping()
    m1.map_fluent_to("F", (x,), And((supp("G", x), supp("H", x))))
    m2 = RefinementMapping()
    m2.map_fluent_to("G", (x,), supp("P", x))
    m2.map_fluent_to("H", (x,), supp("Q", x))

    m = compose(m1, m2)
    # F is pushed through both layers down to P & Q.
    assert m.map_formula(supp("F", C)) == And((supp("P", C), supp("Q", C)))
    # A symbol m1 keeps but m2 maps is inherited from m2.
    assert m.map_formula(supp("G", C)) == supp("P", C)


def test_map_program_maps_if_then_else_condition_and_branches():
    # map_program must map an IfThenElse condition (like a TestFormula) as well as its
    # two branches -- it must not fall through to the structural combinator,
    # which would leave the HL condition unmapped.
    m = RefinementMapping()
    m.map_action_to("A", (x,), PrimAction("B", (x,)))
    m.map_fluent_to("F", (x,), supp("G", x))
    program = IfThenElse(supp("F", C), PrimAction("A", (C,)), PrimAction("A", (R,)))
    assert m.map_program(program) == IfThenElse(
        supp("G", C), PrimAction("B", (C,)), PrimAction("B", (R,)),
    )


def test_map_program_descends_into_star():
    # map_program handles Star structurally (via the shared traversal combinators).
    m = RefinementMapping()
    m.map_action_to("A", (x,), PrimAction("B", (x,)))
    assert m.map_program(Star(PrimAction("A", (C,)))) == Star(PrimAction("B", (C,)))


def test_compose_actions():
    m1 = RefinementMapping()
    m1.map_action_to("A", (x,), PrimAction("B", (x,)))
    m2 = RefinementMapping()
    m2.map_action_to("B", (x,), PrimAction("c", (x,)))

    m = compose(m1, m2)
    assert m.map_action(PrimAction("A", (C,))) == PrimAction("c", (C,))
