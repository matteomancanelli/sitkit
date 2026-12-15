"""SMT/verification core: encoder + Verifier (entails/equivalent/...)."""

import pytest

from sitkit.sitcalc.terms import Sort, Var, Const, ActionConst, S0
from sitkit.sitcalc.formulas import (
    SuppressedPredicateFluent, PredicateFluent, Predicate,
    Top, Bottom, Not, And, Or, Implies, Iff, Eq, Forall, Exists, Poss,
)
from sitkit.sitcalc.regression import regress_through_program, regress_to_S0
from sitkit.golog.programs import PrimAction, Seq
from sitkit.abstraction.mapping import RefinementMapping
from sitkit.smt.encoder import Z3Encoder, EncodingError
from sitkit.smt.verifier import Verifier, mapping_axioms


OBJ = Sort("Object")
c, r, h, x = Var("c", OBJ), Var("r", OBJ), Var("h", OBJ), Var("x", OBJ)


def supp(name, *args):
    return SuppressedPredicateFluent(name, tuple(args))


def test_excluded_middle_is_valid(empty_verifier):
    assert empty_verifier.is_valid(Or((supp("P", c), Not(supp("P", c)))))


def test_contradiction_is_not_satisfiable(empty_verifier):
    assert not empty_verifier.is_sat(And((supp("P", c), Not(supp("P", c)))))


def test_atom_is_neither_valid_nor_unsatisfiable(empty_verifier):
    assert not empty_verifier.is_valid(supp("P", c))
    assert empty_verifier.is_sat(supp("P", c))


def test_top_and_bottom(empty_verifier):
    assert empty_verifier.is_valid(Top())
    assert not empty_verifier.is_sat(Bottom())


def test_quantifier_validity(empty_verifier):
    # (forall x. P(x)) -> P(c) is valid; the converse is not.
    fa = Forall((x,), supp("P", x))
    assert empty_verifier.is_valid(Implies(fa, supp("P", c)))
    assert not empty_verifier.is_valid(Implies(supp("P", c), fa))


def test_equivalent_collapses_verbose_condition(empty_verifier):
    # The documented DPabs caveat: (HRP & Pm) | (~HRP & Pm) is equivalent to Pm.
    verbose = Or((
        And((supp("HasRewardPlan", c), supp("Pm", c))),
        And((Not(supp("HasRewardPlan", c)), supp("Pm", c))),
    ))
    assert empty_verifier.equivalent(verbose, supp("Pm", c))


def test_inequivalent_formulas_have_a_countermodel(empty_verifier):
    assert not empty_verifier.equivalent(supp("P", c), supp("Q", c))
    assert empty_verifier.equivalence_countermodel(supp("P", c), supp("Q", c)) is not None


def test_simplify_modulo_collapses_boolean_redundancy(empty_verifier):
    # The DPabs/AddHLfluents caveat: (HRP & Pm) | (~HRP & Pm) -> Pm.
    verbose = Or((
        And((supp("HasRewardPlan", c), supp("Pm", c))),
        And((Not(supp("HasRewardPlan", c)), supp("Pm", c))),
    ))
    assert empty_verifier.simplify_modulo(verbose) == supp("Pm", c)


def test_simplify_modulo_uses_background(empty_verifier):
    out = empty_verifier.simplify_modulo(supp("P", c))
    assert out == supp("P", c)  # nothing to do, returned unchanged


def test_simplify_modulo_eliminates_trivial_integer_quantifier():
    # exists y. (y >= 0 & y >= 100) is just True; the predicate context survives.
    from sitkit.sitcalc.terms import NUMBER, Var as V, IntLiteral
    from sitkit.sitcalc.formulas import Comparison
    from sitkit.sitcalc.theory import BasicActionTheory
    from sitkit.sitcalc.symbols import PredicateFluentSymbol
    th = BasicActionTheory("q")
    th.register_fluent(PredicateFluentSymbol("P", (OBJ,)))
    v = Verifier(th)
    y = V("y", NUMBER)
    phi = And((
        supp("P", c),
        Exists((y,), And((Comparison(">=", y, IntLiteral(0)), Comparison(">=", y, IntLiteral(100))))),
    ))
    assert v.simplify_modulo(phi) == supp("P", c)


def test_simplify_modulo_is_equivalence_preserving(empty_verifier):
    verbose = Or((
        And((supp("HasRewardPlan", c), supp("Pm", c))),
        And((Not(supp("HasRewardPlan", c)), supp("Pm", c))),
    ))
    assert empty_verifier.equivalent(verbose, empty_verifier.simplify_modulo(verbose))


def _booked_mapping():
    m = RefinementMapping()
    m.map_fluent_to(
        "BookedHotelRoom", (c, r, h),
        And((supp("SelectedHotelRoom", c, r, h), supp("PaidHotelRoom", c, r, h))),
    )
    return m


def test_mapping_axioms_shape():
    axioms = mapping_axioms(_booked_mapping())
    assert len(axioms) == 1
    ax = axioms[0]
    assert isinstance(ax, Forall)
    assert isinstance(ax.body, Iff)
    assert ax.body.left == supp("BookedHotelRoom", c, r, h)


def test_mapping_axioms_let_hl_fluent_unfold(empty_theory):
    m = _booked_mapping()
    v = Verifier(empty_theory, m)
    booked = supp("BookedHotelRoom", c, r, h)
    defn = And((supp("SelectedHotelRoom", c, r, h), supp("PaidHotelRoom", c, r, h)))
    # Under Phi_m the HL fluent is equivalent to its definition...
    assert v.equivalent(booked, defn)
    # ...but not to a strict part of it.
    assert not v.equivalent(booked, supp("SelectedHotelRoom", c, r, h))


def test_without_mapping_axioms_fluent_does_not_unfold(empty_theory):
    v = Verifier(empty_theory)  # no mapping -> no Phi_m
    booked = supp("BookedHotelRoom", c, r, h)
    defn = And((supp("SelectedHotelRoom", c, r, h), supp("PaidHotelRoom", c, r, h)))
    assert not v.equivalent(booked, defn)


def test_distinct_action_functors(door_verifier):
    assert door_verifier.is_valid(
        Not(Eq(ActionConst("unlock", (x,)), ActionConst("push", (x,))))
    )


def test_action_constructor_injective_with_distinct_objects(door_verifier):
    d1, d2 = Const("door1", OBJ), Const("door2", OBJ)
    # unlock(door1) = unlock(door2) would force door1 = door2, contradicting D_coa.
    assert not door_verifier.is_sat(
        Eq(ActionConst("unlock", (d1,)), ActionConst("unlock", (d2,)))
    )


def test_distinct_object_constants(door_verifier):
    d1, d2 = Const("door1", OBJ), Const("door2", OBJ)
    assert door_verifier.is_valid(Not(Eq(d1, d2)))


def test_evaluate_initial_known_true(door_verifier):
    d1 = Const("door1", OBJ)
    assert door_verifier.evaluate_initial(PredicateFluent("HasKey", (d1,), S0()))


def test_evaluate_initial_unknown_is_false(door_verifier):
    d1 = Const("door1", OBJ)
    assert not door_verifier.evaluate_initial(PredicateFluent("Open", (d1,), S0()))


def test_evaluate_after_program(door_verifier, door_theory):
    d1 = Const("door1", OBJ)
    goal = regress_through_program(
        supp("Open", d1), Seq(PrimAction("unlock", (d1,)), PrimAction("push", (d1,))),
        S0(), door_theory,
    )
    # door1 is open after unlock; push -- provable from the initial database.
    assert door_verifier.entails(
        _suppressed_initial(door_theory), _reduce(goal, door_theory)
    )


def test_theory_entails_wires_to_verifier(door_theory):
    d1 = Const("door1", OBJ)
    assert door_theory.entails(PredicateFluent("HasKey", (d1,), S0()))
    assert not door_theory.entails(PredicateFluent("Open", (d1,), S0()))


def test_encoder_rejects_explicit_situation_fluent(door_theory):
    enc = Z3Encoder(door_theory)
    with pytest.raises(EncodingError):
        enc.encode(PredicateFluent("Open", (Const("door1", OBJ),), S0()))


def test_encoder_rejects_poss(door_theory):
    from sitkit.sitcalc.terms import ActionVar, SituationVar
    enc = Z3Encoder(door_theory)
    with pytest.raises(EncodingError):
        enc.encode(Poss(ActionVar("a"), SituationVar("s")))


def _suppressed_initial(theory):
    from sitkit.sitcalc.situation_ops import suppress_situation
    return [suppress_situation(ax) for ax in theory.initial_axioms]


def _reduce(goal, theory):
    from sitkit.sitcalc.situation_ops import suppress_situation
    return suppress_situation(regress_to_S0(goal, theory))


@pytest.fixture
def empty_theory():
    from sitkit.sitcalc.theory import BasicActionTheory
    return BasicActionTheory("empty")


@pytest.fixture
def empty_verifier(empty_theory):
    return Verifier(empty_theory)


@pytest.fixture
def door_verifier(door_theory):
    return Verifier(door_theory)
