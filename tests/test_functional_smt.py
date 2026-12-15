"""Z3 encoding of functional fluents + integer arithmetic / order."""

import pytest

from sitkit.sitcalc.terms import (
    Sort, Var, NUMBER, IntLiteral, Plus, Minus,
    FunctionalFluentTerm, SuppressedFunctionalFluent, S0,
)
from sitkit.sitcalc.formulas import Comparison, Eq, Or, And, Not
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.smt.encoder import Z3Encoder, EncodingError
from sitkit.smt.verifier import Verifier

OBJ = Sort("Object")
c, h = Var("c", OBJ), Var("h", OBJ)
rb = SuppressedFunctionalFluent("rb", (c, h), NUMBER)


def verifier():
    return Verifier(BasicActionTheory("t"))


def test_excluded_middle_over_order():
    v = verifier()
    assert v.is_valid(Or((Comparison(">=", rb, IntLiteral(100)), Comparison("<", rb, IntLiteral(100)))))


def test_order_entailment():
    v = verifier()
    assert v.entails([Comparison(">=", rb, IntLiteral(200))], Comparison(">=", rb, IntLiteral(100)))
    assert not v.entails([Comparison(">=", rb, IntLiteral(50))], Comparison(">=", rb, IntLiteral(100)))


def test_arithmetic_monotone_increase():
    # p + 100 >= 100 whenever p >= 0.
    v = verifier()
    assert v.entails(
        [Comparison(">=", rb, IntLiteral(0))],
        Comparison(">=", Plus(rb, IntLiteral(100)), IntLiteral(100)),
    )


def test_plus_minus_inverse_valid():
    v = verifier()
    assert v.is_valid(Eq(Minus(Plus(rb, IntLiteral(100)), IntLiteral(100)), rb))


def test_order_not_valid_alone():
    v = verifier()
    assert not v.is_valid(Comparison(">=", rb, IntLiteral(100)))


def test_explicit_situation_functional_fluent_rejected():
    enc = Z3Encoder(BasicActionTheory("t"))
    ff = FunctionalFluentTerm("rb", (c, h), S0(), NUMBER)
    with pytest.raises(EncodingError):
        enc.encode(Comparison(">=", ff, IntLiteral(100)))


def test_functional_fluent_inconsistent_arity_rejected():
    enc = Z3Encoder(BasicActionTheory("t"))
    enc.encode(Comparison(">=", rb, IntLiteral(0)))
    with pytest.raises(EncodingError):
        enc.encode(Comparison(">=", SuppressedFunctionalFluent("rb", (c,), NUMBER), IntLiteral(0)))
