"""Z3 -> AST back-translator (decoder), inverse of the encoder.

The decoder is exercised by *round-tripping*: encode an AST formula to Z3, decode
it back, and check the result is semantically equivalent to the original under the
Verifier. Structure may differ (And flattening, argument order, ``-x`` vs ``0-x``);
equivalence is the right notion. Also tests that QE output decodes back to the AST.
"""

import pytest
import z3

from sitkit.sitcalc.terms import (
    Sort, Var, Const, Func, NUMBER, IntLiteral, Plus, Minus,
    SuppressedFunctionalFluent, ActionConst,
)
from sitkit.sitcalc.formulas import (
    SuppressedPredicateFluent, Predicate, Top, Bottom,
    Not, And, Or, Implies, Iff, Eq, Comparison, Forall, Exists,
)
from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.smt.encoder import Z3Encoder
from sitkit.smt.decoder import Z3Decoder, DecodingError
from sitkit.smt.verifier import Verifier


OBJ = Sort("Object")
c, h, x = Var("c", OBJ), Var("h", OBJ), Var("x", OBJ)
p = Var("p", NUMBER)
a_const = Const("a", OBJ)


def supp(name, *args):
    return SuppressedPredicateFluent(name, tuple(args))


def rb(*args):
    return SuppressedFunctionalFluent("rewardPointsBalance", tuple(args), NUMBER)


@pytest.fixture
def theory():
    th = BasicActionTheory("rt")
    th.register_action(ActionSymbol("act", (OBJ,)))
    for n in ("P", "Q", "HasRewardPlan", "HasRewardBenefit"):
        ar = 2 if "Reward" in n else 1
        th.register_fluent(PredicateFluentSymbol(n, (OBJ,) * ar))
    th.register_functional_fluent(FunctionalFluentSymbol("rewardPointsBalance", (OBJ, OBJ), NUMBER))
    return th


@pytest.fixture
def coder(theory):
    enc = Z3Encoder(theory)
    return enc, Z3Decoder(enc), Verifier(theory)


def assert_roundtrip(coder, formula):
    enc, dec, ver = coder
    back = dec.decode(enc.encode(formula))
    assert ver.equivalent(formula, back), f"{formula!r} != {back!r}"
    return back


def test_roundtrip_boolean_connectives(coder):
    assert_roundtrip(coder, And((supp("P", c), Or((supp("Q", c), Not(supp("P", c)))))))
    assert_roundtrip(coder, Implies(supp("P", c), supp("Q", c)))
    assert_roundtrip(coder, Iff(supp("P", c), supp("Q", c)))


def test_roundtrip_top_bottom(coder):
    assert_roundtrip(coder, Top())
    assert_roundtrip(coder, Bottom())


def test_roundtrip_quantifiers(coder):
    assert_roundtrip(coder, Forall((x,), supp("P", x)))
    assert_roundtrip(coder, Exists((x,), And((supp("P", x), supp("Q", x)))))


def test_roundtrip_quantifier_over_variables_of_different_sorts(coder):
    # Z3's de Bruijn index 0 is the *last* binder. Decoding ``exists x, p`` used to
    # swap the two variables in the body: ``P(p) & p > ...`` with ``p`` an Object,
    # which could not even be encoded again (z3 "Sort mismatch").
    assert_roundtrip(coder, Exists((x, p), And((supp("P", x), Comparison(">", p, rb(x, c))))))


def test_roundtrip_predicate_vs_fluent(coder):
    # "P" is a declared fluent -> SuppressedPredicateFluent; "Rigid" is not.
    enc, dec, ver = coder
    back_fluent = dec.decode(enc.encode(supp("P", c)))
    assert isinstance(back_fluent, SuppressedPredicateFluent)
    back_rigid = dec.decode(enc.encode(Predicate("Rigid", (c,))))
    assert isinstance(back_rigid, Predicate)


def test_roundtrip_object_const_and_free_var(coder):
    back = assert_roundtrip(coder, supp("P", a_const))
    assert back == supp("P", a_const)
    # free object variable round-trips to the same Var
    back_var = assert_roundtrip(coder, supp("P", x))
    assert back_var == supp("P", x)


def test_roundtrip_comparison_and_arithmetic(coder):
    assert_roundtrip(coder, Comparison(">=", rb(c, h), IntLiteral(100)))
    assert_roundtrip(coder, Comparison("<", Plus(rb(c, h), IntLiteral(100)), IntLiteral(0)))
    assert_roundtrip(coder, Eq(Minus(rb(c, h), IntLiteral(50)), p))


def test_roundtrip_all_comparison_operators(coder):
    for op in ("<", "<=", ">", ">="):
        assert_roundtrip(coder, Comparison(op, rb(c, h), IntLiteral(0)))


def test_roundtrip_object_function(coder):
    f = Func("owner", (c,), OBJ)
    assert_roundtrip(coder, Eq(f, a_const))


def test_roundtrip_action_const(coder):
    enc, dec, ver = coder
    # Action terms only appear via the datatype; decode the bare constructor app.
    encoded = enc.encode_term(ActionConst("act", (c,)), {})
    back = dec.decode_term(encoded)
    assert back == ActionConst("act", (c,))


def test_decode_qe_output(coder):
    enc, dec, ver = coder
    # Forget rb(c,h) from a HasRewardBenefit-style condition under Phi_sc/Phi_m.
    HRB = supp("HasRewardBenefit", c, h)
    HRP = supp("HasRewardPlan", c, h)
    cond = And((Not(HRB), HRP, Comparison(">=", Plus(rb(c, h), IntLiteral(100)), IntLiteral(100))))
    phi_sc = Comparison(">=", rb(c, h), IntLiteral(0))
    phi_m = Iff(HRB, And((HRP, Comparison(">=", rb(c, h), IntLiteral(100)))))

    z = enc.encode(And((cond, phi_sc, phi_m)))
    k = z3.Const("k!forget", z3.IntSort())
    z = z3.substitute(z, (enc.encode_term(rb(c, h), {}), k))
    goal = z3.Exists([k], z)
    result = z3.Tactic("qe")(goal).as_expr()

    back = dec.decode(result)
    # rb is gone, and the rb-free result is equivalent (under Phi_sc & Phi_m) to
    # the original existential statement -- here: HasRewardPlan & ~HasRewardBenefit.
    from sitkit.smt.decoder import DecodingError as _DE  # ensure import path
    assert "rewardPointsBalance" not in repr(back)
    assert ver.equivalent(back, And((HRP, Not(HRB))))


def test_nonlinear_multiplication_rejected(coder):
    enc, dec, ver = coder
    rbz = enc.encode_term(rb(c, h), {})
    with pytest.raises(DecodingError):
        dec.decode_term(rbz * rbz)
