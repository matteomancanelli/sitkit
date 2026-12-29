"""The signature-aware formula / program parser."""

import pytest

from sitkit.io.parsing.formula_parser import parse_formula, parse_term
from sitkit.io.parsing.lexer import ParseError
from sitkit.io.parsing.program_parser import parse_program
from sitkit.io.parsing.signature import Signature
from sitkit.sitcalc.terms import (
    Sort, Var, Const, NUMBER, IntLiteral, Plus, S0, SituationVar,
    FunctionalFluentTerm, SuppressedFunctionalFluent, ActionConst, DoTerm,
)
from sitkit.sitcalc.formulas import (
    Top, Predicate, SuppressedPredicateFluent, PredicateFluent, Poss, Eq,
    Comparison, Not, And, Or, Implies, Iff, Forall, Exists,
)
from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)
from sitkit.golog.programs import PrimAction, TestFormula, Seq, Choice, Pick, Nil, IfThenElse


OBJ = Sort("Object")


@pytest.fixture
def sig():
    return Signature(
        sorts={"Object": OBJ, "Number": NUMBER},
        default_sort=OBJ,
        actions={
            "selectHotelRoom": ActionSymbol("selectHotelRoom", (OBJ, OBJ, OBJ)),
            "applyHotelReward": ActionSymbol("applyHotelReward", (OBJ, OBJ, OBJ)),
            "payHotelRoom": ActionSymbol("payHotelRoom", (OBJ, OBJ, OBJ)),
        },
        fluents={
            "SelectedHotelRoom": PredicateFluentSymbol("SelectedHotelRoom", (OBJ, OBJ, OBJ)),
            "HasRewardPlan": PredicateFluentSymbol("HasRewardPlan", (OBJ, OBJ)),
            "Open": PredicateFluentSymbol("Open", (OBJ,)),
        },
        functional_fluents={
            "rewardPointsBalance": FunctionalFluentSymbol("rewardPointsBalance", (OBJ, OBJ), NUMBER),
        },
        predicates={"Reachable": (OBJ, OBJ)},
        constants={"d1": Const("d1", OBJ)},
    )


@pytest.fixture
def env():
    c, r, h = Var("c", OBJ), Var("r", OBJ), Var("h", OBJ)
    p, y = Var("p", NUMBER), Var("y", NUMBER)
    return {"c": c, "r": r, "h": h, "p": p, "y": y}


def test_predicate_fluent_atom(sig, env):
    f = parse_formula("HasRewardPlan(c,h)", sig, env)
    assert f == SuppressedPredicateFluent("HasRewardPlan", (env["c"], env["h"]))


def test_rigid_predicate(sig, env):
    f = parse_formula("Reachable(c,h)", sig, env)
    assert f == Predicate("Reachable", (env["c"], env["h"]))


def test_explicit_situation_fluent(sig, env):
    f = parse_formula("Open(d1, s)", sig, env)
    assert isinstance(f, PredicateFluent)
    assert f.situation == SituationVar("s") and f.args == (Const("d1", OBJ),)


def test_functional_equality_is_a_term_relation(sig, env):
    f = parse_formula("rewardPointsBalance(c,h) = p", sig, env)
    assert f == Eq(SuppressedFunctionalFluent("rewardPointsBalance", (env["c"], env["h"]), NUMBER), env["p"])


def test_arithmetic_and_order_atom(sig, env):
    f = parse_formula("rewardPointsBalance(c,h) + 100 >= 100", sig, env)
    assert isinstance(f, Comparison) and f.op == ">="
    assert f.left == Plus(SuppressedFunctionalFluent("rewardPointsBalance", (env["c"], env["h"]), NUMBER), IntLiteral(100))
    assert f.right == IntLiteral(100)


def test_parenthesized_term_in_comparison(sig, env):
    f = parse_formula("(p + 100) >= 100", sig, env)
    assert f == Comparison(">=", Plus(env["p"], IntLiteral(100)), IntLiteral(100))


def test_connectives_and_precedence(sig, env):
    f = parse_formula("HasRewardPlan(c,h) -> SelectedHotelRoom(c,r,h) | Open(c)", sig, env)
    assert isinstance(f, Implies)
    assert isinstance(f.right, Or)


def test_quantifier_default_sort(sig, env):
    f = parse_formula("forall c,h. rewardPointsBalance(c,h) >= 0", sig, {})
    assert isinstance(f, Forall)
    assert all(v.sort == OBJ for v in f.vars)


def test_quantifier_sort_annotation(sig):
    f = parse_formula("exists p:Number. p >= 0", sig, {})
    assert isinstance(f, Exists)
    assert f.vars[0] == Var("p", NUMBER)


def test_negation_and_equality(sig, env):
    f = parse_formula("~Open(d1)", sig, env)
    assert isinstance(f, Not)
    g = parse_formula("c != r", sig, env)
    assert g == Not(Eq(env["c"], env["r"]))


def test_poss_and_do(sig, env):
    f = parse_formula("Poss(selectHotelRoom(c,r,h), s)", sig, env)
    assert isinstance(f, Poss) and isinstance(f.action, ActionConst)
    g = parse_formula("Open(d1, do(selectHotelRoom(c,r,h), s))", sig, env)
    assert isinstance(g, PredicateFluent) and isinstance(g.situation, DoTerm)


def test_true_false(sig, env):
    assert parse_formula("true", sig, env) == Top()


def test_program_sequence(sig, env):
    p = parse_program("selectHotelRoom(c,r,h); payHotelRoom(c,r,h)", sig, env)
    assert isinstance(p, Seq)
    assert p.first == PrimAction("selectHotelRoom", (env["c"], env["r"], env["h"]))


def test_program_if_then_builds_if_then_else(sig, env):
    p = parse_program("if HasRewardPlan(c,h) then applyHotelReward(c,r,h) endif", sig, env)
    # if_then -> IfThenElse(phi, d, nil); a first-class conditional, not a Choice.
    assert isinstance(p, IfThenElse)
    assert not isinstance(p, Choice)
    assert isinstance(p.then_branch, PrimAction)
    assert isinstance(p.else_branch, Nil)


def test_program_test_vs_action(sig, env):
    p = parse_program("HasRewardPlan(c,h)?; payHotelRoom(c,r,h)", sig, env)
    assert isinstance(p, Seq) and isinstance(p.first, TestFormula)


def test_program_choice_and_pick(sig, env):
    p = parse_program("(selectHotelRoom(c,r,h) | payHotelRoom(c,r,h))", sig, env)
    assert isinstance(p, Choice)
    q = parse_program("pi r. selectHotelRoom(c,r,h)", sig, env)
    assert isinstance(q, Pick) and q.vars == (Var("r", OBJ),)


def test_unknown_symbol_rejected(sig, env):
    with pytest.raises(ParseError):
        parse_formula("Bogus(c)", sig, env)


def test_unknown_bare_symbol_rejected(sig, env):
    with pytest.raises(ParseError):
        parse_formula("rewardPointsBalance(c,h) = q", sig, env)  # q unbound


def test_iteration_rejected(sig, env):
    with pytest.raises(ParseError):
        parse_program("while Open(d1) do selectHotelRoom(c,r,h) endwhile", sig, env)
    with pytest.raises(ParseError):
        parse_program("selectHotelRoom(c,r,h)*", sig, env)


def test_trailing_token_rejected(sig, env):
    with pytest.raises(ParseError):
        parse_formula("Open(d1) Open(d1)", sig, env)


def test_fluent_used_as_term_rejected(sig, env):
    with pytest.raises(ParseError):
        parse_formula("HasRewardPlan(c,h) = p", sig, env)  # predicate fluent isn't a term


@pytest.mark.parametrize("text, at, message", [
    ("(Bogus(c))?", "Bogus", "Unknown function symbol 'Bogus'"),
    ("(Open(d1) & Bogus(c))?", "Bogus", "Unknown function symbol 'Bogus'"),
    ("(Open(d1)? | pi x:Nothing. Open(x)?)", "Nothing", "Unknown sort: 'Nothing'"),
    ("((Open(d1) & (Open(d1) | Bogus(c))))?", "Bogus", "Unknown function symbol 'Bogus'"),
    ("(selectHotelRoom(c,r,h); Bogus(c)?)", "Bogus", "Unknown function symbol 'Bogus'"),
])
def test_the_error_inside_parentheses_is_the_real_one(sig, env, text, at, message):
    """Parentheses have two readings; the error is that of the one that got further."""
    with pytest.raises(ParseError) as info:
        parse_program(text, sig, env)
    assert (str(info.value), info.value.offset) == (message, text.index(at))
