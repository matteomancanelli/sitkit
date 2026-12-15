"""Regression tests with hand-computed expected outputs.

Classical regression `regress` follows Reiter, *Knowledge in Action*, Def. 4.5.3. Regression through Golog programs `regress_through_program`
follows Luo et al. 2020, Def. 20:

    R[phi, alpha]      = R_D[Poss(alpha, s) & phi(do(alpha, s))]
    R[phi, psi?]       = psi[s] & phi[s]
    R[phi, d1; d2]     = R[R[phi, d2], d1]
    R[phi, d1 | d2]    = R[phi, d1] | R[phi, d2]
    R[phi, (pi x)d(x)] = (exists x) R[phi, d(x)]

Every expected value below is computed by hand and compared after `simplify`.
"""

from sitkit.sitcalc.symbols import ActionSymbol, PredicateFluentSymbol
from sitkit.sitcalc.terms import Sort, Var, Const, SituationVar, ActionVar, ActionConst, DoTerm, S0
from sitkit.sitcalc.formulas import (
    PredicateFluent, SuppressedPredicateFluent, Poss, Eq, And, Or, Not, Top, Bottom, Exists,
)
from sitkit.sitcalc.axioms import PredicateFluentPattern, SuccessorStateAxiom
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.regression import regress, regress_through_program, regress_to_S0
from sitkit.golog.programs import PrimAction, TestFormula, Seq, Choice, Pick, IfThenElse, if_then

OBJ = Sort("Object")
x, y, z = Var("x", OBJ), Var("y", OBJ), Var("z", OBJ)
s = SituationVar("s")
door1 = Const("door1", OBJ)


def unlock(t): return ActionConst("unlock", (t,))
def push(t): return ActionConst("push", (t,))


def reg(f, theory):
    return simplify(regress(f, theory))


def regp(f, prog, theory, sit=None):
    return simplify(regress_through_program(f, prog, sit or S0(), theory))


def test_regress_fluent_unaffected_by_unrelated_action(door_theory):
    # Open(x, do(unlock(y), s)): unlock does not affect Open -> frame -> Open(x, s).
    f = PredicateFluent("Open", (x,), DoTerm(unlock(y), s))
    assert reg(f, door_theory) == PredicateFluent("Open", (x,), s)


def test_regress_fluent_made_true_by_action(door_theory):
    # Open(x, do(push(x), s)): push(x) makes Open(x) true unconditionally -> True.
    f = PredicateFluent("Open", (x,), DoTerm(push(x), s))
    assert reg(f, door_theory) == Top()


def test_regress_poss(door_theory):
    # Poss(unlock(x), s) -> HasKey(x, s).
    assert reg(Poss(unlock(x), s), door_theory) == PredicateFluent("HasKey", (x,), s)


def test_regress_nested_do_inertial(door_theory):
    # HasKey is inertial: regressing through two actions returns HasKey(x, s).
    f = PredicateFluent("HasKey", (x,), DoTerm(push(y), DoTerm(unlock(z), s)))
    assert reg(f, door_theory) == PredicateFluent("HasKey", (x,), s)


def test_primitive_action(door_theory):
    # R[Open(door1), push(door1)] = Poss(push(door1)) & Open(do(push(door1)))
    #   = Unlocked(door1) & True = Unlocked(door1, S0).
    goal = SuppressedPredicateFluent("Open", (door1,))
    assert regp(goal, PrimAction("push", (door1,)), door_theory) == \
        PredicateFluent("Unlocked", (door1,), S0())


def test_sequence(door_theory):
    # R[Open(door1), unlock(door1); push(door1)] = HasKey(door1, S0)
    # (need the key to unlock; push then makes Open true regardless).
    goal = SuppressedPredicateFluent("Open", (door1,))
    prog = Seq(PrimAction("unlock", (door1,)), PrimAction("push", (door1,)))
    assert regp(goal, prog, door_theory) == PredicateFluent("HasKey", (door1,), S0())


def test_test_program(door_theory):
    # R[Open(door1), HasKey(door1)?] = HasKey(door1, S0) & Open(door1, S0).
    goal = SuppressedPredicateFluent("Open", (door1,))
    prog = TestFormula(SuppressedPredicateFluent("HasKey", (door1,)))
    assert regp(goal, prog, door_theory) == And((
        PredicateFluent("HasKey", (door1,), S0()),
        PredicateFluent("Open", (door1,), S0()),
    ))


def test_choice(door_theory):
    # R[Open(door1), unlock(door1) | push(door1)]
    #   = (HasKey(door1) & Open(door1))   [unlock branch: Open unchanged]
    #   | Unlocked(door1)                 [push branch: Open made true]
    goal = SuppressedPredicateFluent("Open", (door1,))
    prog = Choice(PrimAction("unlock", (door1,)), PrimAction("push", (door1,)))
    assert regp(goal, prog, door_theory) == Or((
        And((PredicateFluent("HasKey", (door1,), S0()),
             PredicateFluent("Open", (door1,), S0()))),
        PredicateFluent("Unlocked", (door1,), S0()),
    ))


def test_if_then_else_regresses_as_disjunction(door_theory):
    # R[Open(door1), if HasKey(door1) then unlock(door1) else push(door1) endif]
    #   = (HasKey & R[Open, unlock])  |  (~HasKey & R[Open, push])
    # i.e. exactly the desugared (phi?; d1) | (~phi?; d2).
    goal = SuppressedPredicateFluent("Open", (door1,))
    cond = SuppressedPredicateFluent("HasKey", (door1,))
    ite = IfThenElse(cond, PrimAction("unlock", (door1,)), PrimAction("push", (door1,)))
    desugared = Choice(
        Seq(TestFormula(cond), PrimAction("unlock", (door1,))),
        Seq(TestFormula(Not(cond)), PrimAction("push", (door1,))),
    )
    assert regp(goal, ite, door_theory) == regp(goal, desugared, door_theory)


def test_if_then_no_else_regresses_as_disjunction(door_theory):
    # if_then builds IfThenElse(phi, d, nil); regression must treat the missing
    # else as the identity (~phi? branch), i.e. as (phi?; d) | ~phi?.
    goal = SuppressedPredicateFluent("Open", (door1,))
    cond = SuppressedPredicateFluent("HasKey", (door1,))
    ite = if_then(cond, PrimAction("unlock", (door1,)))
    desugared = Choice(
        Seq(TestFormula(cond), PrimAction("unlock", (door1,))),
        TestFormula(Not(cond)),
    )
    assert regp(goal, ite, door_theory) == regp(goal, desugared, door_theory)


def test_pick(door_theory):
    # R[Unlocked(door1), (pi x) unlock(x)]
    #   = exists x. HasKey(x, S0) & (x = door1 | Unlocked(door1, S0))
    # The disjunct x = door1 comes from UNA: unlock(x) = unlock(door1) <-> x = door1.
    goal = SuppressedPredicateFluent("Unlocked", (door1,))
    prog = Pick((x,), PrimAction("unlock", (x,)))
    assert regp(goal, prog, door_theory) == Exists((x,), And((
        PredicateFluent("HasKey", (x,), S0()),
        Or((Eq(x, door1), PredicateFluent("Unlocked", (door1,), S0()))),
    )))


def _boarding_theory():
    """Onboard(p, do(a, s)) <-> (a = board(p) & HasTicket(p, s)) | Onboard(p, s)."""
    p = Var("p", OBJ)
    a = ActionVar("a")
    th = BasicActionTheory("boarding")
    th.register_action(ActionSymbol("board", (OBJ,)))
    th.register_fluent(PredicateFluentSymbol("Onboard", (OBJ,)))
    th.register_fluent(PredicateFluentSymbol("HasTicket", (OBJ,)))
    th.add_successor_state_axiom(SuccessorStateAxiom(
        fluent=PredicateFluentPattern("Onboard", (p,)),
        action=a, situation=s,
        rhs=Or((
            And((Eq(a, ActionConst("board", (p,))), PredicateFluent("HasTicket", (p,), s))),
            PredicateFluent("Onboard", (p,), s),
        )),
    ))
    return th


def test_conditional_effect_fires():
    th = _boarding_theory()
    p = Var("p", OBJ)
    # Onboard(p, do(board(p), s)) -> HasTicket(p, s) | Onboard(p, s).
    f = PredicateFluent("Onboard", (p,), DoTerm(ActionConst("board", (p,)), s))
    assert reg(f, th) == Or((
        PredicateFluent("HasTicket", (p,), s),
        PredicateFluent("Onboard", (p,), s),
    ))


def test_conditional_effect_frame_for_distinct_constant():
    th = _boarding_theory()
    alice, bob = Const("alice", OBJ), Const("bob", OBJ)
    # Onboard(alice, do(board(bob), s)): board(bob) != board(alice) (UNA) -> frame.
    f = PredicateFluent("Onboard", (alice,), DoTerm(ActionConst("board", (bob,)), s))
    assert reg(f, th) == PredicateFluent("Onboard", (alice,), s)


def test_regress_to_S0_reduces_to_truth(door_theory):
    # Unlocked(door1, do(unlock(door1), S0)) -> True (unlock makes it true).
    f = PredicateFluent("Unlocked", (door1,), DoTerm(unlock(door1), S0()))
    assert regress_to_S0(f, door_theory) == Top()


def test_regress_to_S0_inertial_chain(door_theory):
    f = PredicateFluent("HasKey", (door1,), DoTerm(push(door1), DoTerm(unlock(door1), S0())))
    assert regress_to_S0(f, door_theory) == PredicateFluent("HasKey", (door1,), S0())
