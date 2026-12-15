"""The shared traversal layer: unified free-variable analysis and structural maps."""

from sitkit.sitcalc.terms import Sort, Var, SituationVar, ActionVar, ActionConst, DoTerm
from sitkit.sitcalc.formulas import PredicateFluent, Poss, Eq, And, Exists, Not
from sitkit.sitcalc.traversal import (
    free_variables, immediate_subformulas, map_immediate_subformulas,
)

OBJ = Sort("Object")
x, y = Var("x", OBJ), Var("y", OBJ)
s = SituationVar("s")
a = ActionVar("a")


def test_free_variables_tracks_three_sorts():
    f = And((
        PredicateFluent("F", (x,), s),
        Poss(a, s),
        Eq(a, ActionConst("act", (y,))),
    ))
    fv = free_variables(f)
    assert fv.objects == {x, y}
    assert fv.situations == {s}
    assert fv.actions == {a}


def test_free_variables_subtracts_bound_objects():
    f = Exists((x,), PredicateFluent("F", (x,), s))
    fv = free_variables(f)
    assert fv.objects == set()
    assert fv.situations == {s}


def test_free_variables_recurses_into_action_arguments():
    # x occurs only inside the action term unlock(x); it must still be found.
    fv = free_variables(Eq(a, ActionConst("unlock", (x,))))
    assert fv.objects == {x}
    assert fv.actions == {a}


def test_map_immediate_subformulas_is_identity_rebuild():
    f = And((PredicateFluent("F", (x,), s), Not(PredicateFluent("G", (y,), s))))
    assert map_immediate_subformulas(f, lambda c: c) == f
    assert immediate_subformulas(f) == f.parts


def test_if_then_else_free_vars_and_subst():
    from sitkit.sitcalc.formulas import SuppressedPredicateFluent
    from sitkit.golog.programs import IfThenElse, PrimAction, Nil
    from sitkit.golog.substitution import free_object_vars_program, subst_program

    ite = IfThenElse(
        SuppressedPredicateFluent("F", (x,)),
        PrimAction("act", (y,)),
        Nil(),
    )
    # Free vars gather the condition and the branches.
    assert free_object_vars_program(ite) == {x, y}
    # Substitution reaches the condition and the branches.
    substituted = subst_program(ite, {x: y})
    assert substituted == IfThenElse(
        SuppressedPredicateFluent("F", (y,)),
        PrimAction("act", (y,)),
        Nil(),
    )


def test_if_then_else_pretty_prints_as_conditional():
    from sitkit.sitcalc.formulas import SuppressedPredicateFluent
    from sitkit.golog.programs import IfThenElse, PrimAction, Nil
    from sitkit.io.printing import pp_program

    ite = IfThenElse(SuppressedPredicateFluent("F", (x,)), PrimAction("act", (x,)), Nil())
    assert pp_program(ite) == "if F(x) then act(x) else nil endif"
