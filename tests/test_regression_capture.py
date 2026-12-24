"""Regression through a program must not capture variables (fixed 2026-12-23).

The goal ``exists x. ~F(x)`` regressed through ``a(x)``, with ``x`` free in the
action, is "some object other than x is not F". Moving the goal under
``do(a(x), s)`` without renaming its binder made it "after a(x), x is not F":
false. Likewise a pick ``pi x`` must not capture a free ``x`` of the goal.
"""
from sitkit.golog.programs import Pick, PrimAction
from sitkit.io.loader import load_theory
from sitkit.sitcalc.finite import holds
from sitkit.sitcalc.formulas import Exists, Not, SuppressedPredicateFluent
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.sitcalc.terms import Sort, SituationVar, Var

MARK = """
theory: mark
sorts: [Thing]
actions:
  - { name: mark, params: [x] }
fluents:
  - { name: F, params: [x] }
preconditions:
  mark: "true"
effects:
  - { action: mark, fluent: F(x) }
"""

THING = Sort("Thing")
x = Var("x", THING)
OBJECTS = {"Thing": ("o1", "o2")}


def theory(tmp_path):
    path = tmp_path / "mark.yaml"
    path.write_text(MARK)
    return load_theory(path, strict=True)


def regress(goal, program, th):
    return simplify(suppress_situation(regress_through_program(goal, program, SituationVar("s"), th)))


def test_the_binders_of_the_goal_do_not_capture_the_action(tmp_path):
    th = theory(tmp_path)
    some_unmarked = Exists((x,), Not(SuppressedPredicateFluent("F", (x,))))
    result = regress(some_unmarked, PrimAction("mark", (x,)), th)
    # Nothing is marked: after mark(o1), o2 is still unmarked.
    assert holds(result, OBJECTS, set(), {x: "o1"})
    # Only o2 is marked: after mark(o1) everything is marked.
    assert not holds(result, OBJECTS, {("F", "o2")}, {x: "o1"})


def test_a_pick_does_not_capture_a_free_variable_of_the_goal(tmp_path):
    th = theory(tmp_path)
    unmarked = Not(SuppressedPredicateFluent("F", (x,)))    # x free in the goal
    result = regress(unmarked, Pick((x,), PrimAction("mark", (x,))), th)
    # x = o1 stays unmarked if the pick marks o2; with one object it cannot.
    assert holds(result, OBJECTS, set(), {x: "o1"})
    assert not holds(result, {"Thing": ("o1",)}, set(), {x: "o1"})
