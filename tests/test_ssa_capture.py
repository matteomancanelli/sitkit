"""Regression test: deriving successor state axioms must not capture variables.

Two effects on the same fluent may name its argument differently (``+At(to)``,
``-At(from)``). Renaming ``from`` to ``to`` in the second one used to capture the
action parameter ``to``, so ``move(from, to)`` deleted ``At(from)`` only when
``from = to``.
"""

from sitkit.io.loader import load_theory
from sitkit.sitcalc.formulas import Not, PredicateFluent
from sitkit.sitcalc.terms import ActionConst, Const, DoTerm, S0, Sort

MOVE = {
    "theory": "move",
    "sorts": ["Place"],
    "constants": [{"name": "c1"}, {"name": "c2"}],
    "actions": [{"name": "move", "params": ["from", "to"]}],
    "fluents": [{"name": "At", "params": ["p"]}],
    "preconditions": {"move": "At(from)"},
    "effects": [
        {"action": "move", "fluent": "At(to)"},
        {"action": "move", "fluent": "At(from)", "sign": "-"},
    ],
    "initial": ["At(c1)", "~At(c2)"],
}


def test_moving_away_deletes_the_old_position():
    theory = load_theory(MOVE)
    c1, c2 = Const("c1", Sort("Place")), Const("c2", Sort("Place"))
    after = DoTerm(ActionConst("move", (c1, c2)), S0())
    assert theory.entails(Not(PredicateFluent("At", (c1,), after)))
    assert theory.entails(PredicateFluent("At", (c2,), after))
