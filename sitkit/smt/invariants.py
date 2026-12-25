"""The largest subset of candidate formulas that the actions of a theory preserve.

:func:`inductive_subset` keeps a candidate ``c`` when, for every action
``A(x)`` of the theory, the kept candidates and the background entail
``Poss(A(x)) -> c[do(A(x), s)]``, i.e. no state that satisfies them has an
execution of ``A(x)`` after which ``c`` is false. A candidate that fails (or
whose check is unknown) is dropped, and the others are checked again without
it, until nothing changes. Only consecution is checked: whether the candidates
hold initially is the caller's business.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from sitkit.golog.programs import PrimAction
from sitkit.sitcalc.formulas import Formula, Not
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.situation_ops import suppress_situation, is_situation_suppressed
from sitkit.sitcalc.terms import SituationVar, Var

from .session import UNSAT, Session, Structure

__all__ = ["Dropped", "inductive_subset", "preservation_violation", "theory_actions"]


@dataclass(frozen=True)
class Dropped:
    """A candidate that was dropped: the action that does not preserve it and the
    answer of the check (``sat`` with a structure where it fails, or ``unknown``)."""
    formula: Formula
    action: str
    status: str
    structure: Optional[Structure] = None
    reason: str = ""


def theory_actions(theory) -> List[PrimAction]:
    """Every action of ``theory`` with variables ``x1, x2, ...`` as arguments, by name."""
    out = []
    for name, symbol in sorted(theory.actions.items()):
        xs = tuple(Var(f"x{i}", sort) for i, sort in enumerate(symbol.arg_sorts, 1))
        out.append(PrimAction(name, xs))
    return out


def preservation_violation(theory, formula: Formula, action: PrimAction) -> Formula:
    """``Poss(A(x)) & ~formula[do(A(x), s)]``, situation-suppressed: satisfiable
    together with ``formula`` exactly when ``A(x)`` can make it false."""
    return suppress_situation(regress_through_program(Not(formula), action, SituationVar("s"), theory))


def inductive_subset(theory, candidates: Iterable[Formula], *, background: Iterable[Formula] = (),
                     timeout_ms: int = 60000) -> Tuple[List[Formula], List[Dropped]]:
    """``(kept, dropped)``: the largest subset of ``candidates`` preserved by every
    action of ``theory`` relative to itself and ``background``, and the dropped ones
    in the order they were dropped."""
    kept = [c if is_situation_suppressed(c) else suppress_situation(c) for c in candidates]
    session = Session(theory, background, timeout_ms=timeout_ms)
    actions = theory_actions(theory)
    dropped: List[Dropped] = []
    changed = True
    while changed:
        changed = False
        for c in list(kept):
            for action in actions:
                answer = session.check(*kept, preservation_violation(theory, c, action))
                if answer.status != UNSAT:
                    kept.remove(c)
                    dropped.append(Dropped(c, action.name, answer.status, answer.structure, answer.reason))
                    changed = True
                    break
    return kept, dropped
