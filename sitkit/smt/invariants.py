"""The largest subset of candidate formulas that the actions of a theory preserve.

:func:`inductive_subset` keeps a candidate ``c`` when, for every action
``A(x)`` of the theory, the kept candidates and the background entail
``Poss(A(x)) -> c[do(A(x), s)]``, i.e. no state that satisfies them has an
execution of ``A(x)`` after which ``c`` is false. A candidate that fails (or
whose check is unknown) is dropped, and the others are checked again without
it, until nothing changes. Only consecution is checked: whether the candidates
hold initially is the caller's business.

:func:`houdini` does the same relative to given transitions (formulas over the
fluents and their primed copies, :mod:`sitkit.sitcalc.primed`), and also checks
that the candidates hold initially. It asks one query per transition and round,
``C & T & ~C'``, and drops every candidate false in the countermodel; a
countermodel is used only after the query has been evaluated on it. A query
whose answer is unknown is split over the candidates of its conclusion, down to
single candidates, which are then dropped as unknown.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable, List, Optional, Tuple

from sitkit.golog.programs import PrimAction
from sitkit.sitcalc.finite import DeadlineReached
from sitkit.sitcalc.formulas import And, Formula, Not
from sitkit.sitcalc.primed import prime
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.situation_ops import suppress_situation, is_situation_suppressed
from sitkit.sitcalc.terms import SituationVar, Var

from .session import SAT, UNKNOWN, UNSAT, Session, Structure

__all__ = ["Dropped", "Houdini", "houdini", "inductive_subset", "preservation_violation", "theory_actions"]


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
                     timeout_ms: int = 60000, session: Optional[Session] = None,
                     deadline: Optional[float] = None) -> Tuple[List[Formula], List[Dropped]]:
    """``(kept, dropped)``: the largest subset of ``candidates`` preserved by every
    action of ``theory`` relative to itself and ``background``, and the dropped ones
    in the order they were dropped. ``session``: the session to use, with its own
    background and time limit, instead of a new one.

    With ``deadline`` (a ``time.perf_counter()`` value) no query goes on after it. What is
    left is then not known to be preserved, so nothing is kept: the candidates left are
    dropped with status ``unknown``, reason ``"deadline"`` and no action."""
    kept = [c if is_situation_suppressed(c) else suppress_situation(c) for c in candidates]
    session = session or Session(theory, background, timeout_ms=timeout_ms)
    actions = theory_actions(theory)
    dropped: List[Dropped] = []
    changed = True
    while changed:
        changed = False
        for c in list(kept):
            for action in actions:
                if deadline is not None and perf_counter() > deadline:
                    answer, shortened = None, True
                else:
                    answer, shortened = session.check_by(deadline, *kept, preservation_violation(theory, c, action))
                if shortened and (answer is None or answer.status not in (SAT, UNSAT)):
                    return [], dropped + [Dropped(k, "", UNKNOWN, reason="deadline") for k in kept]
                if answer.status != UNSAT:
                    kept.remove(c)
                    dropped.append(Dropped(c, action.name, answer.status, answer.structure, answer.reason))
                    changed = True
                    break
    return kept, dropped


@dataclass
class Houdini:
    """What :func:`houdini` kept and dropped. ``dropped``: ``(index, where,
    reason)``, ``where`` being ``"init"`` or the name of a transition and
    ``reason`` ``"countermodel"`` or ``"unknown: ..."``."""
    kept: List[int]
    dropped: List[Tuple[int, str, str]]
    queries: int = 0
    unknown: int = 0
    stopped: bool = False           # the deadline came first: ``kept`` is not a fixed point

    @property
    def had_unknown(self) -> bool:
        return self.unknown > 0


def _conj(formulas):
    formulas = list(formulas)
    return formulas[0] if len(formulas) == 1 else And(tuple(formulas))


def houdini(session: Session, candidates: List[Formula], transitions: Iterable[Tuple[str, Formula]], *,
            initial: Iterable[Formula] = (), check_initial: bool = True,
            stop_on_drop: bool = False, deadline: Optional[float] = None) -> Houdini:
    """The largest subset of ``candidates`` (situation-suppressed, closed) that
    holds in every model of ``initial`` (with the background of ``session``) and
    that every transition ``(name, T)`` preserves: no state that satisfies the
    kept candidates has a ``T``-successor where one of them is false.

    With ``stop_on_drop``, return after the first query that drops candidates
    (``kept`` is then what is left, not yet a fixed point): a caller that replaces
    the dropped candidates with weaker ones adds them before Ind goes on, so that
    every candidate is dropped against all those still alive.

    With ``deadline`` (a ``time.perf_counter()`` value), no query starts after it, the
    time limit of each one is at most what is left, and the evaluation of a countermodel
    ends there too; when that is what stops a query, no candidate is dropped for it. The result then has ``stopped`` set and
    ``kept`` is not a fixed point."""
    fluents = list(session.theory.fluents)
    post = [prime(c, fluents) for c in candidates]
    alive = list(range(len(candidates)))
    out = Houdini([], [])
    # simplified as the session does, so that a countermodel can be evaluated on them
    transitions = [(name, simplify(t)) for name, t in transitions]
    initial = tuple(initial)

    def drop(indices, where, reason):
        for i in sorted(indices):
            if i in alive:
                alive.remove(i)
                out.dropped.append((i, where, reason))

    def ask(premises, conclusion, where, primed):
        """One query; on unknown, split ``conclusion``. Returns the indices to drop."""
        if not conclusion:
            return
        if deadline is not None and perf_counter() > deadline:
            out.stopped = True
            return
        goal = [post[i] if primed else candidates[i] for i in conclusion]
        answer, shortened = session.check_by(deadline, *premises, Not(_conj(goal)))
        out.queries = session.queries
        if shortened and answer.status not in (SAT, UNSAT):
            out.stopped = True
            return
        if answer.status == UNSAT:
            return
        try:
            if answer.status == SAT and answer.structure is not None and _verified(answer.structure, premises, goal,
                                                                                   deadline):
                false = [i for i in alive if not answer.structure.holds(post[i] if primed else candidates[i],
                                                                        deadline=deadline)]
                drop(false, where, "countermodel")
                return
        except DeadlineReached:
            out.stopped = True
            return
        reason = answer.reason if answer.status != SAT else "the countermodel does not satisfy the query"
        if len(conclusion) == 1:
            out.unknown += 1
            drop(conclusion, where, f"unknown: {reason}")
            return
        half = len(conclusion) // 2
        for part in (conclusion[:half], conclusion[half:]):
            if stop_on_drop and out.dropped:
                return
            ask(premises, [i for i in part if i in alive], where, primed)

    def stopped():
        return out.stopped or (stop_on_drop and bool(out.dropped))

    if check_initial:
        while alive and not stopped():
            before = list(alive)
            ask(initial, list(alive), "init", False)
            if alive == before:
                break
    changed = True
    while changed and alive and not stopped():
        changed = False
        for name, formula in transitions:
            while alive and not stopped():
                before = list(alive)
                ask([candidates[i] for i in alive] + [formula], list(alive), name, True)
                if alive == before:
                    break
                changed = True
            if stopped():
                break
    out.kept = list(alive)
    out.queries = session.queries
    return out


def _verified(structure: Structure, premises, goal, deadline: Optional[float] = None) -> bool:
    try:
        return (all(structure.holds(p, deadline=deadline) for p in premises)
                and not all(structure.holds(g, deadline=deadline) for g in goal))
    except DeadlineReached:
        raise
    except Exception:                       # noqa: BLE001 - a structure that cannot be evaluated
        return False
