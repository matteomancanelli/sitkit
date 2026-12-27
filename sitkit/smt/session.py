"""A solver session: three-valued satisfiability with finite countermodels.

:class:`Session` checks whether a set of situation-suppressed formulas, together
with a fixed background, is satisfiable. The answer is one of three:

* ``unsat``: no structure satisfies them;
* ``sat``: Z3 found a model, returned as a finite :class:`Structure` (objects by
  sort, true atoms, values of the free variables). Before it is returned, the
  structure is checked with :func:`sitkit.sitcalc.finite.holds` on every formula
  and on the background. A model that does not pass this check is not used: the
  answer becomes ``unknown``;
* ``unknown``: Z3 gave up (time limit, incompleteness), or its model could not
  be checked.

Sorts are uninterpreted and never empty (a Z3 sort always has an element). A
sort of the theory that the formulas do not mention gets one object in the
structure. Object constants denote distinct objects, named after the constant;
the other objects are named ``Sort#k``. Numbers (the ``Number`` sort) are not
supported in structures: a satisfiable query over them answers ``unknown``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from time import perf_counter
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import re

import z3

from sitkit.sitcalc.finite import DeadlineReached, holds
from sitkit.sitcalc.formulas import Formula
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.substitution import free_object_vars
from sitkit.sitcalc.situation_ops import is_situation_suppressed, suppress_situation
from sitkit.sitcalc.terms import NUMBER, Var

from .encoder import EncodingError, Z3Encoder, _ACTION_SORT

__all__ = ["canonical_smtlib", "minimize", "Structure", "Answer", "Session", "SAT", "UNSAT", "UNKNOWN"]

SAT, UNSAT, UNKNOWN = "sat", "unsat", "unknown"

LATE = "the deadline came while the countermodel was read or checked"


@dataclass(frozen=True)
class Structure:
    """A finite structure: objects by sort name, the true atoms
    (``(name, arg1, ...)``, fluents and rigid predicates alike) and the values of
    the free variables of the query."""
    objects: Mapping[str, Tuple[str, ...]]
    atoms: frozenset
    env: Mapping[Var, str] = field(default_factory=dict)

    def holds(self, formula: Formula, env: Mapping[Var, str] | None = None, deadline: float | None = None) -> bool:
        """Is ``formula`` true here (free variables from ``env``, else from the query)?
        Raises :class:`sitkit.sitcalc.finite.DeadlineReached` at ``deadline``."""
        return holds(formula, self.objects, self.atoms, {**self.env, **(env or {})}, deadline)

    def size(self) -> int:
        """The number of objects."""
        return sum(len(v) for v in self.objects.values())


@dataclass(frozen=True)
class Answer:
    status: str                         # SAT, UNSAT or UNKNOWN
    structure: Optional[Structure] = None
    reason: str = ""                    # why the answer is UNKNOWN
    seconds: float = 0.0


def _suppressed(f: Formula) -> Formula:
    """Situation-suppressed and simplified: equalities between actions, which
    regression leaves, become equalities between their arguments."""
    return simplify(f if is_situation_suppressed(f) else suppress_situation(f))



_NUMBERED = re.compile(r"\$x\d+|\b([A-Za-z_][\w.]*)!(\d+)\b")


def canonical_smtlib(text: str) -> str:
    """``text`` with the names that Z3 numbers from its internal term ids (the
    ``$xN`` of ``let`` and the ``name!N`` of bound variables) renumbered in order
    of first appearance. Renaming is one to one, so the meaning is unchanged, and
    the same query gives the same text whatever Z3 built before."""
    seen: Dict[str, str] = {}

    def rename(m: "re.Match") -> str:
        old = m.group(0)
        if old not in seen:
            seen[old] = f"$x{len(seen)}" if old.startswith("$x") else f"{m.group(1)}!{len(seen)}"
        return seen[old]

    return _NUMBERED.sub(rename, text)

class Session:
    """Satisfiability checks over the vocabulary of ``theory``, each together with
    ``background`` (situation-suppressed formulas, or formulas with a situation,
    which are suppressed). Every formula is simplified first
(:func:`sitkit.sitcalc.simplification.simplify`), so equalities between actions
are reduced to equalities between their arguments. One encoder is shared by all
checks. ``seed``: the random seed of Z3; 0 leaves its default."""

    def __init__(self, theory, background: Iterable[Formula] = (), *, timeout_ms: int = 60000,
                 sorts: Sequence[str] = (), seed: int = 0):
        self.theory = theory
        self.seed = seed
        self.encoder = Z3Encoder(theory)
        self.background = tuple(_suppressed(f) for f in background)
        self.timeout_ms = timeout_ms
        names = set(sorts) | set(getattr(theory, "sorts", {}) or {})
        for sym in list(theory.fluents.values()) + list(theory.actions.values()):
            names |= {s.name for s in sym.arg_sorts}
        names |= {s.name for ss in getattr(theory, "predicates", {}).values() for s in ss}
        self.sorts = sorted(n for n in names if n != NUMBER.name)
        self.queries = 0
        self._deadline: Optional[float] = None       # of the query going on, by check_by

    def check(self, *formulas: Formula) -> Answer:
        """Is the background together with ``formulas`` satisfiable?"""
        start = perf_counter()
        self.queries += 1
        formulas = tuple(_suppressed(f) for f in formulas)
        try:
            encoded = [self.encoder.encode(f) for f in (*self.background, *formulas)]
        except EncodingError as exc:
            return Answer(UNKNOWN, reason=f"not encodable: {exc}", seconds=perf_counter() - start)
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        if self.seed:
            solver.set("random_seed", self.seed)
        solver.add(*self.encoder.una_constraints(), *encoded)
        result = solver.check()
        if result == z3.unsat:
            return Answer(UNSAT, seconds=perf_counter() - start)
        if result != z3.sat:
            return Answer(UNKNOWN, reason=solver.reason_unknown(), seconds=perf_counter() - start)
        try:
            structure = structure_of(solver.model(), self.encoder, self.sorts, self._deadline)
            free = set().union(*(free_object_vars(f) for f in formulas)) if formulas else set()
            structure = Structure(structure.objects, structure.atoms,
                                  {v: o for v, o in structure.env.items() if v in free})
        except DeadlineReached:
            return Answer(UNKNOWN, reason=LATE, seconds=perf_counter() - start)
        except Exception as exc:        # never an exception: the outcome is unknown
            return Answer(UNKNOWN, reason=f"the model cannot be read as a finite structure: {exc!r}",
                          seconds=perf_counter() - start)
        try:
            failed = next((f for f in (*self.background, *formulas) if not structure.holds(f, deadline=self._deadline)),
                          None)
        except DeadlineReached:
            return Answer(UNKNOWN, reason=LATE, seconds=perf_counter() - start)
        except Exception as exc:
            return Answer(UNKNOWN, reason=f"the countermodel cannot be checked: {exc!r}",
                          seconds=perf_counter() - start)
        if failed is not None:
            return Answer(UNKNOWN, reason="the model of Z3 does not satisfy the query",
                          seconds=perf_counter() - start)
        return Answer(SAT, structure, seconds=perf_counter() - start)

    def check_by(self, deadline: Optional[float], *formulas: Formula) -> Tuple[Answer, bool]:
        """``check(*formulas)`` with the time limit cut to what is left before
        ``deadline`` (a ``time.perf_counter()`` value, or ``None``): the answer, and
        whether the limit was cut (an unknown answer may then be due to that). Reading and
        checking the countermodel, which for a large one take longer than the solver, end at
        ``deadline`` too: the answer is then unknown, and counts as cut."""
        if deadline is None:
            return self.check(*formulas), False
        limit = self.timeout_ms
        left = max(1, int(1000 * (deadline - perf_counter())))
        self.timeout_ms, self._deadline = min(left, limit), deadline
        try:
            answer = self.check(*formulas)
        finally:
            self.timeout_ms, self._deadline = limit, None
        return answer, left < limit or answer.reason == LATE

    def minimize(self, structure: Structure, *formulas: Formula, deadline: Optional[float] = None) -> Structure:
        """:func:`minimize` with the background of the session and ``formulas``."""
        return minimize(structure, (*self.background, *(_suppressed(f) for f in formulas)), deadline=deadline)

    def smtlib(self, *formulas: Formula) -> str:
        """The query ``check(*formulas)`` in SMT-LIB 2, for another solver: the
        background, the formulas and the distinctness of the constants."""
        formulas = tuple(_suppressed(f) for f in formulas)
        encoded = [self.encoder.encode(f) for f in (*self.background, *formulas)]
        # A fresh context, so that the sharing that Z3 prints as ``let`` depends
        # only on this query and not on what the session built before.
        context = z3.Context()
        solver = z3.Solver(ctx=context)
        solver.add(*(e.translate(context) for e in (*self.encoder.una_constraints(), *encoded)))
        return "(set-logic ALL)\n" + canonical_smtlib(solver.to_smt2())

    def is_valid(self, formula: Formula, *premises: Formula) -> Answer:
        """Background and ``premises`` entail ``formula``: answers UNSAT when valid,
        SAT with a structure that violates it, or UNKNOWN."""
        from sitkit.sitcalc.formulas import Not
        return self.check(*premises, Not(_suppressed(formula)))


def minimize(structure: Structure, formulas: Sequence[Formula], keep: Iterable[str] = (),
             deadline: Optional[float] = None) -> Structure:
    """A substructure of ``structure`` that still satisfies ``formulas``, from which
    no object can be removed: objects are removed one at a time (never the last of
    its sort, a constant, a value of the environment or one in ``keep``) while
    every formula still holds. For an ``exists* forall*`` conjunction the result has
    at most one object per existential variable and constant (and per empty sort).
    Raises :class:`sitkit.sitcalc.finite.DeadlineReached` at ``deadline``."""
    fixed = set(keep) | set(structure.env.values())
    objects = {s: list(v) for s, v in structure.objects.items()}
    atoms = set(structure.atoms)
    removed = True
    while removed:      # until no object can go: removing one may free another
        removed = False
        for sort in sorted(objects):
            for o in list(objects[sort]):
                if o in fixed or "#" not in o or len(objects[sort]) == 1:
                    continue
                trial = {s: tuple(x for x in v if not (s == sort and x == o)) for s, v in objects.items()}
                kept = frozenset(a for a in atoms if o not in a[1:])
                candidate = Structure(trial, kept, structure.env)
                try:
                    ok = all(candidate.holds(f, deadline=deadline) for f in formulas)
                except ValueError:
                    ok = False
                if ok:
                    objects[sort].remove(o)
                    atoms = set(kept)
                    removed = True
    return Structure({s: tuple(v) for s, v in objects.items()}, frozenset(atoms), structure.env)


def structure_of(model: z3.ModelRef, encoder: Z3Encoder, sorts: Sequence[str] = (),
                 deadline: Optional[float] = None) -> Structure:
    """The finite structure of a Z3 model over the symbols ``encoder`` has seen.
    ``sorts``: sort names that must appear, with one object if the model has none.
    Raises :class:`sitkit.sitcalc.finite.DeadlineReached` at ``deadline``."""
    names: Dict[str, str] = {}
    objects: Dict[str, Tuple[str, ...]] = {}
    universes = {}
    for name, z3sort in encoder._sorts.items():
        if name == _ACTION_SORT:
            continue
        if name == NUMBER.name:
            raise ValueError("numbers are not supported")
        universes[name] = list(model.get_universe(z3sort) or [])
    for (cname, sort), const in encoder._consts.items():
        value = model.eval(const, model_completion=True)
        universe = universes.setdefault(sort, [])
        if not any(value.eq(u) for u in universe):
            universe.append(value)
        names[str(value)] = cname
    # the value of a free variable may be outside the universe Z3 gives for its sort
    for var, const in encoder._free_vars.items():
        if isinstance(var, Var) and var.sort.name in universes:
            value = model.eval(const, model_completion=True)
            universe = universes[var.sort.name]
            if not any(value.eq(u) for u in universe):
                universe.append(value)
    for sort in sorts:
        universes.setdefault(sort, [])
    for sort, universe in universes.items():
        if not universe:
            objects[sort] = (f"{sort}#0",)
            continue
        out, k = [], 0
        for element in universe:
            key = str(element)
            if key not in names:
                names[key] = f"{sort}#{k}"
                k += 1
            out.append(names[key])
        objects[sort] = tuple(out)
    elements = {sort: list(u) for sort, u in universes.items()}

    def value_name(expr) -> str:
        return names[str(model.eval(expr, model_completion=True))]

    atoms = set()
    for pname, decl in encoder._preds.items():
        domain = [decl.domain(i) for i in range(decl.arity())]
        pools = []
        for s in domain:
            sname = s.name()
            if sname not in elements or not elements[sname]:
                pools = None
                break
            pools.append(elements[sname])
        if pools is None:
            continue
        for combo in product(*pools):
            if deadline is not None and perf_counter() > deadline:
                raise DeadlineReached
            if z3.is_true(model.eval(decl(*combo), model_completion=True)):
                atoms.add((pname, *(names[str(c)] for c in combo)))
    if encoder._funcs or encoder._func_fluents:
        raise ValueError("functions are not supported")
    env = {}
    for var, const in encoder._free_vars.items():
        if isinstance(var, Var) and var.sort.name in elements:
            env[var] = value_name(const)
    return Structure(objects, frozenset(atoms), env)
