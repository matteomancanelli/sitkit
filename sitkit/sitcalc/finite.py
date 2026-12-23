"""Truth of a formula in one finite state, by enumeration: no solver, no regression.

A state is given by its objects, by sort, and the set of atoms that are true
(``(name, arg1, ..., argn)``, for fluents and rigid predicates alike). Constants
denote the object with their name, and distinct names denote distinct objects.
Fluents may be written with a situation or situation-suppressed: the situation
is ignored, so the formula is read in the state given.

Used to check that the instances of a class satisfy its declared initial
constraints, and by set-based interpreters.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, Mapping, Sequence

from .formulas import (
    Formula, Top, Bottom, Predicate, SuppressedPredicateFluent, PredicateFluent, Eq, Not,
    And, Or, Implies, Iff, Forall, Exists,
)
from .terms import Var, Const

__all__ = ["holds"]


def holds(formula: Formula, objects: Mapping[str, Sequence[str]], atoms: Iterable[tuple],
          env: Mapping[Var, str] | None = None) -> bool:
    """Is ``formula`` true in the state with ``objects`` (sort name -> object names)
    and true ``atoms``? Free variables take their values from ``env``."""
    return _holds(formula, objects, set(atoms), dict(env or {}))


def _value(term, env):
    if isinstance(term, Var):
        if term not in env:
            raise ValueError(f"free variable {term.name} has no value")
        return env[term]
    if isinstance(term, Const):
        return term.name
    raise ValueError(f"cannot evaluate the term {term!r} in a finite state")


def _holds(f, objects, atoms, env: Dict[Var, str]) -> bool:
    if isinstance(f, Top):
        return True
    if isinstance(f, Bottom):
        return False
    if isinstance(f, (Predicate, SuppressedPredicateFluent, PredicateFluent)):
        return (f.name, *(_value(a, env) for a in f.args)) in atoms
    if isinstance(f, Eq):
        return _value(f.left, env) == _value(f.right, env)
    if isinstance(f, Not):
        return not _holds(f.body, objects, atoms, env)
    if isinstance(f, And):
        return all(_holds(p, objects, atoms, env) for p in f.parts)
    if isinstance(f, Or):
        return any(_holds(p, objects, atoms, env) for p in f.parts)
    if isinstance(f, Implies):
        return (not _holds(f.left, objects, atoms, env)) or _holds(f.right, objects, atoms, env)
    if isinstance(f, Iff):
        return _holds(f.left, objects, atoms, env) == _holds(f.right, objects, atoms, env)
    if isinstance(f, (Forall, Exists)):
        domains = [objects.get(v.sort.name, ()) for v in f.vars]
        values = (_holds(f.body, objects, atoms, {**env, **dict(zip(f.vars, combo))})
                  for combo in product(*domains))
        return all(values) if isinstance(f, Forall) else any(values)
    raise ValueError(f"cannot evaluate {type(f).__name__} in a finite state")
