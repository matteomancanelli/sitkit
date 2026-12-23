"""Propositional formulas over ground fluent atoms.

A formula of the theory, taken over the objects of an instance, becomes a
propositional formula: quantifiers are expanded over the objects, equality is
decided by the names (distinct names denote distinct objects), and rigid
predicates are decided by the instance. What is left mentions fluent atoms only.

Representation (hashable, so that equal formulas are shared):

* ``True`` and ``False``;
* ``("atom", key)``, with ``key = (name, arg1, ..., argn)``;
* ``("not", p)``, ``("and", (p1, ..., pn))``, ``("or", (p1, ..., pn))``.

The constructors simplify: constants are absorbed, nested connectives of the
same kind are flattened, duplicates removed.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, Mapping, Sequence

from ..sitcalc.formulas import (
    And, Bottom, Eq, Exists, Forall, Formula, Iff, Implies, Not, Or, Predicate, PredicateFluent,
    SuppressedPredicateFluent, Top,
)
from ..sitcalc.terms import Const, Var

__all__ = ["atom", "neg", "conj", "disj", "ground_formula", "evaluate", "atoms_of", "substitute"]


def atom(key: tuple):
    return ("atom", key)


def neg(p):
    if p is True:
        return False
    if p is False:
        return True
    if p[0] == "not":
        return p[1]
    return ("not", p)


def _join(tag: str, parts: Iterable, unit: bool):
    out = []
    seen = set()
    for p in parts:
        if p is unit:
            continue
        if p is (not unit):
            return not unit
        items = p[1] if p[0] == tag else (p,)
        for q in items:
            if q not in seen:
                seen.add(q)
                out.append(q)
    if not out:
        return unit
    if len(out) == 1:
        return out[0]
    return (tag, tuple(out))


def conj(parts: Iterable):
    return _join("and", parts, True)


def disj(parts: Iterable):
    return _join("or", parts, False)


def _value(term, env):
    if isinstance(term, Var):
        if term not in env:
            raise ValueError(f"free variable {term.name} has no value")
        return env[term]
    if isinstance(term, Const):
        return term.name
    raise ValueError(f"cannot evaluate the term {term!r} over the objects")


def ground_formula(formula: Formula, objects: Mapping[str, Sequence[str]], fluents: Iterable[str],
                   rigid: frozenset, env: Mapping[Var, str] | None = None):
    """``formula`` over the objects: ``fluents`` are the names of the fluents
    (the other predicates are rigid, true iff their atom is in ``rigid``)."""
    fluents = fluents if isinstance(fluents, (set, frozenset)) else frozenset(fluents)
    return _ground(formula, objects, fluents, rigid, dict(env or {}))


def _ground(f, objects, fluents, rigid, env: Dict[Var, str]):
    if isinstance(f, Top):
        return True
    if isinstance(f, Bottom):
        return False
    if isinstance(f, (Predicate, SuppressedPredicateFluent, PredicateFluent)):
        key = (f.name, *(_value(a, env) for a in f.args))
        if f.name in fluents:
            return ("atom", key)
        return key in rigid
    if isinstance(f, Eq):
        return _value(f.left, env) == _value(f.right, env)
    if isinstance(f, Not):
        return neg(_ground(f.body, objects, fluents, rigid, env))
    if isinstance(f, And):
        return conj(_ground(p, objects, fluents, rigid, env) for p in f.parts)
    if isinstance(f, Or):
        return disj(_ground(p, objects, fluents, rigid, env) for p in f.parts)
    if isinstance(f, Implies):
        return disj((neg(_ground(f.left, objects, fluents, rigid, env)),
                     _ground(f.right, objects, fluents, rigid, env)))
    if isinstance(f, Iff):
        a = _ground(f.left, objects, fluents, rigid, env)
        b = _ground(f.right, objects, fluents, rigid, env)
        return disj((conj((a, b)), conj((neg(a), neg(b)))))
    if isinstance(f, (Forall, Exists)):
        domains = [objects.get(v.sort.name, ()) for v in f.vars]
        parts = (_ground(f.body, objects, fluents, rigid, {**env, **dict(zip(f.vars, combo))})
                 for combo in product(*domains))
        return conj(parts) if isinstance(f, Forall) else disj(parts)
    raise ValueError(f"cannot ground {type(f).__name__}")


def evaluate(p, state) -> bool:
    """The truth of ``p`` in ``state``, the set of true fluent atoms."""
    if p is True or p is False:
        return p
    tag = p[0]
    if tag == "atom":
        return p[1] in state
    if tag == "not":
        return not evaluate(p[1], state)
    if tag == "and":
        return all(evaluate(q, state) for q in p[1])
    return any(evaluate(q, state) for q in p[1])


def atoms_of(p, out: set | None = None) -> set:
    """The atom keys that ``p`` mentions."""
    out = set() if out is None else out
    if p is True or p is False:
        return out
    if p[0] == "atom":
        out.add(p[1])
    elif p[0] == "not":
        atoms_of(p[1], out)
    else:
        for q in p[1]:
            atoms_of(q, out)
    return out


def substitute(p, values: Mapping[tuple, object], cache: dict | None = None):
    """``p`` with each atom ``key`` in ``values`` replaced by ``values[key]`` (a formula)."""
    cache = {} if cache is None else cache
    if p is True or p is False:
        return p
    found = cache.get(p)
    if found is not None:
        return found
    tag = p[0]
    if tag == "atom":
        out = values.get(p[1], p)
    elif tag == "not":
        out = neg(substitute(p[1], values, cache))
    elif tag == "and":
        out = conj(substitute(q, values, cache) for q in p[1])
    else:
        out = disj(substitute(q, values, cache) for q in p[1])
    cache[p] = out
    return out
