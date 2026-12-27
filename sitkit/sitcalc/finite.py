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

from time import perf_counter
from typing import Dict, Iterable, Mapping, Sequence

from .formulas import (
    Formula, Top, Bottom, Predicate, SuppressedPredicateFluent, PredicateFluent, Eq, Not,
    And, Or, Implies, Iff, Forall, Exists,
)
from .substitution import free_object_vars
from .terms import Var, Const

__all__ = ["DeadlineReached", "holds", "embeds"]


class DeadlineReached(Exception):
    """The time ended before the answer."""


def holds(formula: Formula, objects: Mapping[str, Sequence[str]], atoms: Iterable[tuple],
          env: Mapping[Var, str] | None = None, deadline: float | None = None) -> bool:
    """Is ``formula`` true in the state with ``objects`` (sort name -> object names)
    and true ``atoms``? Free variables take their values from ``env``. Raises
    :class:`DeadlineReached` when it is not known at ``deadline`` (a
    ``time.perf_counter()`` value)."""
    return _holds(formula, objects, set(atoms), dict(env or {}), deadline)


def embeds(small_objects: Mapping[str, Sequence[str]], small_atoms: Iterable[tuple],
           big_objects: Mapping[str, Sequence[str]], big_atoms: Iterable[tuple],
           symbols: Mapping[str, Sequence[str]], constants: Iterable[str] = ()) -> dict | None:
    """An embedding of the first state into the second, or ``None``: an injective
    map of the objects, sort by sort, that sends each of ``constants`` to itself
    and under which an atom of ``symbols`` (name -> argument sorts) is true in the
    first state exactly when its image is true in the second. Every universal
    sentence over ``symbols`` true in the second state is then true in the first."""
    small = set(small_atoms)
    big = set(big_atoms)
    constants = set(constants)
    elements = [(s, e) for s, es in sorted(small_objects.items()) for e in es]
    # constants first, then the elements with most atoms
    degree = {}
    for a in small:
        for e in a[1:]:
            degree[e] = degree.get(e, 0) + 1
    elements.sort(key=lambda se: (se[1] not in constants, -degree.get(se[1], 0)))
    by_symbol = {name: tuple(sorts) for name, sorts in symbols.items()}
    image: Dict[str, str] = {}

    def consistent(e):
        done = set(image)
        for name, sorts in by_symbol.items():
            pools = [[x for x in small_objects.get(srt, ()) if x in done] for srt in sorts]
            for args in _product(pools):
                if e not in args:
                    continue
                if ((name, *args) in small) != ((name, *(image[a] for a in args)) in big):
                    return False
        return True

    def search(i):
        if i == len(elements):
            return True
        sort, e = elements[i]
        used = set(image.values())
        choices = [e] if e in constants else [x for x in big_objects.get(sort, ()) if x not in used]
        if e in constants and (e not in big_objects.get(sort, ()) or e in used):
            return False
        for x in choices:
            image[e] = x
            if consistent(e) and search(i + 1):
                return True
            del image[e]
        return False

    return dict(image) if search(0) else None


def _product(pools):
    if not pools:
        yield ()
        return
    for x in pools[0]:
        for rest in _product(pools[1:]):
            yield (x, *rest)


def _value(term, env):
    if isinstance(term, Var):
        if term not in env:
            raise ValueError(f"free variable {term.name} has no value")
        return env[term]
    if isinstance(term, Const):
        return term.name
    raise ValueError(f"cannot evaluate the term {term!r} in a finite state")


def _holds(f, objects, atoms, env: Dict[Var, str], deadline=None) -> bool:
    if isinstance(f, Top):
        return True
    if isinstance(f, Bottom):
        return False
    if isinstance(f, (Predicate, SuppressedPredicateFluent, PredicateFluent)):
        return (f.name, *(_value(a, env) for a in f.args)) in atoms
    if isinstance(f, Eq):
        return _value(f.left, env) == _value(f.right, env)
    if isinstance(f, Not):
        return not _holds(f.body, objects, atoms, env, deadline)
    if isinstance(f, And):
        return all(_holds(p, objects, atoms, env, deadline) for p in f.parts)
    if isinstance(f, Or):
        return any(_holds(p, objects, atoms, env, deadline) for p in f.parts)
    if isinstance(f, Implies):
        return (not _holds(f.left, objects, atoms, env, deadline)) or _holds(f.right, objects, atoms, env, deadline)
    if isinstance(f, Iff):
        return _holds(f.left, objects, atoms, env, deadline) == _holds(f.right, objects, atoms, env, deadline)
    if isinstance(f, Exists):
        plan = _plan(f, f.body, negate=False)
        return _search(plan, 0, objects, atoms, env, deadline)
    if isinstance(f, Forall):
        # forall x. phi  ==  not exists x. not phi
        plan = _plan(f, f.body, negate=True)
        return not _search(plan, 0, objects, atoms, env, deadline)
    raise ValueError(f"cannot evaluate {type(f).__name__} in a finite state")


# A quantifier is evaluated by backtracking over its variables, one at a time: a
# conjunct of the (possibly negated) body is checked as soon as its variables are
# bound, and an equation that fixes the next variable gives its only value. Same
# truth value as enumerating every combination, without enumerating them.

_PLANS: Dict[int, tuple] = {}
_UNSET = object()


def _conjuncts(f, negate: bool) -> list:
    if not negate:
        if isinstance(f, And):
            return [c for p in f.parts for c in _conjuncts(p, False)]
        return [f]
    if isinstance(f, Or):
        return [c for p in f.parts for c in _conjuncts(p, True)]
    if isinstance(f, Implies):
        return _conjuncts(f.left, False) + _conjuncts(f.right, True)
    if isinstance(f, Not):
        return _conjuncts(f.body, False)
    return [Not(f)]


def _plan(node, body, negate: bool) -> tuple:
    cached = _PLANS.get(id(node))
    if cached is not None and cached[0] is node:
        return cached[1]
    variables = list(node.vars)
    bound = set(variables)
    parts = _conjuncts(body, negate)
    free = [free_object_vars(p) & bound for p in parts]
    order, done = [], set()
    remaining = list(variables)
    while remaining:
        # the variable that completes a conjunct with the fewest unbound variables
        def score(v):
            sizes = [len(fv - done) for fv in free if v in fv]
            return (min(sizes) if sizes else len(variables) + 1, variables.index(v))
        v = min(remaining, key=score)
        remaining.remove(v)
        done.add(v)
        order.append(v)
    position = {v: i for i, v in enumerate(order)}
    checks = [[] for _ in range(len(order) + 1)]    # conjuncts to check after binding k variables
    for p, fv in zip(parts, free):
        checks[max((position[v] + 1 for v in fv), default=0)].append(p)
    fixes = [[] for _ in order]                      # equations that give the k-th variable
    for p, fv in zip(parts, free):
        if isinstance(p, Eq):
            for this, other in ((p.left, p.right), (p.right, p.left)):
                if isinstance(this, Var) and this in position:
                    k = position[this]
                    if all(position[w] < k for w in fv if w != this) and other != this:
                        fixes[k].append(other)
    plan = (tuple(order), tuple(map(tuple, checks)), tuple(map(tuple, fixes)))
    if len(_PLANS) > 20000:
        _PLANS.clear()
    _PLANS[id(node)] = (node, plan)
    return plan


def _search(plan, k, objects, atoms, env, deadline=None) -> bool:
    if deadline is not None and perf_counter() > deadline:
        raise DeadlineReached
    order, checks, fixes = plan
    if not all(_holds(p, objects, atoms, env, deadline) for p in checks[k]):
        return False
    if k == len(order):
        return True
    v = order[k]
    domain = objects.get(v.sort.name, ())
    if fixes[k]:
        value = _value(fixes[k][0], env)
        candidates = (value,) if value in domain else ()
    else:
        candidates = domain
    outer = env.get(v, _UNSET)          # a variable of the same name bound outside
    try:
        for value in candidates:
            env[v] = value
            if _search(plan, k + 1, objects, atoms, env, deadline):
                return True
        return False
    finally:
        if outer is _UNSET:
            env.pop(v, None)
        else:
            env[v] = outer
