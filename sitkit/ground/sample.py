"""Initial states of a theory over given objects, found with a SAT solver.

:func:`initial_states` yields distinct sets of true atoms (fluents and rigid
predicates) that satisfy the initial and typing axioms of a theory over the
objects given, and the atoms fixed by the caller; random ones when ``rng`` is
given (each atom fixed to a random value in random order, when consistent),
otherwise in the order the solver finds them. Each one is excluded before the
next is searched, so none repeats; a caller that goes on later gives back those it
has seen (``exclude``). Why the search ended is the value the generator returns.
"""
from __future__ import annotations

import random
from itertools import product
from time import perf_counter
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence

import z3

from ..sitcalc.situation_ops import suppress_situation
from .props import ground_formula
from .theory import GroundingError

__all__ = ["EXHAUSTED", "LIMIT", "STOPPED", "atoms_over", "initial_states", "missing_constants", "objects_of_sizes", "sizes_by_total"]


# why initial_states ended (its return value, ``StopIteration.value``)
EXHAUSTED = "exhausted"          # the solver proved that there is no other state
LIMIT = "limit"                  # ``limit`` states were given
STOPPED = "stopped"              # an unknown answer, or the deadline: there may be others


def atoms_over(theory, objects: Mapping[str, Sequence[str]]) -> list:
    """Every fluent and rigid atom of ``theory`` over ``objects``."""
    out = []
    symbols = {name: [s.name for s in f.arg_sorts] for name, f in theory.fluents.items()}
    symbols.update({name: [s.name for s in sorts] for name, sorts in theory.predicates.items()})
    for name, sorts in sorted(symbols.items()):
        out += [(name, *args) for args in product(*(objects.get(s, ()) for s in sorts))]
    return out


def missing_constants(theory, objects: Mapping[str, Sequence[str]]) -> list:
    """The constants of ``theory`` (``"name:Sort"``) that are not among ``objects``."""
    return [f"{c.name}:{c.sort.name}" for c in getattr(theory, "constants", {}).values()
            if c.name not in objects.get(c.sort.name, ())]


def _sorts(theory) -> list:
    names = set(getattr(theory, "sorts", {}) or {})
    for f in theory.fluents.values():
        names |= {s.name for s in f.arg_sorts}
    for sorts in getattr(theory, "predicates", {}).values():
        names |= {s.name for s in sorts}
    for c in getattr(theory, "constants", {}).values():
        names.add(c.sort.name)
    return sorted(n for n in names if n not in ("Reaction", "Number"))


def objects_of_sizes(theory, sizes: Mapping[str, int], *, reserved: Iterable[str] = ()) -> Dict[str, tuple]:
    """Objects with ``sizes[S]`` elements of each sort ``S``: the constants of the
    theory of that sort first, then new names ``s1, s2, ...`` (lower-case sort name
    and position). A sort with more constants than its size gets all its constants.
    No name is repeated: a new object never takes the name of a constant or of an
    object of any sort, of a reaction of the theory, or one in ``reserved``."""
    constants: Dict[str, list] = {}
    for c in getattr(theory, "constants", {}).values():
        constants.setdefault(c.sort.name, []).append(c.name)
    taken = set(reserved) | {n for names in constants.values() for n in names}
    taken |= {r.name for rs in getattr(theory, "reactions", {}).values() for r in rs}
    out = {}
    for sort, n in sizes.items():
        names = list(constants.get(sort, []))
        k = len(names)
        while len(names) < n:
            k += 1
            name = f"{sort.lower()}{k}"
            if name not in taken:
                names.append(name)
                taken.add(name)
        out[sort] = tuple(names)
    return out


def sizes_by_total(theory, high: int, *, low: int = 1) -> Iterator[Dict[str, int]]:
    """Every assignment of a size in ``low..high`` to each sort of ``theory``, by
    increasing total size and then in lexicographic order; a sort is never smaller
    than its number of constants."""
    sorts = _sorts(theory)
    floor = {s: low for s in sorts}
    for c in getattr(theory, "constants", {}).values():
        if c.sort.name in floor:
            floor[c.sort.name] = max(floor[c.sort.name], sum(1 for d in theory.constants.values()
                                                             if d.sort.name == c.sort.name))
    ranges = [range(floor[s], max(floor[s], high) + 1) for s in sorts]
    for shape in sorted(product(*ranges), key=lambda t: (sum(t), t)):
        yield dict(zip(sorts, shape))


def _z3(p, var):
    if p is True:
        return z3.BoolVal(True)
    if p is False:
        return z3.BoolVal(False)
    tag = p[0]
    if tag == "atom":
        return var(p[1])
    if tag == "not":
        return z3.Not(_z3(p[1], var))
    parts = [_z3(q, var) for q in p[1]]
    return z3.And(parts) if tag == "and" else z3.Or(parts)


def initial_states(theory, objects: Mapping[str, Sequence[str]], *, fixed: Optional[Dict[tuple, bool]] = None,
                   extra: Iterable = (), limit: int = 10, rng: Optional[random.Random] = None,
                   p_true: float = 0.3, timeout_ms: int = 60000, deadline: Optional[float] = None,
                   exclude: Iterable[frozenset] = (), images=None, seed: int = 0) -> Iterator[frozenset]:
    """Up to ``limit`` distinct initial states over ``objects``: sets of true atoms
    that satisfy the initial and typing axioms of ``theory``, the ``fixed`` atom
    values and the ``extra`` formulas (over the same symbols). Raises
    :class:`GroundingError` when a constant of the theory is not among ``objects``.

    With ``deadline`` (a ``time.perf_counter()`` value) the search ends there: no
    query starts after it, and the time limit of each one is what is left. Fewer
    states than ``limit`` do not mean that no other exists: the solver may have
    answered unknown, or the time may have ended. The generator returns which:
    :data:`EXHAUSTED` only when the solver answered ``unsat``, else :data:`LIMIT` or
    :data:`STOPPED`.

    ``exclude``: states not to give. ``images``: a function from a state to the states
    that count as the same (its images under a renaming of the objects, say), which are
    then not given either; also applied to those in ``exclude``. ``seed``: the random seed
    of Z3 (``rng`` only chooses the atoms); 0 leaves its default."""
    missing = missing_constants(theory, objects)
    if missing:
        raise GroundingError(f"the objects lack the constants {', '.join(missing)} of the theory")
    atoms = atoms_over(theory, objects)
    names = set(theory.fluents) | set(theory.predicates)
    variables = {a: z3.Bool("|" + repr(a) + "|") for a in atoms}

    def var(key):
        if key not in variables:        # an atom outside the objects: false
            return z3.BoolVal(False)
        return variables[key]
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    if seed:
        solver.set("random_seed", seed)
    for axiom in (*theory.initial_axioms, *theory.typing_axioms, *extra):
        solver.add(_z3(ground_formula(suppress_situation(axiom), objects, names, frozenset()), var))
    for key, value in (fixed or {}).items():
        solver.add(var(key) if value else z3.Not(var(key)))

    def block(state):
        for one in {state, *(images(state) if images is not None else ())}:
            solver.add(z3.Or([z3.Not(variables[a]) if a in one else variables[a] for a in atoms]) if atoms
                       else z3.BoolVal(False))

    for state in exclude:
        block(state)

    def check():
        if deadline is not None:
            left = int(1000 * (deadline - perf_counter()))
            if left <= 0:
                return z3.unknown
            solver.set("timeout", min(timeout_ms, left))
        return solver.check()

    for _ in range(limit):
        answer = check()
        if answer != z3.sat:
            return EXHAUSTED if answer == z3.unsat else STOPPED
        if rng is not None:
            order = list(atoms)
            rng.shuffle(order)
            base = solver.num_scopes()
            solver.push()
            for a in order:
                literal = variables[a] if rng.random() < p_true else z3.Not(variables[a])
                solver.push()
                solver.add(literal)
                if check() != z3.sat:
                    solver.pop()
                    solver.add(z3.Not(literal))
            model = solver.model() if check() == z3.sat else None
            solver.pop(solver.num_scopes() - base)
            if model is None:
                return STOPPED
        else:
            model = solver.model()
        state = frozenset(a for a in atoms if z3.is_true(model.eval(variables[a], model_completion=True)))
        yield state
        block(state)
    return LIMIT
