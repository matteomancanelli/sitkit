"""Initial states of a theory over given objects, found with a SAT solver.

:func:`initial_states` yields distinct sets of true atoms (fluents and rigid
predicates) that satisfy the initial and typing axioms of a theory over the
objects given, and the atoms fixed by the caller; random ones when ``rng`` is
given (each atom fixed to a random value in random order, when consistent),
otherwise in the order the solver finds them. Each one is excluded before the
next is searched, so none repeats.
"""
from __future__ import annotations

import random
from itertools import product
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence

import z3

from ..sitcalc.situation_ops import suppress_situation
from .props import ground_formula

__all__ = ["atoms_over", "initial_states"]


def atoms_over(theory, objects: Mapping[str, Sequence[str]]) -> list:
    """Every fluent and rigid atom of ``theory`` over ``objects``."""
    out = []
    symbols = {name: [s.name for s in f.arg_sorts] for name, f in theory.fluents.items()}
    symbols.update({name: [s.name for s in sorts] for name, sorts in theory.predicates.items()})
    for name, sorts in sorted(symbols.items()):
        out += [(name, *args) for args in product(*(objects.get(s, ()) for s in sorts))]
    return out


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
                   p_true: float = 0.3, timeout_ms: int = 60000) -> Iterator[frozenset]:
    """Up to ``limit`` distinct initial states over ``objects``: sets of true atoms
    that satisfy the initial and typing axioms of ``theory``, the ``fixed`` atom
    values and the ``extra`` formulas (over the same symbols)."""
    atoms = atoms_over(theory, objects)
    names = set(theory.fluents) | set(theory.predicates)
    variables = {a: z3.Bool("|" + repr(a) + "|") for a in atoms}

    def var(key):
        if key not in variables:        # an atom outside the objects: false
            return z3.BoolVal(False)
        return variables[key]
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    for axiom in (*theory.initial_axioms, *theory.typing_axioms, *extra):
        solver.add(_z3(ground_formula(suppress_situation(axiom), objects, names, frozenset()), var))
    for key, value in (fixed or {}).items():
        solver.add(var(key) if value else z3.Not(var(key)))
    for _ in range(limit):
        if solver.check() != z3.sat:
            return
        if rng is not None:
            order = list(atoms)
            rng.shuffle(order)
            base = solver.num_scopes()
            solver.push()
            for a in order:
                literal = variables[a] if rng.random() < p_true else z3.Not(variables[a])
                solver.push()
                solver.add(literal)
                if solver.check() != z3.sat:
                    solver.pop()
                    solver.add(z3.Not(literal))
            model = solver.model() if solver.check() == z3.sat else None
            solver.pop(solver.num_scopes() - base)
            if model is None:
                return
        else:
            model = solver.model()
        state = frozenset(a for a in atoms if z3.is_true(model.eval(variables[a], model_completion=True)))
        yield state
        solver.add(z3.Or([z3.Not(variables[a]) if a in state else variables[a] for a in atoms]) if atoms
                   else z3.BoolVal(False))
