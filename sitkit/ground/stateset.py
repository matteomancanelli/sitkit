"""Finite sets of states over one set of objects, for evaluating many candidate
invariants at once.

The states are numbered; each ground atom is a Python integer whose bit ``i`` is
set when the atom is true in state ``i``. A candidate (:mod:`sitkit.sitcalc.clauses`)
is true in every state when, for each assignment of its universal variables, the
disjunction of its literals (an OR of integers) has every bit set.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, Mapping, Sequence

from ..sitcalc.clauses import EQ, Candidate

__all__ = ["StateSet"]


class StateSet:
    """``states``: sets of true atoms ``(name, arg, ...)`` over ``objects``;
    ``rigid``: atoms true in all of them."""

    def __init__(self, objects: Mapping[str, Sequence[str]], states: Iterable[frozenset],
                 rigid: Iterable[tuple] = ()):
        self.objects = {s: tuple(v) for s, v in objects.items()}
        self.states = [frozenset(s) for s in states]
        self.size = len(self.states)
        self.full = (1 << self.size) - 1
        masks: Dict[tuple, int] = {}
        for i, state in enumerate(self.states):
            bit = 1 << i
            for atom in state:
                masks[atom] = masks.get(atom, 0) | bit
        for atom in rigid:
            masks[atom] = self.full
        self.masks = masks

    def _value(self, term, env):
        return term[2] if term[0] == "c" else env[term]

    def _literal(self, lit, env) -> int:
        positive, symbol, args = lit
        values = tuple(self._value(t, env) for t in args)
        if symbol == EQ:
            m = self.full if values[0] == values[1] else 0
        else:
            m = self.masks.get((symbol, *values), 0)
        return m if positive else self.full ^ m

    def _assignments(self, variables):
        pools = [self.objects.get(v[1], ()) for v in variables]
        for values in product(*pools):
            yield dict(zip(variables, values))

    def true_mask(self, c: Candidate) -> int:
        """The states (bits) where ``c`` holds."""
        xs = c.variables("x")
        ys = c.variables("y")
        if c.kind == "exists":
            out = 0
            for env in self._assignments(ys):
                m = self.full
                for l in c.existential:
                    m &= self._literal(l, env)
                    if not m:
                        break
                out |= m
                if out == self.full:
                    break
            return out
        out = self.full
        for env in self._assignments(xs):
            m = 0
            for l in c.universal:
                m |= self._literal(l, env)
                if m == self.full:
                    break
            if c.kind == "forall_exists" and m != self.full:
                for env2 in self._assignments(ys):
                    e = {**env, **env2}
                    d = self.full
                    for l in c.existential:
                        d &= self._literal(l, e)
                        if not d:
                            break
                    m |= d
                    if m == self.full:
                        break
            out &= m
            if not out:
                break
        return out

    def holds_everywhere(self, c: Candidate) -> bool:
        """Is ``c`` true in every state of the set? Raises ``ValueError`` when a
        constant of ``c`` is not among the objects."""
        for _, _, args in c.universal + c.existential:
            for t in args:
                if t[0] == "c" and t[2] not in self.objects.get(t[1], ()):
                    raise ValueError(f"the constant {t[2]} of sort {t[1]} is not among the objects")
        return self.true_mask(c) == self.full
