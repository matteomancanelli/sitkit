"""The quantifier prefix of formulas, up to equivalence, and the sizes it bounds.

A formula is read in negation normal form without building it: a quantifier under
an odd number of negations changes kind, and both sides of an equivalence occur
with both signs. :func:`analyse` returns, for a set of formulas (a conjunction),

* whether it is quantifier-free, existential, universal, a Boolean combination of
  existential formulas, ``exists* forall*`` or ``forall* exists*``;
* the alternations between sorts: an edge ``S1 -> S2`` for each existential
  variable of sort ``S2`` in the scope of a universal one of sort ``S1``; they are
  acyclic when no chain of edges leads from a sort back to itself;
* the terms that are neither variables nor constants (functions, numbers);
* the bound on the size of a model: for each sort, the number of ground terms of
  that sort after Skolemization, i.e. its constants and Skolem terms (one for an
  existential variable outside every universal one), and one object for a sort
  that would otherwise be empty. Finite exactly when the alternations are acyclic.

A satisfiable ``exists* forall*`` sentence without functions (EPR) has a model of at
most that size: the substructure on the witnesses and the constants.

"Up to equivalence": before the analysis, :func:`one_point` removes the
quantified variables that an equation fixes (``exists x. x = t & phi`` is
``phi[t/x]``, and ``forall x. x != t | phi`` likewise), which instantiated
successor state axioms are full of.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .formulas import (
    And, Bottom, Comparison, Eq, Exists, Forall, Formula, Iff, Implies, Not, Or, Poss, Predicate,
    PredicateFluent, SuppressedPredicateFluent, Top,
)
from .substitution import free_object_vars, subst_formula
from .terms import Const, Var

__all__ = ["Prefix", "analyse", "one_point"]

EXISTS, FORALL = "exists", "forall"


@dataclass
class Prefix:
    existential: List[Tuple[str, Tuple[str, ...]]] = field(default_factory=list)   # (sort, sorts of the enclosing universals)
    universal: List[Tuple[str, Tuple[str, ...]]] = field(default_factory=list)     # (sort, sorts of the enclosing existentials)
    constants: Dict[str, Set[str]] = field(default_factory=dict)
    sorts: Set[str] = field(default_factory=set)
    non_terms: List[str] = field(default_factory=list)                            # what is not a variable or constant

    @property
    def quantifier_free(self) -> bool:
        return not self.existential and not self.universal

    @property
    def is_existential(self) -> bool:
        return not self.universal

    @property
    def is_universal(self) -> bool:
        return not self.existential

    @property
    def exists_forall(self) -> bool:
        """``exists* forall*``: no existential in the scope of a universal."""
        return all(not outer for _, outer in self.existential)

    @property
    def forall_exists(self) -> bool:
        """``forall* exists*``: no universal in the scope of an existential."""
        return all(not outer for _, outer in self.universal)

    @property
    def boolean_existential(self) -> bool:
        """A Boolean combination of existential formulas: no alternation at all."""
        return self.exists_forall and self.forall_exists

    @property
    def edges(self) -> FrozenSet[Tuple[str, str]]:
        return frozenset((s1, s2) for s2, outer in self.existential for s1 in outer)

    @property
    def acyclic(self) -> bool:
        graph: Dict[str, Set[str]] = {}
        for a, b in self.edges:
            graph.setdefault(a, set()).add(b)
        state: Dict[str, int] = {}

        def cyclic(node) -> bool:
            state[node] = 1
            for nxt in graph.get(node, ()):
                if state.get(nxt) == 1 or (state.get(nxt) is None and cyclic(nxt)):
                    return True
            state[node] = 2
            return False
        return not any(state.get(n) is None and cyclic(n) for n in list(graph))

    @property
    def epr(self) -> bool:
        return self.exists_forall and not self.non_terms

    def bound(self) -> Optional[Dict[str, int]]:
        """Ground terms per sort after Skolemization (at least one per sort);
        ``None`` if the alternations are cyclic or a term is not a variable or constant."""
        if self.non_terms or not self.acyclic:
            return None
        count: Dict[str, int] = {}
        pending = set(self.sorts) | {s for s, _ in self.existential} | set(self.constants)

        def size(sort) -> int:
            if sort in count:
                return count[sort]
            n = len(self.constants.get(sort, ()))
            for s, outer in self.existential:
                if s == sort:
                    product = 1
                    for o in outer:
                        product *= size(o)
                    n += product
            count[sort] = max(n, 1)
            return count[sort]
        for sort in sorted(pending):
            size(sort)
        return dict(sorted(count.items()))


def analyse(formulas: Iterable[Formula]) -> Prefix:
    """The prefix of the conjunction of ``formulas`` (free variables count as
    constants), after :func:`one_point`."""
    out = Prefix()
    for f in formulas:
        _walk(one_point(f), True, (), out, frozenset())
    return out


def _flat(f, cls):
    if isinstance(f, cls):
        return [c for p in f.parts for c in _flat(p, cls)]
    return [f]


def _fixing(parts, variables, negated: bool):
    """An equation (or, ``negated``, a negated one) among ``parts`` that fixes one
    of ``variables`` to a term without it: ``(index, var, term)``."""
    for i, p in enumerate(parts):
        eq = p.body if negated and isinstance(p, Not) else (p if not negated else None)
        if not isinstance(eq, Eq):
            continue
        for v, t in ((eq.left, eq.right), (eq.right, eq.left)):
            if v in variables and v != t and (not isinstance(t, Var) or t not in (v,)):
                if isinstance(t, (Var, Const)):
                    return i, v, t
    return None


def one_point(f: Formula) -> Formula:
    """``f`` without the quantified variables fixed by an equation (one-point rule)."""
    if isinstance(f, Not):
        return Not(one_point(f.body))
    if isinstance(f, And):
        return And(tuple(one_point(p) for p in f.parts))
    if isinstance(f, Or):
        return Or(tuple(one_point(p) for p in f.parts))
    if isinstance(f, Implies):
        return one_point(Or((Not(f.left), f.right)))
    if isinstance(f, Iff):
        return Iff(one_point(f.left), one_point(f.right))
    if isinstance(f, (Exists, Forall)):
        variables = list(f.vars)
        body = one_point(f.body)
        exists = isinstance(f, Exists)
        while variables:
            parts = _flat(body, And if exists else Or)
            found = _fixing(parts, set(variables), negated=not exists)
            if found is None:
                break
            i, v, t = found
            if isinstance(t, Var) and t in set(variables) and t == v:
                break
            rest = parts[:i] + parts[i + 1:]
            body = subst_formula((And if exists else Or)(tuple(rest)) if rest else
                                 (Top() if exists else Bottom()), {v: t})
            variables.remove(v)
        if not variables:
            return body
        return (Exists if exists else Forall)(tuple(variables), body)
    return f


def _term(t, out: Prefix, bound) -> None:
    if isinstance(t, Var):
        out.sorts.add(t.sort.name)
        if t not in bound:      # a free variable is a constant of the query
            out.constants.setdefault(t.sort.name, set()).add("?" + t.name)
    elif isinstance(t, Const):
        out.sorts.add(t.sort.name)
        out.constants.setdefault(t.sort.name, set()).add(t.name)
    else:
        out.non_terms.append(type(t).__name__)


def _walk(f, positive: bool, outer: Tuple[Tuple[str, str], ...], out: Prefix, bound) -> None:
    if isinstance(f, (Top, Bottom)):
        return
    if isinstance(f, (Predicate, SuppressedPredicateFluent, PredicateFluent)):
        for a in f.args:
            _term(a, out, bound)
        return
    if isinstance(f, Eq):
        _term(f.left, out, bound)
        _term(f.right, out, bound)
        return
    if isinstance(f, (Comparison, Poss)):
        out.non_terms.append(type(f).__name__)
        return
    if isinstance(f, Not):
        _walk(f.body, not positive, outer, out, bound)
        return
    if isinstance(f, (And, Or)):
        for p in f.parts:
            _walk(p, positive, outer, out, bound)
        return
    if isinstance(f, Implies):
        _walk(f.left, not positive, outer, out, bound)
        _walk(f.right, positive, outer, out, bound)
        return
    if isinstance(f, Iff):
        for side in (f.left, f.right):
            _walk(side, True, outer, out, bound)
            _walk(side, False, outer, out, bound)
        return
    if isinstance(f, (Exists, Forall)):
        kind = EXISTS if isinstance(f, Exists) == positive else FORALL
        for v in f.vars:
            out.sorts.add(v.sort.name)
            if kind == EXISTS:
                out.existential.append((v.sort.name, tuple(s for k, s in outer if k == FORALL)))
            else:
                out.universal.append((v.sort.name, tuple(s for k, s in outer if k == EXISTS)))
        inner = outer + tuple((kind, v.sort.name) for v in f.vars)
        _walk(f.body, positive, inner, out, bound | frozenset(f.vars))
        return
    out.non_terms.append(type(f).__name__)
