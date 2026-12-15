"""Generic structural traversal of the term/formula AST.

This module encodes the *child structure* of the AST in one place, so that
operations which are plain structural recursions (suppress/restore situation,
uniform/suppressed predicates, refinement-mapping application, free-variable
analysis) don't each re-implement the connective/quantifier ladder. Operations
whose logic is genuinely node-specific (capture-avoiding substitution, Boolean
simplification, regression, pretty-printing) stay hand-written.

Quantifiers (`Forall`/`Exists`) bind object variables only, by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Tuple

from .terms import *
from .formulas import *

__all__ = [
    "immediate_subterms", "immediate_subformulas", "immediate_terms",
    "map_immediate_subterms", "map_immediate_terms",
    "map_immediate_subformulas", "FreeVars", "free_variables_term",
    "free_variables"
]


def immediate_subterms(term: Term) -> Tuple[Term, ...]:
    """The immediate sub-terms of ``term`` (empty for leaves)."""
    if isinstance(term, (ActionConst, Func, SuppressedFunctionalFluent)):
        return term.args
    if isinstance(term, FunctionalFluentTerm):
        return (*term.args, term.situation)
    if isinstance(term, (Plus, Minus)):
        return (term.left, term.right)
    if isinstance(term, DoTerm):
        return (term.action, term.situation)
    return ()


def immediate_subformulas(formula: Formula) -> Tuple[Formula, ...]:
    """The immediate sub-formulas of ``formula`` (empty for atoms)."""
    if isinstance(formula, Not):
        return (formula.body,)
    if isinstance(formula, (And, Or)):
        return formula.parts
    if isinstance(formula, (Implies, Iff)):
        return (formula.left, formula.right)
    if isinstance(formula, (Forall, Exists)):
        return (formula.body,)
    return ()


def immediate_terms(formula: Formula) -> Tuple[Term, ...]:
    """The terms occurring directly in ``formula`` (atom arguments / situations)."""
    if isinstance(formula, (Predicate, SuppressedPredicateFluent)):
        return formula.args
    if isinstance(formula, PredicateFluent):
        return (*formula.args, formula.situation)
    if isinstance(formula, Poss):
        return (formula.action, formula.situation)
    if isinstance(formula, (Eq, Comparison)):
        return (formula.left, formula.right)
    return ()


def map_immediate_subterms(term: Term, fn: Callable[[Term], Term]) -> Term:
    """Rebuild ``term`` with ``fn`` applied to each immediate sub-term.

    Leaves (no sub-terms) are returned unchanged. This is the single
    structural-recursion step for homomorphic term transformations (used by
    situation suppress/restore, which must descend into functional fluents)."""
    if isinstance(term, ActionConst):
        return ActionConst(term.name, tuple(fn(a) for a in term.args))
    if isinstance(term, Func):
        return Func(term.name, tuple(fn(a) for a in term.args), term.result_sort)
    if isinstance(term, SuppressedFunctionalFluent):
        return SuppressedFunctionalFluent(term.name, tuple(fn(a) for a in term.args), term.result_sort)
    if isinstance(term, FunctionalFluentTerm):
        return FunctionalFluentTerm(
            term.name, tuple(fn(a) for a in term.args), fn(term.situation), term.result_sort
        )
    if isinstance(term, Plus):
        return Plus(fn(term.left), fn(term.right))
    if isinstance(term, Minus):
        return Minus(fn(term.left), fn(term.right))
    if isinstance(term, DoTerm):
        return DoTerm(fn(term.action), fn(term.situation))
    return term


def map_immediate_terms(formula: Formula, fn: Callable[[Term], Term]) -> Formula:
    """Rebuild ``formula``'s atom terms with ``fn`` (sub-formulas untouched).

    Only the *atom* nodes carry terms directly; connectives/quantifiers have no
    terms of their own, so they are returned unchanged."""
    if isinstance(formula, Predicate):
        return Predicate(formula.name, tuple(fn(a) for a in formula.args))
    if isinstance(formula, SuppressedPredicateFluent):
        return SuppressedPredicateFluent(formula.name, tuple(fn(a) for a in formula.args))
    if isinstance(formula, PredicateFluent):
        return PredicateFluent(formula.name, tuple(fn(a) for a in formula.args), fn(formula.situation))
    if isinstance(formula, Poss):
        return Poss(fn(formula.action), fn(formula.situation))
    if isinstance(formula, Eq):
        return Eq(fn(formula.left), fn(formula.right))
    if isinstance(formula, Comparison):
        return Comparison(formula.op, fn(formula.left), fn(formula.right))
    return formula


def map_immediate_subformulas(formula: Formula, fn: Callable[[Formula], Formula]) -> Formula:
    """Rebuild ``formula`` with ``fn`` applied to each immediate sub-formula.

    Atoms (no sub-formulas) are returned unchanged; binders keep their bound
    variables. This is the single structural-recursion step for homomorphic
    formula transformations."""
    if isinstance(formula, Not):
        return Not(fn(formula.body))
    if isinstance(formula, And):
        return And(tuple(fn(p) for p in formula.parts))
    if isinstance(formula, Or):
        return Or(tuple(fn(p) for p in formula.parts))
    if isinstance(formula, Implies):
        return Implies(fn(formula.left), fn(formula.right))
    if isinstance(formula, Iff):
        return Iff(fn(formula.left), fn(formula.right))
    if isinstance(formula, Forall):
        return Forall(formula.vars, fn(formula.body))
    if isinstance(formula, Exists):
        return Exists(formula.vars, fn(formula.body))
    return formula


@dataclass(frozen=True)
class FreeVars:
    objects: FrozenSet[Var] = field(default_factory=frozenset)
    situations: FrozenSet[SituationVar] = field(default_factory=frozenset)
    actions: FrozenSet[ActionVar] = field(default_factory=frozenset)

    def __or__(self, other: "FreeVars") -> "FreeVars":
        return FreeVars(
            self.objects | other.objects,
            self.situations | other.situations,
            self.actions | other.actions,
        )


_EMPTY = FreeVars()


def free_variables_term(term: Term) -> FreeVars:
    if isinstance(term, Var):
        return FreeVars(objects=frozenset({term}))
    if isinstance(term, SituationVar):
        return FreeVars(situations=frozenset({term}))
    if isinstance(term, ActionVar):
        return FreeVars(actions=frozenset({term}))
    if isinstance(term, (Const, S0)):
        return _EMPTY
    out = _EMPTY
    for sub in immediate_subterms(term):
        out = out | free_variables_term(sub)
    return out


def free_variables(formula: Formula) -> FreeVars:
    if isinstance(formula, (Forall, Exists)):
        inner = free_variables(formula.body)
        bound = set(formula.vars)
        return FreeVars(inner.objects - bound, inner.situations, inner.actions)

    out = _EMPTY
    for t in immediate_terms(formula):
        out = out | free_variables_term(t)
    for sub in immediate_subformulas(formula):
        out = out | free_variables(sub)
    return out
