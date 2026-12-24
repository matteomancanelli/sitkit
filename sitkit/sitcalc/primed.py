"""Primed copies of the fluents: a second state next to the current one.

The primed copy ``F'`` of a fluent ``F`` is a rigid predicate with the sorts of
``F``. An interpretation of the primed copies fixes a candidate state; the
formula ``Match``, ``AND_F forall y. F(y) <-> F'(y)``, holds in a situation
exactly when its state is that candidate. Regressing ``Match`` through a program
gives the transition relation of the program: a formula over the current state
(the fluents) and the next one (the primed copies).
"""
from __future__ import annotations

from typing import Iterable

from .formulas import And, Forall, Formula, Iff, Predicate, PredicateFluent, SuppressedPredicateFluent, Top
from .terms import Var
from .traversal import map_immediate_subformulas

__all__ = ["primed_name", "prime", "match_formula"]


def primed_name(name: str) -> str:
    """The name of the primed copy of the fluent ``name``."""
    return f"{name}'"


def prime(formula: Formula, fluents: Iterable[str] | None = None) -> Formula:
    """``formula`` with every fluent atom ``F(t)`` (of the fluents named in
    ``fluents``, every fluent if ``None``) replaced by the rigid atom ``F'(t)``.
    The fluents must be situation-suppressed or at a single situation, which is
    dropped."""
    names = None if fluents is None else set(fluents)
    if isinstance(formula, (SuppressedPredicateFluent, PredicateFluent)):
        if names is None or formula.name in names:
            return Predicate(primed_name(formula.name), formula.args)
        return formula
    return map_immediate_subformulas(formula, lambda f: prime(f, fluents))


def match_formula(theory) -> Formula:
    """``AND_F forall y. F(y) <-> F'(y)`` over the predicate fluents of ``theory``."""
    parts = []
    for name, symbol in sorted(theory.fluents.items()):
        ys = tuple(Var(f"y{i}", s) for i, s in enumerate(symbol.arg_sorts, 1))
        body = Iff(SuppressedPredicateFluent(name, ys), Predicate(primed_name(name), ys))
        parts.append(Forall(ys, body) if ys else body)
    if not parts:
        return Top()
    return parts[0] if len(parts) == 1 else And(tuple(parts))
