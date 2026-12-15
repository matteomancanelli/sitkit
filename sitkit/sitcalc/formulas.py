from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .terms import *

__all__ = [
    "Formula", "Top", "Bottom", "Predicate", "SuppressedPredicateFluent",
    "PredicateFluent", "Poss", "Eq", "Comparison", "Not", "And", "Or",
    "Implies", "Iff", "Forall", "Exists"
]


@dataclass(frozen=True)
class Formula:
    pass


@dataclass(frozen=True)
class Top(Formula):
    pass


@dataclass(frozen=True)
class Bottom(Formula):
    pass


@dataclass(frozen=True)
class Predicate(Formula):
    name: str
    args: Tuple[Term, ...]


@dataclass(frozen=True)
class SuppressedPredicateFluent(Formula):
    name: str
    args: Tuple[Term, ...]


@dataclass(frozen=True)
class PredicateFluent(Formula):
    name: str
    args: Tuple[Term, ...]
    situation: SituationTerm


@dataclass(frozen=True)
class Poss(Formula):
    action: ActionTerm
    situation: SituationTerm


@dataclass(frozen=True)
class Eq(Formula):
    left: Term
    right: Term


@dataclass(frozen=True)
class Comparison(Formula):
    """An order atom over numeric terms: ``left op right``.
    ``op`` is one of ``"<"``, ``"<="``, ``">"``, ``">="``."""
    op: str
    left: Term
    right: Term


@dataclass(frozen=True)
class Not(Formula):
    body: Formula


@dataclass(frozen=True)
class And(Formula):
    parts: Tuple[Formula, ...]


@dataclass(frozen=True)
class Or(Formula):
    parts: Tuple[Formula, ...]


@dataclass(frozen=True)
class Implies(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class Iff(Formula):
    left: Formula
    right: Formula


@dataclass(frozen=True)
class Forall(Formula):
    vars: Tuple[Var, ...]
    body: Formula


@dataclass(frozen=True)
class Exists(Formula):
    vars: Tuple[Var, ...]
    body: Formula
