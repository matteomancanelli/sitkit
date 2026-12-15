"""Terms of the situation calculus: object terms, arithmetic terms, actions,
situations and functional fluents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

__all__ = [
    "Sort", "NUMBER", "Term", "Var", "Const", "Func", "IntLiteral", "Plus",
    "Minus", "ActionTerm", "ActionVar", "ActionConst", "SituationTerm",
    "SituationVar", "S0", "DoTerm", "FunctionalFluentTerm",
    "SuppressedFunctionalFluent"
]


@dataclass(frozen=True)
class Sort:
    name: str


# The distinguished numeric sort. The SMT layer maps it to Z3's interpreted
# integer sort; everywhere else it is an ordinary sort.
NUMBER = Sort("Number")


@dataclass(frozen=True)
class Term:
    pass


@dataclass(frozen=True)
class Var(Term):
    name: str
    sort: Sort


@dataclass(frozen=True)
class Const(Term):
    name: str
    sort: Sort


@dataclass(frozen=True)
class Func(Term):
    name: str
    args: Tuple[Term, ...]
    result_sort: Sort


@dataclass(frozen=True)
class IntLiteral(Term):
    value: int
    sort: Sort = NUMBER


@dataclass(frozen=True)
class Plus(Term):
    left: Term
    right: Term
    result_sort: Sort = NUMBER


@dataclass(frozen=True)
class Minus(Term):
    left: Term
    right: Term
    result_sort: Sort = NUMBER


@dataclass(frozen=True)
class ActionTerm(Term):
    pass


@dataclass(frozen=True)
class ActionVar(ActionTerm):
    name: str


@dataclass(frozen=True)
class ActionConst(ActionTerm):
    name: str
    args: Tuple[Term, ...]


@dataclass(frozen=True)
class SituationTerm(Term):
    pass


@dataclass(frozen=True)
class SituationVar(SituationTerm):
    name: str


@dataclass(frozen=True)
class S0(SituationTerm):
    pass


@dataclass(frozen=True)
class DoTerm(SituationTerm):
    action: ActionTerm
    situation: SituationTerm


@dataclass(frozen=True)
class FunctionalFluentTerm(Term):
    """A functional fluent evaluated at an explicit situation."""
    name: str
    args: Tuple[Term, ...]
    situation: SituationTerm
    result_sort: Sort


@dataclass(frozen=True)
class SuppressedFunctionalFluent(Term):
    """A functional fluent with its situation argument suppressed."""
    name: str
    args: Tuple[Term, ...]
    result_sort: Sort
