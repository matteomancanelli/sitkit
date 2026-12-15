"""Error reporting, the validation context and helpers shared by the checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.terms import *

__all__ = [
    "ValidationError", "format_errors", "ValidationContext",
    "check_arity", "check_duplicate_names",
    "check_distinct_vars", "check_sort_compatibility", "infer_term_sort"
]


@dataclass(frozen=True)
class ValidationError:
    kind: str
    message: str
    location: Optional[str] = None

    def __str__(self) -> str:
        if self.location:
            return f"[{self.kind}] {self.location}: {self.message}"
        return f"[{self.kind}] {self.message}"

def format_errors(errors: List[ValidationError]) -> str:
    return "\n".join(str(err) for err in errors)


@dataclass(frozen=True)
class ValidationContext:
    object_vars: Dict[Var, Sort] = field(default_factory=dict)
    situation_vars: Set[SituationVar] = field(default_factory=set)
    action_vars: Set[ActionVar] = field(default_factory=set)


def check_arity(expected: int, actual: int, what: str, location: str) -> List[ValidationError]:
    if expected != actual:
        return [
            ValidationError(
                kind="arity",
                location=location,
                message=f"{what} expects arity {expected}, got {actual}.",
            )
        ]
    return []


def check_duplicate_names(symbols: Iterable[str], what: str, location: str) -> List[ValidationError]:
    seen: Set[str] = set()
    errs: List[ValidationError] = []
    for name in symbols:
        if name in seen:
            errs.append(
                ValidationError(
                    kind="duplicate",
                    location=location,
                    message=f"Duplicate {what} name '{name}'.",
                )
            )
        seen.add(name)
    return errs


def check_distinct_vars(vars_: Iterable[Var], what: str, location: str) -> List[ValidationError]:
    vars_list = list(vars_)
    if len(set(vars_list)) != len(vars_list):
        return [
            ValidationError(
                kind="duplicate-variable",
                location=location,
                message=f"{what} contains duplicated variables.",
            )
        ]
    return []


def check_sort_compatibility(
    expected: Sort,
    actual: Optional[Sort],
    location: str,
    what: str,
) -> List[ValidationError]:
    if actual is None:
        return []
    if expected != actual:
        return [
            ValidationError(
                kind="sort",
                location=location,
                message=f"{what} expects sort '{expected.name}', got '{actual.name}'.",
            )
        ]
    return []


def infer_term_sort(
    term: Term,
    ctx: ValidationContext,
) -> Optional[Sort]:
    if isinstance(term, Var):
        return ctx.object_vars.get(term, term.sort)
    if isinstance(term, Const):
        return term.sort
    if isinstance(term, Func):
        return term.result_sort
    if isinstance(term, IntLiteral):
        return term.sort
    if isinstance(term, (Plus, Minus)):
        return term.result_sort
    if isinstance(term, (FunctionalFluentTerm, SuppressedFunctionalFluent)):
        return term.result_sort
    return None
