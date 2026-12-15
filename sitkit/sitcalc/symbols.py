from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .terms import Sort

__all__ = ["PredicateFluentSymbol", "FunctionalFluentSymbol", "ActionSymbol"]


@dataclass(frozen=True)
class PredicateFluentSymbol:
    name: str
    arg_sorts: Tuple[Sort, ...]


@dataclass(frozen=True)
class FunctionalFluentSymbol:
    name: str
    arg_sorts: Tuple[Sort, ...]
    result_sort: Sort


@dataclass(frozen=True)
class ActionSymbol:
    name: str
    arg_sorts: Tuple[Sort, ...]
