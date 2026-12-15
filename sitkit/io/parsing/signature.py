"""A parsing context that makes the formula/program parser *signature-aware*.

Rather than guessing from case (lower-case = variable, upper-case = constant),
every applied name is resolved by looking it up here: action, predicate fluent,
functional fluent, rigid predicate, or object function. An unknown symbol is a
hard error rather than a guess. The :class:`Signature` is normally built from a
:class:`~sitkit.sitcalc.theory.BasicActionTheory` via :meth:`from_theory`, plus
any rigid predicates / object constants declared in the YAML (the BAT itself has
no separate registry for those).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from sitkit.sitcalc.terms import Sort, Const
from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)

__all__ = ["Signature"]


@dataclass
class Signature:
    sorts: Dict[str, Sort] = field(default_factory=dict)
    default_sort: Sort | None = None

    actions: Dict[str, ActionSymbol] = field(default_factory=dict)
    fluents: Dict[str, PredicateFluentSymbol] = field(default_factory=dict)
    functional_fluents: Dict[str, FunctionalFluentSymbol] = field(default_factory=dict)
    # Rigid (situation-independent) predicates: name -> arg sorts.
    predicates: Dict[str, Tuple[Sort, ...]] = field(default_factory=dict)
    # Object constants: name -> Const.
    constants: Dict[str, Const] = field(default_factory=dict)
    # Names that denote situation variables (besides S0 / do(...)).
    situation_vars: frozenset[str] = frozenset({"s"})

    @classmethod
    def from_theory(
        cls,
        theory,
        *,
        sorts: Dict[str, Sort] | None = None,
        default_sort: Sort | None = None,
        predicates: Dict[str, Tuple[Sort, ...]] | None = None,
        constants: Dict[str, Const] | None = None,
        situation_vars: frozenset[str] | None = None,
    ) -> "Signature":
        return cls(
            sorts=dict(sorts or {}),
            default_sort=default_sort,
            actions=dict(theory.actions),
            fluents=dict(theory.fluents),
            functional_fluents=dict(theory.functional_fluents),
            predicates=dict(predicates or {}),
            constants=dict(constants or {}),
            situation_vars=situation_vars or frozenset({"s"}),
        )

    def kind(self, name: str) -> str | None:
        """Classify an *applied* name, or ``None`` if unknown."""
        if name in self.actions:
            return "action"
        if name in self.fluents:
            return "fluent"
        if name in self.functional_fluents:
            return "functional_fluent"
        if name in self.predicates:
            return "predicate"
        return None

    def is_situation_var(self, name: str) -> bool:
        return name in self.situation_vars
