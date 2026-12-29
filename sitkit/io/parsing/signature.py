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

from sitkit.sitcalc.terms import NUMBER, Sort, Const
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
    # Names of whole sorts, used as unary predicates: ``car(x)`` is true for every x of
    # the sort. A symbol of the theory with the same name comes first.
    whole_sorts: Dict[str, Sort] = field(default_factory=dict)
    # Names that denote situation variables (besides S0 / do(...)).
    situation_vars: frozenset[str] = frozenset({"s"})
    # Whether formulas may use the sort Number, integers, order and arithmetic.
    numbers: bool = True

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
        agent: bool = False,
    ) -> "Signature":
        """The signature of ``theory``.

        Sorts, the default sort, rigid predicates and constants not given here
        are taken from the vocabulary the theory declares, if any. For a
        nondeterministic theory, the sort ``Reaction`` and the reaction constants
        are added; with ``agent=True`` they are not, and an action with reactions
        has the arity of the agent action, without the reaction (the signature
        of programs over agent actions).

        A theory that declares its sorts without ``Number`` (one read with
        ``load_theory(..., numbers=False)``) has a signature without numbers:
        every use of them in a formula or a program is a parse error."""
        sorts = dict(theory.sorts if sorts is None else sorts)
        constants = dict(theory.constants if constants is None else constants)
        actions = dict(theory.actions)
        reactions = getattr(theory, "reactions", {})
        if reactions and not agent:
            from sitkit.sitcalc.ndbat import REACTION
            sorts[REACTION.name] = REACTION
            constants.update(theory.reaction_constants())
        if reactions and agent:
            for name in reactions:
                actions[name] = ActionSymbol(name, theory.agent_arg_sorts(name))
        return cls(
            sorts=sorts,
            default_sort=theory.default_sort if default_sort is None else default_sort,
            actions=actions,
            fluents=dict(theory.fluents),
            functional_fluents=dict(theory.functional_fluents),
            predicates=dict(theory.predicates if predicates is None else predicates),
            constants=constants,
            situation_vars=situation_vars or frozenset({"s"}),
            numbers=not theory.sorts or NUMBER.name in theory.sorts,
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
