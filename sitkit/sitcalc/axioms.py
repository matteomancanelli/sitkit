from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .formulas import *
from .terms import *

__all__ = [
    "ActionPattern", "PredicateFluentPattern", "FunctionalFluentPattern",
    "ActionPreconditionAxiom", "AgentPreconditionAxiom", "SuccessorStateAxiom", "EffectAxiom",
    "FunctionalSuccessorStateAxiom", "FunctionalEffectAxiom"
]


@dataclass(frozen=True)
class ActionPattern:
    """The head ``name(params)`` of an action, used as an axiom template."""
    name: str
    params: Tuple[Var, ...]

    def as_term(self) -> ActionConst:
        return ActionConst(self.name, self.params)


@dataclass(frozen=True)
class PredicateFluentPattern:
    """The head ``name(params)`` of a fluent (a fluent atom schema).

    It carries no situation: where the fluent is evaluated is fixed by the axiom
    that uses it (e.g. a successor state axiom evaluates it at ``do(action, situation)``),
    so the situation cannot disagree with the axiom by construction.
    """
    name: str
    params: Tuple[Var, ...]


@dataclass(frozen=True)
class FunctionalFluentPattern:
    """The head ``name(params)`` of a functional fluent, plus a distinguished
    ``result_var`` ``y`` standing for the fluent's value (``f(params) = y``).

    Similarly to `PredicateFluentPattern`, it carries no situation"""
    name: str
    params: Tuple[Var, ...]
    result_var: Var
    result_sort: Sort


@dataclass(frozen=True)
class ActionPreconditionAxiom:
    action: ActionPattern
    situation: SituationVar
    rhs: Formula


@dataclass(frozen=True)
class AgentPreconditionAxiom:
    """``Poss_ag(A(x), s) <-> rhs`` for an action ``A(x, e)`` with reactions: when
    the agent can do ``A(x)``, whatever the reaction. ``action`` has the agent
    parameters ``x`` only, so ``rhs`` cannot mention the reaction ``e``."""
    action: ActionPattern
    situation: SituationVar
    rhs: Formula


@dataclass(frozen=True)
class SuccessorStateAxiom:
    fluent: PredicateFluentPattern
    action: ActionVar
    situation: SituationVar
    rhs: Formula

    def lhs(self) -> PredicateFluent:
        """The left-hand side atom ``F(params, do(action, situation))``."""
        return PredicateFluent(
            name=self.fluent.name,
            args=self.fluent.params,
            situation=DoTerm(self.action, self.situation),
        )


@dataclass(frozen=True)
class EffectAxiom:
    positive: bool
    action: ActionPattern
    fluent: PredicateFluentPattern
    situation: SituationVar
    condition: Formula

    def lhs(self) -> PredicateFluent:
        """The left-hand side atom ``F(params, do(action, situation))``."""
        return PredicateFluent(
            name=self.fluent.name,
            args=self.fluent.params,
            situation=DoTerm(self.action.as_term(), self.situation),
        )


@dataclass(frozen=True)
class FunctionalSuccessorStateAxiom:
    fluent: FunctionalFluentPattern
    action: ActionVar
    situation: SituationVar
    rhs: Formula

    def lhs(self) -> Formula:
        from .formulas import Eq
        ff = FunctionalFluentTerm(
            name=self.fluent.name,
            args=self.fluent.params,
            situation=DoTerm(self.action, self.situation),
            result_sort=self.fluent.result_sort,
        )
        return Eq(ff, self.fluent.result_var)


@dataclass(frozen=True)
class FunctionalEffectAxiom:
    action: ActionPattern
    fluent: FunctionalFluentPattern
    situation: SituationVar
    condition: Formula
    value: Term

    def lhs(self) -> Formula:
        from .formulas import Eq
        ff = FunctionalFluentTerm(
            name=self.fluent.name,
            args=self.fluent.params,
            situation=DoTerm(self.action.as_term(), self.situation),
            result_sort=self.fluent.result_sort,
        )
        return Eq(ff, self.value)
