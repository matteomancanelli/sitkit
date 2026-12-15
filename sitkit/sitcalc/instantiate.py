from __future__ import annotations

from .terms import ActionTerm, DoTerm, SituationTerm, Term, FunctionalFluentTerm
from .formulas import Formula, PredicateFluent
from .substitution import subst_formula
from .axioms import (
    ActionPreconditionAxiom, SuccessorStateAxiom, FunctionalSuccessorStateAxiom,
)

__all__ = [
    "instantiate_precondition_axiom", "instantiate_ssa",
    "instantiate_functional_ssa"
]


def instantiate_precondition_axiom(
    axiom: ActionPreconditionAxiom,
    action: ActionTerm,
    situation: SituationTerm
) -> Formula:
    if axiom.action.name != action.name:
        raise ValueError(f"Axiom for {axiom.action.name} cannot instantiate {action.name}")

    if len(axiom.action.params) != len(action.args):
        raise ValueError("Arity mismatch")

    sigma = {
        param: arg for param, arg in zip(axiom.action.params, action.args)
    }

    sigma[axiom.situation] = situation
    return subst_formula(axiom.rhs, sigma)


def instantiate_ssa(
    axiom: SuccessorStateAxiom,
    fluent: PredicateFluent
) -> Formula:
    if axiom.fluent.name != fluent.name:
        raise ValueError(f"SSA for {axiom.fluent.name} cannot instantiate {fluent.name}")

    if len(axiom.fluent.params) != len(fluent.args):
        raise ValueError("Arity mismatch")

    if not isinstance(fluent.situation, DoTerm):
        raise ValueError("SSA can only instantiate a fluent at situation do(a, s)")

    sigma = {
        param: arg for param, arg in zip(axiom.fluent.params, fluent.args)
    }
    sigma[axiom.action] = fluent.situation.action
    sigma[axiom.situation] = fluent.situation.situation

    return subst_formula(axiom.rhs, sigma)


def instantiate_functional_ssa(
    axiom: FunctionalSuccessorStateAxiom,
    fluent: FunctionalFluentTerm,
    value: Term,
) -> Formula:
    """Instantiate ``f(params, do(a, s)) = y <-> rhs`` at the concrete functional
    fluent ``fluent`` (which must be at a ``do`` situation) and value ``value``,
    yielding the formula characterizing ``fluent = value``."""
    if axiom.fluent.name != fluent.name:
        raise ValueError(f"Functional SSA for {axiom.fluent.name} cannot instantiate {fluent.name}")

    if len(axiom.fluent.params) != len(fluent.args):
        raise ValueError("Arity mismatch")

    if not isinstance(fluent.situation, DoTerm):
        raise ValueError("Functional SSA can only instantiate a fluent at situation do(a, s)")

    sigma = {
        param: arg for param, arg in zip(axiom.fluent.params, fluent.args)
    }
    sigma[axiom.action] = fluent.situation.action
    sigma[axiom.situation] = fluent.situation.situation
    sigma[axiom.fluent.result_var] = value

    return subst_formula(axiom.rhs, sigma)
