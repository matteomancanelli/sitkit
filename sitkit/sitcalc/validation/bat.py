"""Validation of a whole basic action theory."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.terms import *
from sitkit.sitcalc.traversal import free_variables
from sitkit.sitcalc.validation.common import (
    ValidationContext, ValidationError, check_duplicate_names,
)
from sitkit.sitcalc.validation.expressions import validate_formula
from sitkit.sitcalc.validation.axioms import (
    validate_effect_axiom, validate_functional_effect_axiom, validate_functional_ssa,
    validate_precondition_axiom, validate_ssa,
)

if TYPE_CHECKING:
    from sitkit.sitcalc.theory import BasicActionTheory

__all__ = ["validate_bat"]


def validate_bat(theory: BasicActionTheory) -> List[ValidationError]:
    errs: List[ValidationError] = []

    errs.extend(check_duplicate_names(theory.actions.keys(), "action", "theory.actions"))
    errs.extend(check_duplicate_names(theory.fluents.keys(), "fluent", "theory.fluents"))

    # Initial axioms and state constraints should normally be uniform in S0.
    for i, formula in enumerate(theory.initial_axioms):
        errs.extend(
            validate_formula(
                formula,
                theory,
                ValidationContext(),
                uniform_in=S0(),
                location=f"initial_axioms[{i}]",
            )
        )

    for i, formula in enumerate(getattr(theory, "typing_axioms", [])):
        free_sit = free_variables(formula).situations
        errs.extend(
            validate_formula(
                formula,
                theory,
                ValidationContext(situation_vars=set(free_sit)),
                location=f"typing_axioms[{i}]",
            )
        )

    for i, formula in enumerate(theory.state_constraints):
        # A state constraint is `forall s. S0 <= s -> phi[s]`: its object variables
        # must be bound, but it may carry a single free situation variable (the s
        # it is uniform in), which `suppress_situation` later removes for the SMT
        # core. Allow exactly the situation variables it actually mentions.
        free_sit = free_variables(formula).situations
        errs.extend(
            validate_formula(
                formula,
                theory,
                ValidationContext(situation_vars=set(free_sit)),
                location=f"state_constraints[{i}]",
            )
        )

    for action_name, axiom in theory.precondition_axioms.items():
        errs.extend(validate_precondition_axiom(axiom, theory, f"precondition_axioms[{action_name}]"))

    for fluent_name, axiom in theory.successor_state_axioms.items():
        errs.extend(validate_ssa(axiom, theory, f"successor_state_axioms[{fluent_name}]"))

    for fluent_name, axiom in theory.functional_ssas.items():
        errs.extend(validate_functional_ssa(axiom, theory, f"functional_ssas[{fluent_name}]"))

    # Effect axioms are the intermediate representation the abstraction operations
    # synthesize before deriving successor state axioms, so they are validated too.
    for i, eff in enumerate(theory.effect_axioms):
        errs.extend(validate_effect_axiom(eff, theory, f"effect_axioms[{i}]"))

    for i, feff in enumerate(theory.functional_effect_axioms):
        errs.extend(
            validate_functional_effect_axiom(feff, theory, f"functional_effect_axioms[{i}]")
        )

    # Coverage / consistency checks
    for action_name in theory.actions:
        if action_name not in theory.precondition_axioms:
            errs.append(
                ValidationError(
                    kind="missing-precondition-axiom",
                    location="theory.precondition_axioms",
                    message=f"Missing precondition axiom for action '{action_name}'.",
                )
            )

    for fluent_name in theory.fluents:
        if fluent_name not in theory.successor_state_axioms:
            errs.append(
                ValidationError(
                    kind="missing-ssa",
                    location="theory.successor_state_axioms",
                    message=f"Missing successor state axiom for fluent '{fluent_name}'.",
                )
            )

    for fluent_name in theory.functional_fluents:
        if fluent_name not in theory.functional_ssas:
            errs.append(
                ValidationError(
                    kind="missing-functional-ssa",
                    location="theory.functional_ssas",
                    message=f"Missing functional successor state axiom for fluent '{fluent_name}'.",
                )
            )

    for action_name in theory.precondition_axioms:
        if action_name not in theory.actions:
            errs.append(
                ValidationError(
                    kind="orphan-precondition-axiom",
                    location="theory.precondition_axioms",
                    message=f"Precondition axiom provided for unknown action '{action_name}'.",
                )
            )

    for fluent_name in theory.successor_state_axioms:
        if fluent_name not in theory.fluents:
            errs.append(
                ValidationError(
                    kind="orphan-ssa",
                    location="theory.successor_state_axioms",
                    message=f"SSA provided for unknown fluent '{fluent_name}'.",
                )
            )

    return errs
