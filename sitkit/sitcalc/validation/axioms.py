"""Validation of action and fluent patterns and of the axioms of a theory."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.terms import *
from sitkit.sitcalc.traversal import free_variables, free_variables_term
from sitkit.sitcalc.validation.common import (
    ValidationContext, ValidationError, check_arity, check_distinct_vars,
    check_sort_compatibility,
)
from sitkit.sitcalc.validation.expressions import validate_formula, validate_term

if TYPE_CHECKING:
    from sitkit.sitcalc.theory import BasicActionTheory

__all__ = [
    "validate_action_pattern", "validate_fluent_pattern",
    "validate_functional_ssa", "validate_precondition_axiom", "validate_ssa",
    "validate_effect_axiom", "validate_functional_effect_axiom"
]


def validate_action_pattern(
    pattern: ActionPattern,
    theory: BasicActionTheory,
    location: str = "action-pattern",
) -> List[ValidationError]:
    errs: List[ValidationError] = []
    symbol = theory.actions.get(pattern.name)

    if symbol is None:
        errs.append(
            ValidationError(
                kind="unknown-action",
                location=location,
                message=f"Unknown action symbol '{pattern.name}'.",
            )
        )
        return errs

    errs.extend(check_arity(len(symbol.arg_sorts), len(pattern.params), f"action '{pattern.name}'", location))
    errs.extend(check_distinct_vars(pattern.params, "action parameters", location))

    for i, (param, expected_sort) in enumerate(zip(pattern.params, symbol.arg_sorts)):
        errs.extend(check_sort_compatibility(expected_sort, param.sort, f"{location}.params[{i}]", "action parameter"))

    return errs


def validate_fluent_pattern(
    pattern: PredicateFluentPattern,
    theory: BasicActionTheory,
    *,
    location: str = "fluent-pattern",
) -> List[ValidationError]:
    errs: List[ValidationError] = []
    symbol = theory.fluents.get(pattern.name)

    if symbol is None:
        errs.append(
            ValidationError(
                kind="unknown-fluent",
                location=location,
                message=f"Unknown fluent symbol '{pattern.name}'.",
            )
        )
        return errs

    errs.extend(check_arity(len(symbol.arg_sorts), len(pattern.params), f"fluent '{pattern.name}'", location))
    errs.extend(check_distinct_vars(pattern.params, "fluent parameters", location))

    for i, (param, expected_sort) in enumerate(zip(pattern.params, symbol.arg_sorts)):
        errs.extend(check_sort_compatibility(expected_sort, param.sort, f"{location}.params[{i}]", "fluent parameter"))

    return errs


def validate_functional_ssa(
    axiom: FunctionalSuccessorStateAxiom,
    theory: BasicActionTheory,
    location: str = "functional-ssa",
) -> List[ValidationError]:
    errs: List[ValidationError] = []

    symbol = theory.functional_fluents.get(axiom.fluent.name)
    if symbol is None:
        errs.append(ValidationError(
            kind="unknown-functional-fluent",
            location=f"{location}.fluent",
            message=f"Unknown functional fluent symbol '{axiom.fluent.name}'.",
        ))
    else:
        errs.extend(check_arity(
            len(symbol.arg_sorts), len(axiom.fluent.params),
            f"functional fluent '{axiom.fluent.name}'", f"{location}.fluent",
        ))

    ctx = ValidationContext(
        object_vars={v: v.sort for v in (*axiom.fluent.params, axiom.fluent.result_var)},
        situation_vars={axiom.situation},
        action_vars={axiom.action},
    )
    errs.extend(validate_formula(
        axiom.rhs, theory, ctx, uniform_in=axiom.situation, location=f"{location}.rhs",
    ))

    fv = free_variables(axiom.rhs)
    free_obj, free_sit, free_act = fv.objects, fv.situations, fv.actions
    allowed_obj = set(axiom.fluent.params) | {axiom.fluent.result_var}
    for v in sorted(free_obj - allowed_obj, key=lambda x: x.name):
        errs.append(ValidationError(
            kind="free-variable", location=f"{location}.rhs",
            message=f"Unexpected free object variable '{v.name}' in functional SSA RHS.",
        ))
    for v in sorted(free_sit - {axiom.situation}, key=lambda x: x.name):
        errs.append(ValidationError(
            kind="free-situation-variable", location=f"{location}.rhs",
            message=f"Unexpected free situation variable '{v.name}' in functional SSA RHS.",
        ))
    for v in sorted(free_act - {axiom.action}, key=lambda x: x.name):
        errs.append(ValidationError(
            kind="free-action-variable", location=f"{location}.rhs",
            message=f"Unexpected free action variable '{v.name}' in functional SSA RHS.",
        ))

    return errs


def validate_precondition_axiom(
    axiom: ActionPreconditionAxiom,
    theory: BasicActionTheory,
    location: str = "precondition-axiom",
) -> List[ValidationError]:
    errs: List[ValidationError] = []
    errs.extend(validate_action_pattern(axiom.action, theory, f"{location}.action"))

    ctx = ValidationContext(
        object_vars={v: v.sort for v in axiom.action.params},
        situation_vars={axiom.situation},
        action_vars=set(),
    )

    errs.extend(
        validate_formula(
            axiom.rhs,
            theory,
            ctx,
            uniform_in=axiom.situation,
            location=f"{location}.rhs",
        )
    )

    fv = free_variables(axiom.rhs)
    free_obj, free_sit, free_act = fv.objects, fv.situations, fv.actions
    allowed_obj = set(axiom.action.params)
    allowed_sit = {axiom.situation}

    extra_obj = free_obj - allowed_obj
    extra_sit = free_sit - allowed_sit

    for v in sorted(extra_obj, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free object variable '{v.name}' in precondition RHS.",
            )
        )

    for v in sorted(extra_sit, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-situation-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free situation variable '{v.name}' in precondition RHS.",
            )
        )

    for v in sorted(free_act, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-action-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free action variable '{v.name}' in precondition RHS.",
            )
        )

    return errs


def validate_ssa(
    axiom: SuccessorStateAxiom,
    theory: BasicActionTheory,
    location: str = "ssa",
) -> List[ValidationError]:
    errs: List[ValidationError] = []

    errs.extend(validate_fluent_pattern(axiom.fluent, theory, location=f"{location}.fluent"))

    if not isinstance(axiom.action, ActionVar):
        errs.append(
            ValidationError(
                kind="not-an-action-variable",
                location=f"{location}.action",
                message="SSA action must be an action variable.",
            )
        )

    if not isinstance(axiom.situation, SituationVar):
        errs.append(
            ValidationError(
                kind="not-a-situation-variable",
                location=f"{location}.situation",
                message="SSA situation must be a situation variable.",
            )
        )

    # The LHS situation do(action, situation) is derived from the axiom's own
    # action/situation fields (SuccessorStateAxiom.lhs()), so it cannot disagree.

    ctx = ValidationContext(
        object_vars={v: v.sort for v in axiom.fluent.params},
        situation_vars={axiom.situation},
        action_vars={axiom.action},
    )

    errs.extend(
        validate_formula(
            axiom.rhs,
            theory,
            ctx,
            uniform_in=axiom.situation,
            location=f"{location}.rhs",
        )
    )

    fv = free_variables(axiom.rhs)
    free_obj, free_sit, free_act = fv.objects, fv.situations, fv.actions
    allowed_obj = set(axiom.fluent.params)
    allowed_sit = {axiom.situation}
    allowed_act = {axiom.action}

    for v in sorted(free_obj - allowed_obj, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free object variable '{v.name}' in SSA RHS.",
            )
        )

    for v in sorted(free_sit - allowed_sit, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-situation-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free situation variable '{v.name}' in SSA RHS.",
            )
        )

    for v in sorted(free_act - allowed_act, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-action-variable",
                location=f"{location}.rhs",
                message=f"Unexpected free action variable '{v.name}' in SSA RHS.",
            )
        )

    return errs


def validate_effect_axiom(
    axiom: EffectAxiom,
    theory: BasicActionTheory,
    location: str = "effect-axiom",
) -> List[ValidationError]:
    errs: List[ValidationError] = []

    errs.extend(validate_action_pattern(axiom.action, theory, f"{location}.action"))
    errs.extend(validate_fluent_pattern(axiom.fluent, theory, location=f"{location}.fluent"))

    # The affected atom F(params, do(action, situation)) is derived from the
    # axiom's own action/situation fields (EffectAxiom.lhs()), so no separate
    # situation-consistency check is needed.

    # An effect condition may legitimately carry object variables beyond the action
    # and fluent parameters (e.g. the old value bound by `... & f(x, s) = p`):
    # `from_effect_to_ssa` existentially closes exactly those when it derives the
    # successor state axiom. So they are admitted here rather than reported free.
    extra_obj = free_variables(axiom.condition).objects
    ctx = ValidationContext(
        object_vars={
            v: v.sort
            for v in (*axiom.action.params, *axiom.fluent.params, *extra_obj)
        },
        situation_vars={axiom.situation},
        action_vars=set(),
    )

    errs.extend(
        validate_formula(
            axiom.condition,
            theory,
            ctx,
            uniform_in=axiom.situation,
            location=f"{location}.condition",
        )
    )

    fv = free_variables(axiom.condition)
    free_sit, free_act = fv.situations, fv.actions
    allowed_sit = {axiom.situation}

    for v in sorted(free_sit - allowed_sit, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-situation-variable",
                location=f"{location}.condition",
                message=f"Unexpected free situation variable '{v.name}' in effect condition.",
            )
        )

    for v in sorted(free_act, key=lambda x: x.name):
        errs.append(
            ValidationError(
                kind="free-action-variable",
                location=f"{location}.condition",
                message=f"Unexpected free action variable '{v.name}' in effect condition.",
            )
        )

    return errs


def validate_functional_effect_axiom(
    axiom: FunctionalEffectAxiom,
    theory: BasicActionTheory,
    location: str = "functional-effect-axiom",
) -> List[ValidationError]:
    """``condition -> f(params, do(action, situation)) = value``.

    Like :func:`validate_effect_axiom`, extra free object variables (typically the
    old value, bound in the condition by ``f(params, situation) = p``, and reused
    in ``value``) are admitted: ``from_functional_effect_to_ssa`` existentially
    closes them."""
    errs: List[ValidationError] = []

    errs.extend(validate_action_pattern(axiom.action, theory, f"{location}.action"))

    symbol = theory.functional_fluents.get(axiom.fluent.name)
    if symbol is None:
        errs.append(ValidationError(
            kind="unknown-functional-fluent",
            location=f"{location}.fluent",
            message=f"Unknown functional fluent symbol '{axiom.fluent.name}'.",
        ))
    else:
        errs.extend(check_arity(
            len(symbol.arg_sorts), len(axiom.fluent.params),
            f"functional fluent '{axiom.fluent.name}'", f"{location}.fluent",
        ))

    fv = free_variables(axiom.condition)
    cond_obj, free_sit, free_act = fv.objects, fv.situations, fv.actions
    value_obj = free_variables_term(axiom.value).objects
    ctx = ValidationContext(
        object_vars={
            v: v.sort
            for v in (
                *axiom.action.params, *axiom.fluent.params, axiom.fluent.result_var,
                *cond_obj, *value_obj,
            )
        },
        situation_vars={axiom.situation},
        action_vars=set(),
    )

    errs.extend(validate_formula(
        axiom.condition, theory, ctx,
        uniform_in=axiom.situation, location=f"{location}.condition",
    ))
    errs.extend(validate_term(axiom.value, ctx, f"{location}.value"))

    for v in sorted(free_sit - {axiom.situation}, key=lambda x: x.name):
        errs.append(ValidationError(
            kind="free-situation-variable",
            location=f"{location}.condition",
            message=f"Unexpected free situation variable '{v.name}' in effect condition.",
        ))

    for v in sorted(free_act, key=lambda x: x.name):
        errs.append(ValidationError(
            kind="free-action-variable",
            location=f"{location}.condition",
            message=f"Unexpected free action variable '{v.name}' in effect condition.",
        ))

    return errs
