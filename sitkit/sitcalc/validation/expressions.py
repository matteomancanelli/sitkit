"""Validation of terms and formulas: sorts, arities and variable scoping."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.terms import *
from sitkit.sitcalc.situation_ops import is_situation_suppressed, is_uniform_in
from sitkit.sitcalc.validation.common import (
    ValidationContext, ValidationError, check_arity, check_distinct_vars,
    check_sort_compatibility, infer_term_sort,
)

if TYPE_CHECKING:
    from sitkit.sitcalc.theory import BasicActionTheory

__all__ = [
    "validate_term", "validate_situation_term", "validate_action_term",
    "validate_formula"
]


def validate_term(
    term: Term,
    ctx: Optional[ValidationContext] = None,
    location: str = "term",
) -> List[ValidationError]:
    ctx = ctx or ValidationContext()
    errs: List[ValidationError] = []

    if isinstance(term, Var):
        if term not in ctx.object_vars:
            errs.append(
                ValidationError(
                    kind="free-variable",
                    location=location,
                    message=f"Object variable '{term.name}' is not allowed in this context.",
                )
            )
        return errs

    if isinstance(term, SituationVar):
        if term not in ctx.situation_vars:
            errs.append(
                ValidationError(
                    kind="free-situation-variable",
                    location=location,
                    message=f"Situation variable '{term.name}' is not allowed in this context.",
                )
            )
        return errs

    if isinstance(term, ActionVar):
        if term not in ctx.action_vars:
            errs.append(
                ValidationError(
                    kind="free-action-variable",
                    location=location,
                    message=f"Action variable '{term.name}' is not allowed in this context.",
                )
            )
        return errs

    if isinstance(term, (Const, S0)):
        return errs

    if isinstance(term, ActionConst):
        for i, arg in enumerate(term.args):
            errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    if isinstance(term, DoTerm):
        errs.extend(validate_action_term(term.action, None, ctx, f"{location}.action"))
        errs.extend(validate_situation_term(term.situation, ctx, f"{location}.situation"))
        return errs

    if isinstance(term, Func):
        for i, arg in enumerate(term.args):
            errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    if isinstance(term, IntLiteral):
        return errs

    if isinstance(term, (Plus, Minus)):
        errs.extend(validate_term(term.left, ctx, f"{location}.left"))
        errs.extend(validate_term(term.right, ctx, f"{location}.right"))
        return errs

    if isinstance(term, SuppressedFunctionalFluent):
        for i, arg in enumerate(term.args):
            errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    if isinstance(term, FunctionalFluentTerm):
        for i, arg in enumerate(term.args):
            errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        errs.extend(validate_situation_term(term.situation, ctx, f"{location}.situation"))
        return errs

    errs.append(
        ValidationError(
            kind="unsupported-term",
            location=location,
            message=f"Unsupported term type '{type(term).__name__}'.",
        )
    )
    return errs


def validate_situation_term(
    term: SituationTerm,
    ctx: Optional[ValidationContext] = None,
    location: str = "situation",
) -> List[ValidationError]:
    ctx = ctx or ValidationContext()
    errs: List[ValidationError] = []

    if isinstance(term, SituationVar):
        if term not in ctx.situation_vars:
            errs.append(
                ValidationError(
                    kind="free-situation-variable",
                    location=location,
                    message=f"Situation variable '{term.name}' is not allowed in this context.",
                )
            )
        return errs

    if isinstance(term, S0):
        return errs

    if isinstance(term, DoTerm):
        errs.extend(validate_action_term(term.action, None, ctx, f"{location}.action"))
        errs.extend(validate_situation_term(term.situation, ctx, f"{location}.situation"))
        return errs

    errs.append(
        ValidationError(
            kind="not-a-situation-term",
            location=location,
            message=f"Expected a situation term, got '{type(term).__name__}'.",
        )
    )
    return errs


def validate_action_term(
    term: ActionTerm,
    theory: Optional[BasicActionTheory],
    ctx: Optional[ValidationContext] = None,
    location: str = "action",
) -> List[ValidationError]:
    ctx = ctx or ValidationContext()
    errs: List[ValidationError] = []

    if isinstance(term, ActionVar):
        if term not in ctx.action_vars:
            errs.append(
                ValidationError(
                    kind="free-action-variable",
                    location=location,
                    message=f"Action variable '{term.name}' is not allowed in this context.",
                )
            )
        return errs

    if isinstance(term, ActionConst):
        if theory is not None:
            symbol = theory.actions.get(term.name)
            if symbol is None:
                errs.append(
                    ValidationError(
                        kind="unknown-action",
                        location=location,
                        message=f"Unknown action symbol '{term.name}'.",
                    )
                )
            else:
                errs.extend(check_arity(len(symbol.arg_sorts), len(term.args), f"action '{term.name}'", location))
                for i, (arg, expected_sort) in enumerate(zip(term.args, symbol.arg_sorts)):
                    errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
                    actual_sort = infer_term_sort(arg, ctx)
                    errs.extend(check_sort_compatibility(expected_sort, actual_sort, f"{location}.args[{i}]", "action argument"))
        else:
            for i, arg in enumerate(term.args):
                errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    errs.append(
        ValidationError(
            kind="not-an-action-term",
            location=location,
            message=f"Expected an action term, got '{type(term).__name__}'.",
        )
    )
    return errs


def validate_formula(
    formula: Formula,
    theory: Optional[BasicActionTheory] = None,
    ctx: Optional[ValidationContext] = None,
    *,
    require_suppressed: bool = False,
    uniform_in: Optional[SituationTerm] = None,
    location: str = "formula",
) -> List[ValidationError]:
    ctx = ctx or ValidationContext()
    errs: List[ValidationError] = []

    if require_suppressed and not is_situation_suppressed(formula):
        errs.append(
            ValidationError(
                kind="not-situation-suppressed",
                location=location,
                message="Formula is required to be situation-suppressed.",
            )
        )

    if uniform_in is not None and not is_uniform_in(formula, uniform_in):
        errs.append(
            ValidationError(
                kind="not-uniform",
                location=location,
                message=f"Formula is required to be uniform in the situation term '{uniform_in}'.",
            )
        )

    if isinstance(formula, (Top, Bottom)):
        return errs

    if isinstance(formula, Predicate):
        for i, arg in enumerate(formula.args):
            errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    if isinstance(formula, SuppressedPredicateFluent):
        if theory is not None:
            symbol = theory.fluents.get(formula.name)
            if symbol is None:
                errs.append(
                    ValidationError(
                        kind="unknown-fluent",
                        location=location,
                        message=f"Unknown fluent symbol '{formula.name}'.",
                    )
                )
            else:
                errs.extend(check_arity(len(symbol.arg_sorts), len(formula.args), f"fluent '{formula.name}'", location))
                for i, (arg, expected_sort) in enumerate(zip(formula.args, symbol.arg_sorts)):
                    errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
                    actual_sort = infer_term_sort(arg, ctx)
                    errs.extend(check_sort_compatibility(expected_sort, actual_sort, f"{location}.args[{i}]", "fluent argument"))
        else:
            for i, arg in enumerate(formula.args):
                errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
        return errs

    if isinstance(formula, PredicateFluent):
        if theory is not None:
            symbol = theory.fluents.get(formula.name)
            if symbol is None:
                errs.append(
                    ValidationError(
                        kind="unknown-fluent",
                        location=location,
                        message=f"Unknown fluent symbol '{formula.name}'.",
                    )
                )
            else:
                errs.extend(check_arity(len(symbol.arg_sorts), len(formula.args), f"fluent '{formula.name}'", location))
                for i, (arg, expected_sort) in enumerate(zip(formula.args, symbol.arg_sorts)):
                    errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))
                    actual_sort = infer_term_sort(arg, ctx)
                    errs.extend(check_sort_compatibility(expected_sort, actual_sort, f"{location}.args[{i}]", "fluent argument"))
        else:
            for i, arg in enumerate(formula.args):
                errs.extend(validate_term(arg, ctx, f"{location}.args[{i}]"))

        errs.extend(validate_situation_term(formula.situation, ctx, f"{location}.situation"))
        return errs

    if isinstance(formula, Poss):
        errs.extend(validate_action_term(formula.action, theory, ctx, f"{location}.action"))
        errs.extend(validate_situation_term(formula.situation, ctx, f"{location}.situation"))
        return errs

    if isinstance(formula, Eq):
        errs.extend(validate_term(formula.left, ctx, f"{location}.left"))
        errs.extend(validate_term(formula.right, ctx, f"{location}.right"))

        left_sort = infer_term_sort(formula.left, ctx)
        right_sort = infer_term_sort(formula.right, ctx)
        if left_sort is not None and right_sort is not None and left_sort != right_sort:
            errs.append(
                ValidationError(
                    kind="sort",
                    location=location,
                    message=f"Equality compares incompatible sorts '{left_sort.name}' and '{right_sort.name}'.",
                )
            )
        return errs

    if isinstance(formula, Comparison):
        errs.extend(validate_term(formula.left, ctx, f"{location}.left"))
        errs.extend(validate_term(formula.right, ctx, f"{location}.right"))
        for side, term in (("left", formula.left), ("right", formula.right)):
            sort = infer_term_sort(term, ctx)
            if sort is not None and sort != NUMBER:
                errs.append(
                    ValidationError(
                        kind="sort",
                        location=f"{location}.{side}",
                        message=f"Comparison operand must be of sort 'Number', got '{sort.name}'.",
                    )
                )
        return errs

    if isinstance(formula, Not):
        errs.extend(validate_formula(formula.body, theory, ctx, location=f"{location}.body"))
        return errs

    if isinstance(formula, (And, Or)):
        for i, part in enumerate(formula.parts):
            errs.extend(validate_formula(part, theory, ctx, location=f"{location}.parts[{i}]"))
        return errs

    if isinstance(formula, (Implies, Iff)):
        errs.extend(validate_formula(formula.left, theory, ctx, location=f"{location}.left"))
        errs.extend(validate_formula(formula.right, theory, ctx, location=f"{location}.right"))
        return errs

    if isinstance(formula, (Forall, Exists)):
        errs.extend(check_distinct_vars(formula.vars, "quantified variables", location))

        new_obj_vars = dict(ctx.object_vars)
        for v in formula.vars:
            new_obj_vars[v] = v.sort

        new_ctx = ValidationContext(
            object_vars=new_obj_vars,
            situation_vars=set(ctx.situation_vars),
            action_vars=set(ctx.action_vars),
        )
        errs.extend(validate_formula(formula.body, theory, new_ctx, location=f"{location}.body"))
        return errs

    errs.append(
        ValidationError(
            kind="unsupported-formula",
            location=location,
            message=f"Unsupported formula type '{type(formula).__name__}'.",
        )
    )
    return errs
