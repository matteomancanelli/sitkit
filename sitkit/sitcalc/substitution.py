from __future__ import annotations

from typing import Dict, Set

from .terms import *
from .formulas import *
from .traversal import free_variables, free_variables_term

__all__ = [
    "SubstKey", "Subst", "free_object_vars_term", "free_object_vars",
    "free_object_vars_in_subst_range", "fresh_var_like", "subst_term",
    "subst_formula",
]

SubstKey = Var | SituationVar | ActionVar
Subst = Dict[SubstKey, Term]


def free_object_vars_term(term: Term) -> Set[Var]:
    """The free *object* variables of ``term``."""
    return set(free_variables_term(term).objects)


def free_object_vars(formula: Formula) -> Set[Var]:
    """The free *object* variables of ``formula``."""
    return set(free_variables(formula).objects)


def free_object_vars_in_subst_range(sigma: Subst) -> Set[Var]:
    out = set()
    for term in sigma.values():
        out |= free_object_vars_term(term)
    return out


def fresh_var_like(var: Var, avoid: Set[Var]) -> Var:
    base = var.name
    i = 1
    candidate = Var(f"{base}_{i}", var.sort)
    while candidate in avoid:
        i += 1
        candidate = Var(f"{base}_{i}", var.sort)
    return candidate


def subst_term(term: Term, sigma: Subst) -> Term:
    if isinstance(term, (Var, SituationVar, ActionVar)):
        return sigma.get(term, term)
    
    if isinstance(term, (Const, S0)):
        return term

    if isinstance(term, ActionConst):
        return ActionConst(
            name=term.name,
            args=tuple(subst_term(arg, sigma) for arg in term.args),
        )

    if isinstance(term, DoTerm):
        return DoTerm(
            action=subst_term(term.action, sigma),
            situation=subst_term(term.situation, sigma),
        )
    
    if isinstance(term, Func):
        return Func(
            name=term.name,
            args=tuple(subst_term(arg, sigma) for arg in term.args),
            result_sort=term.result_sort,
        )

    if isinstance(term, IntLiteral):
        return term

    if isinstance(term, Plus):
        return Plus(subst_term(term.left, sigma), subst_term(term.right, sigma))

    if isinstance(term, Minus):
        return Minus(subst_term(term.left, sigma), subst_term(term.right, sigma))

    if isinstance(term, SuppressedFunctionalFluent):
        return SuppressedFunctionalFluent(
            name=term.name,
            args=tuple(subst_term(arg, sigma) for arg in term.args),
            result_sort=term.result_sort,
        )

    if isinstance(term, FunctionalFluentTerm):
        return FunctionalFluentTerm(
            name=term.name,
            args=tuple(subst_term(arg, sigma) for arg in term.args),
            situation=subst_term(term.situation, sigma),
            result_sort=term.result_sort,
        )

    raise TypeError(f"Unsupported term: {type(term)}")


def _subst_quantified(formula: Formula, sigma: Subst, quantifier):
    vars_ = formula.vars
    body = formula.body

    bound = set(vars_)
    filtered_sigma = {k: v for k, v in sigma.items() if k not in bound}

    range_free = free_object_vars_in_subst_range(filtered_sigma)
    to_rename = bound & range_free

    if to_rename:
        avoid = free_object_vars(body) | range_free | bound | set(filtered_sigma.keys())
        renaming = {}
        new_vars = []

        for v in vars_:
            if v in to_rename:
                fresh = fresh_var_like(v, avoid)
                avoid.add(fresh)
                renaming[v] = fresh
                new_vars.append(fresh)
            else:
                new_vars.append(v)

        renamed_body = subst_formula(body, renaming)
        return quantifier(tuple(new_vars), subst_formula(renamed_body, filtered_sigma))

    return quantifier(vars_, subst_formula(body, filtered_sigma))


def subst_formula(formula: Formula, sigma: Subst) -> Formula:
    if isinstance(formula, (Top, Bottom)):
        return formula
    
    if isinstance(formula, Predicate):
        return Predicate(
            name=formula.name, 
            args=tuple(subst_term(arg, sigma) for arg in formula.args)
        )
    
    if isinstance(formula, SuppressedPredicateFluent):
        return SuppressedPredicateFluent(
            name=formula.name,
            args=tuple(subst_term(arg, sigma) for arg in formula.args),
        )

    if isinstance(formula, PredicateFluent):
        return PredicateFluent(
            name=formula.name,
            args=tuple(subst_term(arg, sigma) for arg in formula.args),
            situation=subst_term(formula.situation, sigma)
        )
    
    if isinstance(formula, Poss):
        return Poss(
            action=subst_term(formula.action, sigma),
            situation=subst_term(formula.situation, sigma),
        )
    
    if isinstance(formula, Eq):
        return Eq(subst_term(formula.left, sigma), subst_term(formula.right, sigma))

    if isinstance(formula, Comparison):
        return Comparison(formula.op, subst_term(formula.left, sigma), subst_term(formula.right, sigma))

    if isinstance(formula, Not):
        return Not(subst_formula(formula.body, sigma))
    
    if isinstance(formula, And):
        return And(tuple(subst_formula(p, sigma) for p in formula.parts))
    
    if isinstance(formula, Or):
        return Or(tuple(subst_formula(p, sigma) for p in formula.parts))
    
    if isinstance(formula, Implies):
        return Implies(subst_formula(formula.left, sigma), subst_formula(formula.right, sigma))
    
    if isinstance(formula, Iff):
        return Iff(subst_formula(formula.left, sigma), subst_formula(formula.right, sigma))
    
    '''
    if isinstance(formula, Forall):
        bound = set(formula.vars)
        new_sigma = {k: v for k, v in sigma.items() if k not in bound}
        return Forall(formula.vars, subst_formula(formula.body, new_sigma))
    
    if isinstance(formula, Exists):
        bound = set(formula.vars)
        new_sigma = {k: v for k, v in sigma.items() if k not in bound}
        return Exists(formula.vars, subst_formula(formula.body, new_sigma))
    '''

    if isinstance(formula, Forall):
        return _subst_quantified(formula, sigma, Forall)

    if isinstance(formula, Exists):
        return _subst_quantified(formula, sigma, Exists)
    
    raise TypeError(f"Unsupported formula: {type(formula)}")
