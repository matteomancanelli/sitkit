from __future__ import annotations

from collections import defaultdict
from typing import DefaultDict, Tuple

from .axioms import *
from .formulas import *
from .terms import *
from .substitution import (
    subst_formula, subst_term, free_object_vars, free_object_vars_term, fresh_var_like,
)

__all__ = [
    "from_effect_to_ssa", "inertial_ssa", "gen_reiter_ssas",
    "from_functional_effect_to_ssa", "inertial_functional_ssa",
    "gen_functional_reiter_ssas"
]


def _renaming(own, target, others: set) -> dict:
    """The substitution that renames an effect axiom's fluent arguments ``own`` to
    the shared parameters ``target``. Any other variable of the axiom (in
    ``others``) that equals one of ``target`` is first renamed apart: otherwise it
    would be captured, e.g. the action parameter ``to`` of ``transport(b, from, to)``
    when the argument ``from`` of ``At(b, from)`` is renamed to ``to``."""
    renaming = {p: q for p, q in zip(own, target) if p != q}
    avoid = set(own) | set(target) | set(others)
    for v in sorted(set(others) - set(own), key=lambda x: x.name):
        if v in target:
            fresh = fresh_var_like(v, avoid)
            avoid.add(fresh)
            renaming[v] = fresh
    return renaming


def _effect_vars(eff, extra_terms=()) -> set:
    found: set = set()
    for arg in (*eff.action.params, *extra_terms):
        found |= free_object_vars_term(arg)
    return found | free_object_vars(eff.condition)


def from_effect_to_ssa(effect_axioms: Tuple[EffectAxiom, ...]) -> Tuple[SuccessorStateAxiom, ...]:
    if not effect_axioms:
        return ()

    effects_by_fluent: DefaultDict[str, list[EffectAxiom]] = defaultdict(list)
    for eff in effect_axioms:
        effects_by_fluent[eff.fluent.name].append(eff)

    ssas: list[SuccessorStateAxiom] = []

    for fluent_name, effects in effects_by_fluent.items():
        first = effects[0]
        fluent_params = first.fluent.params
        situation = first.situation
        action_var = ActionVar("a")

        positive_disjuncts = []
        negative_disjuncts = []

        for eff in effects:
            # Different effect axioms for the same fluent may name the fluent's
            # arguments differently; rename them to the shared SSA parameters so
            # the disjuncts are written over a common vocabulary.
            renaming = _renaming(eff.fluent.params, fluent_params, _effect_vars(eff))
            action_args = tuple(subst_term(a, renaming) for a in eff.action.params)
            condition = subst_formula(eff.condition, renaming)

            action_term = ActionConst(name=eff.action.name, args=action_args)
            equality = Eq(action_var, action_term)
            body = equality if isinstance(condition, Top) else And((equality, condition))

            # Reiter's normal form existentially quantifies exactly the variables
            # of the effect axiom *other than* the fluent parameters and s: i.e.
            # the action arguments and the condition's extra variables, minus the
            # fluent parameters (which stay universally quantified on the LHS).
            free: set = set()
            for arg in action_args:
                free |= free_object_vars_term(arg)
            free |= free_object_vars(condition)
            exists_vars = tuple(
                v for v in sorted(free, key=lambda x: x.name) if v not in fluent_params
            )

            disjunct = Exists(exists_vars, body) if exists_vars else body

            if eff.positive:
                positive_disjuncts.append(disjunct)
            else:
                negative_disjuncts.append(disjunct)

        gamma_pos = Or(tuple(positive_disjuncts)) if positive_disjuncts else Bottom()
        gamma_neg = Or(tuple(negative_disjuncts)) if negative_disjuncts else Bottom()

        old_fluent = PredicateFluent(
            name=fluent_name,
            args=fluent_params,
            situation=situation,
        )

        new_fluent = PredicateFluentPattern(name=fluent_name, params=fluent_params)

        ssa = SuccessorStateAxiom(
            fluent=new_fluent,
            action=action_var,
            situation=situation,
            rhs=Or((gamma_pos, And((old_fluent, Not(gamma_neg)))))
        )

        ssas.append(ssa)

    return tuple(ssas)


def inertial_ssa(
    fluent: PredicateFluentPattern, 
    action: ActionVar, 
    situation: SituationVar
) -> SuccessorStateAxiom:
    return SuccessorStateAxiom(
        fluent=PredicateFluentPattern(name=fluent.name, params=fluent.params),
        action=action,
        situation=situation,
        rhs=PredicateFluent(name=fluent.name, args=fluent.params, situation=situation)
    )


def gen_reiter_ssas(
    fluents: Tuple[PredicateFluentPattern, ...],
    effect_axioms: Tuple[EffectAxiom, ...],
    action: ActionVar,
    situation: SituationVar,
) -> Tuple[SuccessorStateAxiom, ...]:
    ssas = from_effect_to_ssa(effect_axioms)

    fluent_names_in_effects = {eff.fluent.name for eff in effect_axioms}
    for fluent in fluents:
        if fluent.name not in fluent_names_in_effects:
            ssas += (inertial_ssa(fluent, action, situation),)

    return ssas


def from_functional_effect_to_ssa(
    effect_axioms: Tuple[FunctionalEffectAxiom, ...],
) -> Tuple[FunctionalSuccessorStateAxiom, ...]:
    """Derive functional successor state axioms (Reiter's normal form):

        f(x, do(a, s)) = y  <->  gamma_f(x, y, a, s)
                                 \\/ ( f(x, s) = y & ~exists y'. gamma_f(x, y', a, s) )

    where ``gamma_f`` collects, per effect ``cond -> f(x, do(A(z), s)) = v``, the
    disjunct ``exists(...). a = A(z) & cond & y = v``. Under the monotonicity
    assumption (the only case in which abstracting a numeric value is meaningful)
    the frame guard ``~exists y'.gamma_f`` simplifies away to the plain
    inertia disjunct ``f(x, s) = y``."""
    if not effect_axioms:
        return ()

    by_fluent: DefaultDict[str, list[FunctionalEffectAxiom]] = defaultdict(list)
    for eff in effect_axioms:
        by_fluent[eff.fluent.name].append(eff)

    ssas: list[FunctionalSuccessorStateAxiom] = []

    for name, effects in by_fluent.items():
        first = effects[0]
        params = first.fluent.params
        y = first.fluent.result_var
        result_sort = first.fluent.result_sort
        situation = first.situation
        action_var = ActionVar("a")

        disjuncts = []
        for eff in effects:
            others = _effect_vars(eff, (eff.value,)) - {eff.fluent.result_var}
            renaming = _renaming(eff.fluent.params, (*params, y), others)
            if eff.fluent.result_var != y:
                renaming[eff.fluent.result_var] = y
            action_args = tuple(subst_term(a, renaming) for a in eff.action.params)
            condition = subst_formula(eff.condition, renaming)
            value = subst_term(eff.value, renaming)

            equality = Eq(action_var, ActionConst(eff.action.name, action_args))
            value_eq = Eq(y, value)
            conjuncts = [equality]
            if not isinstance(condition, Top):
                conjuncts.append(condition)
            conjuncts.append(value_eq)
            body = And(tuple(conjuncts))

            free: set = set()
            for arg in action_args:
                free |= free_object_vars_term(arg)
            free |= free_object_vars(condition)
            free |= free_object_vars_term(value)
            exists_vars = tuple(
                v for v in sorted(free, key=lambda x: x.name)
                if v not in params and v != y
            )
            disjuncts.append(Exists(exists_vars, body) if exists_vars else body)

        gamma = Or(tuple(disjuncts)) if len(disjuncts) > 1 else disjuncts[0]

        old_value = FunctionalFluentTerm(name, params, situation, result_sort)
        yprime = fresh_var_like(y, set(params) | {y})
        gamma_prime = subst_formula(gamma, {y: yprime})
        inertia = And((Eq(old_value, y), Not(Exists((yprime,), gamma_prime))))

        ssas.append(FunctionalSuccessorStateAxiom(
            fluent=FunctionalFluentPattern(name, params, y, result_sort),
            action=action_var,
            situation=situation,
            rhs=Or((gamma, inertia)),
        ))

    return tuple(ssas)


def inertial_functional_ssa(
    fluent: FunctionalFluentPattern,
    action: ActionVar,
    situation: SituationVar,
) -> FunctionalSuccessorStateAxiom:
    return FunctionalSuccessorStateAxiom(
        fluent=fluent,
        action=action,
        situation=situation,
        rhs=Eq(
            FunctionalFluentTerm(fluent.name, fluent.params, situation, fluent.result_sort),
            fluent.result_var,
        ),
    )


def gen_functional_reiter_ssas(
    fluents: Tuple[FunctionalFluentPattern, ...],
    effect_axioms: Tuple[FunctionalEffectAxiom, ...],
    action: ActionVar,
    situation: SituationVar,
) -> Tuple[FunctionalSuccessorStateAxiom, ...]:
    ssas = from_functional_effect_to_ssa(effect_axioms)

    affected = {eff.fluent.name for eff in effect_axioms}
    for fluent in fluents:
        if fluent.name not in affected:
            ssas += (inertial_functional_ssa(fluent, action, situation),)

    return ssas
