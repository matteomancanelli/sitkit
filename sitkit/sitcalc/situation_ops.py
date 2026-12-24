from __future__ import annotations

from typing import Set

from .terms import *
from .formulas import *
from .traversal import *

__all__ = [
    "situation_subterms", "is_uniform_in_S0", "is_uniform_in",
    "is_situation_suppressed", "suppress_situation_term", "suppress_situation",
    "restore_situation_term", "restore_situation", "mentions_fluents"
]


def situation_subterms(term: Term) -> Set[SituationTerm]:
    """All situation subterms occurring (anywhere) inside term."""
    out: Set[SituationTerm] = set()
    if isinstance(term, (S0, SituationVar, DoTerm)):
        out.add(term)
    for sub in immediate_subterms(term):
        out |= situation_subterms(sub)
    return out


def _has_suppressed_fluent(term: Term) -> bool:
    """Whether ``term`` contains a situation-suppressed functional fluent.

    Such a fluent is state-dependent yet carries no situation argument, so it
    must not be mistaken for a uniform (situation-bearing) term."""
    if isinstance(term, SuppressedFunctionalFluent):
        return True
    return any(_has_suppressed_fluent(sub) for sub in immediate_subterms(term))


def _args_mention_only(args, situation: SituationTerm) -> bool:
    return all(
        situation_subterms(arg) <= {situation} and not _has_suppressed_fluent(arg)
        for arg in args
    )


def _args_mention_no_situation(args) -> bool:
    return all(not situation_subterms(arg) for arg in args)


def is_uniform_in_S0(formula: Formula) -> bool:
    return is_uniform_in(formula, S0())


def is_uniform_in(formula: Formula, situation: SituationTerm) -> bool:
    """A formula is uniform in ``situation`` if every fluent is evaluated exactly
    at ``situation``, no other situation term appears, and it mentions no ``Poss``.
    A situation-suppressed fluent carries no situation, so it is not uniform."""
    if isinstance(formula, (Top, Bottom)):
        return True

    if isinstance(formula, SuppressedPredicateFluent):
        return False

    if isinstance(formula, PredicateFluent):
        return formula.situation == situation and _args_mention_only(formula.args, situation)

    if isinstance(formula, Poss):
        return False

    if isinstance(formula, Predicate):
        return _args_mention_only(formula.args, situation)

    if isinstance(formula, (Eq, Comparison)):
        return _args_mention_only((formula.left, formula.right), situation)

    return all(is_uniform_in(sub, situation) for sub in immediate_subformulas(formula))


def is_situation_suppressed(formula: Formula) -> bool:
    if isinstance(formula, (Top, Bottom)):
        return True

    if isinstance(formula, SuppressedPredicateFluent):
        return _args_mention_no_situation(formula.args)

    if isinstance(formula, PredicateFluent):
        return False

    if isinstance(formula, Poss):
        return False

    if isinstance(formula, Predicate):
        return _args_mention_no_situation(formula.args)

    if isinstance(formula, (Eq, Comparison)):
        return not situation_subterms(formula.left) and not situation_subterms(formula.right)

    return all(is_situation_suppressed(sub) for sub in immediate_subformulas(formula))


def suppress_situation_term(term: Term) -> Term:
    """Drop situation arguments inside ``term``, turning each explicit functional
    fluent into a suppressed one."""
    if isinstance(term, FunctionalFluentTerm):
        return SuppressedFunctionalFluent(
            name=term.name,
            args=tuple(suppress_situation_term(a) for a in term.args),
            result_sort=term.result_sort,
        )
    return map_immediate_subterms(term, suppress_situation_term)


def suppress_situation(formula: Formula) -> Formula:
    """Drop situation arguments, turning each explicit fluent (predicate or
    functional) into a suppressed one."""
    if isinstance(formula, PredicateFluent):
        return SuppressedPredicateFluent(
            name=formula.name, args=tuple(suppress_situation_term(a) for a in formula.args)
        )
    formula = map_immediate_terms(formula, suppress_situation_term)
    return map_immediate_subformulas(formula, suppress_situation)


def restore_situation_term(term: Term, situation: SituationTerm) -> Term:
    """Restore ``situation`` into each suppressed functional fluent of ``term``."""
    if isinstance(term, SuppressedFunctionalFluent):
        return FunctionalFluentTerm(
            name=term.name,
            args=tuple(restore_situation_term(a, situation) for a in term.args),
            situation=situation,
            result_sort=term.result_sort,
        )
    return map_immediate_subterms(term, lambda t: restore_situation_term(t, situation))


def restore_situation(formula: Formula, situation: SituationTerm) -> Formula:
    """Restore ``situation`` into each situation-suppressed fluent (predicate or
    functional) of ``formula``."""
    if isinstance(formula, SuppressedPredicateFluent):
        return PredicateFluent(
            name=formula.name,
            args=tuple(restore_situation_term(a, situation) for a in formula.args),
            situation=situation,
        )
    formula = map_immediate_terms(formula, lambda t: restore_situation_term(t, situation))
    return map_immediate_subformulas(formula, lambda f: restore_situation(f, situation))



def _term_mentions_fluents(term: Term) -> bool:
    if isinstance(term, (FunctionalFluentTerm, SuppressedFunctionalFluent)):
        return True
    return any(_term_mentions_fluents(t) for t in immediate_subterms(term))


def mentions_fluents(formula: Formula) -> bool:
    """Does ``formula`` mention a fluent (predicate or functional) or ``Poss``?
    A formula that does not is situation-independent: it speaks only of rigid
    predicates, constants and equality."""
    if isinstance(formula, (SuppressedPredicateFluent, PredicateFluent, Poss)):
        return True
    if any(_term_mentions_fluents(t) for t in immediate_terms(formula)):
        return True
    return any(mentions_fluents(f) for f in immediate_subformulas(formula))
