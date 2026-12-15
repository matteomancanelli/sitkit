"""Size metrics: number of nodes in the syntax tree of terms, formulas and basic
action theories. The size of Golog programs is in :mod:`sitkit.golog.metrics`.

Counting rules
--------------

Every node of the abstract syntax tree counts 1:

* **Terms.** A variable (object, situation or action), a constant, an integer
  literal and ``S0`` are leaves of size 1. A function application, an action
  term ``A(t1, ..., tn)``, a functional fluent ``f(t1, ..., tn[, s])``, ``t1 + t2``,
  ``t1 - t2`` and ``do(a, s)`` count 1 plus the size of their arguments. The
  situation argument of a fluent counts like any other argument, so the same
  formula is larger with explicit situations than situation-suppressed.
* **Formulas.** ``True`` and ``False`` count 1. An atom (predicate, fluent,
  ``Poss``, ``=``, an order comparison) counts 1 plus the size of its terms. A
  connective counts 1 plus the size of its operands; ``And`` and ``Or`` are
  n-ary, so ``p & q & r`` is one ``And`` node with three children. A quantifier
  counts 1, plus 1 per bound variable, plus its body.

For a basic action theory, :func:`bat_size` sums the size of the axioms of the
theory in the sense of Reiter, each written in full as a formula with its
left-hand side, without the implicit universal closure:

* ``initial``: initial-state axioms, as stored;
* ``state_constraints``: state constraints, as stored;
* ``preconditions``: ``Poss(A(x), s) <-> phi``;
* ``ssas``: ``F(x, do(a, s)) <-> phi`` and ``f(x, do(a, s)) = y <-> phi``.

Effect axioms are not part of a basic action theory: they are the intermediate
representation from which the successor state axioms are derived, so counting
both would count the same information twice. :func:`bat_size_breakdown` reports
their size separately, as ``effects`` (``phi -> (~)F(x, do(A(y), s))`` and
``phi -> f(x, do(A(y), s)) = t``), and leaves it out of the ``total``.

Symbol declarations (sorts, the signature of actions and fluents) are not
counted.
"""

from __future__ import annotations

from typing import Dict

from .terms import Term
from .formulas import (
    Formula, Not, Implies, Iff, Forall, Exists, Poss,
)
from .axioms import (
    ActionPreconditionAxiom, SuccessorStateAxiom, EffectAxiom,
    FunctionalSuccessorStateAxiom, FunctionalEffectAxiom,
)
from .theory import BasicActionTheory
from .traversal import (
    immediate_subterms, immediate_subformulas, immediate_terms,
)

__all__ = [
    "term_size", "formula_size",
    "precondition_axiom_formula", "effect_axiom_formula",
    "functional_effect_axiom_formula", "ssa_formula", "functional_ssa_formula",
    "bat_size_breakdown", "bat_size",
]


def term_size(term: Term) -> int:
    """Number of nodes of ``term``."""
    return 1 + sum(term_size(t) for t in immediate_subterms(term))


def formula_size(formula: Formula) -> int:
    """Number of nodes of ``formula`` (bound variables included)."""
    size = 1
    if isinstance(formula, (Forall, Exists)):
        size += len(formula.vars)
    size += sum(term_size(t) for t in immediate_terms(formula))
    size += sum(formula_size(f) for f in immediate_subformulas(formula))
    return size


def precondition_axiom_formula(ax: ActionPreconditionAxiom) -> Formula:
    """``Poss(A(x), s) <-> phi``."""
    return Iff(Poss(ax.action.as_term(), ax.situation), ax.rhs)


def effect_axiom_formula(ax: EffectAxiom) -> Formula:
    """``phi -> F(x, do(A(y), s))``, or ``phi -> ~F(...)`` for a negative effect."""
    head = ax.lhs()
    return Implies(ax.condition, head if ax.positive else Not(head))


def functional_effect_axiom_formula(ax: FunctionalEffectAxiom) -> Formula:
    """``phi -> f(x, do(A(y), s)) = t``."""
    return Implies(ax.condition, ax.lhs())


def ssa_formula(ax: SuccessorStateAxiom) -> Formula:
    """``F(x, do(a, s)) <-> phi``."""
    return Iff(ax.lhs(), ax.rhs)


def functional_ssa_formula(ax: FunctionalSuccessorStateAxiom) -> Formula:
    """``f(x, do(a, s)) = y <-> phi``."""
    return Iff(ax.lhs(), ax.rhs)


def bat_size_breakdown(theory: BasicActionTheory) -> Dict[str, int]:
    """Node counts of each component of ``theory`` and their ``total``.

    Keys: ``initial``, ``state_constraints``, ``preconditions``, ``ssas``,
    ``effects`` and ``total``, the sum of all but ``effects``. See the module
    docstring for how each axiom is written before it is counted."""
    out = {
        "initial": sum(formula_size(f) for f in theory.initial_axioms),
        "state_constraints": sum(formula_size(f) for f in theory.state_constraints),
        "preconditions": sum(
            formula_size(precondition_axiom_formula(ax))
            for ax in theory.precondition_axioms.values()),
        "effects": (
            sum(formula_size(effect_axiom_formula(ax)) for ax in theory.effect_axioms)
            + sum(formula_size(functional_effect_axiom_formula(ax))
                  for ax in theory.functional_effect_axioms)),
        "ssas": (
            sum(formula_size(ssa_formula(ax))
                for ax in theory.successor_state_axioms.values())
            + sum(formula_size(functional_ssa_formula(ax))
                  for ax in theory.functional_ssas.values())),
    }
    out["total"] = sum(size for key, size in out.items() if key != "effects")
    return out


def bat_size(theory: BasicActionTheory) -> int:
    """Number of nodes of ``theory``: the sum of the sizes of its initial axioms,
    state constraints, precondition axioms and successor state axioms (see the
    module docstring)."""
    return bat_size_breakdown(theory)["total"]
