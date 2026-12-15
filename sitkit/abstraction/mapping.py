"""Refinement mappings between action theories (Banihashemi, De Giacomo and
Lespérance, AAAI 2017).

A refinement mapping ``m`` relates a high-level (HL) theory to a low-level (LL) one:

  * each HL primitive action ``A(x)`` is mapped to a Golog program over the LL
    theory that implements it,  ``m(A(x)) = delta_A(x)``;
  * each HL fluent ``F(x)`` is mapped to a situation-suppressed LL state formula
    that characterizes it,  ``m(F(x)) = phi_F(x)``.

A symbol that is *not* in the mapping is kept and maps to itself. The mapping is
extended homomorphically to formulas (``map_formula``) and
to programs (``map_program``), commuting with the connectives, quantifiers, and
program constructors. Mappings compose: ``(m1 . m2)(sigma) = m2(m1(sigma))``
(``compose(m1, m2)`` applies ``m1`` first, then ``m2``), so a sequence of
mappings collapses into a single one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from sitkit.sitcalc.terms import Var, Term
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.substitution import subst_formula
from sitkit.sitcalc.situation_ops import restore_situation
from sitkit.sitcalc.traversal import map_immediate_subformulas
from sitkit.golog.programs import *
from sitkit.golog.substitution import subst_program
from sitkit.golog.traversal import map_immediate_subprograms

__all__ = ["ActionMapping", "FluentMapping", "RefinementMapping", "compose"]


@dataclass(frozen=True)
class ActionMapping:
    """``m(name(params)) = program``, with ``program`` defined over ``params``."""
    params: Tuple[Var, ...]
    program: Program


@dataclass(frozen=True)
class FluentMapping:
    """``m(name(params)) = formula``, a situation-suppressed formula over ``params``."""
    params: Tuple[Var, ...]
    formula: Formula


@dataclass
class RefinementMapping:
    # HL action name -> its implementing LL program (parameterized)
    actions: Dict[str, ActionMapping] = field(default_factory=dict)
    # HL fluent name -> its defining LL state formula (parameterized)
    fluents: Dict[str, FluentMapping] = field(default_factory=dict)

    def map_action_to(self, name: str, params: Tuple[Var, ...], program: Program) -> None:
        self.actions[name] = ActionMapping(params, program)

    def map_fluent_to(self, name: str, params: Tuple[Var, ...], formula: Formula) -> None:
        self.fluents[name] = FluentMapping(params, formula)

    def map_action(self, action) -> Program:
        """Map an HL action ``A(args)`` (a primitive action or an action term) to
        its implementing LL program."""
        entry = self.actions.get(action.name)
        if entry is None:
            return PrimAction(action.name, action.args)
        sigma = dict(zip(entry.params, action.args))
        return subst_program(entry.program, sigma)

    def map_fluent(self, fluent: SuppressedPredicateFluent) -> Formula:
        """Map an HL fluent atom ``F(args)`` to its defining LL state formula."""
        entry = self.fluents.get(fluent.name)
        if entry is None:
            return fluent
        sigma = dict(zip(entry.params, fluent.args))
        return subst_formula(entry.formula, sigma)

    def map_formula(self, formula: Formula) -> Formula:
        if isinstance(formula, SuppressedPredicateFluent):
            return self.map_fluent(formula)

        if isinstance(formula, PredicateFluent):
            # The image is situation-suppressed; restore it at this atom's situation.
            image = self.map_fluent(SuppressedPredicateFluent(formula.name, formula.args))
            return restore_situation(image, formula.situation)

        # Connectives, quantifiers, and atoms without fluents map structurally.
        return map_immediate_subformulas(formula, self.map_formula)

    def map_program(self, program: Program) -> Program:
        if isinstance(program, PrimAction):
            # A primitive HL action expands to its implementing program.
            return self.map_action(program)

        if isinstance(program, TestFormula):
            return TestFormula(self.map_formula(program.condition))

        if isinstance(program, IfThenElse):
            # Like TestFormula, the condition is a formula and must be mapped too.
            return IfThenElse(
                self.map_formula(program.condition),
                self.map_program(program.then_branch),
                self.map_program(program.else_branch),
            )

        return map_immediate_subprograms(program, self.map_program)


def compose(upper: RefinementMapping, lower: RefinementMapping) -> RefinementMapping:
    """Compose two mappings: ``compose(m1, m2)`` applies ``m1`` then ``m2``.

    ``(m1 . m2)(sigma) = m2(m1(sigma))`` for every primitive symbol ``sigma``.
    The result maps the top symbols all the way down to the bottom theory.
    """
    composed = RefinementMapping()

    # Symbols mapped by `upper`: push their images through `lower`.
    for name, entry in upper.actions.items():
        composed.actions[name] = ActionMapping(entry.params, lower.map_program(entry.program))
    for name, entry in upper.fluents.items():
        composed.fluents[name] = FluentMapping(entry.params, lower.map_formula(entry.formula))

    # Symbols kept by `upper` (identity) but mapped by `lower`: inherit lower's image.
    for name, entry in lower.actions.items():
        composed.actions.setdefault(name, entry)
    for name, entry in lower.fluents.items():
        composed.fluents.setdefault(name, entry)

    return composed
