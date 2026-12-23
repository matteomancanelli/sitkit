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
program constructors. The application is simultaneous: an image is never mapped
again, so an HL fluent and an LL fluent may share a name. Mappings compose:
``(m1 . m2)(sigma) = m2(m1(sigma))`` (``compose(m1, m2)`` applies ``m1`` first,
then ``m2``), so a sequence of mappings collapses into a single one.

For nondeterministic theories (:mod:`sitkit.sitcalc.ndbat`) an HL action has two
images (Banihashemi, De Giacomo and Lespérance): ``m_a(A(x))``, a
program over LL *agent* actions, and ``m_s(A(x, e))``, a program over LL
*system* actions, one for each HL reaction ``e``. They are kept in
``agent_actions`` and ``system_actions``; an action in ``actions`` has the same
image for both. ``system_actions`` maps an HL action with reactions to one
program per reaction (by the reaction's name), and an HL action without
reactions to a single program.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Union

from sitkit.sitcalc.terms import Const, Var, Term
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
    # HL action name -> m_a, a program over LL agent actions
    agent_actions: Dict[str, ActionMapping] = field(default_factory=dict)
    # HL action name -> m_s: one program, or one per HL reaction (by name)
    system_actions: Dict[str, Union[ActionMapping, Dict[str, ActionMapping]]] = field(default_factory=dict)

    def map_action_to(self, name: str, params: Tuple[Var, ...], program: Program) -> None:
        self.actions[name] = ActionMapping(params, program)

    def map_agent_action_to(self, name: str, params: Tuple[Var, ...], program: Program) -> None:
        """``m_a(name(params)) = program``; ``params`` are the agent parameters."""
        self.agent_actions[name] = ActionMapping(params, program)

    def map_system_action_to(self, name: str, params: Tuple[Var, ...], program: Program,
                             reaction: str | None = None) -> None:
        """``m_s(name(params, reaction)) = program``, or ``m_s(name(params))``
        without a reaction; ``params`` are the agent parameters."""
        if reaction is None:
            self.system_actions[name] = ActionMapping(params, program)
        else:
            entry = self.system_actions.setdefault(name, {})
            if not isinstance(entry, dict):
                raise ValueError(f"m_s({name}) already has a single program")
            entry[reaction] = ActionMapping(params, program)

    @property
    def is_nondeterministic(self) -> bool:
        """Whether the mapping has separate agent and system images."""
        return bool(self.agent_actions or self.system_actions)

    def map_agent_action(self, action) -> Program:
        """``m_a`` of the HL agent action ``A(args)``."""
        entry = self.agent_actions.get(action.name)
        if entry is None:
            return self.map_action(action)
        return subst_program(entry.program, dict(zip(entry.params, action.args)))

    def map_system_action(self, action) -> Program:
        """``m_s`` of the HL system action ``A(args, e)`` (``A(args)`` if ``A`` has
        no reactions). For a reaction that is not a constant, the result is the
        choice ``(e = r1)? ; m_s(A(args, r1)) | ...`` over the reactions."""
        entry = self.system_actions.get(action.name)
        if entry is None:
            return self.map_action(action)
        if isinstance(entry, ActionMapping):
            return subst_program(entry.program, dict(zip(entry.params, action.args)))
        *args, reaction = action.args
        branches = []
        for name, image in entry.items():
            program = subst_program(image.program, dict(zip(image.params, args)))
            if isinstance(reaction, Const):
                if reaction.name == name:
                    return program
                continue
            branches.append(Seq(TestFormula(Eq(reaction, Const(name, reaction.sort))), program))
        if not branches:
            raise KeyError(f"m_s({action.name}) has no program for reaction {reaction}")
        result = branches[-1]
        for branch in reversed(branches[:-1]):
            result = Choice(branch, result)
        return result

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
    Mappings with agent or system actions are not composed.
    """
    if upper.is_nondeterministic or lower.is_nondeterministic:
        raise ValueError("compose does not support mappings with agent_actions or system_actions")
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
