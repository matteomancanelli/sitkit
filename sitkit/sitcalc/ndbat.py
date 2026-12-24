"""Nondeterministic basic action theories (NDBATs, De Giacomo and Lespérance).

In an NDBAT some actions have a *reaction*: the agent chooses ``A(x)`` and the
environment chooses the reaction ``e``, so the action that happens is the
*system action* ``A(x, e)``. Here the reaction is an explicit last parameter of
sort ``Reaction``, ranging over the constants listed for the action. Two axioms
describe such an action:

* ``Poss(A(x, e), s)``, the precondition of the system action, an ordinary
  precondition axiom over all the parameters;
* ``Poss_ag(A(x), s)``, the agent precondition, over ``x`` only.

An NDBAT is a basic action theory over the system actions, with the reactions
and the agent preconditions on top: regression, successor state axioms and the
SMT encoding work on it unchanged. A theory where no action has reactions is a
plain :class:`~sitkit.sitcalc.theory.BasicActionTheory`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .axioms import AgentPreconditionAxiom
from .formulas import Eq, Forall, Formula, Or, Top
from .terms import Const, Sort, Var
from .theory import BasicActionTheory
from .validation.common import ValidationContext, ValidationError
from .validation.expressions import validate_formula

__all__ = ["REACTION", "NondeterministicActionTheory", "reaction_guard", "reaction_closure"]

# The sort of reactions. Reserved: a theory cannot declare it.
REACTION = Sort("Reaction")


def reaction_guard(var: Var, reactions: Tuple[Const, ...]) -> Formula:
    """``e = r1 | ... | e = rn``: the reaction is one of those of the action."""
    atoms = tuple(Eq(var, r) for r in reactions)
    return atoms[0] if len(atoms) == 1 else Or(atoms)


def reaction_closure(*theories) -> Formula:
    """``forall e:Reaction. e = r1 | ... | e = rn`` over the reactions of
    ``theories``: there are no other reactions (``true`` if there are none)."""
    names = {}
    for theory in theories:
        for rs in getattr(theory, "reactions", {}).values():
            for r in rs:
                names.setdefault(r.name, r)
    if not names:
        return Top()
    e = Var("e", REACTION)
    return Forall((e,), reaction_guard(e, tuple(names[n] for n in sorted(names))))


@dataclass
class NondeterministicActionTheory(BasicActionTheory):
    # Action name -> its reactions, constants of sort Reaction, in input order.
    reactions: Dict[str, Tuple[Const, ...]] = field(default_factory=dict)
    agent_precondition_axioms: Dict[str, AgentPreconditionAxiom] = field(default_factory=dict)

    def is_nondeterministic(self, action_name: str) -> bool:
        return action_name in self.reactions

    def agent_arg_sorts(self, action_name: str) -> Tuple[Sort, ...]:
        """The sorts of the agent action ``A(x)``: without the reaction."""
        sorts = self.actions[action_name].arg_sorts
        return sorts[:-1] if self.is_nondeterministic(action_name) else sorts

    def reaction_constants(self) -> Dict[str, Const]:
        """Every reaction constant, by name."""
        return {r.name: r for rs in self.reactions.values() for r in rs}

    def set_reactions(self, action_name: str, reactions: Tuple[Const, ...]) -> None:
        if action_name in self.reactions:
            raise ValueError(f"Reactions of action '{action_name}' are already set.")
        self.reactions[action_name] = tuple(reactions)

    def add_agent_precondition_axiom(self, axiom: AgentPreconditionAxiom) -> None:
        name = axiom.action.name
        if name in self.agent_precondition_axioms:
            raise ValueError(f"Agent precondition axiom for action '{name}' already exists.")
        self.agent_precondition_axioms[name] = axiom

    def validate(self) -> List[ValidationError]:
        errs = super().validate()

        def error(kind: str, location: str, message: str) -> None:
            errs.append(ValidationError(kind=kind, location=location, message=message))

        for name, symbol in self.actions.items():
            last = symbol.arg_sorts[-1] if symbol.arg_sorts else None
            if REACTION in symbol.arg_sorts[:-1]:
                error("reaction", f"actions[{name}]",
                      "a parameter of sort Reaction must be the last one.")
            if last == REACTION and name not in self.reactions:
                error("reaction", f"actions[{name}]",
                      "the last parameter has sort Reaction, but the action has no reactions.")

        for name, reactions in self.reactions.items():
            location = f"reactions[{name}]"
            symbol = self.actions.get(name)
            if symbol is None:
                error("reaction", location, f"reactions for unknown action '{name}'.")
                continue
            if not symbol.arg_sorts or symbol.arg_sorts[-1] != REACTION:
                error("reaction", location, "an action with reactions needs a last parameter of sort Reaction.")
            if not reactions:
                error("reaction", location, "the list of reactions is empty.")
            if len(set(reactions)) != len(reactions):
                error("reaction", location, "a reaction is listed twice.")
            for r in reactions:
                if not isinstance(r, Const) or r.sort != REACTION:
                    error("reaction", location, f"reaction {r!r} is not a constant of sort Reaction.")
            if name not in self.agent_precondition_axioms:
                error("missing-agent-precondition-axiom", "agent_precondition_axioms",
                      f"Missing agent precondition axiom for action '{name}'.")

        for name, axiom in self.agent_precondition_axioms.items():
            location = f"agent_precondition_axioms[{name}]"
            if name not in self.reactions:
                error("orphan-agent-precondition-axiom", location,
                      f"Agent precondition axiom for action '{name}', which has no reactions.")
                continue
            params = axiom.action.params
            if tuple(p.sort for p in params) != self.agent_arg_sorts(name):
                error("arity", location,
                      "the agent action must have the parameters of the action without the reaction.")
            context = ValidationContext(object_vars={p: p.sort for p in params},
                                        situation_vars={axiom.situation})
            errs.extend(validate_formula(axiom.rhs, self, context, uniform_in=axiom.situation,
                                         location=f"{location}.rhs"))
        return errs
