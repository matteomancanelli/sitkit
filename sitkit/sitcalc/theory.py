from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .formulas import Formula
from .terms import Const, Sort
from .axioms import (
    ActionPreconditionAxiom, SuccessorStateAxiom, EffectAxiom,
    FunctionalSuccessorStateAxiom, FunctionalEffectAxiom,
)
from .symbols import ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol
from .validation.bat import validate_bat
from .validation.common import ValidationError, format_errors

__all__ = ["BasicActionTheory"]


@dataclass
class BasicActionTheory:
    name: str

    actions: Dict[str, ActionSymbol] = field(default_factory=dict)
    fluents: Dict[str, PredicateFluentSymbol] = field(default_factory=dict)
    functional_fluents: Dict[str, FunctionalFluentSymbol] = field(default_factory=dict)

    initial_axioms: List[Formula] = field(default_factory=list)
    state_constraints: List[Formula] = field(default_factory=list)
    # Typing axioms (``F(x) -> t(x)``, inclusion and disjointness of types),
    # uniform in ``s``: part of the encoding of a typed input, kept apart from
    # the initial axioms and the state constraints. Optional.
    typing_axioms: List[Formula] = field(default_factory=list)

    precondition_axioms: Dict[str, ActionPreconditionAxiom] = field(default_factory=dict)
    successor_state_axioms: Dict[str, SuccessorStateAxiom] = field(default_factory=dict)
    functional_ssas: Dict[str, FunctionalSuccessorStateAxiom] = field(default_factory=dict)

    # Effect axioms are an optional intermediate representation: the abstraction
    # operations synthesize them and then derive successor state axioms (Reiter).
    effect_axioms: List[EffectAxiom] = field(default_factory=list)
    functional_effect_axioms: List[FunctionalEffectAxiom] = field(default_factory=list)

    # The declared vocabulary besides actions and fluents, as written in the
    # input: sorts (by name), the sort of a parameter written without one, rigid
    # predicates and object constants. Optional: a theory built in code may leave
    # them empty, and then they are found from the axioms where needed.
    sorts: Dict[str, Sort] = field(default_factory=dict)
    default_sort: Optional[Sort] = None
    predicates: Dict[str, Tuple[Sort, ...]] = field(default_factory=dict)
    constants: Dict[str, Const] = field(default_factory=dict)

    def get_precondition_axiom(self, action_name: str) -> ActionPreconditionAxiom:
        return self.precondition_axioms[action_name]

    def get_ssa(self, fluent_name: str) -> SuccessorStateAxiom:
        return self.successor_state_axioms[fluent_name]

    def get_functional_ssa(self, fluent_name: str) -> FunctionalSuccessorStateAxiom:
        return self.functional_ssas[fluent_name]


    def register_action(self, symbol: ActionSymbol) -> None:
        if symbol.name in self.actions:
            raise ValueError(f"Action '{symbol.name}' is already registered.")
        self.actions[symbol.name] = symbol

    def register_fluent(self, symbol: PredicateFluentSymbol) -> None:
        if symbol.name in self.fluents:
            raise ValueError(f"Fluent '{symbol.name}' is already registered.")
        self.fluents[symbol.name] = symbol

    def register_functional_fluent(self, symbol: FunctionalFluentSymbol) -> None:
        if symbol.name in self.functional_fluents:
            raise ValueError(f"Functional fluent '{symbol.name}' is already registered.")
        self.functional_fluents[symbol.name] = symbol
    

    # NOTE: the add_* methods only enforce cheap structural invariants (no
    # duplicate heads). Semantic validation (sorts, arities, free variables,
    # coverage) is opt-in: call `theory.validate()` / `theory.assert_valid()`
    # when you want it, e.g. after authoring a theory or to check synthesized
    # output. This keeps half-built intermediate theories (during synthesis)
    # from being rejected.

    def add_initial_axiom(self, formula: Formula) -> None:
        self.initial_axioms.append(formula)

    def add_state_constraint(self, formula: Formula) -> None:
        self.state_constraints.append(formula)

    def add_typing_axiom(self, formula: Formula) -> None:
        self.typing_axioms.append(formula)

    def add_precondition_axiom(self, axiom: ActionPreconditionAxiom) -> None:
        action_name = axiom.action.name
        if action_name in self.precondition_axioms:
            raise ValueError(f"Precondition axiom for action '{action_name}' already exists.")
        self.precondition_axioms[action_name] = axiom

    def add_successor_state_axiom(self, axiom: SuccessorStateAxiom) -> None:
        fluent_name = axiom.fluent.name
        if fluent_name in self.successor_state_axioms:
            raise ValueError(f"Successor state axiom for fluent '{fluent_name}' already exists.")
        self.successor_state_axioms[fluent_name] = axiom

    def add_functional_successor_state_axiom(self, axiom: FunctionalSuccessorStateAxiom) -> None:
        fluent_name = axiom.fluent.name
        if fluent_name in self.functional_ssas:
            raise ValueError(f"Functional SSA for fluent '{fluent_name}' already exists.")
        self.functional_ssas[fluent_name] = axiom

    def add_effect_axiom(self, axiom: EffectAxiom) -> None:
        self.effect_axioms.append(axiom)

    def add_functional_effect_axiom(self, axiom: FunctionalEffectAxiom) -> None:
        self.functional_effect_axioms.append(axiom)


    def entails(self, formula: Formula) -> bool:
        """Does this theory entail ``formula`` over the initial situation?

        Regresses ``formula`` to ``S0`` and checks it against the initial
        database under the state constraints (via the SMT core). Imported
        lazily to avoid a package import cycle (the SMT layer depends on the
        theory).
        """
        from sitkit.smt.verifier import Verifier
        return Verifier(self).evaluate_initial(formula)


    def validate(self) -> List[ValidationError]:
        return validate_bat(self)

    def assert_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError(format_errors(errors))
    