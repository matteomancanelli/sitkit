"""A theory taken over the objects of one instance: ground actions and fluents.

A ground action has a precondition and conditional effects, all propositional
formulas over the ground fluent atoms (:mod:`sitkit.ground.props`): rigid
predicates and equalities are already decided by the instance. A state is the
set of true ground fluent atoms. The successor of a state follows the successor
state axiom ``F(do(a, s)) <-> γ⁺ ∨ (F ∧ ¬γ⁻)``: effect conditions are evaluated in
the state before the action, and an atom both added and deleted is added.

The ground actions of an NDBAT are its system actions ``A(o, e)``, with ``e``
among the reactions of ``A``; the agent precondition of ``A(o)`` is kept apart.
Functional fluents are not supported.

With ``prune``, an action whose precondition has a conjunct ``T(x)``, with ``T``
rigid and ``x`` a parameter, is grounded only for the objects of ``T``: the
others would have a precondition false in every state (typed PDDL parameters
become such conjuncts). Actions with reactions are always grounded in full.
:meth:`GroundTheory.add_action` grounds one more action when it is needed.

This module uses no solver and no regression.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Tuple

from ..sitcalc.formulas import And, Predicate
from ..sitcalc.terms import Var
from .instance import Instance, instance_objects
from .props import conj, disj, evaluate, ground_formula, neg

__all__ = ["GroundAction", "GroundTheory", "GroundingError", "ground_theory"]


class GroundingError(ValueError):
    """A theory that cannot be grounded (unsupported construct, or over the limit)."""


@dataclass(frozen=True)
class GroundAction:
    key: tuple                      # (name, arg1, ..., argn), the reaction last for a system action
    precondition: object            # a propositional formula
    adds: Tuple[Tuple[tuple, object], ...]      # (atom, condition)
    deletes: Tuple[Tuple[tuple, object], ...]


@dataclass
class GroundTheory:
    theory: object
    objects: Dict[str, List[str]]
    rigid: frozenset                 # the true rigid atoms
    fluents: frozenset               # the names of the fluents
    atoms: Tuple[tuple, ...]         # every ground fluent atom
    initial: frozenset               # the true fluent atoms of the instance
    actions: Dict[tuple, GroundAction]
    agent: Dict[tuple, object] = field(default_factory=dict)   # agent action -> Poss_ag

    def formula(self, formula, env=None):
        """``formula`` (of the theory) over the objects, as a propositional formula."""
        return ground_formula(formula, self.objects, self.fluents, self.rigid, env)

    def possible(self, key: tuple, state) -> bool:
        return evaluate(self.actions[key].precondition, state)

    def effects(self, key: tuple, state) -> frozenset:
        """The state after the effects of ``key``, whether or not it is possible."""
        action = self.actions[key]
        added = {a for a, c in action.adds if evaluate(c, state)}
        deleted = {a for a, c in action.deletes if evaluate(c, state)}
        return frozenset((set(state) - deleted) | added)

    def successor(self, key: tuple, state) -> Optional[frozenset]:
        """The state after ``key``, or ``None`` if it is not possible."""
        if not self.possible(key, state):
            return None
        return self.effects(key, state)

    def reactions(self, name: str) -> Tuple[str, ...]:
        return tuple(r.name for r in getattr(self.theory, "reactions", {}).get(name, ()))

    def add_action(self, key: tuple) -> GroundAction:
        """The ground action ``key``, grounded now if :func:`ground_theory` left it out."""
        found = self.actions.get(key)
        if found is None:
            found = self.actions[key] = _ground_action(self.theory, key, self.objects, self.fluents,
                                                       self.rigid, _effects_by_action(self.theory))
        return found


def ground_theory(theory, instance: Instance, *, limit: int = 1_000_000, prune: bool = False) -> GroundTheory:
    """``theory`` over the objects of ``instance``. Raises :class:`GroundingError`
    when the ground atoms and actions are more than ``limit``. ``prune``: leave
    out the actions excluded by a rigid unary conjunct of their precondition."""
    if theory.functional_fluents:
        raise GroundingError("functional fluents are not supported by the grounding")
    objects = instance_objects(theory, instance)
    fluents = frozenset(theory.fluents)
    rigid = frozenset(a for a in instance.atoms if a[0] not in fluents)
    initial = frozenset(a for a in instance.atoms if a[0] in fluents)
    used = 0

    def charge(amount=1):
        nonlocal used
        used += amount
        if used > limit:
            raise GroundingError(f"grounding needs more than {limit} atoms and actions")

    def values(sorts):
        return product(*(objects.get(s.name, ()) for s in sorts))

    atoms = []
    for name, symbol in theory.fluents.items():
        for args in values(symbol.arg_sorts):
            charge()
            atoms.append((name, *args))

    by_action = _effects_by_action(theory)
    reactions = getattr(theory, "reactions", {})
    actions: Dict[tuple, GroundAction] = {}
    agent: Dict[tuple, object] = {}
    for name, symbol in theory.actions.items():
        sorts = symbol.arg_sorts
        nd = name in reactions
        domains = [list(objects.get(s.name, ())) for s in (sorts[:-1] if nd else sorts)]
        if nd:
            domains.append([r.name for r in reactions[name]])
        pre = theory.precondition_axioms[name]
        if prune and not nd:
            for i, kept in _rigid_filters(pre, fluents, rigid).items():
                domains[i] = [o for o in domains[i] if o in kept]
        for args in product(*domains):
            charge()
            key = (name, *args)
            actions[key] = _ground_action(theory, key, objects, fluents, rigid, by_action)
        if nd and name in theory.agent_precondition_axioms:
            ag = theory.agent_precondition_axioms[name]
            for args in product(*domains[:-1]):
                agent[(name, *args)] = ground_formula(ag.rhs, objects, fluents, rigid,
                                                      dict(zip(ag.action.params, args)))
    return GroundTheory(theory, objects, rigid, fluents, tuple(atoms), initial, actions, agent)


def _effects_by_action(theory) -> Dict[str, list]:
    by_action: Dict[str, list] = {}
    for axiom in theory.effect_axioms:
        by_action.setdefault(axiom.action.name, []).append(axiom)
    return by_action


def _rigid_filters(pre, fluents, rigid) -> Dict[int, set]:
    """Parameter position -> the objects ``o`` with ``T(o)`` true, for every
    conjunct ``T(x)`` of the precondition with ``T`` rigid and ``x`` a parameter."""
    params = list(pre.action.params)
    parts = pre.rhs.parts if isinstance(pre.rhs, And) else (pre.rhs,)
    out: Dict[int, set] = {}
    for part in parts:
        if (isinstance(part, Predicate) and part.name not in fluents and len(part.args) == 1
                and isinstance(part.args[0], Var) and part.args[0] in params):
            i = params.index(part.args[0])
            kept = {a[1] for a in rigid if a[0] == part.name and len(a) == 2}
            out[i] = kept if i not in out else out[i] & kept
    return out


def _ground_action(theory, key: tuple, objects, fluents, rigid, by_action) -> GroundAction:
    name, args = key[0], key[1:]
    pre = theory.precondition_axioms[name]
    env = dict(zip(pre.action.params, args))
    precondition = ground_formula(pre.rhs, objects, fluents, rigid, env)
    adds, deletes = [], []
    for axiom in by_action.get(name, ()):
        local = dict(zip(axiom.action.params, args))
        extra = [v for v in dict.fromkeys(axiom.fluent.params) if v not in local]
        for combo in product(*(objects.get(v.sort.name, ()) for v in extra)):
            full = {**local, **dict(zip(extra, combo))}
            condition = ground_formula(axiom.condition, objects, fluents, rigid, full)
            if condition is False:
                continue
            atom_ = (axiom.fluent.name, *(full[v] for v in axiom.fluent.params))
            (adds if axiom.positive else deletes).append((atom_, condition))
    return GroundAction(key, precondition, _merge(adds), _merge(deletes))


def _merge(pairs) -> tuple:
    """One condition per atom: the disjunction of its conditions."""
    by_atom: Dict[tuple, list] = {}
    for atom_, condition in pairs:
        by_atom.setdefault(atom_, []).append(condition)
    return tuple((a, disj(cs)) for a, cs in by_atom.items())
