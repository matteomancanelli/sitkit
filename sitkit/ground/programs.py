"""Golog programs over the objects of an instance: their branches.

A program without iteration, taken over finite objects, is a finite set of
*branches*: deterministic sequences of ground actions and tests, one for each way
of resolving its choices and picks. A step is ``("action", key)`` or
``("test", p)`` with ``p`` a propositional formula.

Two things keep the expansion small:

* the variables of a pick are bound lazily, at the first step that uses them;
* a step that can never run is cut where it appears, with its branch: an action
  that is not a ground action of the instance or whose precondition is false
  for every state (its rigid part fails), a test that is false for every state.
  A test that is true for every state is dropped.

A primitive action with the arity of an agent action of an NDBAT (no reaction)
is the choice of its system actions, one per reaction. This module uses no
solver and no regression.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List

from ..golog.programs import Choice, IfThenElse, Nil, Pick, PrimAction, Seq, Star, TestFormula
from ..sitcalc.formulas import Not
from ..sitcalc.substitution import free_object_vars
from ..sitcalc.terms import Const, Var
from .props import evaluate
from .theory import GroundingError, GroundTheory

__all__ = ["Branch", "expand_program", "expand_bindings", "execute", "executions"]


@dataclass(frozen=True)
class Branch:
    steps: tuple

    def actions(self) -> List[tuple]:
        return [value for kind, value in self.steps if kind == "action"]


_UNBOUND = object()


def expand_program(program, ground: GroundTheory, env: Dict[Var, str] | None = None, *,
                   limit: int = 1_000_000) -> List[Branch]:
    """The branches of ``program`` with the values ``env`` of its free variables.
    Raises :class:`GroundingError` past ``limit`` steps or on iteration."""
    return [branch for branch, _ in _expand(program, ground, dict(env or {}), (), limit)]


def expand_bindings(params, program, ground: GroundTheory, env: Dict[Var, str] | None = None, *,
                    limit: int = 1_000_000) -> Dict[tuple, List[Branch]]:
    """The branches of ``program`` for every value of ``params`` at once:
    values of ``params`` -> branches. The parameters are bound lazily, like the
    variables of a pick, so values for which no branch survives cost nothing
    and are not listed. ``env`` gives the other free variables."""
    out: Dict[tuple, List[Branch]] = {}
    for branch, end in _expand(program, ground, dict(env or {}), tuple(params), limit):
        out.setdefault(tuple(end[p] for p in params), []).append(branch)
    return out


def _expand(program, ground: GroundTheory, env: Dict[Var, str], params: tuple, limit: int):
    """Pairs (branch, values of ``params``), with ``params`` bound lazily."""
    theory = ground.theory
    reactions = getattr(theory, "reactions", {})
    objects = ground.objects
    used = 0

    def charge(amount=1):
        nonlocal used
        used += amount
        if used > limit:
            raise GroundingError(f"expanding the program over the objects needs more than {limit} steps")

    def value(term, env):
        if isinstance(term, Var):
            return env[term]
        if isinstance(term, Const):
            return term.name
        raise GroundingError(f"cannot evaluate the term {term!r} over the objects")

    def bind(variables, env):
        free = [v for v in dict.fromkeys(variables) if env.get(v) is _UNBOUND]
        for combo in product(*(objects.get(v.sort.name, ()) for v in free)):
            charge()
            yield {**env, **dict(zip(free, combo))}

    def action_steps(name, args):
        """The steps for ``name(args)``: one, or one per reaction for an agent action."""
        symbol = theory.actions.get(name)
        if symbol is None:
            raise GroundingError(f"{name} is not an action")
        keys = [(name, *args)]
        if name in reactions and len(args) == len(symbol.arg_sorts) - 1:
            keys = [(name, *args, r.name) for r in reactions[name]]
        out = []
        for key in keys:
            action = ground.actions.get(key)
            if action is not None and action.precondition is not False:
                out.append(key)
        return out

    def expand(program, env) -> list:
        charge()
        if isinstance(program, Nil):
            return [((), env)]
        if isinstance(program, PrimAction):
            out = []
            for full in bind([a for a in program.args if isinstance(a, Var)], env):
                args = tuple(value(a, full) for a in program.args)
                for key in action_steps(program.name, args):
                    out.append(((("action", key),), full))
            return out
        if isinstance(program, TestFormula):
            out = []
            for full in bind(sorted(free_object_vars(program.condition), key=repr), env):
                p = ground.formula(program.condition, full)
                if p is True:
                    out.append(((), full))
                elif p is not False:
                    out.append(((("test", p),), full))
            return out
        if isinstance(program, Seq):
            out = []
            for head, mid in expand(program.first, env):
                for tail, end in expand(program.second, mid):
                    charge()
                    out.append((head + tail, end))
            return out
        if isinstance(program, Choice):
            return expand(program.left, env) + expand(program.right, env)
        if isinstance(program, IfThenElse):
            return (expand(Seq(TestFormula(program.condition), program.then_branch), env)
                    + expand(Seq(TestFormula(Not(program.condition)), program.else_branch), env))
        if isinstance(program, Pick):
            inner = {**env, **{v: _UNBOUND for v in program.vars}}
            out = []
            for steps, end in expand(program.body, inner):
                # a variable that no step uses only needs an object of its sort
                if all(objects.get(v.sort.name) for v in program.vars if end[v] is _UNBOUND):
                    outer = {k: v for k, v in end.items() if k not in program.vars}
                    outer.update({v: env[v] for v in program.vars if v in env})
                    out.append((steps, outer))
            return out
        if isinstance(program, Star):
            raise GroundingError("iteration is not supported in a program over the objects")
        raise GroundingError(f"unsupported program {type(program).__name__}")

    start = {**env, **{p: _UNBOUND for p in params}}
    out = []
    for steps, end in expand(program, start):
        free = [p for p in params if end[p] is _UNBOUND]
        for combo in product(*(objects.get(p.sort.name, ()) for p in free)):
            charge()
            out.append((Branch(steps), {**end, **dict(zip(free, combo))}))
    return out


def execute(branch: Branch, ground: GroundTheory, state):
    """The state after ``branch`` from ``state``, or ``None`` if a step cannot run."""
    for kind, value in branch.steps:
        if kind == "test":
            if not evaluate(value, state):
                return None
        else:
            state = ground.successor(value, state)
            if state is None:
                return None
    return state


def executions(branches, ground: GroundTheory, state) -> list:
    """The pairs (branch, final state) of the branches that run from ``state``."""
    out = []
    for branch in branches:
        final = execute(branch, ground, state)
        if final is not None:
            out.append((branch, final))
    return out
