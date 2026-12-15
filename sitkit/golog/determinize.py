"""Determinize an iteration-free nondeterministic Golog program.

A nondeterministic Golog program without iteration can be converted into an
*equivalent* deterministic program that takes extra parameters resolving its
nondeterminism:

  1. rename all pick variables apart and replace them by fresh parameters ``y_i``,
     dropping the pick operators (so the ``y_i`` become program parameters);
  2. for each occurrence ``i`` of a nondeterministic branch ``d1 | d2``, replace it
     by ``if z_i = 0 then d1 else d2 endif`` (a *deterministic* conditional), making
     the ``z_i`` (Number-sorted) program parameters.

The two rewrites are done in a single left-to-right pre-order pass so the ``y_i`` /
``z_i`` numbering is deterministic and reproducible. ``if/then/else`` conditionals
are ``IfThenElse`` nodes (not ``Choice``) and are left alone -- only a genuine
``Choice`` introduces a resolution parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set, Tuple

from sitkit.sitcalc.terms import Var, IntLiteral, NUMBER
from sitkit.sitcalc.formulas import Eq
from sitkit.sitcalc.substitution import Subst
from .programs import (
    Program, Nil, PrimAction, TestFormula, Seq, Choice, Pick, Star, IfThenElse,
)
from .substitution import free_object_vars_program, subst_program

__all__ = ["DeterminizeResult", "determinize"]


@dataclass(frozen=True)
class DeterminizeResult:
    """The output of :func:`determinize`.

    ``program`` is the deterministic program ``δ^d``; ``pick_params`` are the
    ``ȳ`` introduced for the pick variables and ``branch_params`` the Number-sorted
    ``z̄`` introduced for the choices, each in left-to-right traversal order.
    """
    program: Program
    pick_params: Tuple[Var, ...]
    branch_params: Tuple[Var, ...]


def determinize(program: Program, avoid: Set[str] = frozenset()) -> DeterminizeResult:
    """Determinize an iteration-free Golog ``program``.

    ``avoid`` is a set of *names* the generated ``y_i`` / ``z_i`` must steer clear
    of, in addition to the program's own free variables (e.g. the HL action's
    formal parameters ``x̄``). Raises ``NotImplementedError`` on ``Star``
    (iteration is unsupported).
    """
    # Names the fresh parameters must not collide with: the program's free
    # variables plus any caller-supplied names (typically the action parameters).
    reserved: Set[str] = {v.name for v in _free_vars(program)} | set(avoid)

    pick_params: List[Var] = []
    branch_params: List[Var] = []
    counters = {"y": 0, "z": 0}

    def fresh(prefix: str, sort) -> Var:
        while True:
            counters[prefix] += 1
            name = f"{prefix}{counters[prefix]}"
            if name not in reserved:
                reserved.add(name)
                return Var(name, sort)

    def rec(p: Program) -> Program:
        if isinstance(p, (Nil, PrimAction, TestFormula)):
            return p

        if isinstance(p, Seq):
            return Seq(rec(p.first), rec(p.second))

        if isinstance(p, IfThenElse):
            # A deterministic conditional: keep it, recurse into the branches.
            return IfThenElse(p.condition, rec(p.then_branch), rec(p.else_branch))

        if isinstance(p, Pick):
            # Rename each bound variable apart to a fresh y_i, drop the pick.
            renaming: Subst = {}
            for v in p.vars:
                y = fresh("y", v.sort)
                renaming[v] = y
                pick_params.append(y)
            renamed_body = subst_program(p.body, renaming)
            return rec(renamed_body)

        if isinstance(p, Choice):
            # A genuine nondeterministic branch: introduce a resolution z_i.
            z = fresh("z", NUMBER)
            branch_params.append(z)
            return IfThenElse(Eq(z, IntLiteral(0)), rec(p.left), rec(p.right))

        if isinstance(p, Star):
            raise NotImplementedError("iteration (Star) is unsupported")

        raise TypeError(f"Unsupported program: {type(p)}")

    result = rec(program)
    return DeterminizeResult(result, tuple(pick_params), tuple(branch_params))


def _free_vars(program: Program) -> Set[Var]:
    """Free variables of ``program`` with a clean error on iteration."""
    if _contains_star(program):
        raise NotImplementedError("iteration (Star) is unsupported")
    return free_object_vars_program(program)


def _contains_star(program: Program) -> bool:
    if isinstance(program, Star):
        return True
    from .traversal import immediate_subprograms
    return any(_contains_star(sub) for sub in immediate_subprograms(program))
