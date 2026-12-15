from __future__ import annotations

from typing import Set

from sitkit.sitcalc.terms import Var
from sitkit.sitcalc.substitution import *
from .programs import Program, Nil, PrimAction, TestFormula, Seq, Choice, Pick, IfThenElse

__all__ = ["free_object_vars_program", "subst_program"]


def free_object_vars_program(program: Program) -> Set[Var]:
    if isinstance(program, Nil):
        return set()
    if isinstance(program, PrimAction):
        out: Set[Var] = set()
        for arg in program.args:
            out |= free_object_vars_term(arg)
        return out
    if isinstance(program, TestFormula):
        return free_object_vars(program.condition)
    if isinstance(program, Seq):
        return (free_object_vars_program(program.first)
                | free_object_vars_program(program.second))
    if isinstance(program, Choice):
        return (free_object_vars_program(program.left)
                | free_object_vars_program(program.right))
    if isinstance(program, IfThenElse):
        return (free_object_vars(program.condition)
                | free_object_vars_program(program.then_branch)
                | free_object_vars_program(program.else_branch))
    if isinstance(program, Pick):
        return free_object_vars_program(program.body) - set(program.vars)
    raise TypeError(f"Unsupported program: {type(program)}")


def subst_program(program: Program, sigma: Subst) -> Program:
    """Capture-avoiding substitution applied to a Golog program."""
    if isinstance(program, Nil):
        return program

    if isinstance(program, PrimAction):
        return PrimAction(
            name=program.name,
            args=tuple(subst_term(arg, sigma) for arg in program.args),
        )

    if isinstance(program, TestFormula):
        return TestFormula(subst_formula(program.condition, sigma))

    if isinstance(program, Seq):
        return Seq(subst_program(program.first, sigma), subst_program(program.second, sigma))

    if isinstance(program, Choice):
        return Choice(subst_program(program.left, sigma), subst_program(program.right, sigma))

    if isinstance(program, IfThenElse):
        return IfThenElse(
            subst_formula(program.condition, sigma),
            subst_program(program.then_branch, sigma),
            subst_program(program.else_branch, sigma),
        )

    if isinstance(program, Pick):
        bound = set(program.vars)
        filtered = {k: v for k, v in sigma.items() if k not in bound}

        range_free = free_object_vars_in_subst_range(filtered)
        to_rename = bound & range_free

        if to_rename:
            avoid = (free_object_vars_program(program.body) | range_free | bound
                     | set(filtered.keys()))
            renaming: Subst = {}
            new_vars = []
            for v in program.vars:
                if v in to_rename:
                    fresh = fresh_var_like(v, avoid)
                    avoid.add(fresh)
                    renaming[v] = fresh
                    new_vars.append(fresh)
                else:
                    new_vars.append(v)
            renamed_body = subst_program(program.body, renaming)
            return Pick(tuple(new_vars), subst_program(renamed_body, filtered))

        return Pick(program.vars, subst_program(program.body, filtered))

    raise TypeError(f"Unsupported program: {type(program)}")
