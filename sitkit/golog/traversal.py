"""Generic structural traversal of the Golog program AST (cf. sitcalc.traversal)."""

from __future__ import annotations

from typing import Callable, Tuple

from .programs import Program, Nil, PrimAction, TestFormula, Seq, Choice, Pick, Star, IfThenElse

__all__ = ["immediate_subprograms", "map_immediate_subprograms"]


def immediate_subprograms(program: Program) -> Tuple[Program, ...]:
    """The immediate sub-programs of ``program`` (empty for Nil / PrimAction / TestFormula)."""
    if isinstance(program, (Seq, Choice)):
        return (program.first, program.second) if isinstance(program, Seq) \
            else (program.left, program.right)
    if isinstance(program, IfThenElse):
        return (program.then_branch, program.else_branch)
    if isinstance(program, Pick):
        return (program.body,)
    if isinstance(program, Star):
        return (program.body,)
    return ()


def map_immediate_subprograms(program: Program, fn: Callable[[Program], Program]) -> Program:
    """Rebuild ``program`` with ``fn`` applied to each immediate sub-program.

    Programs without sub-programs (Nil, PrimAction, TestFormula) are returned unchanged;
    note that a TestFormula's child is a *formula*, not a program, so it is left to the
    caller to map."""
    if isinstance(program, Seq):
        return Seq(fn(program.first), fn(program.second))
    if isinstance(program, Choice):
        return Choice(fn(program.left), fn(program.right))
    if isinstance(program, IfThenElse):
        # The condition is a *formula*, not a program, so (like TestFormula) it is
        # left untouched here for the caller to map.
        return IfThenElse(program.condition, fn(program.then_branch), fn(program.else_branch))
    if isinstance(program, Pick):
        return Pick(program.vars, fn(program.body))
    if isinstance(program, Star):
        return Star(fn(program.body))
    return program
