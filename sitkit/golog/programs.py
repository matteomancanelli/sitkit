from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from sitkit.sitcalc.formulas import Formula
from sitkit.sitcalc.terms import ActionConst, Term, Var

__all__ = [
    "Program", "Nil", "PrimAction", "TestFormula", "Seq", "Choice", "Pick",
    "Star", "IfThenElse", "if_then_else", "if_then", "as_action_term"
]


@dataclass(frozen=True)
class Program:
    pass


@dataclass(frozen=True)
class Nil(Program):
    pass


@dataclass(frozen=True)
class PrimAction(Program):
    name: str
    args: Tuple[Term, ...]


@dataclass(frozen=True)
class TestFormula(Program):
    """The Golog formula-test program ``condition?``."""

    condition: Formula
    __test__ = False  # the Golog test construct, not a pytest test class


@dataclass(frozen=True)
class Seq(Program):
    first: Program
    second: Program


@dataclass(frozen=True)
class Choice(Program):
    left: Program
    right: Program


@dataclass(frozen=True)
class Pick(Program):
    vars: Tuple[Var, ...]
    body: Program


@dataclass(frozen=True)
class Star(Program):
    body: Program


@dataclass(frozen=True)
class IfThenElse(Program):
    """A *deterministic* conditional ``if phi then d1 else d2 endif``.

    Semantically this is the program ``(phi?; d1) | (~phi?; d2)``, and
    regression expands it to that disjunction. It is kept as a distinct node so
    that a genuine nondeterministic ``Choice`` can be told apart from an
    ordinary conditional. :func:`~sitkit.golog.determinize.determinize` relies on
    this distinction: it introduces a resolution parameter for every ``Choice``
    but leaves conditionals alone.
    """
    condition: Formula
    then_branch: Program
    else_branch: Program

def if_then_else(condition: Formula, then_branch: Program, else_branch: Program) -> Program:
    """``if phi then d1 else d2 endif``, i.e. ``IfThenElse(phi, d1, d2)``."""
    return IfThenElse(condition, then_branch, else_branch)


def if_then(condition: Formula, then_branch: Program) -> Program:
    """``if phi then d1 endif``, i.e. ``IfThenElse(phi, d1, nil)``."""
    return IfThenElse(condition, then_branch, Nil())


def as_action_term(action: PrimAction) -> ActionConst:
    """The action term ``A(t1, ..., tn)`` of the primitive action ``action``."""
    return ActionConst(name=action.name, args=action.args)
