"""Size of Golog programs: number of nodes in the syntax tree.

``nil`` counts 1, a primitive action 1 plus its arguments, a test ``phi?`` 1 plus
``phi``, and sequence, choice, ``pi``, iteration and ``if-then-else`` 1 plus
their parts (and their bound variables or condition). Terms and formulas are
counted as in :mod:`sitkit.sitcalc.metrics`.
"""

from __future__ import annotations

from sitkit.sitcalc.metrics import formula_size, term_size
from .programs import IfThenElse, Pick, PrimAction, Program, TestFormula
from .traversal import immediate_subprograms

__all__ = ["program_size"]


def program_size(program: Program) -> int:
    """Number of nodes of a Golog ``program`` (formulas and terms included)."""
    size = 1
    if isinstance(program, PrimAction):
        size += sum(term_size(t) for t in program.args)
    elif isinstance(program, TestFormula):
        size += formula_size(program.condition)
    elif isinstance(program, IfThenElse):
        size += formula_size(program.condition)
    elif isinstance(program, Pick):
        size += len(program.vars)
    size += sum(program_size(p) for p in immediate_subprograms(program))
    return size
