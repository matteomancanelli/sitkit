"""Warnings about a refinement mapping that are not errors.

:func:`mapping_warnings` checks, for every typing axiom of the high theory, that
its image under the mapping follows from the typing axioms of the low theory. A
typing axiom ``forall x. F(x) -> T(x)`` restricts the HL fluent ``F`` to objects
of type ``T``; if the image of ``F`` (written, or the implicit identity) can hold
for an object outside ``T`` in a low state that satisfies the low typing axioms,
the mapping says something the high theory excludes. The mapping keeps its
meaning: this is only a warning, with the image to write instead.

The check is semantic, with Z3, over the situation-suppressed axioms; an answer
``unknown`` is reported as such.
"""
from __future__ import annotations

from typing import List

import z3

from ..io.printing import pp_formula
from ..sitcalc.formulas import Forall, Implies, PredicateFluent, SuppressedPredicateFluent
from ..sitcalc.situation_ops import suppress_situation
from ..smt.encoder import Z3Encoder
from .mapping import RefinementMapping

__all__ = ["mapping_warnings"]


def _parts(axiom):
    """``(F, params, T)`` for ``forall x. F(x) -> T``, else ``None``."""
    body = axiom.body if isinstance(axiom, Forall) else axiom
    if isinstance(body, Implies) and isinstance(body.left, (PredicateFluent, SuppressedPredicateFluent)):
        return body.left.name, body.left.args, body.right
    return None


def mapping_warnings(mapping: RefinementMapping, low, high, *, timeout_ms: int = 10000) -> List[str]:
    """One message for every typing axiom of ``high`` whose image under ``mapping``
    does not follow (or is not known to follow) from the typing axioms of ``low``."""
    if not high.typing_axioms:
        return []
    encoder = Z3Encoder(low)
    premises = [encoder.encode(suppress_situation(a)) for a in low.typing_axioms]
    sort = high.default_sort
    out = []
    for axiom in high.typing_axioms:
        image = suppress_situation(mapping.map_formula(axiom))
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.add(*encoder.una_constraints(), *premises, z3.Not(encoder.encode(image)))
        answer = solver.check()
        if answer == z3.unsat:
            continue
        shown = pp_formula(suppress_situation(axiom), sort)
        parts = _parts(axiom)
        if parts is None:
            what = "its image"
            hint = ""
        else:
            name, args, guard = parts
            fluent = SuppressedPredicateFluent(name, tuple(args))
            written = suppress_situation(mapping.map_fluent(fluent))
            head = f"{name}({', '.join(a.name for a in args)})"
            what = f"the image of {head}, {pp_formula(written, sort)},"
            hint = (f"; to keep it inside the HL type, write {head}: "
                    f"{pp_formula(suppress_situation(guard), sort)} & {pp_formula(written, sort)}")
        if answer == z3.sat:
            out.append(f"HL typing axiom {shown}: {what} can hold outside the HL type "
                       f"under the LL typing axioms{hint}")
        else:
            out.append(f"HL typing axiom {shown}: Z3 answered unknown, so it is not known whether "
                       f"{what} stays inside the HL type under the LL typing axioms{hint}")
    return out
