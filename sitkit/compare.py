"""Do two theories, or two mappings, say the same thing?

Used to check that the same input written in two formats (PDDL and YAML) gives
the same theory. :func:`compare_theories` checks

1. the signature: sorts, fluents, rigid predicates, constants, actions with the
   sorts of their parameters, and reactions;
2. that every axiom of one is equivalent to the corresponding axiom of the
   other: preconditions, agent preconditions, successor state axioms (so the
   effects), the initial axioms together, the typing axioms together and the
   state constraints together.

:func:`compare_mappings` checks, for two mappings between two such pairs of
theories, that the images of every HL fluent are equivalent and that, for every
HL action ``A`` and its programs (one, or the agent and system programs, one per
reaction), the regressions ``R[true, m(A)]`` and ``R[m(F), m(A)]`` for every HL
fluent ``F`` are equivalent. These are the formulas the obligations are made of.
An agent program is regressed with each call ``B(x)`` of an LL action with
reactions read as ``pi e:Reaction. B(x, e)``, the choice of its outcomes; the
agent preconditions themselves are compared with the theories.

Names of parameters do not matter (they are matched by position). Reactions
may have different names on the two sides: ``reactions`` maps a reaction name of
the second theory to the name it has in the first (``{"ok": "r1"}``).

Equivalence is decided by Z3 without background axioms. An answer that is not
``unsat`` within the time limit is reported as a difference: an unknown result
never counts as equivalent. Each function returns the list of differences,
empty when the two are the same.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import z3

from sitkit.sitcalc.terms import Const, Var, NUMBER
from sitkit.sitcalc.formulas import And, Iff, Not, Top, SuppressedPredicateFluent
from sitkit.sitcalc.substitution import subst_formula
from sitkit.sitcalc.situation_ops import suppress_situation, is_situation_suppressed
from sitkit.sitcalc.traversal import (
    map_immediate_subformulas, map_immediate_subterms, map_immediate_terms,
)
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.terms import SituationVar
from sitkit.golog.programs import PrimAction, TestFormula, Pick
from sitkit.golog.substitution import subst_program
from sitkit.golog.traversal import map_immediate_subprograms
from sitkit.sitcalc.ndbat import REACTION
from sitkit.smt.encoder import Z3Encoder

__all__ = ["compare_theories", "compare_mappings"]

_S = SituationVar("s")


# ------------------------------------------------------------------ renaming

def _rename_consts_term(term, consts):
    term = map_immediate_subterms(term, lambda t: _rename_consts_term(t, consts))
    return consts.get(term, term) if isinstance(term, Const) else term


def _rename_consts(formula, consts: Dict[Const, Const]):
    if not consts:
        return formula
    formula = map_immediate_subformulas(formula, lambda f: _rename_consts(f, consts))
    return map_immediate_terms(formula, lambda t: _rename_consts_term(t, consts))


def _rename_program(program, consts: Dict[Const, Const]):
    if not consts:
        return program
    program = map_immediate_subprograms(program, lambda p: _rename_program(p, consts))
    if isinstance(program, PrimAction):
        return PrimAction(program.name, tuple(_rename_consts_term(a, consts) for a in program.args))
    if isinstance(program, TestFormula):
        return TestFormula(_rename_consts(program.condition, consts))
    return program


def _as_system(program, low):
    """Read each agent call ``B(x)`` of an action with reactions as ``pi e. B(x, e)``."""
    reactions = getattr(low, "reactions", {})
    program = map_immediate_subprograms(program, lambda p: _as_system(p, low))
    if isinstance(program, PrimAction) and program.name in reactions:
        arity = len(low.actions[program.name].arg_sorts)
        if len(program.args) == arity - 1:
            e = Var("e_outcome", REACTION)
            return Pick((e,), PrimAction(program.name, program.args + (e,)))
    return program


def _reaction_consts(reactions: Optional[Mapping[str, str]]) -> Dict[Const, Const]:
    return {Const(b, REACTION): Const(a, REACTION) for b, a in (reactions or {}).items()}


# ------------------------------------------------------------------ checking

class _Checker:
    def __init__(self, theory, timeout_ms: int):
        self.encoder = Z3Encoder(theory)
        self.timeout_ms = timeout_ms
        self.differences: List[str] = []

    def equivalent(self, what: str, f, g) -> None:
        f = f if is_situation_suppressed(f) else suppress_situation(f)
        g = g if is_situation_suppressed(g) else suppress_situation(g)
        try:
            encoded = self.encoder.encode(Not(Iff(f, g)))
        except Exception as exc:     # outside the encodable fragment
            self.differences.append(f"{what}: cannot be compared ({exc})")
            return
        solver = z3.Solver()
        solver.set(timeout=self.timeout_ms)
        for c in self.encoder.una_constraints():
            solver.add(c)
        solver.add(encoded)
        result = solver.check()
        if result == z3.sat:
            self.differences.append(f"{what}: not equivalent")
        elif result != z3.unsat:
            self.differences.append(f"{what}: unknown ({solver.reason_unknown()})")


def _sorts(theory) -> set:
    names = {s for s in getattr(theory, "sorts", {}) if s != NUMBER.name}
    if not names:
        for sym in list(theory.fluents.values()) + list(theory.actions.values()):
            names |= {s.name for s in sym.arg_sorts}
    return names - {REACTION.name}


def _signature(theory, reactions: Dict[str, str]) -> dict:
    rs = getattr(theory, "reactions", {})
    return {
        "sorts": sorted(_sorts(theory)),
        "fluents": {n: tuple(s.name for s in f.arg_sorts) for n, f in theory.fluents.items()},
        "predicates": {n: tuple(s.name for s in ss) for n, ss in getattr(theory, "predicates", {}).items()},
        "constants": {n: c.sort.name for n, c in getattr(theory, "constants", {}).items()},
        "actions": {n: tuple(s.name for s in a.arg_sorts) for n, a in theory.actions.items()},
        "reactions": {n: sorted(reactions.get(c.name, c.name) for c in cs) for n, cs in rs.items()},
    }


def compare_theories(a, b, *, reactions: Optional[Mapping[str, str]] = None,
                     timeout_ms: int = 20000) -> List[str]:
    """Differences between theories ``a`` and ``b`` (empty if they are the same)."""
    reactions = dict(reactions or {})
    sa, sb = _signature(a, {}), _signature(b, reactions)
    out: List[str] = []
    for key in sa:
        if sa[key] != sb[key]:
            out.append(f"{key} differ: {sa[key]} != {sb[key]}")
    if out:
        return out
    consts = _reaction_consts(reactions)
    check = _Checker(a, timeout_ms)

    def renamed(f, params_b, params_a):
        f = subst_formula(f, {vb: va for vb, va in zip(params_b, params_a) if vb != va})
        return _rename_consts(f, consts)

    for name, ax in a.precondition_axioms.items():
        bx = b.precondition_axioms[name]
        check.equivalent(f"precondition of {name}", ax.rhs,
                         renamed(bx.rhs, bx.action.params, ax.action.params))
    agent_a = getattr(a, "agent_precondition_axioms", {})
    agent_b = getattr(b, "agent_precondition_axioms", {})
    if set(agent_a) != set(agent_b):
        check.differences.append(f"agent preconditions for {sorted(agent_a)} != {sorted(agent_b)}")
    for name in set(agent_a) & set(agent_b):
        ax, bx = agent_a[name], agent_b[name]
        check.equivalent(f"agent precondition of {name}", ax.rhs,
                         renamed(bx.rhs, bx.action.params, ax.action.params))
    for name, ax in a.successor_state_axioms.items():
        bx = b.successor_state_axioms.get(name)
        if bx is None:
            check.differences.append(f"no successor state axiom for {name} in the second theory")
            continue
        check.equivalent(f"successor state axiom of {name}", ax.rhs,
                         renamed(bx.rhs, bx.fluent.params, ax.fluent.params))
    for name in set(b.successor_state_axioms) - set(a.successor_state_axioms):
        check.differences.append(f"no successor state axiom for {name} in the first theory")
    for label, field in (("initial axioms", "initial_axioms"), ("typing axioms", "typing_axioms"),
                         ("state constraints", "state_constraints")):
        fa, fb = list(getattr(a, field, [])), list(getattr(b, field, []))
        if fa or fb:
            check.equivalent(label, And(tuple(fa)) if fa else Top(),
                             _rename_consts(And(tuple(fb)), consts) if fb else Top())
    return out + check.differences


# ------------------------------------------------------------------ mappings

def _fluent_image(mapping, high, name) -> Tuple[Tuple[Var, ...], object]:
    entry = mapping.fluents.get(name)
    if entry is not None:
        return entry.params, entry.formula
    params = tuple(Var(f"y{i}", s) for i, s in enumerate(high.fluents[name].arg_sorts, 1))
    return params, SuppressedPredicateFluent(name, params)


def _programs(mapping, name) -> Dict[str, Tuple[Tuple[Var, ...], object]]:
    """The programs of HL action ``name``: {"": m} or {"agent": m_a, "system[:r]": m_s}."""
    if name in mapping.actions:
        e = mapping.actions[name]
        return {"": (e.params, e.program)}
    out = {}
    if name in mapping.agent_actions:
        e = mapping.agent_actions[name]
        out["agent"] = (e.params, e.program)
    sys_ = mapping.system_actions.get(name)
    if isinstance(sys_, dict):
        for r, e in sys_.items():
            out[f"system:{r}"] = (e.params, e.program)
    elif sys_ is not None:
        out["system"] = (sys_.params, sys_.program)
    return out


def compare_mappings(ma, low_a, high_a, mb, low_b, high_b, *,
                     reactions: Optional[Mapping[str, str]] = None,
                     timeout_ms: int = 20000) -> List[str]:
    """Differences between mapping ``ma`` (from ``high_a`` to ``low_a``) and ``mb``."""
    reactions = dict(reactions or {})
    consts = _reaction_consts(reactions)
    check = _Checker(low_a, timeout_ms)
    fluents = sorted(high_a.fluents)
    if sorted(high_b.fluents) != fluents:
        return [f"HL fluents differ: {fluents} != {sorted(high_b.fluents)}"]
    images = {}
    for name in fluents:
        pa, fa = _fluent_image(ma, high_a, name)
        pb, fb = _fluent_image(mb, high_b, name)
        fb = _rename_consts(subst_formula(fb, dict(zip(pb, pa))), consts)
        check.equivalent(f"m({name})", fa, fb)
        images[name] = (pa, fa, fb)
    for action in sorted(high_a.actions):
        progs_a, progs_b = _programs(ma, action), _programs(mb, action)
        keys_b = {k.split(":")[0] + (":" + reactions.get(k.split(":")[1], k.split(":")[1])
                                     if ":" in k else ""): k for k in progs_b}
        if set(progs_a) != set(keys_b):
            check.differences.append(f"programs of {action}: {sorted(progs_a)} != {sorted(keys_b)}")
            continue
        for key, (params_a, prog_a) in progs_a.items():
            params_b, prog_b = progs_b[keys_b[key]]
            prog_b = _rename_program(subst_program(prog_b, dict(zip(params_b, params_a))), consts)
            label = f"m({action})" + (f" [{key}]" if key else "")
            if key == "agent":
                prog_a, prog_b = _as_system(prog_a, low_a), _as_system(prog_b, low_b)
            try:
                ra = regress_through_program(Top(), prog_a, _S, low_a)
                rb = _rename_consts(regress_through_program(Top(), prog_b, _S, low_b), consts)
            except Exception as exc:
                check.differences.append(f"{label}: cannot regress ({exc})")
                continue
            check.equivalent(f"R[true, {label}]", ra, rb)
            for name in fluents:
                pa, fa, fb = images[name]
                avoid = {v.name for v in params_a}
                fresh = tuple(Var(v.name + "_" if v.name in avoid else v.name, v.sort) for v in pa)
                ga = subst_formula(fa, dict(zip(pa, fresh)))
                gb = subst_formula(fb, dict(zip(pa, fresh)))
                ra = regress_through_program(ga, prog_a, _S, low_a)
                rb = _rename_consts(regress_through_program(gb, prog_b, _S, low_b), consts)
                check.equivalent(f"R[m({name}), {label}]", ra, rb)
    return check.differences
