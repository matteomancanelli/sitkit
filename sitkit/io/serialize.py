"""Serialize a :class:`BasicActionTheory` back to the YAML schema of :mod:`sitkit.io.loader`.

This is the inverse of :func:`sitkit.io.loader.load_theory`, and it is what lets a
theory built in code (for instance, one synthesized by a tool on top of sitkit)
be written to a file that the loader can read again.

What is written is the theory's *generating* axioms -- signature, preconditions,
effect axioms, initial database, state constraints -- and **not** the successor
state axioms, which the loader re-derives from the effect axioms (Reiter). This
is the same representation an engineer authors by hand, so a round-trip yields a
theory with the same models rather than a byte-identical file: re-derived SSAs
are rebuilt from the (already simplified) effect conditions and pruned by Boolean
simplification only, so they can be more verbose than the in-memory ones.

Formulas are emitted *situation-suppressed*, matching what the schema expects
(the loader restores ``s`` / ``S0`` per field).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Set, Tuple

import yaml

from sitkit.sitcalc.terms import (
    Sort, Var, Const, Term, IntLiteral, NUMBER,
    SuppressedFunctionalFluent, FunctionalFluentTerm,
)
from sitkit.sitcalc.formulas import Formula, Predicate
from sitkit.sitcalc.axioms import EffectAxiom, FunctionalEffectAxiom
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.substitution import subst_formula, subst_term
from sitkit.sitcalc.situation_ops import suppress_situation, suppress_situation_term
from sitkit.sitcalc.traversal import (
    immediate_subformulas, immediate_subterms, immediate_terms, free_variables,
)
from sitkit.io.printing import pp_formula, pp_term

__all__ = ["SerializationError", "theory_to_dict", "dump_theory"]


class SerializationError(ValueError):
    """Raised when a theory cannot be expressed in the YAML schema."""


def _subformulas(formula: Formula) -> Iterator[Formula]:
    yield formula
    for sub in immediate_subformulas(formula):
        yield from _subformulas(sub)


def _subterms(term: Term) -> Iterator[Term]:
    yield term
    for sub in immediate_subterms(term):
        yield from _subterms(sub)


def _terms_in(formula: Formula) -> Iterator[Term]:
    for sub in _subformulas(formula):
        for term in immediate_terms(sub):
            yield from _subterms(term)


def _sort_of(term: Term) -> Sort | None:
    if isinstance(term, (Var, Const)):
        return term.sort
    if isinstance(term, IntLiteral):
        return NUMBER
    if isinstance(term, (SuppressedFunctionalFluent, FunctionalFluentTerm)):
        return getattr(term, "result_sort", NUMBER)
    return None


def _generated_params(arg_sorts: Tuple[Sort, ...]) -> Tuple[Var, ...]:
    return tuple(Var(f"x{i + 1}", srt) for i, srt in enumerate(arg_sorts))


def _canonical_action_params(theory: BasicActionTheory) -> Dict[str, Tuple[Var, ...]]:
    """One canonical parameter tuple per action.

    The precondition axiom is the authority (it is what the loader itself uses to
    scope effect axioms); an action without one falls back to generated names.
    """
    out: Dict[str, Tuple[Var, ...]] = {}
    for name, sym in theory.actions.items():
        axiom = theory.precondition_axioms.get(name)
        out[name] = axiom.action.params if axiom else _generated_params(sym.arg_sorts)
    return out


def _canonical_fluent_params(theory: BasicActionTheory) -> Dict[str, Tuple[Var, ...]]:
    out: Dict[str, Tuple[Var, ...]] = {}
    for name, sym in theory.fluents.items():
        ssa = theory.successor_state_axioms.get(name)
        out[name] = ssa.fluent.params if ssa else _generated_params(sym.arg_sorts)
    return out


def _canonical_functional_params(theory: BasicActionTheory) -> Dict[str, Tuple[Var, ...]]:
    out: Dict[str, Tuple[Var, ...]] = {}
    for name, sym in theory.functional_fluents.items():
        ssa = theory.functional_ssas.get(name)
        out[name] = ssa.fluent.params if ssa else _generated_params(sym.arg_sorts)
    return out


def _rename(mapping: Dict[Var, Term], formula: Formula) -> Formula:
    if not mapping:
        return formula
    return subst_formula(formula, {v: t for v, t in mapping.items()})


def _align(actual: Tuple[Var, ...], canonical: Tuple[Var, ...], protected: Set[Var],
           where: str) -> Dict[Var, Term]:
    """Substitution renaming ``actual`` parameters to ``canonical`` ones.

    Refuses to rename onto a variable that is already in use for something else
    (``protected``), which would silently identify two distinct variables.
    """
    if len(actual) != len(canonical):
        raise SerializationError(f"{where}: parameter arity mismatch")
    sub: Dict[Var, Term] = {}
    for got, want in zip(actual, canonical):
        if got == want:
            continue
        if want in protected:
            raise SerializationError(
                f"{where}: cannot rename {got.name!r} to {want.name!r} -- "
                f"{want.name!r} is already used for a different variable")
        sub[got] = want
    return sub


def _head(name: str, params: Tuple[Var, ...]) -> str:
    if not params:
        return name
    return f"{name}({', '.join(p.name for p in params)})"


def _param_spec(var: Var, default_sort: Sort) -> str:
    return var.name if var.sort == default_sort else f"{var.name}:{var.sort.name}"


def _extra_vars(formula: Formula, bound: Set[Var], extra_terms: Tuple[Term, ...] = ()) -> List[Var]:
    """Free variables of ``formula`` (and ``extra_terms``) that the loader would not
    already have in scope -- they must be declared in the entry's ``vars:``."""
    free: Set[Var] = set(free_variables(formula).objects)
    for term in extra_terms:
        for sub in _subterms(term):
            if isinstance(sub, Var):
                free.add(sub)
    return sorted(free - bound, key=lambda v: v.name)


def _fmt(formula: Formula, default_sort: Sort) -> str:
    """Emit a formula situation-suppressed, annotating any binder whose sort is not
    the default -- otherwise the parser would re-read e.g. ``exists p. ...`` over a
    Number-sorted ``p`` as an object variable."""
    return pp_formula(suppress_situation(formula), default_sort)


def theory_to_dict(theory: BasicActionTheory) -> dict:
    """Render ``theory`` as a plain dict in the :mod:`sitkit.io.loader` schema."""
    action_params = _canonical_action_params(theory)
    fluent_params = _canonical_fluent_params(theory)
    ffluent_params = _canonical_functional_params(theory)

    # -- everything the theory says, for constant / predicate / sort discovery --
    all_formulas: List[Formula] = [
        *theory.initial_axioms,
        *theory.state_constraints,
        *(ax.rhs for ax in theory.precondition_axioms.values()),
        *(e.condition for e in theory.effect_axioms),
        *(e.condition for e in theory.functional_effect_axioms),
    ]

    constants: Dict[str, Const] = {}
    rigid: Dict[str, Tuple[Sort, ...]] = {}
    for formula in all_formulas:
        for sub in _subformulas(formula):
            if isinstance(sub, Predicate):
                arg_sorts = tuple(_sort_of(a) or NUMBER for a in sub.args)
                rigid.setdefault(sub.name, arg_sorts)
        for term in _terms_in(formula):
            if isinstance(term, Const):
                constants[term.name] = term
    for eff in theory.functional_effect_axioms:
        for term in _subterms(eff.value):
            if isinstance(term, Const):
                constants[term.name] = term

    # Sorts.
    sorts: Set[Sort] = set()
    for sym in theory.actions.values():
        sorts.update(sym.arg_sorts)
    for sym in theory.fluents.values():
        sorts.update(sym.arg_sorts)
    for sym in theory.functional_fluents.values():
        sorts.update(sym.arg_sorts)
        sorts.add(sym.result_sort)
    for const in constants.values():
        sorts.add(const.sort)
    for arg_sorts in rigid.values():
        sorts.update(arg_sorts)
    for params in (*action_params.values(), *fluent_params.values(), *ffluent_params.values()):
        for p in params:
            sorts.add(p.sort)

    object_sorts = sorted((s for s in sorts if s != NUMBER), key=lambda s: s.name)
    default_sort = object_sorts[0] if object_sorts else NUMBER

    data: dict = {"theory": theory.name}
    if object_sorts:
        data["sorts"] = [s.name for s in object_sorts]
        data["default_sort"] = default_sort.name

    if constants:
        data["constants"] = [
            {"name": c.name, "sort": c.sort.name}
            for c in sorted(constants.values(), key=lambda c: c.name)
        ]
    if rigid:
        data["predicates"] = [
            {"name": name,
             "params": [_param_spec(Var(f"x{i + 1}", srt), default_sort)
                        for i, srt in enumerate(arg_sorts)]}
            for name, arg_sorts in sorted(rigid.items())
        ]

    # Signature.
    if theory.actions:
        data["actions"] = [
            {"name": name, "params": [_param_spec(p, default_sort) for p in action_params[name]]}
            for name in theory.actions
        ]
    if theory.fluents:
        data["fluents"] = [
            {"name": name, "params": [_param_spec(p, default_sort) for p in fluent_params[name]]}
            for name in theory.fluents
        ]
    if theory.functional_fluents:
        data["functional_fluents"] = [
            {"name": name,
             "params": [_param_spec(p, default_sort) for p in ffluent_params[name]],
             "result": theory.functional_fluents[name].result_sort.name}
            for name in theory.functional_fluents
        ]

    # Preconditions.
    preconditions = {}
    for name, axiom in theory.precondition_axioms.items():
        sub = _align(axiom.action.params, action_params[name], set(), f"precondition of {name}")
        preconditions[name] = _fmt(_rename(sub, axiom.rhs), default_sort)
    if preconditions:
        data["preconditions"] = preconditions

    # Effect axioms.
    effects = [_effect_entry(e, theory, action_params, fluent_params, default_sort)
               for e in theory.effect_axioms]
    if effects:
        data["effects"] = effects

    feffects = [_functional_effect_entry(e, theory, action_params, ffluent_params, default_sort)
                for e in theory.functional_effect_axioms]
    if feffects:
        data["functional_effects"] = feffects

    # Initial database & state constraints.
    if theory.initial_axioms:
        data["initial"] = [_fmt(f, default_sort) for f in theory.initial_axioms]
    if theory.state_constraints:
        data["state_constraints"] = [_fmt(f, default_sort) for f in theory.state_constraints]
    return data


def _effect_entry(eff: EffectAxiom, theory, action_params, fluent_params, default_sort) -> dict:
    where = f"effect of {eff.action.name} on {eff.fluent.name}"
    canonical = action_params.get(eff.action.name, eff.action.params)
    protected = set(eff.fluent.params)
    sub = _align(eff.action.params, canonical, protected, where)
    condition = _rename(sub, eff.condition)
    fluent_head_params = tuple(sub.get(p, p) for p in eff.fluent.params)

    bound = set(canonical) | set(fluent_head_params)
    entry: dict = {
        "action": eff.action.name,
        "fluent": _head(eff.fluent.name, fluent_head_params),
    }
    if not eff.positive:
        entry["sign"] = "-"
    extra = _extra_vars(condition, bound)
    if extra:
        entry["vars"] = [_param_spec(v, default_sort) for v in extra]
    entry["condition"] = _fmt(condition, default_sort)
    return entry


def _functional_effect_entry(eff: FunctionalEffectAxiom, theory, action_params,
                             ffluent_params, default_sort) -> dict:
    where = f"functional effect of {eff.action.name} on {eff.fluent.name}"
    canonical = action_params.get(eff.action.name, eff.action.params)
    protected = set(eff.fluent.params) | {eff.fluent.result_var}
    sub = _align(eff.action.params, canonical, protected, where)

    # The loader always names the result variable `y`, so rename it to match and
    # declare it, since it is only in scope if listed in `vars:`.
    result_var = eff.fluent.result_var
    target = Var("y", eff.fluent.result_sort)
    if result_var != target:
        if target in (set(canonical) | set(eff.fluent.params)):
            raise SerializationError(
                f"{where}: cannot rename result variable to 'y' -- name already in use")
        sub = {**sub, result_var: target}

    condition = _rename(sub, eff.condition)
    value = subst_term(eff.value, sub) if sub else eff.value
    fluent_head_params = tuple(sub.get(p, p) for p in eff.fluent.params)

    bound = set(canonical) | set(fluent_head_params)
    extra = _extra_vars(condition, bound, extra_terms=(value,))
    entry: dict = {
        "action": eff.action.name,
        "fluent": _head(eff.fluent.name, fluent_head_params),
    }
    if extra:
        entry["vars"] = [_param_spec(v, default_sort) for v in extra]
    entry["condition"] = _fmt(condition, default_sort)
    entry["value"] = pp_term(suppress_situation_term(value))
    return entry


def dump_theory(theory: BasicActionTheory, path: str | Path, *, header: str | None = None) -> None:
    """Write ``theory`` to ``path`` as YAML in the :mod:`sitkit.io.loader` schema."""
    text = yaml.safe_dump(
        theory_to_dict(theory), sort_keys=False, default_flow_style=False, width=100,
    )
    with open(path, "w", encoding="utf-8") as f:
        if header:
            for line in header.splitlines():
                f.write(f"# {line}\n".rstrip() + "\n" if line else "#\n")
            f.write("\n")
        f.write(text)
