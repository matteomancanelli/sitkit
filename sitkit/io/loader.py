"""YAML front-end: build validated BATs and refinement mappings from files.

The schema embeds *situation-suppressed* formula / program strings (parsed by
:mod:`sitkit.io.parsing`) and the loader restores the situation per field, matching
the representations the abstraction operations expect:

* precondition RHS, effect conditions, functional effect conditions/values, and
  state constraints are **uniform in** ``s`` (the author writes them suppressed,
  the loader restores ``s``);
* initial axioms are uniform in ``S0``;
* mapping fluent images and program test conditions stay **suppressed**.

Top-level theory keys: ``theory`` (name), ``sorts``, ``default_sort``,
``constants``, ``predicates``, ``actions``, ``fluents``, ``functional_fluents``,
``preconditions``, ``effects``, ``functional_effects``, ``initial``,
``state_constraints``. A ``mapping`` block has ``actions`` (head → program) and
``fluents`` (head → formula). See ``examples/yaml/`` for worked files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import re

import yaml

from sitkit.sitcalc.terms import (
    Sort, Var, Const, NUMBER, SituationVar, S0, Term,
)
from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)
from sitkit.sitcalc.axioms import (
    ActionPattern, PredicateFluentPattern, FunctionalFluentPattern,
    ActionPreconditionAxiom, EffectAxiom, FunctionalEffectAxiom,
)
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.ssa import gen_reiter_ssas, gen_functional_reiter_ssas
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import restore_situation, restore_situation_term
from sitkit.abstraction.mapping import RefinementMapping
from sitkit.io.parsing.formula_parser import parse_formula, parse_head, parse_term
from sitkit.io.parsing.program_parser import parse_program
from sitkit.io.parsing.signature import Signature

__all__ = ["LoadError", "load_theory", "load_mapping"]

_S = SituationVar("s")
_HEAD_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$", re.DOTALL)


class LoadError(ValueError):
    """Raised when a YAML theory / mapping is malformed."""


def _read(source: str | Path | dict) -> dict:
    if isinstance(source, dict):
        return source
    with open(source, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise LoadError("Top-level YAML value must be a mapping")
    return data


def _build_sorts(data: dict) -> Tuple[Dict[str, Sort], Sort]:
    sorts: Dict[str, Sort] = {NUMBER.name: NUMBER}
    for name in data.get("sorts", []):
        sorts[name] = NUMBER if name == NUMBER.name else Sort(name)
    declared = [n for n in sorts if n != NUMBER.name]
    name = data.get("default_sort")
    if name is None:
        if len(declared) == 1:
            name = declared[0]
        elif "Object" in sorts:
            name = "Object"
        else:
            raise LoadError("default_sort is required when there is not exactly one object sort")
    if name not in sorts:
        raise LoadError(f"Unknown default_sort: {name!r}")
    return sorts, sorts[name]


def _parse_param(spec: str, sorts: Dict[str, Sort], default: Sort) -> Var:
    """A parameter spec ``name`` or ``name:Sort``."""
    parts = [p.strip() for p in str(spec).split(":")]
    name = parts[0]
    if len(parts) == 1:
        return Var(name, default)
    sort_name = parts[1]
    if sort_name not in sorts:
        raise LoadError(f"Unknown sort {sort_name!r} for parameter {name!r}")
    return Var(name, sorts[sort_name])


def _params(specs, sorts: Dict[str, Sort], default: Sort) -> Tuple[Var, ...]:
    return tuple(_parse_param(s, sorts, default) for s in (specs or []))


def _env(params: Tuple[Var, ...]) -> Dict[str, Term]:
    return {v.name: v for v in params}


def _split_head(text: str) -> Tuple[str, List[str]]:
    """Split ``Name(a, b, c)`` (or bare ``Name``) into ``(name, [arg strings])``."""
    m = _HEAD_RE.match(text)
    if not m:
        raise LoadError(f"Malformed head: {text!r}")
    name, arg_blob = m.group(1), m.group(2)
    if not arg_blob or not arg_blob.strip():
        return name, []
    return name, [a.strip() for a in arg_blob.split(",")]


def _restore(formula, situation):
    return restore_situation(formula, situation)


def load_theory(source: str | Path | dict) -> BasicActionTheory:
    data = _read(source)
    sorts, default_sort = _build_sorts(data)

    theory = BasicActionTheory(data.get("theory", "theory"))

    # Symbols.
    action_params: Dict[str, Tuple[Var, ...]] = {}
    for entry in data.get("actions", []):
        params = _params(entry.get("params"), sorts, default_sort)
        action_params[entry["name"]] = params
        theory.register_action(ActionSymbol(entry["name"], tuple(p.sort for p in params)))

    fluent_params: Dict[str, Tuple[Var, ...]] = {}
    for entry in data.get("fluents", []):
        params = _params(entry.get("params"), sorts, default_sort)
        fluent_params[entry["name"]] = params
        theory.register_fluent(PredicateFluentSymbol(entry["name"], tuple(p.sort for p in params)))

    ffluent_params: Dict[str, Tuple[Var, ...]] = {}
    for entry in data.get("functional_fluents", []):
        params = _params(entry.get("params"), sorts, default_sort)
        result_name = entry.get("result", NUMBER.name)
        if result_name not in sorts:
            raise LoadError(f"Unknown result sort {result_name!r} for {entry['name']!r}")
        ffluent_params[entry["name"]] = params
        theory.register_functional_fluent(
            FunctionalFluentSymbol(entry["name"], tuple(p.sort for p in params), sorts[result_name])
        )

    predicates: Dict[str, Tuple[Sort, ...]] = {}
    for entry in data.get("predicates", []):
        params = _params(entry.get("params"), sorts, default_sort)
        predicates[entry["name"]] = tuple(p.sort for p in params)

    constants: Dict[str, Const] = {}
    for entry in data.get("constants", []):
        sort_name = entry.get("sort", default_sort.name)
        if sort_name not in sorts:
            raise LoadError(f"Unknown sort {sort_name!r} for constant {entry['name']!r}")
        constants[entry["name"]] = Const(entry["name"], sorts[sort_name])

    sig = Signature.from_theory(
        theory, sorts=sorts, default_sort=default_sort,
        predicates=predicates, constants=constants,
    )

    # Preconditions (uniform in s).
    preconditions = data.get("preconditions", {})
    for name, rhs_text in preconditions.items():
        if name not in action_params:
            raise LoadError(f"Precondition for unknown action {name!r}")
        params = action_params[name]
        rhs = _restore(parse_formula(rhs_text, sig, _env(params)), _S)
        theory.add_precondition_axiom(ActionPreconditionAxiom(ActionPattern(name, params), _S, rhs))

    # Predicate effects (condition uniform in s).
    for entry in data.get("effects", []):
        eff = _build_effect(entry, action_params, fluent_params, theory, sig, sorts, default_sort)
        theory.add_effect_axiom(eff)

    # Functional effects.
    for entry in data.get("functional_effects", []):
        eff = _build_functional_effect(entry, action_params, ffluent_params, theory, sig, sorts, default_sort)
        theory.add_functional_effect_axiom(eff)

    # -- initial axioms (uniform in S0) & state constraints (uniform in s)
    for text in data.get("initial", []):
        theory.add_initial_axiom(_restore(parse_formula(text, sig, {}), S0()))
    for text in data.get("state_constraints", []):
        theory.add_state_constraint(_restore(parse_formula(text, sig, {}), _S))

    # Derive successor state axioms (Reiter).
    _derive_ssas(theory)

    theory.assert_valid()
    return theory


def _resolve_head_vars(
    head: str, scope: Dict[str, Term], arg_sorts: Tuple[Sort, ...], where: str,
) -> Tuple[str, Tuple[Var, ...]]:
    """Resolve a fluent head ``F(a, b)`` to ``(name, vars)``: each argument reuses
    the surrounding ``scope`` var (sharing the action's variables) or is freshly
    sorted from the fluent's declared ``arg_sorts``."""
    name, arg_names = _split_head(head)
    vars_: List[Var] = []
    for i, an in enumerate(arg_names):
        existing = scope.get(an)
        if isinstance(existing, Var):
            vars_.append(existing)
        elif i < len(arg_sorts):
            vars_.append(Var(an, arg_sorts[i]))
        else:
            raise LoadError(f"Cannot sort argument {an!r} in {where} {head!r}")
    return name, tuple(vars_)


def _build_effect(entry, action_params, fluent_params, theory, sig, sorts, default_sort) -> EffectAxiom:
    aname = entry["action"]
    if aname not in action_params:
        raise LoadError(f"Effect for unknown action {aname!r}")
    a_params = action_params[aname]
    head_name = _split_head(str(entry["fluent"]))[0]
    if head_name not in theory.fluents:
        raise LoadError(f"Effect on unknown fluent {head_name!r}")
    fname, f_vars = _resolve_head_vars(
        str(entry["fluent"]), _env(a_params), theory.fluents[head_name].arg_sorts, "effect")
    if not f_vars:
        f_vars = fluent_params[fname]
    extra = _params(entry.get("vars"), sorts, default_sort)
    scope = {**_env(a_params), **_env(f_vars), **_env(extra)}
    condition = _restore(parse_formula(entry.get("condition", "true"), sig, scope), _S)
    return EffectAxiom(
        positive=(str(entry.get("sign", "+")) != "-"),
        action=ActionPattern(aname, a_params),
        fluent=PredicateFluentPattern(fname, f_vars),
        situation=_S,
        condition=condition,
    )


def _build_functional_effect(entry, action_params, ffluent_params, theory, sig, sorts, default_sort) -> FunctionalEffectAxiom:
    aname = entry["action"]
    if aname not in action_params:
        raise LoadError(f"Functional effect for unknown action {aname!r}")
    a_params = action_params[aname]
    head_name = _split_head(str(entry["fluent"]))[0]
    if head_name not in theory.functional_fluents:
        raise LoadError(f"Functional effect on unknown functional fluent {head_name!r}")
    fsym = theory.functional_fluents[head_name]
    fname, f_vars = _resolve_head_vars(str(entry["fluent"]), _env(a_params), fsym.arg_sorts, "functional effect")
    if not f_vars:
        f_vars = ffluent_params[fname]
    extra = _params(entry.get("vars"), sorts, default_sort)
    scope = {**_env(a_params), **_env(f_vars), **_env(extra)}
    condition = _restore(parse_formula(entry.get("condition", "true"), sig, scope), _S)
    value = restore_situation_term(parse_term(entry["value"], sig, scope), _S)
    pattern = FunctionalFluentPattern(fname, f_vars, Var("y", fsym.result_sort), fsym.result_sort)
    return FunctionalEffectAxiom(
        action=ActionPattern(aname, a_params),
        fluent=pattern,
        situation=_S,
        condition=condition,
        value=value,
    )


def _derive_ssas(theory: BasicActionTheory) -> None:
    from sitkit.sitcalc.terms import ActionVar
    av = ActionVar("a")
    fps = tuple(
        PredicateFluentPattern(f.name, tuple(Var(f"x{i+1}", srt) for i, srt in enumerate(f.arg_sorts)))
        for f in theory.fluents.values()
    )
    for ssa in gen_reiter_ssas(fps, tuple(theory.effect_axioms), av, _S):
        theory.add_successor_state_axiom(
            type(ssa)(ssa.fluent, ssa.action, ssa.situation, simplify(ssa.rhs))
        )
    ffps = tuple(
        FunctionalFluentPattern(
            f.name, tuple(Var(f"x{i+1}", srt) for i, srt in enumerate(f.arg_sorts)),
            Var("y", f.result_sort), f.result_sort)
        for f in theory.functional_fluents.values()
    )
    for ssa in gen_functional_reiter_ssas(ffps, tuple(theory.functional_effect_axioms), av, _S):
        theory.add_functional_successor_state_axiom(ssa)


def load_mapping(block: dict, theory: BasicActionTheory, *,
                 sorts: Dict[str, Sort] | None = None,
                 default_sort: Sort | None = None) -> RefinementMapping:
    """Build a :class:`RefinementMapping` whose bodies are over ``theory``'s (LL)
    signature. Heads (HL symbols) declare their own parameters."""
    if sorts is None or default_sort is None:
        sorts, default_sort = _signature_sorts(theory)
    sig = Signature.from_theory(theory, sorts=sorts, default_sort=default_sort)

    mapping = RefinementMapping()
    for head, prog_text in (block.get("actions") or {}).items():
        name, params = parse_head(head, sig)
        program = parse_program(prog_text, sig, _env(params))
        mapping.map_action_to(name, params, program)
    for head, form_text in (block.get("fluents") or {}).items():
        name, params = parse_head(head, sig)
        formula = parse_formula(form_text, sig, _env(params))
        mapping.map_fluent_to(name, params, formula)
    return mapping


def _signature_sorts(theory: BasicActionTheory) -> Tuple[Dict[str, Sort], Sort]:
    sorts: Dict[str, Sort] = {NUMBER.name: NUMBER}
    for sym in theory.actions.values():
        for s in sym.arg_sorts:
            sorts[s.name] = s
    for sym in theory.fluents.values():
        for s in sym.arg_sorts:
            sorts[s.name] = s
    for sym in theory.functional_fluents.values():
        for s in (*sym.arg_sorts, sym.result_sort):
            sorts[s.name] = s
    objs = [s for n, s in sorts.items() if n != NUMBER.name]
    default = objs[0] if objs else Sort("Object")
    sorts.setdefault(default.name, default)
    return sorts, default

