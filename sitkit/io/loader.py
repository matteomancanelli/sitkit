"""YAML front-end: build validated BATs, NDBATs and refinement mappings from files.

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
``preconditions``, ``agent_preconditions``, ``effects``, ``functional_effects``,
``initial``, ``state_constraints``, ``typing``.

``typing`` lists the typing axioms of a typed input (such as a translated PDDL
domain): closed formulas, written suppressed like state constraints and kept
apart from the initial axioms.

**Reactions.** An action with ``reactions: [r1, ..., rn]`` is a system action of a
nondeterministic theory (:mod:`sitkit.sitcalc.ndbat`): its last parameter has the
reserved sort ``Reaction`` (``e:Reaction``), its precondition is that of the system
action ``A(x, e)``, and ``agent_preconditions`` gives the agent precondition of
``A(x)``, which cannot mention ``e``. The loader adds the guard
``e = r1 | ... | e = rn`` to the precondition, as its first conjunct; writing it
by hand is an error. A theory with no reactions loads as a plain BAT.

**Mappings.** A ``mapping`` block has ``fluents`` (head -> formula) and
``actions`` (head -> program, the same image for agent and system actions), or
``agent_actions`` and ``system_actions``. These are needed when the HL action or
an LL action in its refinement has reactions. ``agent_actions`` maps
``A(x)`` to a program over LL agent actions (actions with reactions are written
without the reaction); ``system_actions`` maps it to a program over LL system
actions, or, if the HL action has reactions, to one such program per HL reaction.

**Errors.** A :class:`LoadError` names the field and, when the input is a file,
its line and column; for a formula or a program, the position of the token where
the error was found. With ``strict=True`` unknown keys are errors too.

See ``examples/yaml/`` for worked files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import re

from sitkit.sitcalc.terms import (
    Sort, Var, Const, NUMBER, SituationVar, S0, Term,
)
from sitkit.sitcalc.formulas import (
    Formula, Predicate, SuppressedPredicateFluent, Eq, Not, And, Or, Implies, Iff,
    Forall, Exists,
)
from sitkit.sitcalc.symbols import (
    ActionSymbol, PredicateFluentSymbol, FunctionalFluentSymbol,
)
from sitkit.sitcalc.axioms import (
    ActionPattern, PredicateFluentPattern, FunctionalFluentPattern,
    ActionPreconditionAxiom, AgentPreconditionAxiom, EffectAxiom, FunctionalEffectAxiom,
)
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.ndbat import REACTION, NondeterministicActionTheory, reaction_guard
from sitkit.sitcalc.ssa import gen_reiter_ssas, gen_functional_reiter_ssas
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import restore_situation, restore_situation_term
from sitkit.sitcalc.validation.common import ValidationContext
from sitkit.sitcalc.validation.expressions import validate_formula
from sitkit.sitcalc.validation.axioms import (
    validate_precondition_axiom, validate_effect_axiom, validate_functional_effect_axiom,
)
from sitkit.golog.programs import (
    Program, Nil, PrimAction, TestFormula, Seq, Choice, Pick, Star, IfThenElse,
)
from sitkit.abstraction.mapping import RefinementMapping
from sitkit.io.located import Located, YAMLError, located, field_name
from sitkit.io.parsing.lexer import NO_NUMBERS, ParseError
from sitkit.io.parsing.formula_parser import parse_formula, parse_head, parse_term
from sitkit.io.parsing.program_parser import parse_program
from sitkit.io.parsing.signature import Signature

__all__ = ["LoadError", "load_theory", "load_mapping", "THEORY_KEYS", "MAPPING_KEYS"]

_S = SituationVar("s")
_HEAD_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$", re.DOTALL)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

THEORY_KEYS = frozenset({
    "theory", "sorts", "default_sort", "constants", "predicates", "actions", "fluents",
    "functional_fluents", "preconditions", "agent_preconditions", "effects",
    "functional_effects", "initial", "state_constraints", "typing",
})
MAPPING_KEYS = frozenset({"actions", "fluents", "agent_actions", "system_actions"})
_ENTRY_KEYS = {
    "actions": ({"name"}, {"params", "reactions"}),
    "fluents": ({"name"}, {"params"}),
    "functional_fluents": ({"name"}, {"params", "result"}),
    "predicates": ({"name"}, {"params"}),
    "constants": ({"name"}, {"sort"}),
    "effects": ({"action", "fluent"}, {"sign", "condition", "vars"}),
    "functional_effects": ({"action", "fluent", "value"}, {"condition", "vars"}),
}


class LoadError(ValueError):
    """Raised when a YAML theory / mapping is malformed.

    ``field`` is the path of the offending value (e.g. ``effects[2].condition``);
    ``file``, ``line`` and ``column`` (1-based) locate it when the input is a file.
    """

    def __init__(self, message: str, *, file: str | None = None, line: int | None = None,
                 column: int | None = None, field: str | None = None):
        self.message, self.file, self.line, self.column, self.field = message, file, line, column, field
        where = ":".join(str(x) for x in (file, line, column) if x is not None)
        prefix = (f"{where}: " if where else "") + (f"{field}: " if field else "")
        super().__init__(prefix + message)


class _Input:
    """A located YAML input and the helpers that turn problems into LoadErrors."""

    def __init__(self, source):
        try:
            self.src: Located = located(source)
        except YAMLError as exc:
            raise LoadError(exc.message, file=exc.file, line=exc.line, column=exc.column) from None
        except OSError as exc:
            raise LoadError(f"cannot read the file: {exc.strerror}", file=str(source)) from None
        if not isinstance(self.src.data, dict):
            raise self.error((), "the top-level YAML value must be a mapping")

    @property
    def data(self) -> dict:
        return self.src.data

    def error(self, path, message: str, offset: int | None = None, key: bool = False) -> LoadError:
        line, column = self.src.where(tuple(path), offset, key)
        return LoadError(message, file=self.src.file, line=line, column=column,
                         field=field_name(tuple(path)) or None)

    def text(self, path, value) -> str:
        """A formula or program written as a YAML scalar."""
        if isinstance(value, bool):
            return "true" if value else "false"
        if not isinstance(value, str):
            raise self.error(path, f"expected a formula or a program as a string, got {value!r}")
        return value

    def formula(self, path, value, sig: Signature, env: Dict[str, Term]) -> Formula:
        text = self.text(path, value)
        try:
            return parse_formula(text, sig, env)
        except ParseError as exc:
            raise self.error(path, str(exc), exc.offset) from None

    def program(self, path, value, sig: Signature, env: Dict[str, Term]) -> Program:
        text = self.text(path, value)
        try:
            return parse_program(text, sig, env)
        except ParseError as exc:
            raise self.error(path, str(exc), exc.offset) from None

    def section(self, key: str, kind: type, default):
        value = self.data.get(key)
        if value is None:
            return default
        if not isinstance(value, kind):
            what = "a list" if kind is list else "a mapping"
            raise self.error((key,), f"expected {what}")
        return value

    def keys(self, path, value: dict, required, optional, strict: bool) -> None:
        for name in sorted(required):
            if name not in value:
                raise self.error(path, f"missing key {name!r}")
        if strict:
            for name in value:
                if name not in required and name not in optional:
                    raise self.error(tuple(path) + (name,), f"unknown key {name!r}", key=True)

    def entries(self, key: str, strict: bool):
        """The entries of a list section, each checked to be a mapping with its keys."""
        required, optional = _ENTRY_KEYS[key]
        for i, entry in enumerate(self.section(key, list, [])):
            if not isinstance(entry, dict):
                raise self.error((key, i), "expected a mapping")
            self.keys((key, i), entry, required, optional, strict)
            yield (key, i), entry


def _known_sort(inp: _Input, path, name, sorts: Dict[str, Sort], what: str) -> Sort:
    """The sort ``name``, or an error with the message ``what``."""
    if name not in sorts:
        raise inp.error(path, f"{NO_NUMBERS}: the sort {name}" if name == NUMBER.name else what)
    return sorts[name]


def _build_sorts(inp: _Input, numbers: bool = True) -> Tuple[Dict[str, Sort], Sort]:
    sorts: Dict[str, Sort] = {NUMBER.name: NUMBER} if numbers else {}
    for i, name in enumerate(inp.section("sorts", list, [])):
        if name == REACTION.name:
            raise inp.error(("sorts", i), "the sort Reaction is reserved: it is declared by "
                                          "giving an action reactions")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise inp.error(("sorts", i), f"not a sort name: {name!r}")
        if name == NUMBER.name and not numbers:
            _known_sort(inp, ("sorts", i), name, {}, "")
        sorts[name] = NUMBER if name == NUMBER.name else Sort(name)
    declared = [n for n in sorts if n != NUMBER.name]
    name = inp.data.get("default_sort")
    if name is None:
        if len(declared) == 1:
            name = declared[0]
        elif "Object" in sorts:
            name = "Object"
        else:
            raise inp.error((), "default_sort is required when there is not exactly one object sort")
    return sorts, _known_sort(inp, ("default_sort",), name, sorts, f"Unknown default_sort: {name!r}")


def _parse_param(inp: _Input, path, spec, sorts: Dict[str, Sort], default: Sort,
                 reaction: bool = False) -> Var:
    """A parameter spec ``name`` or ``name:Sort``."""
    parts = [p.strip() for p in str(spec).split(":")]
    name = parts[0]
    if not _NAME_RE.match(name) or len(parts) > 2:
        raise inp.error(path, f"not a parameter: {spec!r}")
    if len(parts) == 1:
        return Var(name, default)
    sort_name = parts[1]
    if sort_name == REACTION.name:
        if not reaction:
            raise inp.error(path, f"parameter {name!r} has sort Reaction, but only an action "
                                  "with reactions has one")
        return Var(name, REACTION)
    return Var(name, _known_sort(inp, path, sort_name, sorts, f"Unknown sort {sort_name!r} for parameter {name!r}"))


def _params(inp: _Input, path, specs, sorts, default, reaction: bool = False) -> Tuple[Var, ...]:
    if specs is None:
        return ()
    if not isinstance(specs, list):
        raise inp.error(path, "expected a list of parameters")
    params = tuple(_parse_param(inp, tuple(path) + (i,), s, sorts, default, reaction)
                   for i, s in enumerate(specs))
    names = [p.name for p in params]
    for i, name in enumerate(names):
        if name in names[:i]:
            raise inp.error(tuple(path) + (i,), f"parameter {name!r} is repeated")
    return params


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


def _first_error(inp: _Input, path, errors) -> None:
    if errors:
        raise inp.error(path, errors[0].message)


def _only_reaction(formula: Formula, var: Var) -> bool:
    """Whether ``formula`` only constrains the reaction ``var``: ``e = r``,
    ``e != r``, or a disjunction of such atoms."""
    if isinstance(formula, Eq):
        return var in (formula.left, formula.right) and all(
            t == var or (isinstance(t, Const) and t.sort == REACTION)
            for t in (formula.left, formula.right))
    if isinstance(formula, Not):
        return _only_reaction(formula.body, var)
    if isinstance(formula, Or):
        return all(_only_reaction(p, var) for p in formula.parts)
    return False


def load_theory(source: str | Path | dict | Located, *, strict: bool = False,
                numbers: bool = True) -> BasicActionTheory:
    """Load a theory from a YAML file (or a dict, or a :class:`Located`).

    With ``numbers=False`` the theory has no sort ``Number``, and every use of it, of an
    integer, of the order or of arithmetic is an error; the same holds for what is read
    over the theory afterwards (mappings, instances, formulas over its signature).

    Returns a :class:`NondeterministicActionTheory` if some action has reactions,
    a :class:`BasicActionTheory` otherwise. Raises :class:`LoadError`."""
    inp = _Input(source)
    data = inp.data
    if strict:
        for key in data:
            if key not in THEORY_KEYS:
                raise inp.error((key,), f"unknown key {key!r}", key=True)
    sorts, default_sort = _build_sorts(inp, numbers)

    actions = list(inp.entries("actions", strict))
    nondeterministic = any(entry.get("reactions") is not None for _, entry in actions)
    cls = NondeterministicActionTheory if nondeterministic else BasicActionTheory
    theory = cls(str(data.get("theory", "theory")))
    theory.sorts, theory.default_sort = dict(sorts), default_sort

    # Symbols.
    action_params: Dict[str, Tuple[Var, ...]] = {}
    action_paths: Dict[str, tuple] = {}
    for path, entry in actions:
        name = entry["name"]
        has_reactions = entry.get("reactions") is not None
        params = _params(inp, path + ("params",), entry.get("params"), sorts, default_sort,
                         reaction=has_reactions)
        if has_reactions:
            _check_reaction_param(inp, path, params)
        try:
            theory.register_action(ActionSymbol(name, tuple(p.sort for p in params)))
        except ValueError as exc:
            raise inp.error(path + ("name",), str(exc)) from None
        if has_reactions:
            theory.set_reactions(name, _reactions(inp, path + ("reactions",), entry["reactions"]))
        action_params[name] = params
        action_paths[name] = path

    fluent_params: Dict[str, Tuple[Var, ...]] = {}
    for path, entry in inp.entries("fluents", strict):
        params = _params(inp, path + ("params",), entry.get("params"), sorts, default_sort)
        try:
            theory.register_fluent(PredicateFluentSymbol(entry["name"], tuple(p.sort for p in params)))
        except ValueError as exc:
            raise inp.error(path + ("name",), str(exc)) from None
        fluent_params[entry["name"]] = params

    ffluent_params: Dict[str, Tuple[Var, ...]] = {}
    for path, entry in inp.entries("functional_fluents", strict):
        params = _params(inp, path + ("params",), entry.get("params"), sorts, default_sort)
        result_name = entry.get("result", NUMBER.name)
        _known_sort(inp, path + (("result",) if "result" in entry else ()), result_name, sorts,
                    f"Unknown result sort {result_name!r} for {entry['name']!r}")
        try:
            theory.register_functional_fluent(
                FunctionalFluentSymbol(entry["name"], tuple(p.sort for p in params), sorts[result_name]))
        except ValueError as exc:
            raise inp.error(path + ("name",), str(exc)) from None
        ffluent_params[entry["name"]] = params

    predicates: Dict[str, Tuple[Sort, ...]] = {}
    for path, entry in inp.entries("predicates", strict):
        params = _params(inp, path + ("params",), entry.get("params"), sorts, default_sort)
        if strict and entry["name"] in predicates:
            raise inp.error(path + ("name",), f"predicate {entry['name']!r} is declared twice")
        predicates[entry["name"]] = tuple(p.sort for p in params)

    constants: Dict[str, Const] = {}
    reaction_names = {r.name for rs in getattr(theory, "reactions", {}).values() for r in rs}
    for path, entry in inp.entries("constants", strict):
        sort_name = entry.get("sort", default_sort.name)
        _known_sort(inp, path + ("sort",), sort_name, sorts,
                    f"Unknown sort {sort_name!r} for constant {entry['name']!r}")
        if strict and entry["name"] in constants:
            raise inp.error(path + ("name",), f"constant {entry['name']!r} is declared twice")
        if entry["name"] in reaction_names:
            raise inp.error(path + ("name",), f"constant {entry['name']!r} has the name of a reaction")
        constants[entry["name"]] = Const(entry["name"], sorts[sort_name])
    theory.predicates, theory.constants = predicates, constants

    sig = Signature.from_theory(theory)

    # Preconditions (uniform in s).
    reactions = getattr(theory, "reactions", {})
    for name, rhs_text in inp.section("preconditions", dict, {}).items():
        path = ("preconditions", name)
        if name not in action_params:
            raise inp.error(path, f"Precondition for unknown action {name!r}", key=True)
        params = action_params[name]
        rhs = inp.formula(path, rhs_text, sig, _env(params))
        if name in reactions:
            reaction = params[-1]
            parts = rhs.parts if isinstance(rhs, And) else (rhs,)
            if any(_only_reaction(part, reaction) for part in parts):
                raise inp.error(path, f"a conjunct only constrains the reaction {reaction.name!r}: "
                                      "the loader adds the guard on the reactions, do not write it")
            rhs = And((reaction_guard(reaction, reactions[name]), rhs))
        axiom = ActionPreconditionAxiom(ActionPattern(name, params), _S, _restore(rhs, _S))
        _first_error(inp, path, validate_precondition_axiom(axiom, theory, field_name(path)))
        theory.add_precondition_axiom(axiom)
    for name, path in action_paths.items():
        if name not in theory.precondition_axioms:
            raise inp.error(path, f"action {name!r} has no precondition")

    # Agent preconditions (uniform in s, without the reaction).
    agent_sig = Signature.from_theory(theory, agent=True)
    for name, rhs_text in inp.section("agent_preconditions", dict, {}).items():
        path = ("agent_preconditions", name)
        if name not in action_params:
            raise inp.error(path, f"Agent precondition for unknown action {name!r}", key=True)
        if name not in reactions:
            raise inp.error(path, f"action {name!r} has no reactions, so it has no agent precondition",
                            key=True)
        params, reaction = action_params[name][:-1], action_params[name][-1]
        try:
            rhs = inp.formula(path, rhs_text, agent_sig, _env(params))
        except LoadError as exc:
            if f"Unknown symbol {reaction.name!r}" in exc.message:
                raise inp.error(path, f"the agent precondition cannot mention the reaction "
                                      f"{reaction.name!r}") from None
            raise
        axiom = AgentPreconditionAxiom(ActionPattern(name, params), _S, _restore(rhs, _S))
        context = ValidationContext(object_vars={p: p.sort for p in params}, situation_vars={_S})
        _first_error(inp, path, validate_formula(axiom.rhs, theory, context, uniform_in=_S))
        theory.add_agent_precondition_axiom(axiom)
    for name in reactions:
        if name not in theory.agent_precondition_axioms:
            raise inp.error(action_paths[name], f"action {name!r} has reactions but no agent precondition")

    # Predicate effects (condition uniform in s).
    for path, entry in inp.entries("effects", strict):
        eff = _build_effect(inp, path, entry, action_params, fluent_params, theory, sig, sorts,
                            default_sort, strict)
        _first_error(inp, path, validate_effect_axiom(eff, theory, field_name(path)))
        theory.add_effect_axiom(eff)

    # Functional effects.
    for path, entry in inp.entries("functional_effects", strict):
        eff = _build_functional_effect(inp, path, entry, action_params, ffluent_params, theory, sig,
                                       sorts, default_sort)
        _first_error(inp, path, validate_functional_effect_axiom(eff, theory, field_name(path)))
        theory.add_functional_effect_axiom(eff)

    # -- initial axioms (uniform in S0) & state constraints (uniform in s)
    for i, text in enumerate(inp.section("initial", list, [])):
        formula = _restore(inp.formula(("initial", i), text, sig, {}), S0())
        _first_error(inp, ("initial", i), validate_formula(formula, theory, uniform_in=S0()))
        theory.add_initial_axiom(formula)
    for i, text in enumerate(inp.section("state_constraints", list, [])):
        theory.add_state_constraint(_restore(inp.formula(("state_constraints", i), text, sig, {}), _S))
    for i, text in enumerate(inp.section("typing", list, [])):
        formula = _restore(inp.formula(("typing", i), text, sig, {}), _S)
        context = ValidationContext(situation_vars={_S})
        _first_error(inp, ("typing", i), validate_formula(formula, theory, context, uniform_in=_S))
        theory.add_typing_axiom(formula)

    # Derive successor state axioms (Reiter).
    _derive_ssas(theory)

    errors = theory.validate()
    if errors:
        raise inp.error((), "; ".join(str(e) for e in errors))
    return theory


def _check_reaction_param(inp: _Input, path, params: Tuple[Var, ...]) -> None:
    if not params or params[-1].sort != REACTION:
        raise inp.error(path + ("params",), "an action with reactions needs a last parameter "
                                            "of sort Reaction, e.g. e:Reaction")
    for i, p in enumerate(params[:-1]):
        if p.sort == REACTION:
            raise inp.error(path + ("params", i), "only the last parameter can have sort Reaction")


def _reactions(inp: _Input, path, value) -> Tuple[Const, ...]:
    if not isinstance(value, list) or not value:
        raise inp.error(path, "expected a non-empty list of reactions")
    out: List[Const] = []
    for i, name in enumerate(value):
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise inp.error(path + (i,), f"not a reaction name: {name!r} (quote it if YAML reads it "
                                         "as a boolean or a number)")
        if name in (r.name for r in out):
            raise inp.error(path + (i,), f"reaction {name!r} is listed twice")
        out.append(Const(name, REACTION))
    return tuple(out)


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


def _effect_head(inp: _Input, path, entry, action_params, symbols, what: str):
    aname = entry["action"]
    if aname not in action_params:
        raise inp.error(path + ("action",), f"{what} for unknown action {aname!r}")
    try:
        head_name, arg_names = _split_head(str(entry["fluent"]))
    except LoadError as exc:
        raise inp.error(path + ("fluent",), exc.message) from None
    symbol = symbols.get(head_name)
    if symbol is None:
        raise inp.error(path + ("fluent",), f"{what} on unknown fluent {head_name!r}")
    if arg_names and len(arg_names) != len(symbol.arg_sorts):
        raise inp.error(path + ("fluent",), f"fluent {head_name!r} takes {len(symbol.arg_sorts)} "
                                            f"arguments, got {len(arg_names)}")
    try:
        return aname, _resolve_head_vars(str(entry["fluent"]), _env(action_params[aname]),
                                         symbol.arg_sorts, what)
    except LoadError as exc:
        raise inp.error(path + ("fluent",), exc.message) from None


def _build_effect(inp, path, entry, action_params, fluent_params, theory, sig, sorts,
                  default_sort, strict) -> EffectAxiom:
    aname, (fname, f_vars) = _effect_head(inp, path, entry, action_params, theory.fluents, "Effect")
    a_params = action_params[aname]
    if not f_vars:
        f_vars = fluent_params[fname]
    sign = str(entry.get("sign", "+"))
    if strict and sign not in ("+", "-"):
        raise inp.error(path + ("sign",), f"sign must be '+' or '-', got {sign!r}")
    extra = _params(inp, path + ("vars",), entry.get("vars"), sorts, default_sort)
    scope = {**_env(a_params), **_env(f_vars), **_env(extra)}
    condition = inp.formula(path + ("condition",), entry.get("condition", "true"), sig, scope)
    return EffectAxiom(
        positive=(sign != "-"),
        action=ActionPattern(aname, a_params),
        fluent=PredicateFluentPattern(fname, f_vars),
        situation=_S,
        condition=_restore(condition, _S),
    )


def _build_functional_effect(inp, path, entry, action_params, ffluent_params, theory, sig, sorts,
                             default_sort) -> FunctionalEffectAxiom:
    aname, (fname, f_vars) = _effect_head(inp, path, entry, action_params,
                                          theory.functional_fluents, "Functional effect")
    fsym = theory.functional_fluents[fname]
    a_params = action_params[aname]
    if not f_vars:
        f_vars = ffluent_params[fname]
    extra = _params(inp, path + ("vars",), entry.get("vars"), sorts, default_sort)
    scope = {**_env(a_params), **_env(f_vars), **_env(extra)}
    condition = inp.formula(path + ("condition",), entry.get("condition", "true"), sig, scope)
    try:
        value = parse_term(inp.text(path + ("value",), entry["value"]), sig, scope)
    except ParseError as exc:
        raise inp.error(path + ("value",), str(exc), exc.offset) from None
    pattern = FunctionalFluentPattern(fname, f_vars, Var("y", fsym.result_sort), fsym.result_sort)
    return FunctionalEffectAxiom(
        action=ActionPattern(aname, a_params),
        fluent=pattern,
        situation=_S,
        condition=_restore(condition, _S),
        value=restore_situation_term(value, _S),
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


# ---------------------------------------------------------------------------
# Mappings


def load_mapping(block: str | Path | dict | Located, theory: BasicActionTheory, *,
                 sorts: Dict[str, Sort] | None = None,
                 default_sort: Sort | None = None,
                 high: BasicActionTheory | None = None,
                 strict: bool = False,
                 whole_sorts: Dict[str, str] | None = None) -> RefinementMapping:
    """Build a :class:`RefinementMapping` whose bodies are over ``theory``'s (LL)
    signature.

    Without ``high``, heads (HL symbols) declare their own parameters. With the HL
    theory ``high``, every head must be an HL symbol, with its arity, and takes
    its sorts from it; with ``strict`` too, every HL symbol needs an entry unless
    the LL has a symbol with the same name and sorts (an implicit identity), and
    unknown keys are errors. ``whole_sorts`` maps names of types to the sort each one
    fills (:attr:`sitkit.pddl.theory.TypeInfo.whole`): the bodies can use them as unary
    predicates, true on the whole sort. Raises :class:`LoadError`."""
    inp = _Input(block)
    data = inp.data
    if strict:
        for key in data:
            if key not in MAPPING_KEYS:
                raise inp.error((key,), f"unknown key {key!r}", key=True)
    if sorts is None and default_sort is None and theory.default_sort is not None:
        sig = Signature.from_theory(theory)
        agent_sig = Signature.from_theory(theory, agent=True)
    else:
        if sorts is None or default_sort is None:
            sorts, default_sort = _signature_sorts(theory)
        sig = Signature.from_theory(theory, sorts=sorts, default_sort=default_sort)
        agent_sig = Signature.from_theory(theory, sorts=sorts, default_sort=default_sort, agent=True)
    for s in (sig, agent_sig):
        s.whole_sorts = {name: s.sorts[sort] for name, sort in (whole_sorts or {}).items()}
    for name in ("actions", "fluents", "agent_actions", "system_actions"):
        inp.section(name, dict, {})

    low_reactions = getattr(theory, "reactions", {})
    high_reactions = getattr(high, "reactions", {}) if high is not None else {}
    mapping = RefinementMapping()

    for head, text in (data.get("actions") or {}).items():
        path = ("actions", head)
        if _HEAD_RE.match(str(head)) and _split_head(str(head))[0] in high_reactions:
            raise inp.error(path, f"HL action {_split_head(str(head))[0]!r} has reactions: map it "
                                  "with agent_actions and system_actions", key=True)
        name, params = _mapping_head(inp, path, head, sig, high, "action", agent=False)
        program = inp.program(path, text, sig, _env(params))
        used = sorted(_actions_in(program) & set(low_reactions))
        if used:
            raise inp.error(path, f"the refinement uses {used[0]!r}, which has reactions: map "
                                  f"{name!r} with agent_actions and system_actions")
        _check_program(inp, path, program, sig, "")
        mapping.map_action_to(name, params, program)

    for head, text in (data.get("agent_actions") or {}).items():
        path = ("agent_actions", head)
        name, params = _mapping_head(inp, path, head, agent_sig, high, "action", agent=True)
        if name in mapping.actions:
            raise inp.error(path, f"{name!r} is in both actions and agent_actions", key=True)
        program = inp.program(path, text, agent_sig, _env(params))
        _check_program(inp, path, program, agent_sig, "agent ")
        mapping.map_agent_action_to(name, params, program)

    for head, value in (data.get("system_actions") or {}).items():
        path = ("system_actions", head)
        name, params = _mapping_head(inp, path, head, agent_sig, high, "action", agent=True)
        if name in mapping.actions:
            raise inp.error(path, f"{name!r} is in both actions and system_actions", key=True)
        if isinstance(value, dict):
            if high is not None and name not in high_reactions:
                raise inp.error(path, f"HL action {name!r} has no reactions: give a single program")
            expected = [r.name for r in high_reactions.get(name, ())]
            if high is not None and sorted(map(str, value)) != sorted(expected):
                raise inp.error(path, f"the reactions of {name!r} are {', '.join(expected)}; "
                                      f"got {', '.join(map(str, value))}")
            for reaction, text in value.items():
                rpath = path + (reaction,)
                program = inp.program(rpath, text, sig, _env(params))
                _check_program(inp, rpath, program, sig, "system ")
                mapping.map_system_action_to(name, params, program, str(reaction))
        else:
            if name in high_reactions:
                raise inp.error(path, f"HL action {name!r} has reactions "
                                      f"({', '.join(r.name for r in high_reactions[name])}): "
                                      "give one program for each")
            program = inp.program(path, value, sig, _env(params))
            _check_program(inp, path, program, sig, "system ")
            mapping.map_system_action_to(name, params, program)

    for side, other in (("agent_actions", "system_actions"), ("system_actions", "agent_actions")):
        for head in data.get(side) or {}:
            name = _split_head(str(head))[0]
            if name not in getattr(mapping, other):
                raise inp.error((side, head), f"{name!r} is in {side} but not in {other}", key=True)

    for head, text in (data.get("fluents") or {}).items():
        path = ("fluents", head)
        name, params = _mapping_head(inp, path, head, agent_sig, high, "fluent", agent=False)
        formula = inp.formula(path, text, agent_sig, _env(params))
        _check_formula(inp, path, formula, agent_sig)
        mapping.map_fluent_to(name, params, formula)

    if high is not None and strict:
        _check_coverage(inp, mapping, theory, high)
    return mapping


def _mapping_head(inp: _Input, path, head, sig: Signature, high, kind: str, agent: bool):
    """The name and parameters of a mapping head ``A(x1, ..., xn)``."""
    text = str(head)
    if high is None:
        try:
            return parse_head(text, sig)
        except ParseError as exc:
            raise inp.error(path, str(exc), key=True) from None
    try:
        name, args = _split_head(text)
    except LoadError as exc:
        raise inp.error(path, exc.message, key=True) from None
    if kind == "action":
        symbol = high.actions.get(name)
        if symbol is None:
            raise inp.error(path, f"{name!r} is not an HL action", key=True)
        arg_sorts = high.agent_arg_sorts(name) if agent and hasattr(high, "agent_arg_sorts") \
            else symbol.arg_sorts
    else:
        symbol = high.fluents.get(name)
        if symbol is None:
            raise inp.error(path, f"{name!r} is not an HL fluent", key=True)
        arg_sorts = symbol.arg_sorts
    if len(args) != len(arg_sorts):
        what = "agent action" if agent and name in getattr(high, "reactions", {}) else kind
        raise inp.error(path, f"HL {what} {name!r} takes {len(arg_sorts)} parameters, "
                              f"got {len(args)}", key=True)
    params: List[Var] = []
    for arg, sort in zip(args, arg_sorts):
        var_name, _, sort_name = (p.strip() for p in arg.partition(":"))
        if not _NAME_RE.match(var_name):
            raise inp.error(path, f"not a parameter: {arg!r}", key=True)
        if sort_name and sort_name != sort.name:
            raise inp.error(path, f"parameter {var_name!r} of {name!r} has sort {sort.name}, "
                                  f"not {sort_name}", key=True)
        if var_name in (p.name for p in params):
            raise inp.error(path, f"parameter {var_name!r} is repeated", key=True)
        params.append(Var(var_name, sort))
    return name, tuple(params)


def _actions_in(program: Program) -> set:
    if isinstance(program, PrimAction):
        return {program.name}
    if isinstance(program, Seq):
        return _actions_in(program.first) | _actions_in(program.second)
    if isinstance(program, Choice):
        return _actions_in(program.left) | _actions_in(program.right)
    if isinstance(program, (Pick, Star)):
        return _actions_in(program.body)
    if isinstance(program, IfThenElse):
        return _actions_in(program.then_branch) | _actions_in(program.else_branch)
    return set()


def _sort_of(term: Term) -> Sort | None:
    return term.sort if isinstance(term, (Var, Const)) else None


def _check_args(inp: _Input, path, what: str, name: str, args, arg_sorts) -> None:
    if len(args) != len(arg_sorts):
        raise inp.error(path, f"{what}{name!r} takes {len(arg_sorts)} arguments, got {len(args)}")
    for i, (arg, sort) in enumerate(zip(args, arg_sorts)):
        got = _sort_of(arg)
        if got is not None and got != sort:
            raise inp.error(path, f"argument {i + 1} of {name!r} has sort {got.name}, "
                                  f"expected {sort.name}")


def _check_formula(inp: _Input, path, formula: Formula, sig: Signature) -> None:
    """Arity and sorts of the atoms of a mapping formula (the parser checks names)."""
    if isinstance(formula, SuppressedPredicateFluent):
        _check_args(inp, path, "fluent ", formula.name, formula.args,
                    sig.fluents[formula.name].arg_sorts)
    elif isinstance(formula, Predicate):
        if formula.name in sig.predicates:
            _check_args(inp, path, "predicate ", formula.name, formula.args,
                        sig.predicates[formula.name])
    elif isinstance(formula, Eq):
        left, right = _sort_of(formula.left), _sort_of(formula.right)
        if left is not None and right is not None and left != right:
            raise inp.error(path, f"equality between sorts {left.name} and {right.name}")
    elif isinstance(formula, Not):
        _check_formula(inp, path, formula.body, sig)
    elif isinstance(formula, (And, Or)):
        for part in formula.parts:
            _check_formula(inp, path, part, sig)
    elif isinstance(formula, (Implies, Iff)):
        _check_formula(inp, path, formula.left, sig)
        _check_formula(inp, path, formula.right, sig)
    elif isinstance(formula, (Forall, Exists)):
        _check_formula(inp, path, formula.body, sig)


def _check_program(inp: _Input, path, program: Program, sig: Signature, side: str) -> None:
    """Arity and sorts of the actions and tests of a mapping program. ``side`` is
    ``"agent "`` or ``"system "`` (for the messages), or empty."""
    if isinstance(program, PrimAction):
        _check_args(inp, path, f"{side}action ", program.name, program.args,
                    sig.actions[program.name].arg_sorts)
    elif isinstance(program, TestFormula):
        _check_formula(inp, path, program.condition, sig)
    elif isinstance(program, Seq):
        _check_program(inp, path, program.first, sig, side)
        _check_program(inp, path, program.second, sig, side)
    elif isinstance(program, Choice):
        _check_program(inp, path, program.left, sig, side)
        _check_program(inp, path, program.right, sig, side)
    elif isinstance(program, Pick):
        _check_program(inp, path, program.body, sig, side)
    elif isinstance(program, IfThenElse):
        _check_formula(inp, path, program.condition, sig)
        _check_program(inp, path, program.then_branch, sig, side)
        _check_program(inp, path, program.else_branch, sig, side)
    elif not isinstance(program, Nil):
        raise inp.error(path, f"unsupported program construct {type(program).__name__}")


def _check_coverage(inp: _Input, mapping: RefinementMapping, low, high) -> None:
    """Every HL symbol has an entry, or an LL symbol with the same name and sorts."""
    for name, symbol in high.fluents.items():
        if name in mapping.fluents:
            continue
        same = low.fluents.get(name)
        if same is None or same.arg_sorts != symbol.arg_sorts:
            raise inp.error(("fluents",), f"no entry for HL fluent {name!r}, and the LL has no "
                                          "fluent with that name and the same sorts")
    high_reactions = getattr(high, "reactions", {})
    low_reactions = getattr(low, "reactions", {})
    for name, symbol in high.actions.items():
        if name in mapping.actions or name in mapping.agent_actions:
            continue
        same = low.actions.get(name)
        if (same is None or same.arg_sorts != symbol.arg_sorts
                or high_reactions.get(name) != low_reactions.get(name)):
            raise inp.error((), f"no entry for HL action {name!r}, and the LL has no action with "
                                "that name, the same sorts and the same reactions")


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
