"""Grounding: a typed STRIPS task over its objects -> a propositional BAT.

Each ground atom becomes a 0-ary fluent and each ground action a 0-ary action.
The initial database is complete: absent initial atoms are false (closed world),
and no object exists besides the declared ones.

If a ground action adds and deletes the same atom, the add wins: deletes are
applied before adds, as in PDDL. The delete is dropped from the action, and the
overlap is recorded in ``Grounded.add_delete_overlaps``.

``evaluate`` and ``apply`` are a set-based STRIPS interpreter, independent of the
BAT and of its successor state axioms, used as an oracle.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import prod
from pathlib import Path
import re

from sitkit.io.loader import load_theory
from sitkit.io.parsing.lexer import KEYWORDS
from sitkit.sitcalc.formulas import And, Bottom, Not, Or, SuppressedPredicateFluent, Top

from . import reader as pddl

__all__ = [
    "conjunction", "disjunction", "formula", "formula_text", "ground_names",
    "GroundAction", "Grounded", "ground", "load", "export_theory", "evaluate",
    "apply", "apply_sequence"
]


def conjunction(parts):
    parts = tuple(parts)
    return Top() if not parts else parts[0] if len(parts) == 1 else And(parts)


def disjunction(parts):
    parts = tuple(parts)
    return Bottom() if not parts else parts[0] if len(parts) == 1 else Or(parts)


def formula(expr: list, atoms: dict):
    if not expr:
        return Top()
    head, *args = expr
    if head == "and":
        return conjunction(formula(x, atoms) for x in args)
    if head == "or":
        return disjunction(formula(x, atoms) for x in args)
    if head == "not" and len(args) == 1:
        return Not(formula(args[0], atoms))
    if head == "=" and len(args) == 2:
        return Top() if args[0] == args[1] else Bottom()
    key = tuple(expr)
    if key not in atoms:
        raise pddl.PDDLError(f"Unknown or ill-typed ground atom {expr!r}")
    return SuppressedPredicateFluent(atoms[key], ())


def formula_text(expr: list, atoms: dict) -> str:
    from sitkit.io.printing import pp_formula
    return pp_formula(formula(expr, atoms))


def ground_names(entries, prefix="") -> dict:
    """Name ground fluents/actions from their source symbol and object arguments.

    Ordinary names stay readable (availablememory_mem1). A namespace is optional.
    Hyphens become underscores for sitkit's identifier grammar. If flattening
    loses a distinction, an exact source encoding disambiguates the affected names.
    Allocation is independent of input order, and never silently merges symbols.
    """
    if prefix and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix):
        raise pddl.PDDLError("Ground-symbol prefix must be a valid identifier")
    bases = {}
    for kind, key in entries:
        stem = re.sub(r"[^A-Za-z0-9_]", "_", "_".join(key))
        if not stem or stem[0].isdigit() or stem in KEYWORDS:
            stem = "symbol__" + stem
        bases[kind, key] = f"{prefix}__{stem}" if prefix else stem
    counts = Counter(bases.values())
    names = {}
    for (kind, key), stem in bases.items():
        if counts[stem] > 1:
            # Preserve the readable stem, then encode the exact tuple and role.
            # This also separates an action and fluent with the same source name.
            stem += "__" + kind + "__" + "_".join(part.encode("utf-8").hex() for part in key)
        names[kind, key] = stem
    if len(set(names.values())) != len(names):
        raise pddl.PDDLError("Ground-symbol names collide after disambiguation")
    return names


@dataclass(frozen=True)
class GroundAction:
    name: str
    key: tuple
    precondition: list
    add: frozenset[tuple]
    delete: frozenset[tuple]


@dataclass
class Grounded:
    domain: pddl.Domain
    problem: pddl.Problem
    atoms: dict[tuple, str]
    actions: dict[tuple, GroundAction]
    initial: frozenset[tuple]
    data: dict
    theory: object
    add_delete_overlaps: dict[tuple, frozenset[tuple]] = field(default_factory=dict)

    def labels(self) -> dict:
        return {
            "domain": self.domain.name,
            "problem": self.problem.name,
            "objects": self.problem.objects,
            "fluents": {v: list(k) for k, v in self.atoms.items()},
            "actions": {v.name: list(k) for k, v in self.actions.items()},
            "goal_pddl": self.problem.goal,
            "goal_formula": formula_text(self.problem.goal, self.atoms),
            "scope": "This finite object universe; all absent initial atoms are false.",
        }


def ground(d: pddl.Domain, p: pddl.Problem, prefix="", limit=10000) -> Grounded:
    collections = [*d.predicates.values(), *(a.parameters for a in d.actions.values())]
    total = sum(prod(sum(d.subtype(t, sort) for t in p.objects.values()) for _, sort in parameters) for parameters in collections)
    if total > limit:
        raise pddl.PDDLError(f"Grounding requires {total} atoms/actions; limit is {limit}")
    atoms, actions, overlaps = {}, {}, {}
    for name, params in sorted(d.predicates.items()):
        for env in pddl.bindings(params, p.objects, d):
            key = (name, *env.values())
            atoms[key] = ""
    for name, schema in sorted(d.actions.items()):
        for env in pddl.bindings(schema.parameters, p.objects, d):
            key = (name, *env.values())
            pos, neg = pddl.effect_atoms(pddl.substitute(schema.effect, env))
            if pos & neg:
                overlaps[key] = frozenset(pos & neg)  # delete before add: the add wins
            actions[key] = GroundAction("", key, pddl.substitute(schema.precondition, env), frozenset(pos), frozenset(neg - pos))
    names = ground_names([*(('fluent', key) for key in atoms), *(('action', key) for key in actions)], prefix)
    atoms = {key: names['fluent', key] for key in atoms}
    actions = {key: replace(action, name=names['action', key]) for key, action in actions.items()}
    positive, _ = pddl.effect_atoms(["and", *p.initial])
    data = {
        "theory": d.name + "__" + p.name,
        "sorts": ["Object"],
        "actions": [{"name": a.name} for a in actions.values()],
        "fluents": [{"name": name} for name in atoms.values()],
        "preconditions": {a.name: formula_text(a.precondition, atoms) for a in actions.values()},
        "effects": [{"action": a.name, "fluent": atoms[atom] + "()", "sign": sign}
                    for a in actions.values() for sign, affected in [("+", a.add), ("-", a.delete)] for atom in sorted(affected)],
        "initial": [("" if atom in positive else "~") + name + "()" for atom, name in atoms.items()],
    }
    return Grounded(d, p, atoms, actions, frozenset(positive), data, load_theory(data), overlaps)


def load(domain: Path, problem: Path, prefix="", limit=10000) -> Grounded:
    d = pddl.domain(domain)
    return ground(d, pddl.problem(problem, d), prefix, limit)


def export_theory(theory, path: Path) -> None:
    """Keep the loader's required default sort even for variable-free BATs.

    sitkit's serializer discovers sorts from used terms. A completely ground
    BAT has none, so an otherwise faithful export cannot be reloaded as-is.
    The unused Object sort is loader metadata; it adds no ground propositions.
    """
    import yaml
    from sitkit.io.serialize import theory_to_dict
    data = theory_to_dict(theory)
    if not data.get("sorts"):
        data["sorts"] = ["Object"]
        data["default_sort"] = "Object"
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def evaluate(expr: list, state: frozenset) -> bool:
    if not expr:
        return True
    head, *args = expr
    if head == "and":
        return all(evaluate(x, state) for x in args)
    if head == "or":
        return any(evaluate(x, state) for x in args)
    if head == "not":
        return not evaluate(args[0], state)
    if head == "=":
        return args[0] == args[1]
    return tuple(expr) in state


def apply(action: GroundAction, state: frozenset) -> frozenset | None:
    """Independent set-based STRIPS oracle; does not use BAT/SSA code."""
    if not evaluate(action.precondition, state):
        return None
    return (state - action.delete) | action.add


def apply_sequence(sequence: tuple, state: frozenset, low: Grounded) -> frozenset | None:
    for key in sequence:
        state = apply(low.actions[key], state)
        if state is None:
            return None
    return state
