"""Strict reader for typed STRIPS PDDL.

Supported: ``:strips``, ``:typing``, ``:negative-preconditions`` and ``:equality``.
PDDL is case insensitive, so every name is lowercased. No syntax is repaired and
unknown constructs are errors.

Tokens follow the PDDL lexer: ``?`` always starts a variable, even when it is
written without a space after a name (``(p?x)``), and a hyphen at the start of a
token separates a type (``?x -room`` reads as ``?x - room``). Hyphens inside
names are kept.

An action may add and delete the same atom, possibly only for some instances of
its parameters. The semantics is the standard one of PDDL: deletes are applied
before adds, so the atom is true afterwards (see :mod:`sitkit.pddl.grounding`).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re

__all__ = [
    "PDDLError", "tokenize", "parse", "read", "typed", "fields", "Action",
    "Domain", "domain", "parse_domain", "domain_from_tree", "validate_formula",
    "effect_atoms", "Problem", "problem", "parse_problem", "problem_from_tree",
    "bindings", "substitute", "show"
]


class PDDLError(ValueError):
    pass


def tokenize(text: str) -> list[str]:
    """Split PDDL text into tokens, after removing comments and lowercasing."""
    text = re.sub(r";[^\n]*", "", text).lower()
    tokens = []
    for token in re.findall(r"\(|\)|\?[^\s()?]*|[^\s()?]+", text):
        if len(token) > 1 and token.startswith("-"):
            tokens.extend(["-", token[1:]])
        else:
            tokens.append(token)
    return tokens


def parse(text: str) -> list:
    tokens = tokenize(text)
    stack: list[list] = [[]]
    for token in tokens:
        if token == "(":
            child: list = []
            stack[-1].append(child)
            stack.append(child)
        elif token == ")":
            if len(stack) == 1:
                raise PDDLError("Unmatched closing parenthesis")
            stack.pop()
        else:
            stack[-1].append(token)
    if len(stack) != 1:
        raise PDDLError("Unclosed parenthesis")
    if len(stack[0]) != 1 or not isinstance(stack[0][0], list):
        raise PDDLError("Expected exactly one S-expression")
    return stack[0][0]


def read(path: Path | str) -> list:
    path = Path(path)
    try:
        return parse(path.read_text(encoding="utf-8-sig"))
    except PDDLError as exc:
        raise PDDLError(f"{path}: {exc}") from exc


def typed(items: list, default: str = "object") -> tuple[tuple[str, str], ...]:
    result, pending = [], []
    i = 0
    while i < len(items):
        item = items[i]
        if not isinstance(item, str):
            raise PDDLError("Compound type expressions such as either are unsupported")
        if item == "-":
            if not pending or i + 1 == len(items) or not isinstance(items[i + 1], str):
                raise PDDLError("Malformed typed list")
            result.extend((name, items[i + 1]) for name in pending)
            pending = []
            i += 2
        else:
            pending.append(item)
            i += 1
    result.extend((name, default) for name in pending)
    names = [name for name, _ in result]
    if len(names) != len(set(names)):
        raise PDDLError("Duplicate name in typed list")
    return tuple(result)


def fields(items: list) -> dict:
    if len(items) % 2:
        raise PDDLError("Expected keyword/value pairs")
    result = {}
    for key, value in zip(items[::2], items[1::2]):
        if not isinstance(key, str) or not key.startswith(":") or key in result:
            raise PDDLError(f"Invalid or duplicate field {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Action:
    name: str
    parameters: tuple[tuple[str, str], ...]
    precondition: list
    effect: list


@dataclass
class Domain:
    name: str
    types: dict[str, str]
    constants: dict[str, str]
    predicates: dict[str, tuple[tuple[str, str], ...]]
    actions: dict[str, Action]
    requirements: tuple[str, ...]

    def subtype(self, child: str, parent: str) -> bool:
        seen = set()
        while child not in seen:
            if child == parent:
                return True
            if child == "object" or child not in self.types:
                return False
            seen.add(child)
            child = self.types[child]
        return False


def domain(path: Path | str) -> Domain:
    """Read a domain file."""
    try:
        return domain_from_tree(read(path))
    except PDDLError as exc:
        if str(path) in str(exc):
            raise
        raise PDDLError(f"{path}: {exc}") from exc


def parse_domain(text: str) -> Domain:
    """Read a domain from its text."""
    return domain_from_tree(parse(text))


def domain_from_tree(tree: list) -> Domain:
    if len(tree) < 2 or tree[0] != "define" or not isinstance(tree[1], list) or len(tree[1]) != 2 or tree[1][0] != "domain":
        raise PDDLError("Expected (define (domain NAME) ...)")
    types, constants, predicates, actions = {}, {}, {}, {}
    requirements = ()
    seen = set()
    for block in tree[2:]:
        if not isinstance(block, list) or not block:
            raise PDDLError("Invalid domain section")
        head = block[0]
        if head != ":action" and head in seen:
            raise PDDLError(f"Duplicate section {head}")
        seen.add(head)
        if head == ":requirements":
            requirements = tuple(block[1:])
            unsupported = set(requirements) - {":strips", ":typing", ":negative-preconditions", ":equality"}
            if unsupported:
                raise PDDLError(f"Unsupported requirements: {sorted(unsupported)}")
        elif head == ":types":
            types = dict(typed(block[1:]))
        elif head == ":constants":
            constants = dict(typed(block[1:]))
        elif head == ":predicates":
            for decl in block[1:]:
                if not isinstance(decl, list) or not decl or decl[0] in predicates:
                    raise PDDLError(f"Invalid/duplicate predicate {decl!r}")
                predicates[decl[0]] = typed(decl[1:])
        elif head == ":action":
            if len(block) < 2 or not isinstance(block[1], str) or block[1] in actions:
                raise PDDLError("Invalid/duplicate action")
            f = fields(block[2:])
            if set(f) - {":parameters", ":precondition", ":effect"}:
                raise PDDLError(f"Unsupported action fields in {block[1]}")
            if ":effect" not in f:
                raise PDDLError(f"Missing effect in {block[1]}")
            actions[block[1]] = Action(block[1], typed(f.get(":parameters", [])), f.get(":precondition", []), f[":effect"])
        else:
            raise PDDLError(f"Unsupported domain section {head} (HTN, ADL and numeric constructs are not compiled)")
    d = Domain(tree[1][1], types, constants, predicates, actions, requirements)
    for name, parent in types.items():
        if parent != "object" and parent not in types:
            raise PDDLError(f"Unknown parent type {parent}")
        cursor, ancestors = name, set()
        while cursor != "object":
            if cursor in ancestors:
                raise PDDLError("Cyclic type hierarchy")
            ancestors.add(cursor)
            cursor = types[cursor]
    for collection in [constants.items(), *predicates.values(), *(a.parameters for a in actions.values())]:
        for _, type_name in collection:
            if type_name != "object" and type_name not in types:
                raise PDDLError(f"Unknown type {type_name}")
    for parameters in [*predicates.values(), *(a.parameters for a in actions.values())]:
        if any(not name.startswith("?") for name, _ in parameters):
            raise PDDLError("Predicate/action parameters must start with ?")
    for a in actions.values():
        env = dict(a.parameters)
        validate_formula(a.precondition, d, env)
        validate_formula(a.effect, d, env, effect=True)
    return d


def validate_formula(expr: list, d: Domain, variables: dict, *, objects: dict | None = None, effect: bool = False) -> None:
    if not isinstance(expr, list):
        raise PDDLError(f"Expected a formula, got {expr!r}")
    if not expr:
        return
    name, *args = expr
    if name == "and":
        for arg in args:
            validate_formula(arg, d, variables, objects=objects, effect=effect)
        return
    if name == "not":
        if len(args) != 1 or not isinstance(args[0], list) or not args[0] or args[0][0] in {"and", "not", "or"}:
            raise PDDLError("Only negation of an atom is supported")
        if effect and args[0][0] == "=":
            raise PDDLError("Equality cannot be an effect")
        validate_formula(args[0], d, variables, objects=objects)
        return
    if name == "=" and not effect:
        if len(args) != 2:
            raise PDDLError("Equality requires two arguments")
        expected = (("?a", "object"), ("?b", "object"))
    else:
        if name not in d.predicates:
            raise PDDLError(f"Unknown predicate {name}")
        expected = d.predicates[name]
    if len(args) != len(expected):
        raise PDDLError(f"Predicate {name}: expected {len(expected)} arguments, got {len(args)}")
    terms = d.constants | (objects or {})
    for arg, (_, sort) in zip(args, expected):
        if not isinstance(arg, str):
            raise PDDLError("Function terms/compound expressions are unsupported")
        declared = variables if arg.startswith("?") else terms
        if arg not in declared:
            raise PDDLError(f"Undeclared term {arg} in {name}")
        if not d.subtype(declared[arg], sort):
            raise PDDLError(f"Type mismatch in {name}: {arg} has {declared[arg]}, expected {sort}")


def effect_atoms(expr: list) -> tuple[set[tuple], set[tuple]]:
    if not expr:
        return set(), set()
    if expr[0] == "and":
        pos, neg = set(), set()
        for part in expr[1:]:
            p, n = effect_atoms(part)
            pos |= p
            neg |= n
        return pos, neg
    if expr[0] == "not":
        return set(), {tuple(expr[1])}
    return {tuple(expr)}, set()


@dataclass
class Problem:
    name: str
    domain: str
    objects: dict[str, str]
    initial: list
    goal: list


def problem(path: Path | str, d: Domain) -> Problem:
    """Read a problem file of domain ``d``."""
    try:
        return problem_from_tree(read(path), d)
    except PDDLError as exc:
        if str(path) in str(exc):
            raise
        raise PDDLError(f"{path}: {exc}") from exc


def parse_problem(text: str, d: Domain) -> Problem:
    """Read a problem of domain ``d`` from its text."""
    return problem_from_tree(parse(text), d)


def problem_from_tree(tree: list, d: Domain) -> Problem:
    if len(tree) < 2 or tree[0] != "define" or len(tree[1]) != 2 or tree[1][0] != "problem":
        raise PDDLError("Expected (define (problem NAME) ...)")
    blocks = {}
    for block in tree[2:]:
        if not isinstance(block, list) or not block or block[0] in blocks:
            raise PDDLError("Invalid/duplicate problem section")
        blocks[block[0]] = block[1:]
    if set(blocks) - {":domain", ":objects", ":init", ":goal"}:
        raise PDDLError("Unsupported problem section (e.g. HTN or metric)")
    if blocks.get(":domain") != [d.name]:
        raise PDDLError(f"Problem domain does not match {d.name}")
    objects = dict(typed(blocks.get(":objects", [])))
    if set(objects) & set(d.constants):
        raise PDDLError("Problem object redeclares a domain constant")
    if any(t != "object" and t not in d.types for t in objects.values()):
        raise PDDLError("Unknown object type")
    goal = blocks.get(":goal", [])
    if len(goal) != 1:
        raise PDDLError("Expected one goal formula")
    initial = blocks.get(":init", [])
    for atom in initial:
        if not atom or atom[0] in {"and", "or", "=", "forall", "exists"}:
            raise PDDLError("Initial state must list literals")
        if atom[0] == "not" and atom[1] and atom[1][0] == "=":
            raise PDDLError("Initial state must list predicate literals, not equalities")
        validate_formula(atom, d, {}, objects=objects)
    pos, neg = effect_atoms(["and", *initial])
    if pos & neg:
        raise PDDLError("Inconsistent initial state")
    validate_formula(goal[0], d, {}, objects=objects)
    return Problem(tree[1][1], d.name, d.constants | objects, initial, goal[0])


def bindings(parameters: tuple, objects: dict[str, str], d: Domain):
    choices = [[name for name, typ in sorted(objects.items()) if d.subtype(typ, sort)] for _, sort in parameters]
    for values in product(*choices):
        yield dict(zip((name for name, _ in parameters), values))


def substitute(expr, env: dict):
    if isinstance(expr, list):
        return [substitute(item, env) for item in expr]
    return env.get(expr, expr)


def show(atom: tuple) -> str:
    return f"{atom[0]}({', '.join(atom[1:])})"
