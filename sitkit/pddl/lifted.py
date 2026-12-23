"""Lifted PDDL: domains and problems read with positions, for translation into theories.

The reader of :mod:`sitkit.pddl.reader` serves grounding: it lowercases every
name and reads typed STRIPS only. This one keeps the objects lifted and is the
input of :func:`sitkit.pddl.theory.domain_to_theory`:

* names are compared without case, as PDDL wants, but keep the spelling of
  their declaration (``chooseBoard``);
* every error is a :class:`PDDLInputError` with the file, line and column of
  the token where it was found;
* besides typed STRIPS with equality and negative preconditions, effects may
  use ``forall`` and ``when`` (conditional effects, with quantifier-free
  conditions) and one ``oneof`` at the top level (one reaction per branch).

What is rejected, each with its own message: requirements other than
``:strips``, ``:typing``, ``:negative-preconditions``, ``:equality``,
``:conditional-effects`` and ``:non-deterministic``; ``either`` types;
preconditions that are not conjunctions of literals and equalities
(``or``, ``imply``, ``exists``, ``forall``); numeric fluents, action costs,
derived predicates, durative actions and HTN sections; ``oneof`` nested, inside
``forall`` or ``when``, or twice in one action; malformed typed lists (such as
``?r -room``), unknown types, predicates, variables and constants, wrong
arities and type mismatches.

Formulas are nested tuples: ``("and", parts)``, ``("or", parts)``,
``("not", f)``, ``("atom", predicate_key, args)``, ``("=", a, b)``. Arguments
are variable names (``?x``) or constant keys. Keys are lowercase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .reader import PDDLError

__all__ = [
    "PDDLInputError", "SUPPORTED_REQUIREMENTS", "TypeDecl", "PredicateDecl", "Effect",
    "ActionDecl", "LiftedDomain", "LiftedProblem", "read_domain", "parse_domain",
    "read_problem", "parse_problem",
]

SUPPORTED_REQUIREMENTS = frozenset({
    ":strips", ":typing", ":negative-preconditions", ":equality", ":conditional-effects",
    ":non-deterministic",
})
_UNSUPPORTED_SECTIONS = {
    ":functions": "numeric fluents are not supported",
    ":derived": "derived predicates are not supported",
    ":durative-action": "durative actions are not supported",
    ":constraints": "state trajectory constraints are not supported",
    ":method": "HTN methods are not supported",
    ":task": "HTN tasks are not supported",
    ":tasks": "HTN tasks are not supported",
}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*$")
_VAR = re.compile(r"\?[A-Za-z][A-Za-z0-9_-]*$")
_TOKEN = re.compile(r";[^\n]*|\(|\)|\?[^\s();?]*|[^\s();?]+")


class PDDLInputError(PDDLError):
    """A PDDL input that cannot be read, with the position of the offending token."""

    def __init__(self, message: str, *, file: str | None = None, line: int | None = None,
                 column: int | None = None):
        self.message, self.file, self.line, self.column = message, file, line, column
        where = ":".join(str(x) for x in (file, line, column) if x is not None)
        super().__init__(f"{where}: {message}" if where else message)


class _Tok(str):
    offset: int


class _Node(list):
    offset: int


class _Source:
    def __init__(self, text: str, file: str | None):
        self.text, self.file = text, file

    def error(self, message: str, at=None) -> PDDLInputError:
        offset = getattr(at, "offset", at if isinstance(at, int) else None)
        if offset is None:
            return PDDLInputError(message, file=self.file)
        line = self.text.count("\n", 0, offset) + 1
        column = offset - (self.text.rfind("\n", 0, offset) + 1) + 1
        return PDDLInputError(message, file=self.file, line=line, column=column)

    def tree(self) -> _Node:
        root = _Node()
        root.offset = 0
        stack = [root]
        for match in _TOKEN.finditer(self.text):
            token = match.group()
            if token.startswith(";"):
                continue
            if token == "(":
                node = _Node()
                node.offset = match.start()
                stack[-1].append(node)
                stack.append(node)
            elif token == ")":
                if len(stack) == 1:
                    raise self.error("unmatched closing parenthesis", match.start())
                stack.pop()
            else:
                tok = _Tok(token)
                tok.offset = match.start()
                stack[-1].append(tok)
        if len(stack) != 1:
            raise self.error("unclosed parenthesis", stack[-1].offset)
        if len(root) != 1 or not isinstance(root[0], _Node):
            raise self.error("expected exactly one (define ...)", root[1] if len(root) > 1 else None)
        return root[0]


def _key(token: str) -> str:
    return token.lower()


@dataclass
class TypeDecl:
    name: str                 # spelling
    parent: str               # key of the parent type, "object" for a top type
    offset: Optional[int] = field(default=None, compare=False)


@dataclass
class PredicateDecl:
    name: str
    params: Tuple[Tuple[str, str], ...]    # (variable, type key)
    offset: Optional[int] = field(default=None, compare=False)


@dataclass
class Effect:
    """One literal of an action's effect, with its context.

    ``vars`` are the variables of the enclosing ``forall`` (with their type
    keys), ``condition`` the conjunction of the enclosing ``when`` conditions
    (``None`` if there is none) and ``branch`` the index (from 1) of the
    ``oneof`` branch it belongs to, ``None`` outside a ``oneof``."""
    atom: Tuple[str, Tuple[str, ...]]
    positive: bool
    vars: Tuple[Tuple[str, str], ...] = ()
    condition: Optional[tuple] = None
    branch: Optional[int] = None


@dataclass
class ActionDecl:
    name: str
    params: Tuple[Tuple[str, str], ...]
    precondition: tuple                    # ("and", literals)
    effects: List[Effect]
    branches: int = 0                      # number of oneof branches, 0 if deterministic
    conditional: bool = False              # uses forall or when
    offset: Optional[int] = field(default=None, compare=False)


@dataclass
class LiftedDomain:
    name: str
    requirements: Tuple[str, ...]
    types: Dict[str, TypeDecl]
    constants: Dict[str, Tuple[str, str]]  # key -> (spelling, type key)
    predicates: Dict[str, PredicateDecl]
    actions: Dict[str, ActionDecl]
    file: str | None = None
    text: str = field(default="", repr=False)

    def error(self, message: str, offset: Optional[int] = None) -> "PDDLInputError":
        """An error located at ``offset`` of the domain's text."""
        return _Source(self.text, self.file).error(message, offset)

    def ancestors(self, type_key: str) -> List[str]:
        """``type_key`` and its ancestors, up to (and without) ``object``."""
        out = []
        while type_key != "object":
            out.append(type_key)
            type_key = self.types[type_key].parent
        return out

    def subtype(self, child: str, parent: str) -> bool:
        return parent == "object" or parent in self.ancestors(child)

    def type_name(self, type_key: str) -> str:
        return "object" if type_key == "object" else self.types[type_key].name

    def changed_predicates(self) -> set:
        """Keys of the predicates that some action adds or deletes."""
        return {e.atom[0] for a in self.actions.values() for e in a.effects}

    @property
    def conditional(self) -> bool:
        return any(a.conditional for a in self.actions.values())

    @property
    def nondeterministic(self) -> bool:
        return any(a.branches for a in self.actions.values())


@dataclass
class LiftedProblem:
    name: str
    domain: str
    objects: Dict[str, Tuple[str, str]]    # key -> (spelling, type key)
    init: List[Tuple[str, Tuple[str, ...]]]
    goal: tuple
    file: str | None = None


# --------------------------------------------------------------------- domains

def read_domain(path: str | Path) -> LiftedDomain:
    """Read a domain file. Raises :class:`PDDLInputError`."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PDDLInputError(f"cannot read the file: {exc.strerror}", file=str(path)) from None
    return parse_domain(text, file=str(path))


def parse_domain(text: str, *, file: str | None = None) -> LiftedDomain:
    return _DomainReader(_Source(text, file)).read()


class _DomainReader:
    def __init__(self, src: _Source):
        self.src = src
        self.types: Dict[str, TypeDecl] = {}
        self.constants: Dict[str, Tuple[str, str]] = {}
        self.predicates: Dict[str, PredicateDecl] = {}
        self.actions: Dict[str, ActionDecl] = {}
        self.requirements: Tuple[str, ...] = ()

    def error(self, message, at=None):
        return self.src.error(message, at)

    def read(self) -> LiftedDomain:
        tree = self.src.tree()
        if (len(tree) < 2 or _key(tree[0]) != "define" or not isinstance(tree[1], _Node)
                or len(tree[1]) != 2 or _key(tree[1][0]) != "domain"):
            raise self.error("expected (define (domain NAME) ...)", tree)
        name = tree[1][1]
        sections = [b for b in tree[2:]]
        seen = set()
        for block in sections:
            if not isinstance(block, _Node) or not block or not isinstance(block[0], _Tok):
                raise self.error("expected a section such as (:predicates ...)", block)
            head = _key(block[0])
            if head != ":action" and head in seen:
                raise self.error(f"section {head} appears twice", block[0])
            seen.add(head)
        order = {":requirements": 0, ":types": 1, ":constants": 2, ":predicates": 3, ":action": 4}
        for block in sorted(sections, key=lambda b: order.get(_key(b[0]), 9)):
            head = _key(block[0])
            if head == ":requirements":
                self.read_requirements(block)
            elif head == ":types":
                self.read_types(block)
            elif head == ":constants":
                for tok, type_key in self.typed(block[1:], variables=False):
                    if _key(tok) in self.constants:
                        raise self.error(f"constant {tok} is declared twice", tok)
                    self.constants[_key(tok)] = (str(tok), type_key)
            elif head == ":predicates":
                self.read_predicates(block)
            elif head == ":action":
                self.read_action(block)
            elif head in _UNSUPPORTED_SECTIONS:
                raise self.error(f"{_UNSUPPORTED_SECTIONS[head]} ({head})", block[0])
            else:
                raise self.error(f"unknown domain section {block[0]}", block[0])
        return LiftedDomain(str(name), self.requirements, self.types, self.constants,
                            self.predicates, self.actions, self.src.file, self.src.text)

    # -- declarations

    def read_requirements(self, block):
        out = []
        for tok in block[1:]:
            if not isinstance(tok, _Tok):
                raise self.error("expected a requirement such as :strips", tok)
            req = _key(tok)
            if req not in SUPPORTED_REQUIREMENTS:
                hint = " (a space is missing?)" if req.count(":") > 1 else ""
                raise self.error(f"unsupported requirement {tok}{hint}; supported: "
                                 + ", ".join(sorted(SUPPORTED_REQUIREMENTS)), tok)
            out.append(req)
        self.requirements = tuple(out)

    def read_types(self, block):
        entries = self.typed(block[1:], variables=False, check_types=False)
        for tok, parent in entries:
            key = _key(tok)
            if key == "object":
                continue
            if key in self.types:
                raise self.error(f"type {tok} is declared twice", tok)
            self.types[key] = TypeDecl(str(tok), parent, tok.offset)
        for tok, parent in entries:
            if parent != "object" and parent not in self.types:
                raise self.error(f"unknown parent type {parent} of {tok}", tok)
        for key in self.types:
            seen, cursor = set(), key
            while cursor != "object":
                if cursor in seen:
                    raise self.error(f"the type hierarchy has a cycle through {self.types[key].name}")
                seen.add(cursor)
                cursor = self.types[cursor].parent

    def typed(self, items, *, variables: bool, check_types: bool = True) -> List[Tuple[_Tok, str]]:
        """A typed list ``a b - t c``: (token, type key) pairs; untyped items are objects."""
        out, pending, i = [], [], 0
        pattern = _VAR if variables else _NAME
        what = "a variable such as ?x" if variables else "a name"
        while i < len(items):
            item = items[i]
            if isinstance(item, _Node):
                if item and _key(item[0]) == "either":
                    raise self.error("either types are not supported", item)
                raise self.error(f"expected {what}", item)
            if item == "-":
                if not pending or i + 1 == len(items):
                    raise self.error("malformed typed list: '-' must follow names and precede a type",
                                     item)
                type_tok = items[i + 1]
                if isinstance(type_tok, _Node):
                    if type_tok and _key(type_tok[0]) == "either":
                        raise self.error("either types are not supported", type_tok)
                    raise self.error("expected a type name", type_tok)
                type_key = _key(type_tok)
                if check_types and type_key != "object" and type_key not in self.types:
                    raise self.error(f"unknown type {type_tok}", type_tok)
                out.extend((p, type_key) for p in pending)
                pending, i = [], i + 2
                continue
            if item.startswith("-"):
                raise self.error(f"malformed typed list: {item!s} (a space is missing after '-'?)",
                                 item)
            if not pattern.match(item):
                raise self.error(f"expected {what}, got {item!s}", item)
            pending.append(item)
            i += 1
        out.extend((p, "object") for p in pending)
        keys = [_key(t) for t, _ in out]
        for j, (tok, _) in enumerate(out):
            if _key(tok) in keys[:j]:
                raise self.error(f"{tok} appears twice in the list", tok)
        return out

    def read_predicates(self, block):
        for decl in block[1:]:
            if not isinstance(decl, _Node) or not decl or not isinstance(decl[0], _Tok):
                raise self.error("expected a predicate declaration such as (at ?x ?y)", decl)
            name = decl[0]
            if not _NAME.match(name):
                raise self.error(f"not a predicate name: {name}", name)
            if _key(name) in self.predicates:
                raise self.error(f"predicate {name} is declared twice", name)
            params = self.typed(decl[1:], variables=True)
            self.predicates[_key(name)] = PredicateDecl(str(name), tuple((_key(v), t) for v, t in params),
                                                        name.offset)

    def read_action(self, block):
        if len(block) < 2 or not isinstance(block[1], _Tok) or not _NAME.match(block[1]):
            raise self.error("expected (:action NAME ...)", block)
        name = block[1]
        if _key(name) in self.actions:
            raise self.error(f"action {name} is declared twice", name)
        fields = {}
        items = block[2:]
        if len(items) % 2:
            raise self.error(f"action {name}: expected :parameters, :precondition and :effect "
                             "followed by their values", items[-1])
        for k, v in zip(items[::2], items[1::2]):
            key = _key(k) if isinstance(k, _Tok) else None
            if key not in (":parameters", ":precondition", ":effect"):
                raise self.error(f"action {name}: unknown field {k}", k)
            if key in fields:
                raise self.error(f"action {name}: field {k} appears twice", k)
            fields[key] = v
        if ":effect" not in fields:
            raise self.error(f"action {name} has no :effect", name)
        raw_params = fields.get(":parameters", _Node())
        if not isinstance(raw_params, _Node):
            raise self.error("expected a parameter list in parentheses", raw_params)
        params = tuple((_key(v), t) for v, t in self.typed(raw_params, variables=True))
        scope = dict(params)
        pre = fields.get(":precondition")
        precondition = ("and", ()) if pre is None else self.precondition(pre, scope)
        action = ActionDecl(str(name), params, precondition, [], offset=name.offset)
        self.effects(fields[":effect"], scope, action)
        self.actions[_key(name)] = action

    # -- formulas

    def term(self, tok, scope: Dict[str, str]) -> Tuple[str, str]:
        """The key and type key of a variable or constant."""
        if not isinstance(tok, _Tok):
            raise self.error("expected a variable or a constant", tok)
        key = _key(tok)
        if tok.startswith("?"):
            if key not in scope:
                raise self.error(f"undeclared variable {tok}", tok)
            return key, scope[key]
        if key not in self.constants:
            raise self.error(f"unknown constant {tok}", tok)
        return key, self.constants[key][1]

    def atom(self, node, scope) -> tuple:
        name = node[0]
        if not isinstance(name, _Tok):
            raise self.error("expected a predicate", node)
        key = _key(name)
        if key == "=":
            if len(node) != 3:
                raise self.error("= takes two arguments", name)
            return ("=", self.term(node[1], scope)[0], self.term(node[2], scope)[0])
        if key not in self.predicates:
            raise self.error(f"unknown predicate {name}", name)
        decl = self.predicates[key]
        args = node[1:]
        if len(args) != len(decl.params):
            raise self.error(f"predicate {decl.name} takes {len(decl.params)} arguments, "
                             f"got {len(args)}", name)
        out = []
        for arg, (_, expected) in zip(args, decl.params):
            arg_key, arg_type = self.term(arg, scope)
            if not self._subtype(arg_type, expected):
                raise self.error(f"{arg} has type {arg_type}, but {decl.name} expects {expected}", arg)
            out.append(arg_key)
        return ("atom", key, tuple(out))

    def _subtype(self, child: str, parent: str) -> bool:
        if parent == "object":
            return True
        while child != "object":
            if child == parent:
                return True
            child = self.types[child].parent
        return False

    def literal(self, node, scope, *, allow_equality: bool = True) -> tuple:
        if not isinstance(node, _Node) or not node:
            raise self.error("expected a literal", node)
        if _key(node[0]) == "not":
            if len(node) != 2 or not isinstance(node[1], _Node) or not node[1]:
                raise self.error("not takes one atom", node)
            inner = node[1]
            if _key(inner[0]) in ("and", "or", "not", "imply", "exists", "forall", "when", "oneof"):
                raise self.error(f"only an atom can be negated here, not ({inner[0]} ...)", inner)
            return ("not", self.literal(inner, scope, allow_equality=allow_equality))
        head = _key(node[0]) if isinstance(node[0], _Tok) else None
        if head == "=" and not allow_equality:
            raise self.error("an equality cannot be an effect", node)
        return self.atom(node, scope)

    def precondition(self, node, scope) -> tuple:
        if not isinstance(node, _Node):
            raise self.error("expected a precondition in parentheses", node)
        if not node:
            return ("and", ())
        head = _key(node[0]) if isinstance(node[0], _Tok) else None
        if head == "and":
            parts = []
            for part in node[1:]:
                parts.extend(self.precondition(part, scope)[1])
            return ("and", tuple(parts))
        if head in ("or", "imply", "exists", "forall"):
            raise self.error(f"{head} in a precondition is not supported: PDDL preconditions are "
                             "conjunctions of literals and equalities (write first-order "
                             "preconditions in YAML)", node[0])
        if head in ("when", "oneof", "increase", "decrease", "assign"):
            raise self.error(f"{head} cannot appear in a precondition", node[0])
        return ("and", (self.literal(node, scope),))

    def condition(self, node, scope) -> tuple:
        """A quantifier-free condition of a when."""
        if not isinstance(node, _Node) or not node:
            raise self.error("expected a condition", node)
        head = _key(node[0]) if isinstance(node[0], _Tok) else None
        if head in ("and", "or"):
            return (head, tuple(self.condition(p, scope) for p in node[1:]))
        if head == "not":
            if len(node) != 2:
                raise self.error("not takes one formula", node)
            return ("not", self.condition(node[1], scope))
        if head in ("exists", "forall", "imply"):
            raise self.error(f"{head} in the condition of a when is not supported: conditions are "
                             "quantifier-free (and, or, not, atoms, equalities)", node[0])
        return self.atom(node, scope)

    def effects(self, node, scope, action: ActionDecl, *, top=True, vars_=(), condition=None,
                branch=None):
        if not isinstance(node, _Node):
            raise self.error("expected an effect in parentheses", node)
        if not node:
            return
        head = _key(node[0]) if isinstance(node[0], _Tok) else None
        if head == "and":
            for part in node[1:]:
                self.effects(part, scope, action, top=top, vars_=vars_, condition=condition,
                             branch=branch)
            return
        if head == "oneof":
            if not top or branch is not None:
                raise self.error("oneof must be at the top level of the effect (nested oneof, or "
                                 "oneof inside forall or when, is not supported)", node[0])
            if action.branches:
                raise self.error(f"action {action.name} has two oneof: write one oneof over the "
                                 "combinations of their branches", node[0])
            if len(node) < 2:
                raise self.error("oneof needs at least one branch", node[0])
            action.branches = len(node) - 1
            for i, part in enumerate(node[1:], 1):
                self.effects(part, scope, action, top=False, branch=i)
            return
        if head == "forall":
            if len(node) != 3 or not isinstance(node[1], _Node):
                raise self.error("expected (forall (?x - type ...) effect)", node)
            bound = [(_key(v), t) for v, t in self.typed(node[1], variables=True)]
            for v, _ in bound:
                if v in scope:
                    raise self.error(f"forall rebinds {v}, already a variable here", node[1])
            action.conditional = True
            self.effects(node[2], {**scope, **dict(bound)}, action, top=False,
                         vars_=vars_ + tuple(bound), condition=condition, branch=branch)
            return
        if head == "when":
            if len(node) != 3:
                raise self.error("expected (when condition effect)", node)
            if condition is not None:
                raise self.error("nested when is not supported", node[0])
            action.conditional = True
            cond = self.condition(node[1], scope)
            self._when_body(node[2], scope, action, vars_, cond, branch)
            return
        if head in ("increase", "decrease", "assign", "scale-up", "scale-down"):
            raise self.error(f"numeric effects are not supported ({node[0]})", node[0])
        lit = self.literal(node, scope, allow_equality=False)
        positive = lit[0] != "not"
        atom = lit if positive else lit[1]
        action.effects.append(Effect((atom[1], atom[2]), positive, vars_, condition, branch))

    def _when_body(self, node, scope, action, vars_, cond, branch):
        if not isinstance(node, _Node) or not node:
            raise self.error("expected the effect of a when", node)
        head = _key(node[0]) if isinstance(node[0], _Tok) else None
        if head == "and":
            for part in node[1:]:
                self._when_body(part, scope, action, vars_, cond, branch)
            return
        if head in ("when", "forall", "oneof"):
            raise self.error(f"{head} inside a when is not supported: its effect is a conjunction "
                             "of literals", node[0])
        lit = self.literal(node, scope, allow_equality=False)
        positive = lit[0] != "not"
        atom = lit if positive else lit[1]
        action.effects.append(Effect((atom[1], atom[2]), positive, vars_, cond, branch))


# -------------------------------------------------------------------- problems

def read_problem(path: str | Path, domain: LiftedDomain) -> LiftedProblem:
    """Read a problem file of ``domain``. Raises :class:`PDDLInputError`."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PDDLInputError(f"cannot read the file: {exc.strerror}", file=str(path)) from None
    return parse_problem(text, domain, file=str(path))


def parse_problem(text: str, domain: LiftedDomain, *, file: str | None = None) -> LiftedProblem:
    src = _Source(text, file)
    reader = _DomainReader(src)
    reader.types, reader.predicates = domain.types, domain.predicates
    reader.constants = dict(domain.constants)
    tree = src.tree()
    if (len(tree) < 2 or _key(tree[0]) != "define" or not isinstance(tree[1], _Node)
            or len(tree[1]) != 2 or _key(tree[1][0]) != "problem"):
        raise src.error("expected (define (problem NAME) ...)", tree)
    blocks = {}
    for block in tree[2:]:
        if not isinstance(block, _Node) or not block or not isinstance(block[0], _Tok):
            raise src.error("expected a section such as (:init ...)", block)
        head = _key(block[0])
        if head not in (":domain", ":objects", ":init", ":goal"):
            raise src.error(f"unsupported problem section {block[0]}", block[0])
        if head in blocks:
            raise src.error(f"section {head} appears twice", block[0])
        blocks[head] = block
    if ":domain" not in blocks:
        raise src.error("the problem names no domain", tree)
    dom = blocks[":domain"]
    if len(dom) != 2 or _key(dom[1]) != domain.name.lower():
        raise src.error(f"the problem is for domain {dom[1] if len(dom) > 1 else '?'}, "
                        f"not {domain.name}", dom[1] if len(dom) > 1 else dom)
    objects: Dict[str, Tuple[str, str]] = {}
    for tok, type_key in reader.typed(blocks.get(":objects", _Node())[1:], variables=False):
        key = _key(tok)
        if key in domain.constants:
            raise src.error(f"object {tok} redeclares a constant of the domain", tok)
        if key in objects:
            raise src.error(f"object {tok} is declared twice", tok)
        objects[key] = (str(tok), type_key)
    reader.constants.update(objects)
    init, negative = [], set()
    for item in blocks.get(":init", _Node())[1:]:
        lit = reader.literal(item, {}, allow_equality=False)
        if lit[0] == "not":
            negative.add((lit[1][1], lit[1][2]))
        else:
            init.append((lit[1], lit[2]))
    for atom in init:
        if atom in negative:
            raise src.error(f"the initial state has {atom[0]} both true and false", blocks[":init"])
    goal_block = blocks.get(":goal")
    goal = ("and", ())
    if goal_block is not None:
        if len(goal_block) != 2:
            raise src.error("expected one goal formula", goal_block)
        goal = reader.condition(goal_block[1], {})
    return LiftedProblem(str(tree[1][1]), domain.name, objects, init, goal, file)
