"""Signature-aware recursive-descent parser for the situation-calculus fragment.

Covers the whole language: connectives / quantifiers, predicate fluents
(situation-suppressed or explicit), rigid predicates, ``Poss``, equality, order
atoms (``< <= > >=``), integer literals, arithmetic (``+ -``), and functional
fluents. Symbol resolution is driven by a :class:`Signature`; the central design
point is the ``F(x)`` (atom) vs ``f(x) = v`` (relational over a term) ambiguity,
resolved by looking the head name up in the signature: a *fluent/predicate* head
is an atom, anything else (functional fluent, action, var, const, integer) is a
term and must be followed by a relational operator.

Variables are object variables. Their sorts come from ``var_env`` (head
parameters, ``vars:`` declarations) or from quantifier binders, falling back to
``signature.default_sort``. Optional ``v:Sort`` annotations override.
"""

from __future__ import annotations

from typing import Dict, Tuple

from sitkit.sitcalc.terms import (
    Sort, Var, NUMBER, IntLiteral, Plus, Minus,
    SituationTerm, SituationVar, S0, ActionTerm, ActionVar, ActionConst, DoTerm,
    Term, FunctionalFluentTerm, SuppressedFunctionalFluent,
)
from sitkit.sitcalc.formulas import (
    Formula, Top, Bottom, Predicate, SuppressedPredicateFluent, PredicateFluent,
    Poss, Eq, Comparison, Not, And, Or, Implies, Iff, Forall, Exists,
)
from .lexer import NumberError, ParseError, clearest, tokenize_spans, is_identifier, is_integer
from .signature import Signature

__all__ = ["parse_formula", "parse_term", "parse_head"]

_RELOPS = {"=", "!=", "<", "<=", ">", ">="}
_KEYWORDS_NOT_NAMES = {
    "forall", "exists", "true", "false", "Poss", "nil", "pi",
    "if", "then", "else", "endif", "while", "endwhile",
}


class _Parser:
    def __init__(self, tokens: list[str], signature: Signature, var_env: Dict[str, Term],
                 offsets: list[int] | None = None, length: int | None = None):
        self.tokens = tokens
        self.pos = 0
        self.sig = signature
        self.env = dict(var_env)
        self.offsets = offsets
        self.length = length

    @classmethod
    def of(cls, text: str, signature: Signature, var_env: Dict[str, Term] | None = None):
        spans = tokenize_spans(text)
        return cls([t for t, _ in spans], signature, var_env or {},
                   [o for _, o in spans], len(text.rstrip()))

    def error(self, message: str, index: int | None = None) -> ParseError:
        """A :class:`ParseError` located at token ``index`` (default: the next one)."""
        index = self.pos if index is None else index
        offset = None
        if self.offsets is not None:
            offset = self.offsets[index] if index < len(self.offsets) else self.length
        return ParseError(message, offset)

    def peek(self, ahead: int = 0) -> str | None:
        i = self.pos + ahead
        return self.tokens[i] if i < len(self.tokens) else None

    def eat(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise self.error("Unexpected end of input")
        if expected is not None and tok != expected:
            raise self.error(f"Expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def match(self, tok: str) -> bool:
        if self.peek() == tok:
            self.pos += 1
            return True
        return False

    def eat_name(self) -> str:
        tok = self.peek()
        if tok is None or not is_identifier(tok):
            raise self.error(f"Expected an identifier, got {tok!r}")
        self.pos += 1
        return tok

    def number(self, what: str, index: int | None = None) -> None:
        """Raise :class:`NumberError` at token ``index`` when the signature has no numbers."""
        if not self.sig.numbers:
            raise NumberError(what, self.error("", index).offset)

    def _sort(self, name: str) -> Sort:
        if name in self.sig.sorts:
            return self.sig.sorts[name]
        if name == NUMBER.name:
            self.number(f"the sort {name}", self.pos - 1)
            return NUMBER
        raise self.error(f"Unknown sort: {name!r}", self.pos - 1)

    def parse_formula(self) -> Formula:
        return self.parse_iff()

    def parse_iff(self) -> Formula:
        left = self.parse_implies()
        while self.match("<->"):
            left = Iff(left, self.parse_implies())
        return left

    def parse_implies(self) -> Formula:
        left = self.parse_or()
        # Right-associative reads more naturally for implication chains.
        if self.match("->"):
            return Implies(left, self.parse_implies())
        return left

    def parse_or(self) -> Formula:
        parts = [self.parse_and()]
        while self.match("|"):
            parts.append(self.parse_and())
        return parts[0] if len(parts) == 1 else Or(tuple(parts))

    def parse_and(self) -> Formula:
        parts = [self.parse_not()]
        while self.match("&"):
            parts.append(self.parse_not())
        return parts[0] if len(parts) == 1 else And(tuple(parts))

    def parse_not(self) -> Formula:
        if self.match("~"):
            return Not(self.parse_not())
        return self.parse_primary_formula()

    def parse_primary_formula(self) -> Formula:
        tok = self.peek()
        if tok == "forall":
            return self.parse_quantifier(Forall)
        if tok == "exists":
            return self.parse_quantifier(Exists)
        if tok == "true":
            self.eat(); return Top()
        if tok == "false":
            self.eat(); return Bottom()
        if tok == "Poss":
            return self.parse_poss()
        if tok == "(":
            return self.parse_parenthesized()
        return self.parse_atom()

    def parse_parenthesized(self) -> Formula:
        # "(" may open a sub-formula or a parenthesized *term* that is the LHS of
        # a relational atom, e.g. "(p + 100) >= 100". Try the formula reading and
        # backtrack if a relational operator follows (or it fails to parse).
        save = self.pos
        failed = None
        try:
            self.eat("(")
            inner = self.parse_formula()
            self.eat(")")
            if self.peek() not in _RELOPS:
                return inner
        except NumberError:
            raise
        except ParseError as exc:
            failed = exc
        self.pos = save
        try:
            return self.parse_atom()
        except NumberError:
            raise
        except ParseError as exc:
            raise (clearest(failed, exc) if failed else exc) from None

    def parse_quantifier(self, ctor):
        self.eat()  # forall / exists
        binders = self.parse_binder_list()
        self.eat(".")
        saved = dict(self.env)
        try:
            for v in binders:
                self.env[v.name] = v
            body = self.parse_formula()
            return ctor(tuple(binders), body)
        finally:
            self.env = saved

    def parse_binder_list(self) -> list[Var]:
        binders = [self.parse_binder()]
        while self.match(","):
            binders.append(self.parse_binder())
        return binders

    def parse_binder(self) -> Var:
        name = self.eat_name()
        if self.match(":"):
            sort = self._sort(self.eat_name())
        elif name in self.env and isinstance(self.env[name], Var):
            sort = self.env[name].sort
        elif self.sig.default_sort is not None:
            sort = self.sig.default_sort
        else:
            raise self.error(f"No sort for bound variable {name!r} (annotate as {name}:Sort)",
                             self.pos - 1)
        return Var(name, sort)

    def parse_poss(self) -> Poss:
        self.eat("Poss")
        self.eat("(")
        action = self.parse_action_term()
        self.eat(",")
        situation = self.parse_situation_term()
        self.eat(")")
        return Poss(action, situation)

    def parse_atom(self) -> Formula:
        tok = self.peek()
        if tok is not None and is_identifier(tok) and tok not in _KEYWORDS_NOT_NAMES:
            kind = self.sig.kind(tok)
            if kind in ("fluent", "predicate"):
                return self.parse_predicate_atom()
            if kind is None and tok in self.sig.whole_sorts and self.peek(1) == "(":
                return self.parse_whole_sort()
        # Otherwise it is a relational atom over terms: t1 op t2.
        left = self.parse_term()
        op = self.peek()
        if op not in _RELOPS:
            raise self.error(f"Expected a relational operator, got {op!r}")
        if op not in ("=", "!="):
            self.number(f"the order {op!r}")
        self.eat()
        right = self.parse_term()
        if op == "=":
            return Eq(left, right)
        if op == "!=":
            return Not(Eq(left, right))
        return Comparison(op, left, right)

    def parse_predicate_atom(self) -> Formula:
        name = self.eat_name()
        args = self.parse_arg_list() if self.peek() == "(" else ()
        kind = self.sig.kind(name)
        if kind == "fluent":
            if args and isinstance(args[-1], SituationTerm):
                return PredicateFluent(name, args[:-1], args[-1])
            return SuppressedPredicateFluent(name, args)
        return Predicate(name, args)

    def parse_whole_sort(self) -> Formula:
        """``car(x)``, where ``car`` names the whole sort of ``x``: true."""
        start = self.pos
        name = self.eat_name()
        sort = self.sig.whole_sorts[name]
        args = self.parse_arg_list()
        if len(args) != 1:
            raise self.error(f"{name!r} is a type: it takes 1 argument, got {len(args)}", start)
        found = getattr(args[0], "sort", None) or getattr(args[0], "result_sort", None)
        if found != sort:
            raise self.error(f"{name!r} is the whole sort {sort.name}, but its argument has "
                             f"{f'sort {found.name}' if found else 'no object sort'}", start)
        return Top()

    def parse_term(self) -> Term:
        left = self.parse_primary_term()
        while self.peek() in ("+", "-"):
            self.number(f"the operation {self.peek()!r}")
            op = self.eat()
            right = self.parse_primary_term()
            left = Plus(left, right) if op == "+" else Minus(left, right)
        return left

    def parse_primary_term(self) -> Term:
        tok = self.peek()
        if tok is None:
            raise self.error("Unexpected end of input while parsing a term")
        if tok == "(":
            self.eat("(")
            inner = self.parse_term()
            self.eat(")")
            return inner
        if is_integer(tok):
            self.number(f"the integer {tok}")
            self.eat()
            return IntLiteral(int(tok))
        if tok == "do":
            return self.parse_situation_term()
        if not is_identifier(tok) or tok in _KEYWORDS_NOT_NAMES:
            raise self.error(f"Unexpected token in term: {tok!r}")
        start = self.pos
        name = self.eat_name()
        if self.peek() == "(":
            args = self.parse_arg_list()
            return self.build_applied_term(name, args, start)
        return self.build_atomic_term(name)

    def build_applied_term(self, name: str, args: Tuple[Term, ...], start: int | None = None) -> Term:
        kind = self.sig.kind(name)
        if kind == "action":
            return ActionConst(name, args)
        if kind == "functional_fluent":
            sym = self.sig.functional_fluents[name]
            if args and isinstance(args[-1], SituationTerm):
                return FunctionalFluentTerm(name, args[:-1], args[-1], sym.result_sort)
            return SuppressedFunctionalFluent(name, args, sym.result_sort)
        if kind in ("fluent", "predicate"):
            raise self.error(f"{name!r} is a formula (fluent/predicate), not a term", start)
        raise self.error(f"Unknown function symbol {name!r}", start)

    def build_atomic_term(self, name: str) -> Term:
        if name == "S0":
            return S0()
        if name in self.env:
            return self.env[name]
        if name in self.sig.constants:
            return self.sig.constants[name]
        if self.sig.is_situation_var(name):
            return SituationVar(name)
        raise self.error(f"Unknown symbol {name!r} (not a bound variable, constant, or situation)",
                         self.pos - 1)

    def parse_arg_list(self) -> Tuple[Term, ...]:
        self.eat("(")
        args: list[Term] = []
        if self.peek() != ")":
            args.append(self.parse_term())
            while self.match(","):
                args.append(self.parse_term())
        self.eat(")")
        return tuple(args)

    def parse_action_term(self) -> ActionTerm:
        name = self.eat_name()
        if self.peek() == "(":
            return ActionConst(name, self.parse_arg_list())
        if name in self.env and isinstance(self.env[name], ActionTerm):
            return self.env[name]
        return ActionVar(name)

    def parse_situation_term(self) -> SituationTerm:
        tok = self.peek()
        if tok == "do":
            self.eat("do")
            self.eat("(")
            action = self.parse_action_term()
            self.eat(",")
            situation = self.parse_situation_term()
            self.eat(")")
            return DoTerm(action, situation)
        name = self.eat_name()
        if name == "S0":
            return S0()
        if name in self.env and isinstance(self.env[name], SituationTerm):
            return self.env[name]
        return SituationVar(name)


def parse_formula(text: str, signature: Signature, var_env: Dict[str, Term] | None = None) -> Formula:
    parser = _Parser.of(text, signature, var_env)
    result = parser.parse_formula()
    if parser.peek() is not None:
        raise parser.error(f"Unexpected trailing token: {parser.peek()!r}")
    return result


def parse_term(text: str, signature: Signature, var_env: Dict[str, Term] | None = None) -> Term:
    parser = _Parser.of(text, signature, var_env)
    result = parser.parse_term()
    if parser.peek() is not None:
        raise parser.error(f"Unexpected trailing token: {parser.peek()!r}")
    return result


def parse_head(text: str, signature: Signature) -> Tuple[str, Tuple[Var, ...]]:
    """Parse a symbol head ``Name`` or ``Name(p1[:Sort], ..., pn[:Sort])``.

    Returns the name and the parameters, with their sorts resolved as for
    quantifier binders. Used for the heads of mapping entries."""
    parser = _Parser.of(text, signature)
    name = parser.eat_name()
    params: Tuple[Var, ...] = ()
    if parser.match("("):
        if parser.peek() != ")":
            params = tuple(parser.parse_binder_list())
        parser.eat(")")
    if parser.peek() is not None:
        raise parser.error(f"Unexpected trailing token in head {text!r}: {parser.peek()!r}")
    return name, params
