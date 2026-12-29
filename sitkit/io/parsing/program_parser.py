"""Signature-aware parser for the (iteration-free) Golog mapping language.

Concrete syntax, lowest precedence first:

    program  := choice
    choice   := seq ('|' seq)*                 -- nondeterministic branch
    seq      := primary (';' primary)*         -- sequence (right-nested Seq)
    primary  := 'nil'
              | 'pi' v[:Sort] (',' v[:Sort])* '.' program
              | 'if' formula 'then' program ['else' program] 'endif'
              | '(' program ')'
              | formula '?'                     -- test
              | name '(' args ')'               -- primitive action

``if/then/else/endif`` desugars through the existing
:func:`~sitkit.golog.programs.if_then` / ``if_then_else``. Iteration
(``while`` / ``*``) is rejected, because regression and the structural
traversals do not support it.
"""

from __future__ import annotations

from typing import Dict

from sitkit.sitcalc.terms import Term
from sitkit.golog.programs import (
    Program, Nil, PrimAction, TestFormula, Seq, Choice, Pick, if_then, if_then_else,
)
from .lexer import NumberError, ParseError, clearest, is_identifier
from .signature import Signature
from .formula_parser import _Parser

__all__ = ["parse_program"]


class _ProgramParser(_Parser):

    def parse_program(self) -> Program:
        return self.parse_choice()

    def parse_choice(self) -> Program:
        left = self.parse_seq()
        while self.match("|"):
            left = Choice(left, self.parse_seq())
        return left

    def parse_seq(self) -> Program:
        parts = [self.parse_primary_program()]
        while self.match(";"):
            parts.append(self.parse_primary_program())
        result = parts[-1]
        for part in reversed(parts[:-1]):
            result = Seq(part, result)
        return result

    def parse_primary_program(self) -> Program:
        tok = self.peek()
        if tok in ("while", "*"):
            raise self.error("iteration (while / *) is unsupported")
        if tok == "nil":
            self.eat()
            return Nil()
        if tok == "pi":
            return self.parse_pick()
        if tok == "if":
            return self.parse_if()
        if tok == "(":
            return self.parse_paren_program()

        # A primitive action vs a test: an action *head* is a primitive action,
        # anything else is a test formula ending in '?'.
        if tok is not None and is_identifier(tok) and self.sig.kind(tok) == "action":
            return self.parse_prim_action()
        return self.parse_test()

    def parse_pick(self) -> Program:
        self.eat("pi")
        binders = self.parse_binder_list()
        self.eat(".")
        saved = dict(self.env)
        try:
            for v in binders:
                self.env[v.name] = v
            body = self.parse_program()
            return Pick(tuple(binders), body)
        finally:
            self.env = saved

    def parse_if(self) -> Program:
        self.eat("if")
        condition = self.parse_formula()
        self.eat("then")
        then_branch = self.parse_program()
        if self.match("else"):
            else_branch = self.parse_program()
            self.eat("endif")
            return if_then_else(condition, then_branch, else_branch)
        self.eat("endif")
        return if_then(condition, then_branch)

    def parse_paren_program(self) -> Program:
        # "(" opens a parenthesized program, unless it is a parenthesized test
        # formula "(phi)?" -- decided by the trailing '?'.
        save = self.pos
        failed = None
        try:
            self.eat("(")
            prog = self.parse_program()
            self.eat(")")
            if self.peek() != "?":
                return prog
        except NumberError:
            raise
        except ParseError as exc:
            failed = exc
        self.pos = save
        try:
            return self.parse_test()
        except NumberError:
            raise
        except ParseError as exc:
            raise (clearest(failed, exc) if failed else exc) from None

    def parse_prim_action(self) -> Program:
        name = self.eat_name()
        args = self.parse_arg_list() if self.peek() == "(" else ()
        return PrimAction(name, args)

    def parse_test(self) -> Program:
        condition = self.parse_formula()
        self.eat("?")
        return TestFormula(condition)


def parse_program(text: str, signature: Signature, var_env: Dict[str, Term] | None = None) -> Program:
    parser = _ProgramParser.of(text, signature, var_env)
    result = parser.parse_program()
    if parser.peek() is not None:
        raise parser.error(f"Unexpected trailing token: {parser.peek()!r}")
    return result
