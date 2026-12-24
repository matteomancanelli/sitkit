"""Patterns and restrictions of iteration-free programs, and agent programs.

* :func:`system_program` reads an agent program of an NDBAT as a system program:
  each call ``B(x)`` of an action with reactions, without its reaction, becomes
  ``pi e. B(x, e)``, the choice of its outcomes.
* The *patterns* of a program (:func:`patterns`) are the sequences of action
  names its executions can perform: an action gives its name, a test the empty
  pattern, a sequence concatenates, choice and pick take the union.
* For a pattern ``A1 ... An``, :func:`pattern_actions` gives the sequence of
  system actions ``A1(z1, e1) ... An(zn, en)`` with fresh variables, and
  :func:`restrict` the restriction ``delta|beta`` of a program to such a
  sequence: the executions of ``delta`` that perform exactly ``beta``. An
  action ``A(x, e)`` restricted to ``A(z, e')`` is ``(x = z & e = e')?; A(x, e)``,
  an agent call ``A(x)`` is ``(x = z)?; A(x, e')``; a test or ``nil`` keeps only
  the empty sequence; a sequence splits ``beta`` in every way that its parts
  can perform; choice and pick go inside. What cannot perform ``beta`` is
  ``false?``. Equalities between actions never appear: only equalities between
  their arguments.

No regression and no solver here.
"""
from __future__ import annotations

from itertools import count
from typing import Dict, FrozenSet, Iterable, List, Tuple

from sitkit.sitcalc.formulas import And, Bottom, Eq, Formula, Not, Top
from sitkit.sitcalc.substitution import fresh_var_like
from sitkit.sitcalc.terms import Sort, Var

from .programs import Choice, IfThenElse, Nil, Pick, PrimAction, Program, Seq, Star, TestFormula
from .substitution import free_object_vars_program, subst_program
from .traversal import map_immediate_subprograms

__all__ = ["system_program", "is_agent_call", "patterns", "pattern_actions", "restrict",
           "PatternError"]

_REACTION = Sort("Reaction")


class PatternError(ValueError):
    """A program with iteration, or with too many patterns."""


def _reactions(theory) -> dict:
    return getattr(theory, "reactions", {}) or {}


def is_agent_call(action: PrimAction, theory) -> bool:
    """Is ``action`` a call of an action with reactions, without its reaction?"""
    symbol = theory.actions.get(action.name)
    return (action.name in _reactions(theory) and symbol is not None
            and len(action.args) == len(symbol.arg_sorts) - 1)


def system_program(program: Program, theory) -> Program:
    """``program`` with each agent call ``B(x)`` read as ``pi e. B(x, e)``."""
    taken = set(free_object_vars_program(program))
    fresh = count()

    def walk(p: Program) -> Program:
        p = map_immediate_subprograms(p, walk)
        if isinstance(p, PrimAction) and is_agent_call(p, theory):
            while True:
                e = Var(f"e_outcome{next(fresh)}", _REACTION)
                if e not in taken:
                    break
            taken.add(e)
            return Pick((e,), PrimAction(p.name, p.args + (e,)))
        return p

    return walk(program)


def patterns(program: Program, *, limit: int = 10000) -> List[Tuple[str, ...]]:
    """The patterns of ``program``, sorted. Raises :class:`PatternError` on
    iteration or past ``limit`` patterns."""
    return sorted(_patterns(program, limit, {}))


def _patterns(program: Program, limit: int, memo: Dict) -> FrozenSet[Tuple[str, ...]]:
    found = memo.get(program)
    if found is not None:
        return found
    if isinstance(program, (Nil, TestFormula)):
        out = frozenset({()})
    elif isinstance(program, PrimAction):
        out = frozenset({(program.name,)})
    elif isinstance(program, Seq):
        out = frozenset(a + b for a in _patterns(program.first, limit, memo)
                        for b in _patterns(program.second, limit, memo))
    elif isinstance(program, Choice):
        out = _patterns(program.left, limit, memo) | _patterns(program.right, limit, memo)
    elif isinstance(program, IfThenElse):
        out = _patterns(program.then_branch, limit, memo) | _patterns(program.else_branch, limit, memo)
    elif isinstance(program, Pick):
        out = _patterns(program.body, limit, memo)
    elif isinstance(program, Star):
        raise PatternError("a program with iteration has no finite set of patterns")
    else:
        raise PatternError(f"unsupported program {type(program).__name__}")
    if len(out) > limit:
        raise PatternError(f"more than {limit} patterns")
    memo[program] = out
    return out


def pattern_actions(pattern: Iterable[str], theory, avoid: Iterable[Var] = ()) -> Tuple[PrimAction, ...]:
    """``A1(z1, e1) ... An(zn, en)``: system actions with fresh variables, one per
    name of ``pattern`` (with the reaction variable when the action has reactions)."""
    taken = set(avoid)
    out = []
    for i, name in enumerate(pattern, 1):
        symbol = theory.actions[name]
        args = []
        for j, sort in enumerate(symbol.arg_sorts, 1):
            base = Var(f"e{i}" if sort == _REACTION else f"z{i}_{j}", sort)
            v = fresh_var_like(base, taken) if base in taken else base
            taken.add(v)
            args.append(v)
        out.append(PrimAction(name, tuple(args)))
    return tuple(out)


_FALSE = TestFormula(Bottom())


def _is_false(p: Program) -> bool:
    return isinstance(p, TestFormula) and isinstance(p.condition, Bottom)


def _equal(left, right) -> Formula:
    parts = tuple(Eq(a, b) for a, b in zip(left, right) if a != b)
    if not parts:
        return Top()
    return parts[0] if len(parts) == 1 else And(parts)


def _choice(options: List[Program]) -> Program:
    options = [o for o in options if not _is_false(o)]
    if not options:
        return _FALSE
    out = options[-1]
    for o in reversed(options[:-1]):
        out = Choice(o, out)
    return out


def restrict(program: Program, beta: Tuple[PrimAction, ...], theory) -> Program:
    """The restriction ``program|beta`` (see the module). ``beta`` is a sequence of
    system actions whose arguments are variables, as :func:`pattern_actions` gives."""
    beta = tuple(beta)
    bound = {a for b in beta for a in b.args if isinstance(a, Var)}
    return _restrict(program, beta, theory, bound, {})


def _restrict(program, beta, theory, bound, memo) -> Program:
    names = tuple(b.name for b in beta)
    if isinstance(program, (Nil, TestFormula)):
        return program if not beta else _FALSE
    if isinstance(program, PrimAction):
        if len(beta) != 1 or beta[0].name != program.name:
            return _FALSE
        target = beta[0]
        if is_agent_call(program, theory):
            test = _equal(program.args, target.args[:-1])
            action = PrimAction(program.name, program.args + (target.args[-1],))
        else:
            test = _equal(program.args, target.args)
            action = program
        return action if isinstance(test, Top) else Seq(TestFormula(test), action)
    if isinstance(program, Seq):
        options = []
        first, second = _patterns(program.first, 10 ** 9, memo), _patterns(program.second, 10 ** 9, memo)
        for k in range(len(beta) + 1):
            if names[:k] in first and names[k:] in second:
                options.append(Seq(_restrict(program.first, beta[:k], theory, bound, memo),
                                   _restrict(program.second, beta[k:], theory, bound, memo)))
        return _choice(options)
    if isinstance(program, Choice):
        return _choice([_restrict(program.left, beta, theory, bound, memo),
                        _restrict(program.right, beta, theory, bound, memo)])
    if isinstance(program, IfThenElse):
        return _restrict(Choice(Seq(TestFormula(program.condition), program.then_branch),
                                Seq(TestFormula(Not(program.condition)), program.else_branch)),
                         beta, theory, bound, memo)
    if isinstance(program, Pick):
        variables, body = program.vars, program.body
        clash = set(variables) & bound
        if clash:
            avoid = set(bound) | free_object_vars_program(body) | set(variables)
            renaming = {}
            for v in clash:
                renaming[v] = fresh_var_like(v, avoid)
                avoid.add(renaming[v])
            variables = tuple(renaming.get(v, v) for v in variables)
            body = subst_program(body, renaming)
        inner = _restrict(body, beta, theory, bound, memo)
        return _FALSE if _is_false(inner) else Pick(variables, inner)
    if isinstance(program, Star):
        raise PatternError("a program with iteration cannot be restricted")
    raise PatternError(f"unsupported program {type(program).__name__}")
