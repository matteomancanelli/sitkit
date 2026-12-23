"""Translate Z3 expressions back into the situation-suppressed FO AST.

This is the inverse of :mod:`sitkit.smt.encoder`: it reads a Z3 expression --
typically the **output of a tactic** such as quantifier elimination -- and
reconstructs the corresponding :class:`~sitkit.sitcalc.formulas.Formula` /
:class:`~sitkit.sitcalc.terms.Term`.

A :class:`Z3Decoder` is always built *from* a live :class:`~sitkit.smt.encoder.Z3Encoder`
so that it can invert that encoder's symbol tables exactly -- the same Z3 function
declaration that encoded a fluent decodes back to that fluent, never a guess. The
distinction a decoder still has to make on its own:

  * an uninterpreted Boolean application is a **fluent** if its name is one of the
    theory's predicate fluents, otherwise a rigid :class:`Predicate`;
  * a nullary uninterpreted constant is a **free object variable** (its Z3 name ends
    in ``!free`` and it round-trips to the original :class:`Var`), a **free action
    variable** (same, over the action sort), or an **object constant**.

Only the fragment the encoder can produce is supported -- Booleans, (in)equalities
and order atoms, linear integer arithmetic, uninterpreted fluents/predicates/functions,
the action datatype, and quantifiers. Anything else (e.g. non-linear multiplication)
raises :class:`DecodingError`, so callers can degrade gracefully (keep the original,
report a residual).
"""

from __future__ import annotations

from typing import Dict, List

import z3

from sitkit.sitcalc.terms import (
    Sort, Term, Var, Const, Func, NUMBER, IntLiteral, Plus, Minus,
    SuppressedFunctionalFluent, ActionVar, ActionConst,
)
from sitkit.sitcalc.formulas import (
    Formula, Top, Bottom, Predicate, SuppressedPredicateFluent,
    Eq, Comparison, Not, And, Or, Implies, Iff, Forall, Exists,
)

from .encoder import Z3Encoder, _ACTION_SORT

__all__ = ["DecodingError", "Z3Decoder"]


class DecodingError(Exception):
    """Raised when a Z3 expression falls outside the decodable fragment."""


_FREE_SUFFIX = "!free"


class Z3Decoder:
    """Reconstruct AST formulas/terms from Z3 expressions, inverting an encoder."""

    def __init__(self, encoder: Z3Encoder):
        self.encoder = encoder
        self.theory = encoder.theory

    def _refresh(self) -> None:
        """Rebuild the reverse symbol tables from the encoder's caches.

        The encoder fills several of these caches *lazily* while encoding, so the
        reverse maps are rebuilt at the start of each public decode call rather
        than snapshotted at construction time.
        """
        enc = self.encoder
        # Free variables: Z3 decl name -> the original Var / ActionVar.
        self._free_obj: Dict[str, Var] = {}
        self._free_act: Dict[str, ActionVar] = {}
        for var, const in enc._free_vars.items():
            name = const.decl().name()
            if isinstance(var, ActionVar):
                self._free_act[name] = var
            else:
                self._free_obj[name] = var

        # Object constants: decl name -> Const (the Z3 name alone is enough, since
        # the sort comes from the expression being decoded).
        self._consts: Dict[str, Const] = {
            name: Const(name, Sort(sort_name))
            for (name, sort_name) in enc._consts
        }

        self._func_fluent_names = set(enc._func_fluents)
        self._func_names = set(enc._funcs)
        self._action_ctor_names = set(enc._action_ctors)
        # A predicate name is a fluent iff the theory declares it as one.
        self._pred_fluent_names = set(self.theory.fluents)

    def _decode_sort(self, zsort: z3.SortRef) -> Sort:
        if zsort.kind() == z3.Z3_INT_SORT:
            return NUMBER
        return Sort(zsort.name())

    def decode(self, expr: z3.BoolRef) -> Formula:
        self._refresh()
        return self._decode_formula(expr, [])

    def decode_term(self, expr: z3.ExprRef) -> Term:
        self._refresh()
        return self._decode_term(expr, [])

    def _decode_formula(self, e: z3.ExprRef, env: List[Var]) -> Formula:
        if z3.is_quantifier(e):
            return self._decode_quantifier(e, env)

        decl = e.decl()
        kind = decl.kind()

        if kind == z3.Z3_OP_TRUE:
            return Top()
        if kind == z3.Z3_OP_FALSE:
            return Bottom()
        if kind == z3.Z3_OP_AND:
            return And(tuple(self._decode_formula(c, env) for c in e.children()))
        if kind == z3.Z3_OP_OR:
            return Or(tuple(self._decode_formula(c, env) for c in e.children()))
        if kind == z3.Z3_OP_NOT:
            return Not(self._decode_formula(e.arg(0), env))
        if kind == z3.Z3_OP_IMPLIES:
            return Implies(self._decode_formula(e.arg(0), env),
                           self._decode_formula(e.arg(1), env))
        if kind == z3.Z3_OP_EQ:
            # Equality over Booleans is Iff; otherwise an object/number equality.
            if e.arg(0).sort().kind() == z3.Z3_BOOL_SORT:
                return Iff(self._decode_formula(e.arg(0), env),
                           self._decode_formula(e.arg(1), env))
            return Eq(self._decode_term(e.arg(0), env), self._decode_term(e.arg(1), env))
        if kind in _COMPARISONS:
            return Comparison(_COMPARISONS[kind],
                              self._decode_term(e.arg(0), env),
                              self._decode_term(e.arg(1), env))

        if kind == z3.Z3_OP_UNINTERPRETED:
            name = decl.name()
            if name in self._pred_fluent_names:
                return SuppressedPredicateFluent(
                    name, tuple(self._decode_term(a, env) for a in e.children()))
            return Predicate(name, tuple(self._decode_term(a, env) for a in e.children()))

        raise DecodingError(f"Cannot decode formula with decl {decl} (kind {kind}).")

    def _decode_quantifier(self, e, env: List[Var]) -> Formula:
        # Z3 binds variables by de Bruijn index; the *last* bound var has index 0.
        bound: List[Var] = []
        for i in range(e.num_vars()):
            bound.append(Var(e.var_name(i), self._decode_sort(e.var_sort(i))))
        # Extend the environment. _decode_term reads index i at env[-1 - i], so
        # the last binder (index 0) must come last.
        new_env = env + bound
        body = self._decode_formula(e.body(), new_env)
        node = Forall if e.is_forall() else Exists
        return node(tuple(bound), body)

    def _decode_term(self, e: z3.ExprRef, env: List[Var]) -> Term:
        if z3.is_var(e):  # de Bruijn bound variable
            idx = z3.get_var_index(e)
            return env[len(env) - 1 - idx]

        if z3.is_int_value(e):
            return IntLiteral(e.as_long())

        decl = e.decl()
        kind = decl.kind()

        if kind == z3.Z3_OP_ADD:
            return _fold(Plus, [self._decode_term(c, env) for c in e.children()])
        if kind == z3.Z3_OP_SUB:
            return _fold(Minus, [self._decode_term(c, env) for c in e.children()])
        if kind == z3.Z3_OP_UMINUS:
            return Minus(IntLiteral(0), self._decode_term(e.arg(0), env))
        if kind == z3.Z3_OP_MUL:
            return self._decode_mul(e, env)

        if kind == z3.Z3_OP_DT_CONSTRUCTOR:
            # An action-datatype constructor application -> ActionConst.
            return ActionConst(decl.name(),
                               tuple(self._decode_term(a, env) for a in e.children()))

        if kind == z3.Z3_OP_UNINTERPRETED:
            name = decl.name()
            args = tuple(self._decode_term(a, env) for a in e.children())
            if e.num_args() == 0:
                return self._decode_const(e, name)
            if name in self._action_ctor_names:
                return ActionConst(name, args)
            if name in self._func_fluent_names:
                return SuppressedFunctionalFluent(
                    name, args, self._decode_sort(e.sort()))
            if name in self._func_names:
                return Func(name, args, self._decode_sort(e.sort()))
            raise DecodingError(f"Unknown uninterpreted symbol in term: {name!r}.")

        raise DecodingError(f"Cannot decode term with decl {decl} (kind {kind}).")

    def _decode_mul(self, e, env: List[Var]) -> Term:
        """Linear multiplication only: ``k * t`` with ``k`` a numeral in {-1, +1}.

        (Z3 sometimes prints ``-t`` as ``-1 * t``.) Anything else is non-linear for
        our purposes and is rejected so the caller can keep the original axiom."""
        children = e.children()
        if len(children) == 2 and z3.is_int_value(children[0]):
            k = children[0].as_long()
            t = self._decode_term(children[1], env)
            if k == 1:
                return t
            if k == -1:
                return Minus(IntLiteral(0), t)
        raise DecodingError("Non-linear multiplication is outside the decodable fragment.")

    def _decode_const(self, e, name: str) -> Term:
        if e.sort().name() == _ACTION_SORT:
            if name in self._action_ctor_names:
                return ActionConst(name, ())
            av = self._free_act.get(name)
            if av is not None:
                return av
            raise DecodingError(f"Unknown action constant: {name!r}.")
        v = self._free_obj.get(name)
        if v is not None:
            return v
        c = self._consts.get(name)
        if c is not None:
            return c
        if name.endswith(_FREE_SUFFIX):
            # A free var the encoder hasn't seen as such; rebuild from the Z3 sort.
            return Var(name[: -len(_FREE_SUFFIX)], self._decode_sort(e.sort()))
        raise DecodingError(f"Unknown constant: {name!r}.")


_COMPARISONS = {
    z3.Z3_OP_LT: "<",
    z3.Z3_OP_LE: "<=",
    z3.Z3_OP_GT: ">",
    z3.Z3_OP_GE: ">=",
}


def _fold(op, terms: List[Term]) -> Term:
    """Left-fold a flat n-ary Z3 ``+``/``-`` into binary :class:`Plus`/:class:`Minus`."""
    if not terms:
        return IntLiteral(0)
    acc = terms[0]
    for t in terms[1:]:
        acc = op(acc, t)
    return acc
