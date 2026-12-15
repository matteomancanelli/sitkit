"""Translate the situation-suppressed FO fragment of the AST into Z3.

The formula AST quantifies over object variables only, so a situation-suppressed
(or already regressed-to-``S0`` and suppressed) formula is plain many-sorted
first-order logic over uninterpreted object sorts -- a direct fit for Z3:

  * each :class:`Sort` becomes an uninterpreted Z3 sort;
  * object constants become Z3 constants and are asserted pairwise ``Distinct``
    per sort (the unique-name assumption on objects, ``D_coa``);
  * object functions become uninterpreted Z3 functions;
  * fluents (``SuppressedPredicateFluent``) and rigid predicates (``Predicate``)
    become uninterpreted Boolean Z3 functions, keyed by name;
  * actions become a single Z3 **datatype** with one constructor per action
    symbol -- constructor injectivity + cross-constructor distinctness give the
    unique-name assumption on actions (``D_una``) for free, so an equation like
    ``a = unlock(x)`` is encoded faithfully;
  * free object variables are encoded as fresh per-variable constants (sound and
    complete for validity / equivalence checks: a formula with free variables is
    valid iff it is valid with those variables treated as fresh constants);
  * ``Forall`` / ``Exists`` become Z3 quantifiers over fresh bound constants.

Anything carrying a situation -- ``PredicateFluent`` (explicit situation),
``Poss``, or a ``DoTerm`` -- is rejected: regress it away first.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import z3

from sitkit.sitcalc.terms import (
    Sort, Term, Var, Const, Func, NUMBER, IntLiteral, Plus, Minus,
    FunctionalFluentTerm, SuppressedFunctionalFluent,
    ActionTerm, ActionVar, ActionConst, SituationTerm,
)
from sitkit.sitcalc.formulas import (
    Formula, Top, Bottom, Predicate, SuppressedPredicateFluent, PredicateFluent,
    Poss, Eq, Comparison, Not, And, Or, Implies, Iff, Forall, Exists,
)
from sitkit.sitcalc.theory import BasicActionTheory

__all__ = ["EncodingError", "Z3Encoder"]


class EncodingError(Exception):
    """Raised when a formula/term falls outside the encodable fragment."""


# A reserved sort name for the Z3 action datatype.
_ACTION_SORT = "$Action"


class Z3Encoder:
    """Stateful AST -> Z3 encoder for one :class:`BasicActionTheory`.

    The encoder caches sort/constant/function/predicate declarations so that the
    same symbol always maps to the same Z3 object across calls -- this is what
    makes premises and conclusions of an entailment talk about the same things.
    A single encoder should back all checks within one :class:`Verifier`.
    """

    def __init__(self, theory: BasicActionTheory):
        self.theory = theory
        self._sorts: Dict[str, z3.SortRef] = {}
        self._consts: Dict[Tuple[str, str], z3.ExprRef] = {}      # (name, sort) -> const
        self._free_vars: Dict[Var, z3.ExprRef] = {}               # free object var -> const
        self._funcs: Dict[str, z3.FuncDeclRef] = {}               # object function decls
        self._func_fluents: Dict[str, z3.FuncDeclRef] = {}        # functional-fluent decls
        self._preds: Dict[str, z3.FuncDeclRef] = {}               # predicate/fluent decls
        self._action_ctors: Dict[str, z3.FuncDeclRef] = {}        # action name -> constructor
        self._fresh = 0

        self._build_action_datatype()

    def sort(self, sort: Sort) -> z3.SortRef:
        return self._z3_sort(sort.name)

    def _z3_sort(self, name: str) -> z3.SortRef:
        s = self._sorts.get(name)
        if s is None:
            # The distinguished numeric sort maps to Z3's interpreted integers
            # (giving us arithmetic and order for free); all others are
            # uninterpreted.
            s = z3.IntSort() if name == NUMBER.name else z3.DeclareSort(name)
            self._sorts[name] = s
        return s

    @property
    def action_sort(self) -> z3.SortRef:
        return self._sorts[_ACTION_SORT]

    def _build_action_datatype(self) -> None:
        """Build the action datatype from the theory's action signature."""
        dt = z3.Datatype(_ACTION_SORT)
        symbols = sorted(self.theory.actions.values(), key=lambda a: a.name)
        for sym in symbols:
            fields = [
                (f"{sym.name}_arg{i}", self._z3_sort(arg.name))
                for i, arg in enumerate(sym.arg_sorts)
            ]
            dt.declare(sym.name, *fields)
        if not symbols:
            # A datatype needs at least one constructor; add an unused placeholder.
            dt.declare("$noaction")
        action_sort = dt.create()
        self._sorts[_ACTION_SORT] = action_sort
        for i in range(action_sort.num_constructors()):
            ctor = action_sort.constructor(i)
            self._action_ctors[ctor.name()] = ctor

    def _term_sort(self, term: Term) -> z3.SortRef:
        if isinstance(term, Var):
            return self.sort(term.sort)
        if isinstance(term, Const):
            return self.sort(term.sort)
        if isinstance(term, Func):
            return self.sort(term.result_sort)
        if isinstance(term, (IntLiteral, Plus, Minus)):
            return self.sort(NUMBER)
        if isinstance(term, (FunctionalFluentTerm, SuppressedFunctionalFluent)):
            return self.sort(term.result_sort)
        if isinstance(term, (ActionTerm,)):
            return self.action_sort
        raise EncodingError(f"Cannot infer sort of term: {term!r}")

    def encode_term(self, term: Term, env: Dict[Var, z3.ExprRef]) -> z3.ExprRef:
        if isinstance(term, Var):
            if term in env:
                return env[term]
            return self._free_var(term)

        if isinstance(term, Const):
            return self._const(term)

        if isinstance(term, Func):
            decl = self._func_decl(term)
            return decl(*(self.encode_term(a, env) for a in term.args))

        if isinstance(term, IntLiteral):
            return z3.IntVal(term.value)

        if isinstance(term, Plus):
            return self.encode_term(term.left, env) + self.encode_term(term.right, env)

        if isinstance(term, Minus):
            return self.encode_term(term.left, env) - self.encode_term(term.right, env)

        if isinstance(term, SuppressedFunctionalFluent):
            decl = self._func_fluent_decl(term)
            return decl(*(self.encode_term(a, env) for a in term.args))

        if isinstance(term, FunctionalFluentTerm):
            raise EncodingError(
                f"Explicit-situation functional fluent {term.name!r} is not encodable; "
                "suppress the situation (or regress to S0) first."
            )

        if isinstance(term, ActionVar):
            if term in env:
                return env[term]
            return self._free_action_var(term)

        if isinstance(term, ActionConst):
            ctor = self._action_ctors.get(term.name)
            if ctor is None:
                raise EncodingError(f"Unknown action symbol in term: {term.name!r}")
            return ctor(*(self.encode_term(a, env) for a in term.args))

        if isinstance(term, SituationTerm):
            raise EncodingError(
                "Situation terms are not encodable; regress to S0 and suppress first."
            )
        raise EncodingError(f"Unsupported term: {term!r}")

    def _const(self, term: Const) -> z3.ExprRef:
        key = (term.name, term.sort.name)
        c = self._consts.get(key)
        if c is None:
            c = z3.Const(term.name, self.sort(term.sort))
            self._consts[key] = c
        return c

    def _free_var(self, term: Var) -> z3.ExprRef:
        c = self._free_vars.get(term)
        if c is None:
            c = z3.Const(f"{term.name}!free", self.sort(term.sort))
            self._free_vars[term] = c
        return c

    def _free_action_var(self, term: ActionVar) -> z3.ExprRef:
        key = term
        c = self._free_vars.get(key)
        if c is None:
            c = z3.Const(f"{term.name}!free", self.action_sort)
            self._free_vars[key] = c
        return c

    def _func_decl(self, term: Func) -> z3.FuncDeclRef:
        decl = self._funcs.get(term.name)
        arg_sorts = [self._term_sort(a) for a in term.args]
        if decl is None:
            decl = z3.Function(term.name, *arg_sorts, self.sort(term.result_sort))
            self._funcs[term.name] = decl
        return decl

    def _func_fluent_decl(self, term: SuppressedFunctionalFluent) -> z3.FuncDeclRef:
        decl = self._func_fluents.get(term.name)
        if decl is None:
            arg_sorts = [self._term_sort(a) for a in term.args]
            decl = z3.Function(term.name, *arg_sorts, self.sort(term.result_sort))
            self._func_fluents[term.name] = decl
        elif decl.arity() != len(term.args):
            raise EncodingError(
                f"Functional fluent {term.name!r} used with inconsistent arity."
            )
        return decl

    def _pred_decl(self, name: str, args: Tuple[Term, ...]) -> z3.FuncDeclRef:
        decl = self._preds.get(name)
        if decl is None:
            arg_sorts = [self._term_sort(a) for a in args]
            decl = z3.Function(name, *arg_sorts, z3.BoolSort())
            self._preds[name] = decl
        elif decl.arity() != len(args):
            raise EncodingError(
                f"Predicate/fluent {name!r} used with inconsistent arity."
            )
        return decl

    def encode(self, formula: Formula) -> z3.BoolRef:
        """Encode a closed-or-open situation-suppressed formula to a Z3 Bool."""
        return self._encode(formula, {})

    def _encode(self, formula: Formula, env: Dict[Var, z3.ExprRef]) -> z3.BoolRef:
        if isinstance(formula, Top):
            return z3.BoolVal(True)
        if isinstance(formula, Bottom):
            return z3.BoolVal(False)

        if isinstance(formula, (Predicate, SuppressedPredicateFluent)):
            decl = self._pred_decl(formula.name, formula.args)
            return decl(*(self.encode_term(a, env) for a in formula.args))

        if isinstance(formula, PredicateFluent):
            raise EncodingError(
                f"Explicit-situation fluent {formula.name!r} is not encodable; "
                "suppress the situation (or regress to S0) first."
            )
        if isinstance(formula, Poss):
            raise EncodingError("Poss is not encodable; regress it away first.")

        if isinstance(formula, Eq):
            return self.encode_term(formula.left, env) == self.encode_term(formula.right, env)

        if isinstance(formula, Comparison):
            left = self.encode_term(formula.left, env)
            right = self.encode_term(formula.right, env)
            if formula.op == "<":
                return left < right
            if formula.op == "<=":
                return left <= right
            if formula.op == ">":
                return left > right
            if formula.op == ">=":
                return left >= right
            raise EncodingError(f"Unknown comparison operator: {formula.op!r}")

        if isinstance(formula, Not):
            return z3.Not(self._encode(formula.body, env))
        if isinstance(formula, And):
            return z3.And(*(self._encode(p, env) for p in formula.parts)) \
                if formula.parts else z3.BoolVal(True)
        if isinstance(formula, Or):
            return z3.Or(*(self._encode(p, env) for p in formula.parts)) \
                if formula.parts else z3.BoolVal(False)
        if isinstance(formula, Implies):
            return z3.Implies(self._encode(formula.left, env), self._encode(formula.right, env))
        if isinstance(formula, Iff):
            return self._encode(formula.left, env) == self._encode(formula.right, env)

        if isinstance(formula, (Forall, Exists)):
            return self._encode_quantified(formula, env)

        raise EncodingError(f"Unsupported formula: {formula!r}")

    def _encode_quantified(self, formula, env: Dict[Var, z3.ExprRef]) -> z3.BoolRef:
        new_env = dict(env)
        bound: List[z3.ExprRef] = []
        for v in formula.vars:
            self._fresh += 1
            c = z3.Const(f"{v.name}!{self._fresh}", self.sort(v.sort))
            new_env[v] = c
            bound.append(c)
        body = self._encode(formula.body, new_env)
        if not bound:
            return body
        if isinstance(formula, Forall):
            return z3.ForAll(bound, body)
        return z3.Exists(bound, body)

    def una_constraints(self) -> List[z3.BoolRef]:
        """``Distinct`` over all object constants seen so far, grouped by sort.

        Action distinctness (``D_una``) is built into the datatype, so it needs
        no extra constraints here.
        """
        by_sort: Dict[str, List[z3.ExprRef]] = {}
        for (_, sort_name), c in self._consts.items():
            by_sort.setdefault(sort_name, []).append(c)
        return [z3.Distinct(*cs) for cs in by_sort.values() if len(cs) >= 2]
