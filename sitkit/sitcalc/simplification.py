from __future__ import annotations

from typing import FrozenSet, Tuple

from .terms import *
from .formulas import *
from .traversal import map_immediate_subterms

__all__ = ["simplify"]


# Atoms that can be treated as propositional literals for the cheap, sound
# rules below (complementary-literal detection and unit propagation). Top/Bottom
# are excluded -- they are folded away directly.
_LITERAL_ATOMS = (Predicate, PredicateFluent, SuppressedPredicateFluent, Poss, Eq, Comparison)


def _eval_cmp(op: str, left: int, right: int) -> bool:
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    raise ValueError(f"Unknown comparison operator: {op!r}")


def _simplify_term(term: Term) -> Term:
    """Constant-fold arithmetic over integer literals (recursively)."""
    term = map_immediate_subterms(term, _simplify_term)
    if isinstance(term, Plus) and isinstance(term.left, IntLiteral) and isinstance(term.right, IntLiteral):
        return IntLiteral(term.left.value + term.right.value)
    if isinstance(term, Minus) and isinstance(term.left, IntLiteral) and isinstance(term.right, IntLiteral):
        return IntLiteral(term.left.value - term.right.value)
    return term


def _is_literal_atom(formula: Formula) -> bool:
    return isinstance(formula, _LITERAL_ATOMS)


def _dedup(parts: Tuple[Formula, ...]) -> Tuple[Formula, ...]:
    """Drop duplicate conjuncts/disjuncts, preserving first-occurrence order."""
    out: list[Formula] = []
    for p in parts:
        if p not in out:
            out.append(p)
    return tuple(out)


def _condition_on(
    formula: Formula,
    true_atoms: FrozenSet[Formula],
    false_atoms: FrozenSet[Formula],
) -> Formula:
    """Replace atoms known true/false (by structural equality) with Top/Bottom.

    Sound *unit propagation*: under the assumption that every atom in
    ``true_atoms`` holds and every atom in ``false_atoms`` fails, an occurrence
    of such an atom can be replaced by its truth value. Propagation stops at
    quantifier binders (a bound variable could shadow a name, so the closed
    literal may not refer to the same thing inside) -- those are left untouched.
    """
    if formula in true_atoms:
        return Top()
    if formula in false_atoms:
        return Bottom()

    if isinstance(formula, Not):
        body = formula.body
        if body in true_atoms:
            return Bottom()
        if body in false_atoms:
            return Top()
        return Not(_condition_on(body, true_atoms, false_atoms))

    if isinstance(formula, And):
        return And(tuple(_condition_on(p, true_atoms, false_atoms) for p in formula.parts))
    if isinstance(formula, Or):
        return Or(tuple(_condition_on(p, true_atoms, false_atoms) for p in formula.parts))
    if isinstance(formula, Implies):
        return Implies(
            _condition_on(formula.left, true_atoms, false_atoms),
            _condition_on(formula.right, true_atoms, false_atoms),
        )
    if isinstance(formula, Iff):
        return Iff(
            _condition_on(formula.left, true_atoms, false_atoms),
            _condition_on(formula.right, true_atoms, false_atoms),
        )

    # Atoms (other than the matched ones) and binders are left as-is.
    return formula


def simplify(formula: Formula) -> Formula:
    if isinstance(formula, Eq):
        left, right = _simplify_term(formula.left), _simplify_term(formula.right)

        if left == right:
            return Top()

        # Distinct integer literals are never equal (and equal ones are caught
        # by the left == right test above).
        if isinstance(left, IntLiteral) and isinstance(right, IntLiteral):
            return Bottom()

        # Unique-name axioms for actions: act(u) = act(v) iff u = v, and
        # distinct action functors are never equal.
        if isinstance(left, ActionConst) and isinstance(right, ActionConst):
            if left.name != right.name or len(left.args) != len(right.args):
                return Bottom()
            return simplify(And(tuple(Eq(a, b) for a, b in zip(left.args, right.args))))

        # Unique names for object constants (D_coa).
        if isinstance(left, Const) and isinstance(right, Const):
            return Bottom() if left.name != right.name else Top()

        return Eq(left, right)

    if isinstance(formula, Comparison):
        left, right = _simplify_term(formula.left), _simplify_term(formula.right)
        if isinstance(left, IntLiteral) and isinstance(right, IntLiteral):
            return Top() if _eval_cmp(formula.op, left.value, right.value) else Bottom()
        return Comparison(formula.op, left, right)

    if isinstance(formula, Not):
        body = simplify(formula.body)
        if isinstance(body, Top):
            return Bottom()
        if isinstance(body, Bottom):
            return Top()
        if isinstance(body, Not):
            return body.body
        return Not(body)

    if isinstance(formula, And):
        parts = tuple(simplify(part) for part in formula.parts)

        # Flatten nested conjunctions.
        flat: list[Formula] = []
        for part in parts:
            if isinstance(part, And):
                flat.extend(part.parts)
            else:
                flat.append(part)
        parts = tuple(flat)

        if any(isinstance(part, Bottom) for part in parts):
            return Bottom()
        parts = tuple(part for part in parts if not isinstance(part, Top))
        parts = _dedup(parts)

        # Complementary literals at this level: p & ~p is unsatisfiable.
        pos = frozenset(p for p in parts if _is_literal_atom(p))
        neg = frozenset(p.body for p in parts if isinstance(p, Not) and _is_literal_atom(p.body))
        if pos & neg:
            return Bottom()

        # Unit propagation: feed this level's literals into the non-literal
        # conjuncts (e.g. ~F & (... | (F & ...)) collapses the F disjuncts).
        if pos or neg:
            new_parts = []
            changed = False
            for part in parts:
                is_lit = _is_literal_atom(part) or (
                    isinstance(part, Not) and _is_literal_atom(part.body)
                )
                if is_lit:
                    new_parts.append(part)
                    continue
                propagated = _condition_on(part, pos, neg)
                if propagated != part:
                    changed = True
                new_parts.append(propagated)
            if changed:
                return simplify(And(tuple(new_parts)))

        if not parts:
            return Top()
        if len(parts) == 1:
            return parts[0]
        return And(parts)

    if isinstance(formula, Or):
        parts = tuple(simplify(part) for part in formula.parts)

        # Flatten nested disjunctions.
        flat = []
        for part in parts:
            if isinstance(part, Or):
                flat.extend(part.parts)
            else:
                flat.append(part)
        parts = tuple(flat)

        if any(isinstance(part, Top) for part in parts):
            return Top()
        parts = tuple(part for part in parts if not isinstance(part, Bottom))
        parts = _dedup(parts)

        # Complementary literals at this level: p | ~p is valid.
        pos = frozenset(p for p in parts if _is_literal_atom(p))
        neg = frozenset(p.body for p in parts if isinstance(p, Not) and _is_literal_atom(p.body))
        if pos & neg:
            return Top()

        if not parts:
            return Bottom()
        if len(parts) == 1:
            return parts[0]
        return Or(parts)

    if isinstance(formula, Implies):
        left = simplify(formula.left)
        right = simplify(formula.right)
        if isinstance(left, Bottom) or isinstance(right, Top):
            return Top()
        if isinstance(left, Top) and isinstance(right, Bottom):
            return Bottom()
        if isinstance(left, Top):
            return right
        if isinstance(right, Bottom):
            return Not(left)
        return Implies(left, right)

    if isinstance(formula, Iff):
        left = simplify(formula.left)
        right = simplify(formula.right)
        if (isinstance(left, Top) and isinstance(right, Bottom)) or (isinstance(left, Bottom) and isinstance(right, Top)):
            return Bottom()
        if (isinstance(left, Top) and isinstance(right, Top)) or (isinstance(left, Bottom) and isinstance(right, Bottom)):
            return Top()
        if isinstance(left, Top):
            return right
        if isinstance(left, Bottom):
            return Not(right)
        if isinstance(right, Top):
            return left
        if isinstance(right, Bottom):
            return Not(left)
        return Iff(left, right)

    if isinstance(formula, Forall):
        body = simplify(formula.body)
        if isinstance(body, Top):
            return Top()
        if isinstance(body, Bottom):
            return Bottom()
        return Forall(vars=formula.vars, body=body)

    if isinstance(formula, Exists):
        body = simplify(formula.body)
        if isinstance(body, Top):
            return Top()
        if isinstance(body, Bottom):
            return Bottom()
        return Exists(vars=formula.vars, body=body)

    return formula
