"""Verification primitives over the encoded fragment.

A :class:`Verifier` bundles a theory (and optionally a refinement mapping) with
a shared :class:`Z3Encoder`, and answers questions *under the background
theory*:

  * ``Phi_sc`` -- the theory's state constraints, situation-suppressed;
  * ``Phi_m``  -- the mapping axioms ``{F(x) == m(F(x))}`` (see :func:`mapping_axioms`).

Every query also asserts the unique-name constraints of the encoder: object
constants pairwise distinct (the unique-name part of ``D_coa``; domain closure is
not asserted) and actions distinct by construction (``D_una``). A condition
stated modulo ``Phi_m & Phi_sc & D_coa`` is therefore checked under premises
that are, if anything, weaker than the full ``D_coa``.

It exposes ``is_valid`` / ``is_sat`` / ``entails`` / ``equivalent``, an
``evaluate_initial`` that regresses a goal to ``S0`` and checks it against the
initial axioms, and ``*_countermodel`` variants that return a Z3 model as a
diagnostic when a check fails.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

import z3

from sitkit.sitcalc.terms import NUMBER
from sitkit.sitcalc.formulas import (
    Formula, Top, Bottom, Not, And, Or, Implies, Iff, Forall, Exists,
    SuppressedPredicateFluent,
)
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.sitcalc.simplification import simplify as _ast_simplify
from sitkit.sitcalc.regression import regress_to_S0
from sitkit.abstraction.mapping import RefinementMapping

from .encoder import Z3Encoder

__all__ = ["mapping_axioms", "Verifier"]


def _has_numeric_quantifier(phi: Formula) -> bool:
    """Is any *numeric* variable bound in ``phi``? Only those are worth a ``qe``
    pre-pass -- object existentials (e.g. in a Reiter SSA) are legitimate and
    cannot be eliminated, so running ``qe`` on them is wasted work."""
    from sitkit.sitcalc.traversal import immediate_subformulas
    if isinstance(phi, (Forall, Exists)) and any(v.sort == NUMBER for v in phi.vars):
        return True
    return any(_has_numeric_quantifier(s) for s in immediate_subformulas(phi))


def mapping_axioms(mapping: RefinementMapping) -> List[Formula]:
    """The ``Phi_m`` generator: ``forall x. F(x) == m(F(x))`` per mapped fluent.

    Each axiom equates the (situation-suppressed) HL fluent atom with its LL
    definition under the mapping: the bridge axioms that let a condition over
    the HL fluents be checked or simplified against their LL definitions.
    """
    axioms: List[Formula] = []
    for name, entry in mapping.fluents.items():
        atom = SuppressedPredicateFluent(name, entry.params)
        body = Iff(atom, entry.formula)
        axioms.append(Forall(entry.params, body) if entry.params else body)
    return axioms


class Verifier:
    def __init__(self, theory: BasicActionTheory, mapping: Optional[RefinementMapping] = None):
        self.theory = theory
        self.mapping = mapping
        self.encoder = Z3Encoder(theory)
        self.background: List[Formula] = self._build_background()

    def _build_background(self) -> List[Formula]:
        bg: List[Formula] = [suppress_situation(sc) for sc in self.theory.state_constraints]
        if self.mapping is not None:
            bg.extend(mapping_axioms(self.mapping))
        return bg

    def _solver(self, assertions: Iterable[Formula]) -> z3.Solver:
        encoded = [self.encoder.encode(f) for f in assertions]
        solver = z3.Solver()
        for c in self.encoder.una_constraints():
            solver.add(c)
        for e in encoded:
            solver.add(e)
        return solver

    def _unsat(self, assertions: Iterable[Formula]) -> bool:
        return self._solver(assertions).check() == z3.unsat

    def _model_if_sat(self, assertions: Iterable[Formula]) -> Optional[z3.ModelRef]:
        solver = self._solver(assertions)
        return solver.model() if solver.check() == z3.sat else None

    def is_valid(self, phi: Formula) -> bool:
        """Background |= phi."""
        return self._unsat([*self.background, Not(phi)])

    def is_sat(self, phi: Formula) -> bool:
        """Background & phi is satisfiable."""
        return self._model_if_sat([*self.background, phi]) is not None

    def entails(self, premises: Iterable[Formula], phi: Formula) -> bool:
        """Background & premises |= phi."""
        return self._unsat([*self.background, *premises, Not(phi)])

    def equivalent(self, phi: Formula, psi: Formula) -> bool:
        """Background |= phi == psi."""
        return self._unsat([*self.background, Not(Iff(phi, psi))])

    def entailment_countermodel(
        self, premises: Iterable[Formula], phi: Formula
    ) -> Optional[z3.ModelRef]:
        return self._model_if_sat([*self.background, *premises, Not(phi)])

    def equivalence_countermodel(self, phi: Formula, psi: Formula) -> Optional[z3.ModelRef]:
        return self._model_if_sat([*self.background, Not(Iff(phi, psi))])

    def simplify_modulo(self, phi: Formula) -> Formula:
        """Return a formula equivalent to ``phi`` under ``Phi_sc & Phi_m`` but,
        where possible, simpler -- for instance, collapsing the verbose but correct
        conditions produced by regression and quantifier elimination.

        Two stages: (1) if ``phi`` still carries quantifiers (the integer
        existentials a functional regression / forgetting leaves behind), eliminate
        them with Z3's ``qe`` -- *purifying* first by abstracting each predicate atom
        to a fresh Boolean so the quantified integer variables are over pure linear
        arithmetic, which ``qe`` discharges; (2) a theory-aware contextual
        simplifier replaces a subformula by ``True`` / ``False`` when the background
        plus its context (sibling conjuncts, or the negated sibling disjuncts)
        entail / refute it.

        The result is checked for equivalence to the input under the background; if
        (for any reason) it is not equivalent, the original is returned unchanged --
        so the pass is always sound. Formulas outside the encodable fragment (e.g.
        containing ``Poss`` or an explicit situation) are returned only Boolean-simplified.
        """
        from .encoder import EncodingError
        try:
            reduced = self._qe_purified(phi) if _has_numeric_quantifier(phi) else phi
            out = _ast_simplify(self._simp_ctx(reduced, []))
            return out if self.equivalent(phi, out) else phi
        except EncodingError:
            return _ast_simplify(phi)

    def _qe_purified(self, phi: Formula) -> Formula:
        """Eliminate quantifiers from ``phi`` via ``qe``, abstracting predicate atoms
        to fresh Booleans first so the quantified (integer) variables range over pure
        arithmetic. Falls back to ``phi`` if the result is not decodable."""
        import z3
        from .decoder import Z3Decoder, DecodingError
        enc = self.encoder
        try:
            z = enc.encode(phi)
            atoms = {}
            self._collect_pred_atoms(z, atoms)
            subs, back = [], []
            for i, atom in enumerate(atoms.values()):
                fresh = z3.Const(f"$pure{i}", z3.BoolSort())
                subs.append((atom, fresh))
                back.append((fresh, atom))
            pure = z3.substitute(z, *subs) if subs else z
            eliminated = z3.Tactic("qe")(pure).as_expr()
            restored = z3.substitute(eliminated, *back) if back else eliminated
            return Z3Decoder(enc).decode(z3.simplify(restored))
        except (DecodingError, z3.Z3Exception):
            return phi

    @staticmethod
    def _collect_pred_atoms(e, atoms) -> None:
        """Collect distinct Boolean uninterpreted applications (predicate/fluent
        atoms) in a Z3 expression -- the atoms purification abstracts away."""
        import z3
        if z3.is_quantifier(e):
            Verifier._collect_pred_atoms(e.body(), atoms)
            return
        if z3.is_app(e):
            d = e.decl()
            if d.kind() == z3.Z3_OP_UNINTERPRETED and e.sort().kind() == z3.Z3_BOOL_SORT:
                atoms.setdefault(e.get_id(), e)
            for ch in e.children():
                Verifier._collect_pred_atoms(ch, atoms)

    def _entails_ctx(self, assumptions, conclusion: Formula) -> bool:
        return self._unsat([*self.background, *assumptions, Not(conclusion)])

    def _simp_ctx(self, phi: Formula, assumptions) -> Formula:
        # Whole-subformula collapse: True / False under background + context.
        if self._entails_ctx(assumptions, phi):
            return Top()
        if self._unsat([*self.background, *assumptions, phi]):
            return Bottom()

        if isinstance(phi, And):
            result = []
            parts = list(phi.parts)
            for i, p in enumerate(parts):
                ctx = [*assumptions, *result, *parts[i + 1:]]
                sp = self._simp_ctx(p, ctx)
                if isinstance(sp, Bottom):
                    return Bottom()
                if isinstance(sp, Top):
                    continue
                result.append(sp)
            if not result:
                return Top()
            return result[0] if len(result) == 1 else And(tuple(result))

        if isinstance(phi, Or):
            result = []
            parts = list(phi.parts)
            for i, p in enumerate(parts):
                # In a disjunction, a disjunct only matters when the others are
                # false, so we may simplify it assuming their negations.
                ctx = [*assumptions, *(Not(q) for q in result), *(Not(q) for q in parts[i + 1:])]
                sp = self._simp_ctx(p, ctx)
                if isinstance(sp, Top):
                    return Top()
                if isinstance(sp, Bottom):
                    continue
                result.append(sp)
            if not result:
                return Bottom()
            return result[0] if len(result) == 1 else Or(tuple(result))

        if isinstance(phi, Not):
            return Not(self._simp_ctx(phi.body, assumptions))
        if isinstance(phi, Implies):
            return self._simp_ctx(Or((Not(phi.left), phi.right)), assumptions)
        if isinstance(phi, Iff):
            return Iff(self._simp_ctx(phi.left, assumptions),
                       self._simp_ctx(phi.right, assumptions))
        if isinstance(phi, (Forall, Exists)):
            # Drop the (object-level) assumptions under a binder to avoid capturing
            # the quantified variables; the background is quantifier-safe.
            return type(phi)(phi.vars, self._simp_ctx(phi.body, []))
        return phi

    def evaluate_initial(self, phi: Formula) -> bool:
        """Does the initial database (plus background) entail ``phi``?

        Regresses ``phi`` to ``S0`` (Reiter), suppresses the situation, and
        checks entailment from the situation-suppressed initial axioms. Because
        the initial database may be incomplete, a ``False`` result means *not
        provably true*, not *provably false*.
        """
        reduced = suppress_situation(regress_to_S0(phi, self.theory))
        premises = [suppress_situation(ax) for ax in self.theory.initial_axioms]
        return self.entails(premises, reduced)
