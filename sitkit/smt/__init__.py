"""SMT-based verification core.

Encodes the situation-suppressed / uniform first-order fragment of the AST into
Z3 and provides the verification primitives:

  * ``encoder.Z3Encoder`` -- AST -> Z3 translation for the predicate fragment
    (one uninterpreted sort per :class:`Sort`; fluents/predicates as uninterpreted
    Boolean functions; actions as a Z3 datatype giving UNA -- ``D_una`` -- for free;
    object constants asserted ``Distinct`` -- ``D_coa``).
  * ``decoder.Z3Decoder`` -- Z3 expressions -> AST, the inverse of the encoder.
  * ``verifier.Verifier`` -- ``entails`` / ``equivalent`` / ``is_valid`` / ``is_sat``
    under the background theory (state constraints ``Phi_sc`` + mapping axioms
    ``Phi_m``), initial-state evaluation, and countermodel diagnostics.
  * ``verifier.mapping_axioms`` -- the ``Phi_m`` generator ``{F(x) == m(F(x))}``.

Only the situation-suppressed fragment is accepted: callers must regress away
``Poss`` / ``do(...)`` first (e.g. with :func:`regress_to_S0`). Functional
fluents over the numeric sort are encoded with Z3's integer arithmetic.
"""
