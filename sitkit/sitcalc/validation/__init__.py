"""Validation of terms, formulas, axioms and basic action theories.

Each check returns a list of ``ValidationError``; an empty list means the input
is well formed. ``common`` holds the error type, the validation context and the
shared helpers; ``expressions`` checks terms and formulas, ``axioms`` patterns
and axioms, and ``bat`` a whole theory.
"""
