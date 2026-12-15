# Changelog

All notable changes to SitKit are listed here. Versions follow
[semantic versioning](https://semver.org/).

## [0.1.0] - 2026-12-15

First release.

- Situation calculus: terms, formulas, axioms and basic action theories, with predicate and functional fluents and linear integer arithmetic; validation of a theory; successor state axioms from effect axioms (Reiter); classical regression and regression through iteration-free Golog programs.
- Golog: program syntax, substitution, and determinization of nondeterministic programs with resolution parameters.
- Refinement mappings between a high-level and a low-level theory, and their composition.
- SMT reasoning with Z3: validity, satisfiability, entailment and equivalence under the background theory (state constraints and mapping axioms), with countermodels, and simplification modulo the background.
- Surface syntax for formulas and programs; YAML loading and serialization of theories and mappings; pretty-printing.
- PDDL: typed STRIPS domains and problems, grounding into a propositional theory, and a set-based STRIPS interpreter.
- Size metrics: the number of syntax-tree nodes of terms, formulas, programs and theories.

[0.1.0]: https://github.com/matteomancanelli/sitkit/releases/tag/v0.1.0
