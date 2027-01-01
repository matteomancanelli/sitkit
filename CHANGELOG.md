# Changelog

All notable changes to SitKit are listed here. Versions follow
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- `sitkit.sitcalc.clauses.minimal` with `deadline`: it raises `DeadlineReached` when the time ends first.
- `sitkit.sitcalc.regression.regress_for_every_reaction`: the states where the agent can execute an iteration-free agent
  program to its end and reach a goal, whatever the reactions of the environment are.

## [0.2.0] - 2026-12-31

### Added

- Nondeterministic theories (`sitkit.sitcalc.ndbat`): actions with reactions, agent preconditions (`AgentPreconditionAxiom`), loaded from YAML (`reactions`, `agent_preconditions`) with the guard on the reactions added to the precondition; printing and serialization.
- Refinement mappings with agent and system images (`agent_actions`, `system_actions`, `map_agent_action`, `map_system_action`); `load_mapping(high=..., strict=...)` takes head sorts from the high-level theory and checks arities, sorts and coverage; `pp_mapping`, `mapping_to_dict`, `dump_mapping`.
- `load_theory(numbers=False)`: a theory without the sort `Number`; every use of it, of an integer, of the order or of arithmetic is an error with its position, in the theory and in what is read over it (mappings, instances, formulas). `Signature.numbers`.
- Error positions: `LoadError` has `file`, `line`, `column` and `field`, `ParseError` has `offset`; `sitkit.io.located` reads YAML with positions. `load_theory(strict=True)` rejects unknown keys.
- `BasicActionTheory` records the declared `sorts`, `default_sort`, rigid `predicates` and `constants` (optional fields); `Signature.from_theory` uses them, and `agent=True` gives the agent arity of actions with reactions.
- `pp_program(program, default_sort)` annotates the sorts of picked variables.
- Lifted PDDL (`sitkit.pddl.lifted`, `sitkit.pddl.types`, `sitkit.pddl.theory`): domains and problems read with positions and case-preserving names, conditional effects (`forall`, `when`) and `oneof`; types to sorts by connected components, with type predicates and guards, also across two levels (`partners`, `universe`); translation into a BAT or an NDBAT; `initial_state` of a problem.
- Typing axioms: `BasicActionTheory.typing_axioms`, YAML key `typing`, kept apart from the initial axioms; printed and serialized.
- Text mappings (`sitkit.io.text_mapping`): the notation `m(A(x)) = ...`, with `ma`/`ms`, read into mapping data with positions; `Located` can carry positions for non-YAML sources.
- `load_mapping(whole_sorts=...)`, `Signature.whole_sorts` and `TypeInfo.whole`: a type that is a whole sort can be used as a unary predicate in the bodies of a mapping, true on its sort; on a term of another sort it is an error with its position.
- Parse errors inside parentheses: when a text can be read in two ways and neither works, the error is that of the reading that gets further. What is accepted does not change.
- `sitkit.compare`: compare two theories (signature, equivalent axioms) and two mappings (fluent images, regressions through the programs), with renamed reactions; an unknown answer is a difference.
- `sitkit.sitcalc.finite.holds`: a formula in one finite state, without a solver.
- Examples: the jam door in PDDL with `oneof`, and its mapping in text.
- Instances and grounding (`sitkit.ground`): YAML instances (`objects`, `init`, `goal`, `hl_goal`) with positions in errors and `violated_axioms`; propositional formulas over ground atoms; `ground_theory` for BATs and NDBATs with conditional effects and an optional pruning by rigid unary conjuncts; `expand_program`, `expand_bindings` and `execute` for iteration-free programs. `sitkit.pddl.theory.problem_to_instance_data` turns a PDDL problem into an instance.
- `sitkit.abstraction.warnings.mapping_warnings`: images of high-level fluents that can hold outside their high-level type.
- `sitkit.smt.session`: `Session`, three-valued satisfiability checks with a background; a satisfiable answer carries a finite `Structure` checked with `finite.holds`, and a model that fails the check gives `unknown`.
- Deadlines hold also while a countermodel is read, checked and minimized: `deadline` in `finite.holds` (which raises `DeadlineReached`), `Structure.holds` and `minimize`; `Session.check_by` and `houdini` use it.
- `sitkit.sitcalc.primed`: primed copies of the fluents and `match_formula`.
- `sitkit.golog.restriction`: `patterns`, `pattern_actions`, `restrict` (the restriction of a program to a sequence of system actions) and `system_program`; `regress_through_agent_program`.
- `sitkit.smt.invariants.inductive_subset`: the candidates that every action preserves, dropped one at a time and rechecked.
- `mentions_fluents` in `sitkit.sitcalc.situation_ops`; `reaction_closure` in `sitkit.sitcalc.ndbat`.
- `sitkit.sitcalc.prefix`: quantifier prefixes up to the one-point rule, alternations between sorts, and the bound on the size of a model.
- `sitkit.smt.invariants.preservation_violation` and `theory_actions`: the query that an action preserves a formula, as `inductive_subset` checks it.
- `sitkit.ground.sample.initial_states`: initial states over given objects that satisfy the initial and typing axioms; `exclude` and `images` leave out states already seen and those that are the same up to a renaming, and the generator returns whether the states are over (`EXHAUSTED`) or a limit was met (`LIMIT`, `STOPPED`).
- `sitkit.sitcalc.clauses`: candidate invariants (clauses, existential conjunctions, `forall x. (C | exists y. D)`) enumerated up to renaming, subsumption, `minimal` and `weakenings`; `sitkit.ground.stateset.StateSet`; `sitkit.sitcalc.finite.embeds`; `sitkit.smt.invariants.houdini` with `stop_on_drop` and `deadline`; `Session.check_by`, a check that ends by a deadline; `inductive_subset` with `session` and `deadline`; `sitkit.ground.sample.objects_of_sizes`, `sizes_by_total` and `missing_constants`.
- `Session(seed=...)` and `initial_states(seed=...)`: the random seed of Z3; 0, the default, does not set it.
- `sitkit.smt.session`: `minimize` and `Session.minimize` shrink a structure; `Session.smtlib` writes a query in SMT-LIB, the same text whatever Z3 built before (`canonical_smtlib`).

### Changed

- `initial_states` raises `GroundingError` when the objects lack a constant of the theory, instead of leaving its atoms false.

- `load_mapping` uses the default sort declared by the low-level theory, when there is one, for variables written without a sort.
- The serializer keeps the declared sorts, default sort, predicates and constants, so the dump of a loaded theory lists them as written.
- `pp_program` puts a pick that ends the left side of a sequence or a choice in parentheses, so that the text parses back to the same program.
- `finite.holds` evaluates a quantifier by backtracking over its variables: each conjunct of the body is checked as soon as its variables are bound, and an equation that fixes a variable gives its only value. Same results; a countermodel of a large query is checked without enumerating every combination.
- The loader reports a missing required key, a missing precondition, a malformed axiom or a validation error as `LoadError` with its position, instead of a `KeyError` or a `ValueError` after loading.

### Fixed

- Regression through programs (`regress_through_program`): a quantifier of the goal could capture a variable of the action it was moved under (`exists x. ~F(x)` through `a(x)` became "x is not F after a(x)"), and a pick could capture a free variable of the goal. Bound variables are now renamed apart.

- `smt.session`: the value of a free variable could lie outside the universe Z3 gives for its sort (a sort its model never mentions), and reading the countermodel raised `KeyError`. The value is now an object of the structure, as for constants; any other failure to read or check a structure gives `unknown`, never an exception.
- Successor state axioms: deriving them from effect axioms that name the fluent's arguments differently could capture an action parameter (for `move(from, to)` with `+At(to)` and `-At(from)`, the deletion applied only when `from = to`). Also for functional fluents.
- `ground.sample.initial_states` with a random generator left its choices on the solver after the first state, so it gave at most one state.
- `minimize` removed objects in one pass: an object needed only by one removed later stayed. It now repeats until no object can be removed.
- SMT decoder: a quantifier over several variables came back with its variables swapped in the body (Z3's de Bruijn index 0 is the last binder). With variables of different sorts the result could not be encoded again, so `Verifier.simplify_modulo` raised a Z3 "Sort mismatch".

### Tests

- Tests for lifted PDDL, types and sorts, conditional effects, `oneof`, typing axioms, text mappings, comparison and finite evaluation (`tests/test_pddl_lifted.py`), with the position of every error.
- Tests for instances, grounding and program branches, and for the mapping warnings (`tests/test_ground.py`).
- Regression tests for variable capture in regression through programs (`tests/test_regression_capture.py`), failing before the fix.
- Tests for sessions, primed fluents, restriction and patterns, compared with the execution of programs over the objects of an instance on every state (`tests/test_lifted_tools.py`).
- `finite.holds` against plain enumeration on random formulas (`tests/test_finite_backtracking.py`).
- Tests for prefixes, the one-point rule and bounds, the sampling of initial states, minimization and the SMT-LIB of a query (`tests/test_fragment_tools.py`).
- Tests for PDDL grounding: objects of subtypes, closed-world initial database, readable and prefixed ground names, name collisions, unknown requirements and fields, contradictory initial states, the grounding limit.

## [0.1.0] - 2026-12-15

First release.

- Situation calculus: terms, formulas, axioms and basic action theories, with predicate and functional fluents and linear integer arithmetic; validation of a theory; successor state axioms from effect axioms (Reiter); classical regression and regression through iteration-free Golog programs.
- Golog: program syntax, substitution, and determinization of nondeterministic programs with resolution parameters.
- Refinement mappings between a high-level and a low-level theory, and their composition.
- SMT reasoning with Z3: validity, satisfiability, entailment and equivalence under the background theory (state constraints and mapping axioms), with countermodels, and simplification modulo the background.
- Surface syntax for formulas and programs; YAML loading and serialization of theories and mappings; pretty-printing.
- PDDL: typed STRIPS domains and problems, grounding into a propositional theory, and a set-based STRIPS interpreter.
- Size metrics: the number of syntax-tree nodes of terms, formulas, programs and theories.

[0.2.0]: https://github.com/matteomancanelli/sitkit/releases/tag/v0.2.0
[0.1.0]: https://github.com/matteomancanelli/sitkit/releases/tag/v0.1.0
