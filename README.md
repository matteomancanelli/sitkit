# SitKit: A Toolkit for Situation Calculus and Golog in Python

**SitKit** is a Python library for reasoning in the situation calculus and Golog.
It represents basic action theories (BATs), regresses formulas through actions
and through iteration-free Golog programs, and decides entailment and equivalence
with the SMT solver [Z3](https://github.com/Z3Prover/z3), returning a countermodel
when a check fails. Theories and refinement mappings can be written by hand in a
small YAML format.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Writing a theory](#writing-a-theory)
- [Refinement mappings](#refinement-mappings)
- [PDDL](#pddl)
- [Package layout](#package-layout)
- [Scope and limitations](#scope-and-limitations)
- [Tests](#tests)
- [Citing](#citing)
- [Licence](#licence)

## Installation

SitKit needs Python 3.10 or later. Its dependencies are
[`z3-solver`](https://pypi.org/project/z3-solver/) (≥ 4.13) and
[`pyyaml`](https://pypi.org/project/PyYAML/) (≥ 6.0); `pytest` is needed only for
the test suite. It has been tested with Python 3.10 (z3-solver 4.13.0, PyYAML 6.0)
and Python 3.12 (z3-solver 5.5.0, PyYAML 6.0.4).

With pip, from GitHub:

```bash
pip install "git+https://github.com/matteomancanelli/sitkit.git@v0.2.0"
```

From a clone, in editable mode with the test dependencies:

```bash
git clone https://github.com/matteomancanelli/sitkit.git
cd sitkit
pip install -e ".[dev]"
pytest
```

With conda, the same from a clone:

```bash
conda env create -f environment.yml
conda activate sitkit
```

## Quick start

Load the door theory shipped in `examples/yaml/`, regress a goal through a Golog
program, and check the result against the initial database:

```python
from sitkit.io.loader import load_theory
from sitkit.io.parsing.formula_parser import parse_formula
from sitkit.io.parsing.program_parser import parse_program
from sitkit.io.parsing.signature import Signature
from sitkit.io.printing import pp_formula
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.terms import S0, Const, Sort
from sitkit.smt.verifier import Verifier

theory = load_theory("examples/yaml/door.yaml")
obj = Sort("Object")
sig = Signature.from_theory(theory, sorts={"Object": obj}, default_sort=obj,
                            constants={"door1": Const("door1", obj)})

goal = parse_formula("Open(door1)", sig)
program = parse_program("unlock(door1); push(door1)", sig)

# R[Open(door1), unlock(door1); push(door1)], uniform in S0
condition = simplify(regress_through_program(goal, program, S0(), theory))
print(pp_formula(condition))                          # HasKey(door1, S0)

# Does the initial database entail it?
print(Verifier(theory).evaluate_initial(condition))   # True
```

`examples/door.py` builds the same theory directly in Python, without YAML.

## Writing a theory

A theory file declares a signature and the axioms over it. Formulas are written
**situation-suppressed** (`Open(x)`, not `Open(x, s)`): the loader restores the
situation per field (`s` for preconditions, effects and state constraints, `S0`
for the initial database). Successor state axioms are not written: they are
derived from the effect axioms (Reiter's solution to the frame problem).

```yaml
theory: door                 # the theory's name
sorts: [Object]              # object sorts; `Number` is built in and interpreted
default_sort: Object         # optional if there is exactly one object sort

constants:                   # optional: rigid object constants
  - { name: door1, sort: Object }
predicates:                  # optional: rigid (non-fluent) predicates
  - { name: Adjacent, params: [x, y] }

actions:
  - { name: unlock, params: [x] }
  - { name: push,   params: [x] }

fluents:                     # predicate fluents
  - { name: HasKey,   params: [x] }
  - { name: Unlocked, params: [x] }
  - { name: Open,     params: [x] }

functional_fluents:          # optional: functional fluents (here Number-valued)
  - { name: rewardPointsBalance, params: [c, h], result: Number }

preconditions:               # Poss(a(x), s) <-> ...
  unlock: "HasKey(x)"
  push:   "Unlocked(x)"

effects:                     # positive/negative effect axioms
  - { action: unlock, fluent: "Unlocked(x)" }
  - { action: push,   fluent: "Open(x)" }
  # with a condition and an explicit sign:
  # - { action: pay, fluent: "Available(r,h)", sign: "-", condition: "Selected(c,r,h)" }

functional_effects:          # `value` is the new value of the fluent
  - action: applyHotelReward
    fluent: "rewardPointsBalance(c,h)"
    vars: [p:Number]         # variables of the condition that are not parameters
    condition: "rewardPointsBalance(c,h) = p"
    value: "p + 100"

initial:                     # the initial database, at S0
  - "HasKey(door1)"

state_constraints:           # Phi_sc, holding in every situation
  - "forall c,h. rewardPointsBalance(c,h) >= 0"
```

A parameter is `name` (of the default sort) or `name:Sort`. Every symbol must be
declared: the parser resolves names against the signature and rejects unknown
ones, so a typo is reported instead of being read as a new symbol.

**Formulas.** `&` `|` `~` `->` `<->`; `forall x, y. φ` and `exists x. φ` (object
variables; annotate as `x:Sort` when not of the default sort); `true`, `false`;
equality `t = u`; order atoms `<` `<=` `>` `>=`; integer literals with `+` and
`-`; `Poss(a(x), s)` and `do(a, s)`. A fluent may be written suppressed (`F(x)`)
or with an explicit situation (`F(x, s)`).

**Programs.** Sequence `δ1; δ2`, test `φ?`, nondeterministic branch `δ1 | δ2`,
nondeterministic choice of argument `pi x. δ`, `nil`, and
`if φ then δ1 else δ2 endif` (`else` optional). Iteration (`while`, `δ*`) is
rejected.

`sitkit.io.serialize.dump_theory` writes a theory back in this format, so a theory
built or transformed in code can be saved and loaded again. The round trip is
semantic: successor state axioms are re-derived on load.

**Errors.** A malformed file raises `LoadError`, whose message starts with the
file, line and column, and the field (`effects[2].condition`); in a formula or a
program, the position is that of the token where the error was found. The
attributes `file`, `line`, `column`, `field` and `message` give the parts.
`load_theory(path, strict=True)` also rejects unknown keys; with `numbers=False`
every use of a number is an error, here and in what is read over the theory.

### Nondeterministic theories

In a nondeterministic theory (NDBAT) the agent chooses an action and the
environment chooses its *reaction*. An action with `reactions` has an explicit
last parameter of the reserved sort `Reaction`; its precondition is that of the
system action `A(x, e)`, and `agent_preconditions` gives the agent precondition
`Poss_ag(A(x))`, which cannot mention `e`:

```yaml
actions:
  - { name: push, params: [d, e:Reaction], reactions: [ok, jam] }
preconditions:
  push: ~Open(d) & ~Jammed(d)
agent_preconditions:
  push: ~Open(d) & ~Jammed(d)
effects:
  - { action: push, fluent: Open(d),   condition: e = ok }
  - { action: push, fluent: Jammed(d), condition: e = jam }
```

The loader returns a `NondeterministicActionTheory`
(`sitkit.sitcalc.ndbat`) and adds the guard `e = ok | e = jam` to the
precondition, as its first conjunct; writing that guard by hand is an error. The
printer shows the whole axiom, the serializer leaves the guard out. An NDBAT is a
BAT over its system actions, so regression and the SMT layer work on it
unchanged; a theory without reactions loads as a plain `BasicActionTheory`. See
`examples/yaml/jam_ll.yaml`.

## Refinement mappings

A refinement mapping relates a high-level (HL) theory to a low-level (LL) one: it
maps each HL action to a Golog program over the LL theory and each HL fluent to an
LL formula. Symbols not in the mapping map to themselves. Mappings compose, which
is what lets a sequence of abstraction steps collapse into one mapping.

```python
from sitkit.io.loader import load_mapping

mapping = load_mapping(
    {"actions": {"enter(x)": "unlock(x); push(x)"},
     "fluents": {"Accessible(x)": "Open(x)"}},
    theory)                       # bodies are parsed over the LL theory
```

Given the HL theory, `load_mapping(block, theory, high=hl_theory, strict=True)`
takes the sorts of each head from the HL symbol, checks the arity and sorts of the
bodies, and requires an entry for every HL symbol that has no LL symbol with the
same name and sorts. The application of a mapping is simultaneous, so HL and LL
symbols may share a name.

When an HL action, or an LL action in its refinement, has reactions, the HL
action has two images: `agent_actions` maps `A(x)` to a program over LL agent
actions (written without the reaction), and `system_actions` maps it to a program
over LL system actions, one per HL reaction if the HL action has reactions:

```yaml
agent_actions:
  open(d): push(d); (Jammed(d)?; kick(d) | Open(d)?)
  try(d): push(d)
system_actions:
  open(d): pi e:Reaction. push(d, e); (e = jam?; kick(d) | e = ok?)
  try(d): { ok: "push(d, ok)", jam: "push(d, jam)" }
```

`map_agent_action` and `map_system_action` apply them; `compose` does not support
them. `sitkit.io.printing.pp_mapping` prints a mapping (with the HL theory, also
the HL symbols mapped to themselves), and `sitkit.io.serialize.dump_mapping`
writes it in the format above. See `examples/yaml/jam_hl.yaml` and
`examples/yaml/jam_mapping.yaml`.

`Verifier(theory, mapping)` adds the mapping axioms `F(x) <-> m(F(x))` to the
background theory. `sitkit.golog.determinize` turns a nondeterministic
iteration-free program into an equivalent deterministic one whose extra
parameters resolve its choices.

## PDDL

`sitkit.pddl` reads typed STRIPS domains and problems (`:strips`, `:typing`,
`:negative-preconditions`, `:equality`) and grounds a domain/problem pair into a
propositional BAT: one fluent per ground atom, one action per ground action, a
complete initial database (closed world, only the declared objects). If a ground
action adds and deletes the same atom, the add wins, as in PDDL.

```python
from sitkit.pddl.grounding import load
from sitkit.pddl.grounding import apply

task = load("examples/pddl/move_domain.pddl", "examples/pddl/move_problem.pddl")
task.theory                    # the BAT, ready for regression and the Verifier
task.atoms                     # ground atom -> fluent name
apply(task.actions[("go", "a", "b")], task.initial)   # STRIPS successor, or None
```

`apply` is a set-based STRIPS interpreter, independent of the BAT, useful as an
oracle.

### Lifted PDDL

`sitkit.pddl.lifted` reads a domain without grounding it, and
`sitkit.pddl.theory.domain_to_theory` turns it into a BAT, or an NDBAT when an
action has `oneof`. Errors carry the file, line and column of the offending
token.

```python
from sitkit.pddl.lifted import read_domain, read_problem
from sitkit.pddl.theory import domain_to_theory

domain = read_domain("examples/pddl/jam_ll.pddl")
theory = domain_to_theory(domain)     # push(d, e) with reactions r1 and r2
```

- **Accepted:** `:strips`, `:typing`, `:negative-preconditions`, `:equality`,
  `:conditional-effects` (`forall` and `when` in effects, with quantifier-free
  conditions, evaluated before the action) and `:non-deterministic` (one
  `oneof` at the top level of an effect: one reaction `r1 ... rk` per branch).
  Preconditions are conjunctions of literals and equalities.
- **Rejected, with a message:** `either`, `or`/`imply`/`exists`/`forall` in
  preconditions, numeric fluents, derived predicates, durative actions, HTN
  sections, nested `oneof` or `when`, two `oneof` in one action, malformed typed
  lists such as `?r -room`.
- **Names** are matched without case but keep their spelling; hyphens become
  underscores.
- **Types and sorts:** each connected component of the type graph is one sort
  (`sitkit.pddl.types.type_components`, which also accepts links between the
  types of two domains). Inside a sort, the types that are not the whole sort are
  rigid unary predicates: a parameter of such a type adds a guard to the
  precondition. Untyped domains have the single sort `Object`. For two levels
  that share sorts, pass the other domain as `partners` and `universe=False` for
  the level whose objects are some of the other's: a domain that lacks some type
  of a sort describes only part of it, and a type the two share is one predicate.
- **Typing axioms** (inclusion and disjointness of types, `P(x) -> t(x)` for the
  arguments of predicates) go to the theory's `typing_axioms`, YAML key
  `typing`, apart from the initial axioms.
- **Semantics:** predicates no action changes are rigid (unless named in
  `fluents`, which also accepts types); an atom both added and deleted is added;
  `:constants` are object constants; problem objects are not part of the theory.

`sitkit.sitcalc.finite.holds` evaluates a formula in one finite state (objects by
sort and true atoms), without a solver; `sitkit.pddl.theory.initial_state` gives
that state for a problem, in the names of the translation.

### Instances and grounding

`sitkit.ground` takes a theory over the objects of one instance, without a
solver. An instance lists the objects of each sort, the atoms true initially
(closed world) and optional goals, in YAML:

```yaml
objects: {Board: [b1], Memory: [n1, n2]}
init:
  - AvailB(b1)
  - AvailM(n1)
  - Compat(b1, n1)
goal: ~AvailM(n1)          # optional; hl_goal: a goal over a high-level theory
```

`load_instance(path, theory, high=...)` reads it, with positions in errors;
`violated_axioms` lists the initial and typing axioms it violates;
`sitkit.pddl.theory.problem_to_instance_data` turns a PDDL problem into one.
`ground_theory(theory, instance)` gives the ground actions of a BAT or an NDBAT
(one per reaction) with propositional preconditions and conditional effects
(`sitkit.ground.props`); with `prune=True`, actions excluded by a rigid unary
conjunct of their precondition are left out. `expand_program` gives the
branches of an iteration-free program over the objects, binding picks lazily
and cutting steps that can never run; `expand_bindings` does the same for
every value of some parameters at once; `execute` runs a branch.

`sitkit.abstraction.warnings.mapping_warnings(mapping, low, high)` warns when
the image of a high-level fluent can hold outside the type its typing axiom
gives it, under the low-level typing axioms (checked with Z3).

### Text mappings

`sitkit.io.text_mapping` reads the text notation of refinement mappings
(`m(A(x)) = ...` in sections `Types`, `Predicates` and `Actions`, with `ma(...)`
and `ms(...)` for agent and system programs) into the data of a YAML mapping
block, with positions, so that `load_mapping` checks it and points into the text
file. See `examples/pddl/jam_mapping.txt`.

The type predicates of a PDDL domain can be used in the bodies. A type that is a
whole sort has no predicate in the theory: give these types to `load_mapping` as
`whole_sorts` (from `TypeInfo.whole`, and to `read_text_mapping` among the
`arg_sorts`), and `car(x)` is read as true for every `x` of the sort.

### Comparing two inputs

`sitkit.compare.compare_theories(a, b)` checks that two theories have the same
signature and equivalent axioms; `compare_mappings` checks that two mappings
give equivalent fluent images and equivalent regressions through their
programs. Both use Z3 and count an unknown answer as a difference; reactions
may be renamed (`reactions={"ok": "r1"}`).

### Tools for lifted verification

- `sitkit.smt.session.Session`: satisfiability checks over a theory's vocabulary
  with a fixed background, answering `unsat`, `sat` or `unknown`. A `sat` answer
  carries a finite `Structure` (objects by sort, true atoms, values of the free
  variables), checked with `sitkit.sitcalc.finite.holds` before it is returned;
  a model that fails the check gives `unknown`.
- `sitkit.sitcalc.primed`: primed copies `F'` of the fluents (rigid predicates)
  and `match_formula`, `AND_F forall y. F(y) <-> F'(y)`; regressed through a
  program it gives the program's transition relation.
- `sitkit.golog.restriction`: the patterns of a program (sequences of action
  names), the restriction `delta|beta` of a program to a sequence of system
  actions, and `system_program`, which reads each agent call `B(x)` of an action
  with reactions as `pi e. B(x, e)`. `regress_through_agent_program` regresses
  an agent program that way. `regress_for_every_reaction` asks more: that the agent
  can execute the program to its end whatever the reactions are.
- `sitkit.smt.invariants.inductive_subset`: the largest subset of candidate
  formulas that every action of a theory preserves (consecution only);
  `preservation_violation(theory, formula, action)` is the query it checks for
  one formula and action (`theory_actions` lists the actions with variables).
- `mentions_fluents` (situation-independent formulas) and `reaction_closure`
  (there are no reactions besides the declared ones).
- `Session.smtlib(*formulas)`: the query in SMT-LIB 2, for another solver. The
  text depends only on the query: it is printed from a fresh Z3 context, and the
  names Z3 numbers (`$xN`, `name!N`) are renumbered in order of appearance
  (`canonical_smtlib`).
- `sitkit.smt.session.minimize` and `Session.minimize`: a substructure from which
  no object can be removed while the formulas still hold.
- `sitkit.sitcalc.prefix.analyse`: the quantifier prefix of a set of formulas up
  to the one-point rule (`one_point`), read through negations and equivalences:
  quantifier-free, existential, `exists* forall*`, `forall* exists*`, the
  alternations between sorts and whether they are acyclic, and `bound()`, the
  number of ground terms per sort after Skolemization.
- `sitkit.ground.sample.initial_states`: distinct initial states over given
  objects that satisfy the initial and typing axioms, with some atoms fixed,
  enumerated or at random; the objects must contain the theory's constants.
  `objects_of_sizes` names the objects of given sizes per sort (constants
  first) and `sizes_by_total` lists the sizes by increasing total.
- `sitkit.sitcalc.clauses`: candidate invariants over a theory's vocabulary
  (`Vocabulary`), enumerated up to renaming of the variables: clauses
  `forall x. l1 | ... | lk`, existential conjunctions `exists y. l1 & ... & lr`
  and `forall x. (C | exists y. D)`; subsumption, `minimal` and `weakenings`
  (one more literal, two variables identified, a variable replaced by a
  constant), from which every clause a given one subsumes is reached.
- `sitkit.ground.stateset.StateSet`: the states of an instance as one integer
  bitmask per ground atom, to check a candidate in all of them at once.
- `sitkit.sitcalc.finite.embeds`: an injective embedding of one finite state into
  another, preserving the constants.
- `sitkit.smt.invariants.houdini`: the largest subset of candidates that holds
  initially and that given transition relations preserve, one query per
  transition and round, removing every candidate false in a countermodel;
  unknown answers split the query. `stop_on_drop` returns after the first drop,
  for callers that replace dropped candidates with weaker ones.

## Package layout

Packages do not re-export names: import each name from the module that defines
it, e.g. `from sitkit.sitcalc.terms import Var`. Every module lists its public
names in `__all__`.

```
sitkit/
  sitcalc/              the situation calculus
    terms.py              terms: sorts, variables, constants, functions, situations
                          (S0, do), actions; the interpreted sort Number
    formulas.py           formulas: connectives, quantifiers over objects, predicate
                          and functional fluents (with or without a situation),
                          Poss, equality, order atoms
    symbols.py            signature symbols: actions, predicate and functional fluents
    axioms.py             precondition, successor state and effect axioms
    theory.py             BasicActionTheory: the container of a BAT
    ndbat.py              NondeterministicActionTheory: reactions and agent
                          preconditions
    validation/           sort, arity, free-variable and coverage checks of terms,
                          formulas, axioms and a BAT
    ssa.py                successor state axioms from effect axioms (Reiter),
                          for predicate and functional fluents
    regression.py         classical regression R_D, and regression through
                          iteration-free Golog programs R[φ, δ] (Luo et al. 2020)
    simplification.py     Boolean and equality simplification, with unique names
                          for actions and object constants
    substitution.py       capture-avoiding substitution; free variables
    situation_ops.py      situation-suppressed and uniform formulas; conversions
    instantiate.py        instantiate an axiom at an action and a situation
    traversal.py          shared child traversals of terms and formulas
    metrics.py            size: number of nodes of terms, formulas and BATs
    finite.py             truth of a formula in one finite state; embeddings of states
    clauses.py            candidate invariants: enumeration, subsumption, weakenings
    prefix.py             quantifier prefixes, alternations between sorts, model bounds
    primed.py             primed copies of the fluents; Match
  golog/
    programs.py           program syntax: nil, primitive actions, tests, sequence,
                          nondeterministic branch and pick, iteration (syntax only),
                          if-then-else; primitive actions as action terms
    restriction.py        patterns, restriction to a sequence of actions, agent
                          programs read as system programs
    determinize.py        nondeterministic iteration-free program -> equivalent
                          deterministic program with resolution parameters
    substitution.py       capture-avoiding substitution in programs
    traversal.py          shared child traversals of programs
    metrics.py            size: number of nodes of programs
  abstraction/
    mapping.py            refinement mappings: map actions, formulas and programs;
                          composition
    warnings.py           images that can hold outside their high-level type
  ground/
    instance.py           instances: objects, initial atoms, goals (YAML)
    props.py              propositional formulas over ground atoms
    theory.py             a BAT or NDBAT over the objects of an instance
    programs.py           branches of an iteration-free program over the objects
    sample.py             initial states over given objects that satisfy the axioms;
                          objects of given sizes per sort
    stateset.py           sets of states as bitmasks, to check candidates at once
  smt/
    encoder.py            formulas -> Z3: one uninterpreted sort per object sort,
                          Number as integers, actions as a datatype (unique names)
    verifier.py           Verifier: validity, satisfiability, entailment and
                          equivalence under the background theory (state constraints
                          and mapping axioms), countermodels, simplification
                          modulo the background
    decoder.py            Z3 expressions -> formulas (the inverse of the encoder)
    session.py            three-valued checks with finite countermodels; their
                          minimization; queries in SMT-LIB
    invariants.py         the inductive subset of candidate formulas; Houdini
  io/
    parsing/
      lexer.py            tokenizer
      signature.py        symbol resolution from a theory's signature
      formula_parser.py   formulas, terms and symbol heads
      program_parser.py   iteration-free Golog programs
    printing.py           pretty-printing of every syntax node, of a BAT and of a
                          mapping; the output is valid input syntax
    located.py            YAML with the line and column of every value
    text_mapping.py       text notation of refinement mappings -> mapping data
    loader.py             YAML -> validated BAT, NDBAT or refinement mapping
    serialize.py          BAT, NDBAT or mapping -> YAML (the inverse of the loader)
  pddl/
    reader.py             typed STRIPS PDDL: domains and problems, for grounding
    grounding.py          a domain/problem pair -> propositional BAT; a set-based
                          STRIPS interpreter
    lifted.py             lifted PDDL with positions: conditional effects, oneof
    types.py              PDDL types -> sorts (connected components)
    theory.py             a lifted domain -> BAT or NDBAT
  compare.py            same signature, equivalent axioms and regressions
examples/
  door.py               a BAT built in code; regression through a program
  yaml/                 door, travel (accommodation) and nondet theories; jam
                        (an NDBAT, a high-level theory and a mapping)
  pddl/                 a small typed STRIPS domain and problem; jam in PDDL
                        with oneof, and its mapping in text
tests/                  pytest suite
```

## Scope and limitations

- Quantifiers range over objects (including `Number`). Quantification over
  situations and actions is handled algorithmically, not by binder nodes.
- Golog programs must be iteration-free: `Star` exists as a syntax node, but
  regression, printing and parsing do not support it.
- The SMT encoding covers the situation-suppressed first-order fragment with
  linear integer arithmetic. Formulas mentioning `Poss` or explicit situations
  must be regressed first.
- Every SMT check on the background theory re-encodes it, so checks on large
  theories are comparatively expensive.
- Functional fluents were added after predicate fluents and their support is
  partial. They are covered by the syntax, the YAML format, validation,
  successor state axioms, regression and the SMT encoding, but refinement
  mappings cannot map them: a functional fluent is always kept as itself. The
  rest of the library has not yet been reviewed systematically for them.

## Tests

```bash
pytest
```

The suite has 324 tests.

## Citing

The citation metadata of SitKit are in [CITATION.cff](CITATION.cff); GitHub
shows them, also as BibTeX, under "Cite this repository".

## Licence

MIT, see [LICENSE](LICENSE).
