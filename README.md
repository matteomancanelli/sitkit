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
pip install "git+https://github.com/matteomancanelli/sitkit.git@v0.1.0"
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
  golog/
    programs.py           program syntax: nil, primitive actions, tests, sequence,
                          nondeterministic branch and pick, iteration (syntax only),
                          if-then-else; primitive actions as action terms
    determinize.py        nondeterministic iteration-free program -> equivalent
                          deterministic program with resolution parameters
    substitution.py       capture-avoiding substitution in programs
    traversal.py          shared child traversals of programs
    metrics.py            size: number of nodes of programs
  abstraction/
    mapping.py            refinement mappings: map actions, formulas and programs;
                          composition
  smt/
    encoder.py            formulas -> Z3: one uninterpreted sort per object sort,
                          Number as integers, actions as a datatype (unique names)
    verifier.py           Verifier: validity, satisfiability, entailment and
                          equivalence under the background theory (state constraints
                          and mapping axioms), countermodels, simplification
                          modulo the background
    decoder.py            Z3 expressions -> formulas (the inverse of the encoder)
  io/
    parsing/
      lexer.py            tokenizer
      signature.py        symbol resolution from a theory's signature
      formula_parser.py   formulas, terms and symbol heads
      program_parser.py   iteration-free Golog programs
    printing.py           pretty-printing of every syntax node and of a BAT; the
                          output is valid input syntax
    loader.py             YAML -> validated BAT or refinement mapping
    serialize.py          BAT -> YAML (the inverse of the loader)
  pddl/
    reader.py             typed STRIPS PDDL: domains and problems
    grounding.py          a domain/problem pair -> propositional BAT; a set-based
                          STRIPS interpreter
examples/
  door.py               a BAT built in code; regression through a program
  yaml/                 door, travel (accommodation) and nondet theories
  pddl/                 a small typed STRIPS domain and problem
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

The suite has 192 tests.

## Citing

The citation metadata of SitKit are in [CITATION.cff](CITATION.cff); GitHub
shows them, also as BibTeX, under "Cite this repository".

## Licence

MIT, see [LICENSE](LICENSE).
