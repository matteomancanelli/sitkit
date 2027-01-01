"""Tools for lifted verification: solver sessions with finite countermodels,
primed fluents and Match, patterns and restrictions of programs, agent programs,
the inductive subset of candidate formulas, rigid-only formulas.

Restriction and Match are compared with the execution of the programs over the
objects of a small instance (sitkit.ground, which uses no regression), on every
state: R[true, delta|beta] holds exactly when some branch of delta performs beta,
and R[Match, delta] exactly when some branch leads to the primed state."""

from itertools import chain, combinations, product
from pathlib import Path
import random

import pytest
import z3

from sitkit.golog.substitution import free_object_vars_program
from sitkit.golog.programs import Choice, IfThenElse, Nil, Pick, PrimAction, Seq, Star, TestFormula
from sitkit.golog.restriction import (
    PatternError, is_agent_call, pattern_actions, patterns, restrict, system_program,
)
from sitkit.ground import Instance, executions, expand_program, ground_theory
from sitkit.io.loader import load_mapping, load_theory
from sitkit.sitcalc.finite import holds
from sitkit.sitcalc.formulas import (
    And, Bottom, Eq, Exists, Forall, Not, Or, Predicate, SuppressedPredicateFluent, Top,
)
from sitkit.sitcalc.ndbat import REACTION, reaction_closure
from sitkit.sitcalc.primed import match_formula, prime, primed_name
from sitkit.sitcalc.regression import (
    regress_for_every_reaction, regress_through_agent_program, regress_through_program,
)
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.situation_ops import mentions_fluents, suppress_situation
from sitkit.sitcalc.terms import Const, Sort, SituationVar, Var
from sitkit.smt import session as session_module
from sitkit.smt.invariants import inductive_subset
from sitkit.smt.session import SAT, UNKNOWN, UNSAT, Session, Structure

YAML_DIR = Path(__file__).resolve().parent.parent / "examples" / "yaml"
DOOR = Sort("Door")
d = Var("d", DOOR)
e = Var("e", REACTION)
S = SituationVar("s")


def jam():
    low = load_theory(YAML_DIR / "jam_ll.yaml", strict=True)
    high = load_theory(YAML_DIR / "jam_hl.yaml", strict=True)
    mapping = load_mapping(YAML_DIR / "jam_mapping.yaml", low, high=high, strict=True)
    return low, high, mapping


def regress(goal, program, theory):
    return simplify(suppress_situation(regress_through_program(goal, program, S, theory)))


def powerset(items):
    items = list(items)
    return chain.from_iterable(combinations(items, k) for k in range(len(items) + 1))


# -- the programs of the jam mapping over two doors ---------------------------

def jam_programs():
    low, high, mapping = jam()
    return low, [
        mapping.map_agent_action(PrimAction("open", (d,))),
        mapping.map_system_action(PrimAction("open", (d,))),
        mapping.map_agent_action(PrimAction("try", (d,))),
        mapping.map_system_action(PrimAction("try", (d, e))),
        Seq(PrimAction("push", (d,)), Choice(PrimAction("kick", (d,)), Nil())),
    ]


def jam_ground():
    low, _, _ = jam()
    objects = {"Door": ["door1", "door2"]}
    ground = ground_theory(low, Instance(objects, frozenset()))
    return low, ground


def env_values(variables, objects):
    variables = sorted(variables, key=lambda v: v.name)
    for combo in product(*(objects[v.sort.name] for v in variables)):
        yield dict(zip(variables, combo))


def test_patterns_of_programs():
    low, programs = jam_programs()
    agent_open, system_open, _, system_try, _ = programs
    assert patterns(agent_open) == [("push",), ("push", "kick")]
    assert patterns(system_open) == [("push",), ("push", "kick")]
    assert patterns(system_try) == [("push",)]
    assert patterns(TestFormula(Top())) == [()]
    with pytest.raises(PatternError):
        patterns(Star(PrimAction("kick", (d,))))
    with pytest.raises(PatternError, match="more than 1"):
        patterns(Choice(PrimAction("kick", (d,)), PrimAction("push", (d, e))), limit=1)


def test_pattern_actions_have_fresh_variables_and_a_reaction():
    low, _, _ = jam()
    z = Var("z1_1", DOOR)
    beta = pattern_actions(("push", "kick"), low, avoid={z})
    assert [b.name for b in beta] == ["push", "kick"]
    first, second = beta
    assert first.args[0] != z and first.args[0].sort == DOOR and first.args[1].sort == REACTION
    assert len(second.args) == 1 and second.args[0] not in first.args


def test_agent_calls_become_picks_of_the_reaction():
    low, _, _ = jam()
    call = PrimAction("push", (d,))
    assert is_agent_call(call, low) and not is_agent_call(PrimAction("push", (d, e)), low)
    out = system_program(Seq(call, call), low)
    assert isinstance(out.first, Pick) and isinstance(out.second, Pick)
    assert out.first.vars != out.second.vars
    assert out.first.body == PrimAction("push", (d, out.first.vars[0]))
    goal = SuppressedPredicateFluent("Open", (d,))
    assert (regress_through_agent_program(goal, call, S, low)
            == regress_through_program(goal, system_program(call, low), S, low))


def test_restriction_agrees_with_the_executions_on_every_state():
    """R[true, delta|beta] holds iff some branch of delta performs exactly beta."""
    low, programs = jam_programs()
    _, ground = jam_ground()
    objects = {"Door": ("door1", "door2"), "Reaction": ("ok", "jam")}
    states = [frozenset(s) for s in powerset(ground.atoms)]
    checked = 0
    for program in programs:
        for tau in patterns(program):
            beta = pattern_actions(tau, low, avoid={d, e})
            formula = regress(Top(), restrict(program, beta, low), low)
            free = free_object_vars_program(program) | {a for b in beta for a in b.args}
            for env in env_values(free, objects):
                branches = expand_program(system_program(program, low), ground, env)
                target = [(b.name, *(env[a] for a in b.args)) for b in beta]
                for state in states:
                    expected = any(br.actions() == target for br, _ in executions(branches, ground, state))
                    assert holds(formula, objects, state, env) == expected, (program, beta, env, state)
                    checked += 1
    assert checked > 1000


def test_match_regressed_is_the_transition_relation():
    """R[Match, delta] holds of (state, primed next) iff some branch leads there."""
    low, programs = jam_programs()
    _, ground = jam_ground()
    objects = {"Door": ("door1", "door2"), "Reaction": ("ok", "jam")}
    match = match_formula(low)
    states = [frozenset(s) for s in powerset(ground.atoms)]
    for program in programs[:3] + programs[4:]:      # no free reaction variable
        relation = simplify(suppress_situation(regress_through_agent_program(match, program, S, low)))
        for env in env_values({d}, objects):
            branches = expand_program(system_program(program, low), ground, env)
            for state in states:
                reached = {final for _, final in executions(branches, ground, state)}
                for after in states:
                    atoms = set(state) | {(primed_name(a[0]), *a[1:]) for a in after}
                    assert holds(relation, objects, atoms, env) == (after in reached)


# -- every reaction ------------------------------------------------------------

OPEN, JAMMED = (lambda t, name=name: SuppressedPredicateFluent(name, (t,)) for name in ("Open", "Jammed"))


def for_every_reaction(goal, program, theory):
    return simplify(suppress_situation(regress_for_every_reaction(goal, program, S, theory)))


def test_every_reaction_by_hand():
    low, _, _ = jam()
    push, kick = PrimAction("push", (d,)), PrimAction("kick", (d,))
    closed = And((Not(OPEN(d)), Not(JAMMED(d))))
    objects = {"Door": ("door1", "door2"), "Reaction": ("ok", "jam")}

    def same(formula, expected):
        for state in powerset([(f, x) for f in ("Open", "Jammed") for x in objects["Door"]]):
            for env in env_values({d}, objects):
                assert holds(formula, objects, state, env) == holds(expected, objects, state, env)
    same(for_every_reaction(Top(), push, low), closed)
    # some reaction opens the door, but not every one
    same(regress(OPEN(d), system_program(push, low), low), closed)
    same(for_every_reaction(OPEN(d), push, low), Bottom())
    same(for_every_reaction(Top(), Seq(push, TestFormula(OPEN(d))), low), Bottom())
    # a program that handles both
    handled = Seq(push, Choice(TestFormula(OPEN(d)), Seq(TestFormula(JAMMED(d)), kick)))
    same(for_every_reaction(OPEN(d), handled, low), closed)
    # with its reaction written, or without reactions, it is the usual regression
    for program in (PrimAction("push", (d, Const("ok", REACTION))), Seq(kick, kick), Nil()):
        assert for_every_reaction(OPEN(d), program, low) == regress(OPEN(d), program, low)
    # the choice comes before the reaction: enough for the agent, not necessary when the program is not situation-determined
    late = Choice(Seq(push, TestFormula(OPEN(d))), Seq(push, TestFormula(JAMMED(d))))
    same(for_every_reaction(Top(), late, low), Bottom())


def test_every_reaction_does_not_capture_variables():
    """The reaction variable against one with the same name in the goal, in the call and in a binder."""
    low, _, _ = jam()
    x = Var("e", DOOR)
    outer = Exists((d,), Not(OPEN(d)))
    objects = {"Door": ("door1", "door2"), "Reaction": ("ok", "jam")}
    for goal, call in ((outer, PrimAction("push", (d,))), (OPEN(x), PrimAction("push", (x,))),
                       (Forall((e,), Or((Eq(e, Const("ok", REACTION)), OPEN(d)))), PrimAction("push", (d,)))):
        formula = for_every_reaction(goal, call, low)
        for state in powerset([(f, o) for f in ("Open", "Jammed") for o in objects["Door"]]):
            for env in env_values({d, x}, objects):
                assert holds(formula, objects, state, env) == _wins(low, objects, call, set(state), env, goal)


def _wins(low, objects, program, state, env, goal) -> bool:
    """``W[goal, program]`` in a state of the jam theory, by its meaning: no regression."""
    ground = ground_theory(low, Instance({"Door": list(objects["Door"])}, frozenset()))

    def step(key, now):
        after = ground.successor(key, frozenset(now))
        return None if after is None else set(after)

    def go(p, now, env, then) -> bool:
        if isinstance(p, Nil):
            return then(now)
        if isinstance(p, TestFormula):
            return holds(p.condition, objects, now, env) and then(now)
        if isinstance(p, Seq):
            return go(p.first, now, env, lambda later: go(p.second, later, env, then))
        if isinstance(p, Choice):
            return go(p.left, now, env, then) or go(p.right, now, env, then)
        if isinstance(p, IfThenElse):
            return go(p.then_branch if holds(p.condition, objects, now, env) else p.else_branch, now, env, then)
        if isinstance(p, Pick):
            return any(go(p.body, now, {**env, **dict(zip(p.vars, values))}, then)
                       for values in product(*(objects[v.sort.name] for v in p.vars)))
        args = tuple(env.get(a, getattr(a, "name", a)) for a in p.args)
        if is_agent_call(p, low):
            after = [step((p.name, *args, r), now) for r in objects["Reaction"]]
            after = [s for s in after if s is not None]
            return bool(after) and all(map(then, after))
        after = step((p.name, *args), now)
        return after is not None and then(after)
    return go(program, state, env, lambda now: holds(goal, objects, now, env))


def test_every_reaction_agrees_with_its_meaning_on_random_programs():
    low, _, _ = jam()
    objects = {"Door": ("door1", "door2"), "Reaction": ("ok", "jam")}
    states = [set(s) for s in powerset([(f, o) for f in ("Open", "Jammed") for o in objects["Door"]])]
    rng = random.Random(7)

    def test(t):
        f = rng.choice((OPEN, JAMMED))(t)
        return f if rng.random() < 0.5 else Not(f)

    def program(depth, scope):
        kind = rng.choice(("act", "act", "test", "nil") if depth == 0 else ("seq", "seq", "seq", "choice", "if", "pick", "act"))
        t = rng.choice(scope)
        if kind == "act":
            return PrimAction(rng.choice(("push", "push", "kick")), (t,))
        if kind == "test":
            return TestFormula(test(t))
        if kind == "nil":
            return Nil()
        if kind == "pick":
            x = rng.choice((d, Var("x", DOOR)))            # it may hide an outer one, or the d of the goal
            return Pick((x,), program(depth - 1, [*scope, x, x]))
        if kind == "if":
            return IfThenElse(test(t), program(depth - 1, scope), program(depth - 1, scope))
        return (Seq if kind == "seq" else Choice)(program(depth - 1, scope), program(depth - 1, scope))
    answers, strict = {True: 0, False: 0}, 0
    for _ in range(250):
        p = program(3, [d])
        goal = rng.choice((Top(), OPEN(d), Exists((d,), JAMMED(d))))
        formula, some = for_every_reaction(goal, p, low), regress(goal, system_program(p, low), low)
        for env in env_values({d}, objects):
            for state in rng.sample(states, 6):
                won = holds(formula, objects, state, env)
                assert won == _wins(low, objects, p, state, env, goal), (p, goal, state, env)
                possible = holds(some, objects, state, env)
                assert possible or not won                 # it is stronger than the existence of an execution
                answers[won] += 1
                strict += possible and not won
    assert min(answers.values()) > 300 and strict > 100


def test_prime_and_match():
    low, _, _ = jam()
    formula = And((SuppressedPredicateFluent("Open", (d,)), Not(SuppressedPredicateFluent("Jammed", (d,)))))
    assert prime(formula) == And((Predicate("Open'", (d,)), Not(Predicate("Jammed'", (d,)))))
    assert prime(formula, ["Open"]) == And((Predicate("Open'", (d,)), Not(SuppressedPredicateFluent("Jammed", (d,)))))
    match = match_formula(low)
    assert isinstance(match, And) and len(match.parts) == 2
    assert not mentions_fluents(prime(match.parts[0].body.left))


def test_rigid_only_formulas_and_reaction_closure():
    low, high, _ = jam()
    assert not mentions_fluents(Forall((d,), Or((Eq(d, Const("door1", DOOR)), Predicate("Big", (d,))))))
    assert mentions_fluents(Exists((d,), SuppressedPredicateFluent("Open", (d,))))
    closure = reaction_closure(low, high)
    assert closure == Forall((Var("e", REACTION),), Or((Eq(Var("e", REACTION), Const("jam", REACTION)),
                                                         Eq(Var("e", REACTION), Const("ok", REACTION)))))
    assert reaction_closure(load_theory(YAML_DIR / "door.yaml")) == Top()


# -- sessions ----------------------------------------------------------------

def test_a_session_answers_unsat_or_a_checked_structure():
    low, _, _ = jam()
    opened = SuppressedPredicateFluent("Open", (d,))
    session = Session(low, [reaction_closure(low)])
    assert session.check(opened, Not(opened)).status == UNSAT
    answer = session.check(opened, Exists((Var("x", DOOR),), Not(SuppressedPredicateFluent("Open", (Var("x", DOOR),)))))
    assert answer.status == SAT
    structure = answer.structure
    assert structure.holds(opened) and ("Open", structure.env[d]) in structure.atoms
    assert set(structure.objects["Reaction"]) == {"ok", "jam"}
    assert len(structure.objects["Door"]) >= 2
    assert session.queries == 2
    valid = session.is_valid(Or((opened, Not(opened))))
    assert valid.status == UNSAT


def test_constants_name_their_objects_and_unused_sorts_get_one():
    low, _, _ = jam()
    door1 = Const("door1", DOOR)
    answer = Session(low, sorts=["Room"]).check(SuppressedPredicateFluent("Open", (door1,)))
    assert answer.status == SAT
    assert "door1" in answer.structure.objects["Door"]
    assert answer.structure.objects["Room"] == ("Room#0",)
    assert ("Open", "door1") in answer.structure.atoms


def test_a_model_that_fails_the_check_gives_unknown(monkeypatch):
    low, _, _ = jam()
    opened = SuppressedPredicateFluent("Open", (d,))
    wrong = Structure({"Door": ("Door#0",)}, frozenset(), {d: "Door#0"})
    monkeypatch.setattr(session_module, "structure_of", lambda *args, **kw: wrong)
    answer = Session(low).check(opened)
    assert answer.status == UNKNOWN and "does not satisfy" in answer.reason


def test_a_solver_unknown_is_unknown(monkeypatch):
    low, _, _ = jam()
    monkeypatch.setattr(z3.Solver, "check", lambda self, *a: z3.unknown)
    monkeypatch.setattr(z3.Solver, "reason_unknown", lambda self: "timeout")
    answer = Session(low).check(SuppressedPredicateFluent("Open", (d,)))
    assert answer.status == UNKNOWN and answer.reason == "timeout"


def test_formulas_outside_the_encodable_fragment_give_unknown():
    from sitkit.sitcalc.formulas import Poss
    from sitkit.sitcalc.terms import ActionConst
    low, _, _ = jam()
    answer = Session(low).check(Poss(ActionConst("kick", (d,)), S))
    assert answer.status == UNKNOWN and "not encodable" in answer.reason


# -- inductive subset ---------------------------------------------------------

TWO_FLAGS = """
theory: flags
sorts: [Thing]
actions:
  - { name: go,   params: [] }
  - { name: drop, params: [] }
fluents:
  - { name: A, params: [] }
  - { name: B, params: [] }
preconditions:
  go: "true"
  drop: "true"
effects:
  - { action: go, fluent: A, condition: B }
  - { action: go, fluent: A, sign: "-", condition: ~B }
  - { action: drop, fluent: B, sign: "-" }
"""


def test_inductive_subset_drops_and_rechecks(tmp_path):
    """A is preserved only while B holds; drop makes B false, so B goes first and
    then A, rechecked without B."""
    path = tmp_path / "flags.yaml"
    path.write_text(TWO_FLAGS)
    theory = load_theory(path, strict=True)
    a, b = SuppressedPredicateFluent("A", ()), SuppressedPredicateFluent("B", ())
    kept, dropped = inductive_subset(theory, [a, b])
    assert kept == []
    assert [(x.formula, x.action, x.status) for x in dropped] == [(b, "drop", SAT), (a, "go", SAT)]
    assert dropped[0].structure.holds(b)     # a state where drop falsifies B


def test_inductive_subset_keeps_what_every_action_preserves():
    low, _, _ = jam()
    x = Var("x", DOOR)
    exclusive = Forall((x,), Not(And((SuppressedPredicateFluent("Open", (x,)),
                                      SuppressedPredicateFluent("Jammed", (x,))))))
    closed = Forall((x,), Not(SuppressedPredicateFluent("Open", (x,))))
    kept, dropped = inductive_subset(low, [exclusive, closed], background=[reaction_closure(low)])
    assert kept == [exclusive]
    assert [(x.formula, x.action) for x in dropped] == [(closed, "kick")]


TWO_SORTS = """
theory: two_sorts
sorts: [T, L]
default_sort: L
actions:
  - { name: a, params: [t:T] }
fluents:
  - { name: P, params: [l] }
  - { name: Q, params: [t:T] }
preconditions:
  a: "true"
effects: []
initial: []
"""


def test_a_free_variable_outside_the_universe_of_its_sort_gets_an_object(tmp_path):
    # Z3 gives no universe for a sort that its model never mentions, yet a free
    # variable of that sort has a value: it becomes an object, like a constant
    from sitkit.smt.encoder import Z3Encoder
    from sitkit.smt.session import structure_of
    path = tmp_path / "two_sorts.yaml"
    path.write_text(TWO_SORTS)
    theory = load_theory(path)
    t, l = Var("t", Sort("T")), Var("l", Sort("L"))
    encoder = Z3Encoder(theory)
    encoder.encode(SuppressedPredicateFluent("Q", (t,)))
    solver = z3.Solver()
    solver.add(encoder.encode(SuppressedPredicateFluent("P", (l,))))
    assert solver.check() == z3.sat
    structure = structure_of(solver.model(), encoder)
    assert structure.env[t] in structure.objects["T"]
    assert structure.holds(SuppressedPredicateFluent("P", (l,)), {l: structure.env[l]})


def test_a_structure_that_cannot_be_read_is_unknown(monkeypatch):
    low, _, _ = jam()
    door = Var("d", DOOR)

    def broken(*args, **kw):
        raise KeyError("no such element")
    monkeypatch.setattr(session_module, "structure_of", broken)
    answer = Session(low).check(SuppressedPredicateFluent("Open", (door,)))
    assert answer.status == UNKNOWN
    assert "cannot be read" in answer.reason
