"""Candidate invariants: enumeration up to renaming, subsumption and weakening,
evaluation on sets of states, embeddings, and Houdini relative to transitions."""

import itertools
import random

import pytest

from sitkit.ground.stateset import StateSet
from sitkit.io.printing import pp_formula
from sitkit.io.loader import load_theory
from sitkit.sitcalc import clauses as clauses_module
from sitkit.sitcalc.clauses import (EQ, Candidate, Vocabulary, canonical_clause, clauses, existentials,
                                    forall_exists, minimal, subsumes, weakenings)
from sitkit.sitcalc.finite import DeadlineReached, embeds, holds
from sitkit.sitcalc.primed import match_formula
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.smt.invariants import houdini, theory_actions
from sitkit.smt.session import UNKNOWN, Answer, Session
from sitkit.sitcalc.formulas import Not
from sitkit.sitcalc.primed import prime
from sitkit.sitcalc.terms import SituationVar

GRIPPER = """
theory: gripper
sorts: [Room, Ball, Gripper]
default_sort: Room
actions:
  - { name: move, params: [from, to] }
  - { name: pick, params: [b:Ball, r, g:Gripper] }
  - { name: drop, params: [b:Ball, r, g:Gripper] }
fluents:
  - { name: at_robby, params: [r] }
  - { name: at,       params: [b:Ball, r] }
  - { name: free,     params: [g:Gripper] }
  - { name: carry,    params: [b:Ball, g:Gripper] }
preconditions:
  move: at_robby(from)
  pick: at(b, r) & at_robby(r) & free(g)
  drop: carry(b, g) & at_robby(r)
effects:
  - { action: move, fluent: "at_robby(to)" }
  - { action: move, fluent: "at_robby(from)", sign: "-" }
  - { action: pick, fluent: "carry(b, g)" }
  - { action: pick, fluent: "at(b, r)", sign: "-" }
  - { action: pick, fluent: "free(g)", sign: "-" }
  - { action: drop, fluent: "at(b, r)" }
  - { action: drop, fluent: "free(g)" }
  - { action: drop, fluent: "carry(b, g)", sign: "-" }
initial:
  - forall g:Gripper. free(g)
  - forall b:Ball, g:Gripper. ~carry(b, g)
  - exists r. at_robby(r)
"""

KITCHEN = """
theory: kitchen
sorts: [Tray, Place]
default_sort: Tray
constants:
  - { name: kitchen, sort: Place }
actions:
  - { name: move, params: [t, p:Place] }
fluents:
  - { name: at, params: [t, p:Place] }
preconditions:
  move: true
effects:
  - { action: move, fluent: "at(t, p)" }
initial:
  - forall t. at(t, kitchen)
"""


def _load(tmp_path, text, name="theory.yaml"):
    path = tmp_path / name
    path.write_text(text)
    return load_theory(path, strict=True)


@pytest.fixture
def gripper(tmp_path):
    return _load(tmp_path, GRIPPER)


@pytest.fixture
def kitchen(tmp_path):
    return _load(tmp_path, KITCHEN, "kitchen.yaml")


def _vars(c):
    return sorted({t for _, _, args in c.universal + c.existential for t in args if t[0] != "c"})


# --- enumeration -----------------------------------------------------------------------

def test_clauses_are_canonical_distinct_and_with_a_fluent(gripper):
    v = Vocabulary.of(gripper)
    cs, complete = clauses(v, 3, 3)
    assert complete and len(cs) == len(set(cs)) == 180
    for c in cs:
        assert canonical_clause(c.universal) == c.universal
        assert any(s != EQ and v.symbols[s][1] for _, s, _ in c.universal)
        assert all(p for p, s, _ in c.universal if s == EQ)          # equality only positive
        assert len(c.universal) <= 3 and len(_vars(c)) <= 3
    # counted with an independent enumeration in the design measurements
    assert [len(clauses(v, k, n)[0]) for k, n in [(1, 1), (2, 2), (2, 3), (3, 2)]] == [4, 26, 70, 32]


def test_existentials_are_negated_clauses(gripper):
    v = Vocabulary.of(gripper)
    es, _ = existentials(v, 2, 2)
    assert len(es) == len(clauses(v, 2, 2)[0]) == 26
    assert all(e.kind == "exists" and not e.universal and e.existential for e in es)
    assert all(not p for e in es for p, s, _ in e.existential if s == EQ)    # only disequality


def test_constants_enter_the_language(kitchen):
    v = Vocabulary.of(kitchen)
    assert v.constants == {"Place": ("kitchen",)}
    cs, _ = clauses(v, 1, 1)
    texts = {str(c.formula(kitchen)) for c in cs}
    assert any("kitchen" in t for t in texts)
    with_objects = Vocabulary.of(kitchen, {"Tray": ["t1"], "Place": ["kitchen", "hall"]})
    assert with_objects.constants == {"Place": ("hall", "kitchen"), "Tray": ("t1",)}
    assert len(clauses(with_objects, 1, 1)[0]) > len(cs)


def test_forall_exists_candidates_mention_their_existential_variables(gripper):
    v = Vocabulary.of(gripper)
    fe, _ = forall_exists(v, 0, 1, 1, 1)
    texts = {str(c.formula(gripper)) for c in fe}
    assert len(fe) == len(texts)
    assert all(all(any(t[0] == "y" for t in args) for _, _, args in c.existential) for c in fe)


# --- subsumption and weakening ---------------------------------------------------------

def test_subsumption_by_substitution(kitchen):
    x0, x1, k = ("x", "Tray", 0), ("x", "Place", 0), ("c", "Place", "kitchen")
    general = Candidate("forall", ((True, "at", (x0, x1)),))
    at_kitchen = Candidate("forall", ((True, "at", (x0, k)),))
    weaker = Candidate("forall", canonical_clause(((True, "at", (x0, x1)), (False, "at", (x0, k)))))
    consts = {"Place": ("kitchen",)}
    assert subsumes(general, at_kitchen, consts) and not subsumes(at_kitchen, general, consts)
    assert subsumes(general, weaker, consts)
    assert minimal([weaker, at_kitchen, general], consts) == [general]


def _subsumes_by_definition(a, b, constants):
    """Some substitution of the variables of ``a`` sends its literals into those of
    ``b``: written from the definition (every substitution, sets of literals, a
    symmetric equality), with none of the code under test."""
    def key(positive, symbol, args):
        return (positive, symbol, frozenset(args) if symbol == EQ else args)

    target = {key(*l) for l in b.universal}
    terms = {t for _, _, args in b.universal for t in args} | {
        ("c", s, c) for s, cs in constants.items() for c in cs}
    names = sorted({t for _, _, args in a.universal for t in args if t[0] != "c"})
    for image in itertools.product(*[[t for t in terms if t[1] == x[1]] for x in names]):
        theta = dict(zip(names, image))
        if all(key(p, s, tuple(theta.get(t, t) for t in args)) in target for p, s, args in a.universal):
            return True
    return False


BINARY = Vocabulary({"R": (("Object", "Object"), True)}, {})
BINARY_AND_CONSTANT = Vocabulary({"R": (("Object", "Object"), True), "P": (("Object",), False)},
                                 {"Object": ("a",)})


def test_a_longer_clause_may_subsume_a_shorter_one():
    # R(x, y) | R(y, x) with y := x is R(x, x)
    x, y = ("x", "Object", 0), ("x", "Object", 1)
    longer = Candidate("forall", ((True, "R", (x, y)), (True, "R", (y, x))))
    shorter = Candidate("forall", ((True, "R", (x, x)),))
    assert subsumes(longer, shorter) and not subsumes(shorter, longer)
    assert minimal([shorter, longer]) == minimal([longer, shorter]) == [longer]


@pytest.mark.parametrize("v,k,n", [(BINARY, 2, 2), (BINARY, 3, 2), (BINARY, 2, 3), (BINARY_AND_CONSTANT, 2, 2)],
                         ids=["R22", "R32", "R23", "RPa22"])
def test_subsumption_and_the_minimal_clauses_agree_with_the_definition(v, k, n):
    cs, complete = clauses(v, k, n)
    assert complete
    rng = random.Random(0)
    pairs = list(itertools.product(cs, cs))
    for a, b in pairs if len(pairs) <= 20000 else rng.sample(pairs, 20000):
        assert subsumes(a, b, v.constants) == _subsumes_by_definition(a, b, v.constants), (a, b)
    pool = rng.sample(cs, min(len(cs), 60))
    kept = minimal(pool, v.constants)
    assert all(any(_subsumes_by_definition(m, c, v.constants) for m in kept) for c in pool)
    assert not any(_subsumes_by_definition(a, b, v.constants) for a in kept for b in kept if a != b)
    # the same clauses whatever the order they come in
    rng.shuffle(pool)
    assert minimal(pool, v.constants) == kept


def test_minimal_stops_at_its_deadline(monkeypatch):
    cs, _ = clauses(BINARY, 2, 3)
    now = [0]

    def clock():
        now[0] += 1
        return now[0]
    monkeypatch.setattr(clauses_module, "perf_counter", clock)
    kept = minimal(cs)
    assert now[0] == 0                       # without a deadline nobody looks at the time
    assert minimal(cs, deadline=len(cs)) == kept
    now[0] = 0
    with pytest.raises(DeadlineReached):
        minimal(cs, deadline=len(cs) - 1)
    now[0] = 0
    with pytest.raises(DeadlineReached):
        minimal(cs, deadline=3)
    assert now[0] == 4


def _closure(start, v, k, n):
    seen, todo = set(start), list(start)
    while todo:
        c = todo.pop()
        for d in weakenings(c, v, k, n):
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return seen


@pytest.mark.parametrize("k,n", [(2, 2), (3, 2), (2, 3)])
def test_weakenings_of_the_minimal_clauses_reach_every_clause(gripper, k, n):
    v = Vocabulary.of(gripper)
    cs, _ = clauses(v, k, n)
    reached = _closure(minimal(cs), v, k, n)
    assert set(cs) <= reached


def test_weakenings_with_constants_reach_every_clause(kitchen):
    v = Vocabulary.of(kitchen, {"Tray": ["t1"], "Place": ["kitchen"]})
    cs, _ = clauses(v, 2, 2)
    assert set(cs) <= _closure(minimal(cs, v.constants), v, 2, 2)


def test_identification_and_new_literals_are_weakenings(gripper):
    v = Vocabulary.of(gripper)
    r0, r1, g0 = ("x", "Room", 0), ("x", "Room", 1), ("x", "Gripper", 0)
    one = Candidate("forall", ((True, "at_robby", (r0,)),))
    two = Candidate("forall", canonical_clause(((True, "at_robby", (r0,)), (True, "at_robby", (r1,)))))
    mixed = Candidate("forall", canonical_clause(((True, "at_robby", (r0,)), (False, "at_robby", (r1,)))))
    # identifying r0 and r1 in at_robby(r0) | ~at_robby(r1) gives a tautology: not a weakening
    assert all(len(_vars(w)) == 2 for w in weakenings(mixed, v, 3, 3) if len(w.universal) == 2)
    # a new literal, possibly with a new variable
    assert Candidate("forall", canonical_clause(((True, "at_robby", (r0,)), (True, "free", (g0,))))) in \
        weakenings(one, v, 2, 2)
    # at_robby(r0) | at_robby(r1) condenses to at_robby(r0): not a weakening of it
    assert two not in weakenings(one, v, 2, 2)
    eq = Candidate("forall", canonical_clause(((True, "at_robby", (r0,)), (True, EQ, (r0, r1)), (False, "at_robby", (r1,)))))
    assert eq in weakenings(mixed, v, 3, 2)


# --- evaluation on sets of states ------------------------------------------------------

def _random_states(rng, objects, symbols, count):
    atoms = [(name, *args) for name, sorts in symbols.items()
             for args in _tuples([objects[s] for s in sorts])]
    return [frozenset(a for a in atoms if rng.random() < 0.4) for _ in range(count)]


def _tuples(pools):
    if not pools:
        return [()]
    return [(x, *rest) for x in pools[0] for rest in _tuples(pools[1:])]


def test_stateset_agrees_with_holds(gripper):
    rng = random.Random(3)
    v = Vocabulary.of(gripper)
    objects = {"Room": ["r1", "r2"], "Ball": ["b1", "b2"], "Gripper": ["g1"]}
    symbols = {n: s for n, (s, _) in v.symbols.items()}
    states = _random_states(rng, objects, symbols, 12)
    sample = StateSet(objects, states)
    cands = clauses(v, 2, 2)[0] + existentials(v, 2, 2)[0] + forall_exists(v, 1, 1, 1, 1)[0]
    for c in cands:
        f = c.formula(gripper)
        expected = [holds(f, objects, s) for s in states]
        mask = sample.true_mask(c)
        assert [(mask >> i) & 1 == 1 for i in range(len(states))] == expected, str(f)
        assert sample.holds_everywhere(c) == all(expected)


def test_stateset_rejects_a_missing_constant(kitchen):
    c = Candidate("forall", ((True, "at", (("x", "Tray", 0), ("c", "Place", "kitchen"))),))
    with pytest.raises(ValueError, match="kitchen"):
        StateSet({"Tray": ["t1"], "Place": ["hall"]}, [frozenset()]).holds_everywhere(c)
    assert StateSet({"Tray": ["t1"], "Place": ["kitchen"]}, [frozenset({("at", "t1", "kitchen")})]).holds_everywhere(c)


# --- embeddings ------------------------------------------------------------------------

def test_embeddings_preserve_atoms_both_ways_and_constants():
    symbols = {"on": ("B", "B"), "clear": ("B",)}
    small = ({"B": ["a", "b"]}, {("on", "a", "b"), ("clear", "a")})
    big = ({"B": ["x", "y", "z"]}, {("on", "y", "z"), ("clear", "y"), ("clear", "x")})
    assert embeds(*small, *big, symbols) == {"a": "y", "b": "z"}
    # induced: clear(b) is false in the small state, so b cannot go to x
    assert embeds({"B": ["b"]}, set(), {"B": ["x"]}, {("clear", "x")}, symbols) is None
    assert embeds({"B": ["k"]}, {("clear", "k")}, {"B": ["k", "x"]}, {("clear", "x")}, symbols, ["k"]) is None
    assert embeds({"B": ["k"]}, {("clear", "k")}, {"B": ["k", "x"]}, {("clear", "k")}, symbols, ["k"]) == {"k": "k"}


# --- Houdini ---------------------------------------------------------------------------

def _transitions(theory):
    match = match_formula(theory)
    out = []
    for a in theory_actions(theory):
        t = suppress_situation(regress_through_program(match, a, SituationVar("s"), theory))
        out.append((a.name, t))
    return out


def test_houdini_keeps_the_inductive_candidates(gripper):
    v = Vocabulary.of(gripper)
    session = Session(gripper)
    cands = clauses(v, 2, 2)[0] + existentials(v, 1, 1)[0]
    formulas = [c.formula(gripper) for c in cands]
    initial = [suppress_situation(a) for a in gripper.initial_axioms]
    out = houdini(session, formulas, _transitions(gripper), initial=initial)
    kept = {pp_formula(formulas[i], gripper.default_sort) for i in out.kept}
    # the robot is somewhere; "every gripper is free" is not preserved by pick
    assert "(exists y1. at_robby(y1))" in kept
    assert "(forall x1:Gripper. free(x1))" not in kept
    assert "(forall x1:Gripper. free(x1))" in {pp_formula(f, gripper.default_sort) for f in formulas}
    assert out.queries < len(formulas) * 3 and not out.had_unknown
    # every kept formula holds initially and is preserved, checked one by one
    for i in out.kept:
        for name, t in _transitions(gripper):
            answer = Session(gripper).check(*[formulas[j] for j in out.kept], t, Not(prime(formulas[i], list(gripper.fluents))))
            assert answer.status == "unsat"


def test_houdini_splits_an_unknown_query(gripper, monkeypatch):
    v = Vocabulary.of(gripper)
    session = Session(gripper)
    cands = clauses(v, 1, 1)[0]
    formulas = [c.formula(gripper) for c in cands]
    real = session.check

    def check(*formulas_):
        # unknown whenever the conclusion has more than one candidate
        goal = formulas_[-1]
        body = goal.body
        if type(body).__name__ == "And" and len(body.parts) > 1:
            return Answer(UNKNOWN, reason="forced")
        return real(*formulas_)
    monkeypatch.setattr(session, "check", check)
    initial = [suppress_situation(a) for a in gripper.initial_axioms]
    out = houdini(session, formulas, _transitions(gripper), initial=initial)
    reference = houdini(Session(gripper), formulas, _transitions(gripper), initial=initial)
    assert sorted(out.kept) == sorted(reference.kept) and not out.had_unknown


def test_houdini_can_stop_at_the_first_drop(gripper):
    v = Vocabulary.of(gripper)
    cands = clauses(v, 2, 2)[0] + existentials(v, 1, 1)[0]
    formulas = [c.formula(gripper) for c in cands]
    initial = [suppress_situation(a) for a in gripper.initial_axioms]
    transitions = _transitions(gripper)
    whole = houdini(Session(gripper), formulas, transitions, initial=initial)
    # one query that drops, then a return: what is left still contains the fixed point
    first = houdini(Session(gripper), formulas, transitions, initial=initial, stop_on_drop=True)
    assert first.dropped and set(whole.kept) <= set(first.kept) < set(range(len(formulas)))
    assert len({where for _, where, _ in first.dropped}) == 1
    # called again on what is left, until nothing is dropped, it reaches the same fixed point
    alive = list(range(len(formulas)))
    while True:
        out = houdini(Session(gripper), [formulas[i] for i in alive], transitions, initial=initial,
                      stop_on_drop=True)
        if not out.dropped:
            break
        alive = [alive[i] for i in out.kept]
    assert sorted(alive) == sorted(whole.kept)


def test_houdini_starts_no_query_after_the_deadline(gripper):
    v = Vocabulary.of(gripper)
    formulas = [c.formula(gripper) for c in clauses(v, 2, 2)[0]]
    initial = [suppress_situation(a) for a in gripper.initial_axioms]
    session = Session(gripper)
    out = houdini(session, formulas, _transitions(gripper), initial=initial, deadline=0.0)
    assert out.stopped and out.queries == 0 and out.kept == list(range(len(formulas)))
    assert not houdini(Session(gripper), formulas, _transitions(gripper), initial=initial).stopped


def test_the_enumerations_stop_at_a_deadline(gripper):
    v = Vocabulary.of(gripper)
    past = 0.0                     # a time.perf_counter() value already gone
    for found, complete in (clauses(v, 3, 3, deadline=past), existentials(v, 2, 2, deadline=past),
                            forall_exists(v, 1, 2, 2, 1, deadline=past)):
        assert not complete and len(found) < 5


def test_a_query_cut_by_the_deadline_drops_no_candidate(gripper, monkeypatch):
    from time import perf_counter
    session = Session(gripper, timeout_ms=60000)
    limits = []

    def unknown(self, *formulas):
        limits.append(self.timeout_ms)
        return Answer(UNKNOWN, reason="timeout")
    monkeypatch.setattr(Session, "check", unknown)
    candidates = [suppress_situation(a) for a in gripper.initial_axioms]
    out = houdini(session, candidates, [], deadline=perf_counter() + 5)
    assert out.stopped and not out.dropped and out.unknown == 0 and out.kept == [0, 1, 2]
    assert limits and limits[0] <= 5000 and session.timeout_ms == 60000
    # with time to spare the unknown is the solver's, and the candidates are dropped
    out = houdini(session, candidates, [], deadline=perf_counter() + 1000)
    assert not out.stopped and out.unknown == 3 and out.kept == []


def _slow_model(monkeypatch, seconds):
    """Reading a model takes ``seconds`` more, as with a large one."""
    import time
    from sitkit.smt import session as module
    read = module.structure_of

    def slow(*args):
        out = read(*args[:3])
        time.sleep(seconds)
        return out
    monkeypatch.setattr(module, "structure_of", slow)


def test_reading_and_checking_a_countermodel_end_at_the_deadline(gripper, monkeypatch):
    from time import perf_counter
    from sitkit.smt.session import LATE, SAT
    formula = suppress_situation(gripper.initial_axioms[0])
    session = Session(gripper)
    assert session.check_by(perf_counter() + 60, formula)[0].status == SAT
    _slow_model(monkeypatch, 0.5)
    answer, shortened = session.check_by(perf_counter() + 0.4, formula)
    assert (answer.status, answer.reason, shortened) == (UNKNOWN, LATE, True)
    # also when the limit of the query is lower than what is left
    session.timeout_ms = 300
    answer, shortened = session.check_by(perf_counter() + 0.4, formula)
    assert (answer.reason, shortened, session.timeout_ms) == (LATE, True, 300)
    assert session.check(formula).status == SAT       # no deadline is left behind


def test_houdini_drops_nothing_for_a_countermodel_that_it_has_no_time_to_check(gripper, monkeypatch):
    from time import perf_counter
    v = Vocabulary.of(gripper)
    formulas = [c.formula(gripper) for c in clauses(v, 1, 2)[0]]
    assert houdini(Session(gripper), formulas, _transitions(gripper), stop_on_drop=True).dropped
    _slow_model(monkeypatch, 0.5)
    out = houdini(Session(gripper), formulas, _transitions(gripper), deadline=perf_counter() + 0.4)
    assert out.stopped and not out.dropped and out.kept == list(range(len(formulas)))


def test_the_evaluation_of_a_formula_ends_at_the_deadline():
    from time import perf_counter
    from sitkit.sitcalc.finite import DeadlineReached, holds
    from sitkit.sitcalc.formulas import Eq, Forall, Or
    from sitkit.sitcalc.terms import Sort, Var
    thing = Sort("Thing")
    xs = tuple(Var(f"x{i}", thing) for i in range(5))
    objects = {"Thing": [f"o{i}" for i in range(4)]}
    formula = Forall(xs, Or((Eq(xs[0], xs[0]), Eq(xs[1], xs[2]))))
    assert holds(formula, objects, ()) and holds(formula, objects, (), deadline=perf_counter() + 60)
    with pytest.raises(DeadlineReached):
        holds(formula, objects, (), deadline=perf_counter() - 1)
