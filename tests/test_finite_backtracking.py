"""finite.holds evaluates quantifiers by backtracking: it must agree with plain
enumeration of every combination, on random formulas and states."""
import random
from itertools import product
from sitkit.sitcalc.finite import holds
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.terms import Var, Const, Sort
A, B = Sort("A"), Sort("B")
VARS = [Var("x", A), Var("y", A), Var("z", B), Var("w", B)]
CONSTS = [Const("a1", A), Const("b1", B)]
def naive(f, objs, atoms, env):
    h = lambda g, e=env: naive(g, objs, atoms, e)
    val = lambda t: env[t] if isinstance(t, Var) else t.name
    if isinstance(f, Top): return True
    if isinstance(f, Bottom): return False
    if isinstance(f, Predicate): return (f.name, *map(val, f.args)) in atoms
    if isinstance(f, Eq): return val(f.left) == val(f.right)
    if isinstance(f, Not): return not h(f.body)
    if isinstance(f, And): return all(map(h, f.parts))
    if isinstance(f, Or): return any(map(h, f.parts))
    if isinstance(f, Implies): return (not h(f.left)) or h(f.right)
    if isinstance(f, Iff): return h(f.left) == h(f.right)
    vals = [naive(f.body, objs, atoms, {**env, **dict(zip(f.vars, c))}) for c in product(*[objs[v.sort.name] for v in f.vars])]
    return all(vals) if isinstance(f, Forall) else any(vals)
def term(rng, s, bound):
    opts = [v for v in bound if v.sort == s] + [c for c in CONSTS if c.sort == s]
    return rng.choice(opts)
def form(rng, bound, d):
    k = rng.random()
    if d == 0 or k < .25:
        r = rng.random()
        if r < .4:
            x = term(rng, A, bound); return Predicate("P", (x,))
        if r < .7:
            return Predicate("R", (term(rng, A, bound), term(rng, B, bound)))
        s = rng.choice([A, B]); return Eq(term(rng, s, bound), term(rng, s, bound))
    if k < .4: return Not(form(rng, bound, d-1))
    if k < .55: return And(tuple(form(rng, bound, d-1) for _ in range(rng.randint(2, 4))))
    if k < .7: return Or(tuple(form(rng, bound, d-1) for _ in range(rng.randint(2, 3))))
    if k < .75: return Implies(form(rng, bound, d-1), form(rng, bound, d-1))
    if k < .78: return Iff(form(rng, bound, d-1), form(rng, bound, d-1))
    vs = tuple(rng.sample(VARS, rng.randint(1, 3)))
    nb = bound | set(vs)
    Q = Exists if rng.random() < .5 else Forall
    return Q(vs, form(rng, nb, d-1))


def test_backtracking_agrees_with_enumeration():
    rng = random.Random(1)
    for _ in range(3000):
        objs = {"A": ["a1"] + [f"a{i}" for i in range(2, rng.randint(2, 4))],
                "B": ["b1"] + [f"b{i}" for i in range(2, rng.randint(2, 4))]}
        atoms = ({("P", a) for a in objs["A"] if rng.random() < .5}
                 | {("R", a, b) for a in objs["A"] for b in objs["B"] if rng.random() < .4})
        env = {VARS[0]: rng.choice(objs["A"]), VARS[2]: rng.choice(objs["B"])}
        f = form(rng, {VARS[0], VARS[2]}, 4)
        assert holds(f, objs, atoms, env) == naive(f, objs, atoms, env), f


def test_a_long_existential_conjunction_is_fast():
    # ten variables over ten objects: 10^10 combinations by enumeration
    xs = [Var(f"x{i}", A) for i in range(10)]
    objs = {"A": [f"a{i}" for i in range(1, 11)], "B": ["b1"]}
    chain = [Predicate("R", (xs[i], Const("b1", B))) for i in range(10)]
    chain += [Eq(xs[i], xs[i + 1]) for i in range(9)] + [Predicate("P", (xs[9],))]
    atoms = {("R", a, "b1") for a in objs["A"]} | {("P", "a7")}
    assert holds(Exists(tuple(xs), And(tuple(chain))), objs, atoms)
    assert not holds(Exists(tuple(xs), And(tuple(chain[:-1] + [Not(Predicate("R", (xs[0], Const("b1", B))))]))),
                     objs, atoms)
