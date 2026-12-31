"""Candidate invariants of a theory: universal clauses, existential conjunctions
and clauses with one existential conjunction, enumerated up to renaming.

A **term** is ``("x", sort, i)`` (a universal variable), ``("y", sort, i)`` (an
existential variable) or ``("c", sort, name)`` (a constant: of the theory, or an
object of an instance). A **literal** is ``(positive, symbol, args)``; the symbol
``"="`` is equality, with its two arguments in sorted order. A :class:`Candidate`
is one of

* ``forall``: ``forall x. l1 | ... | lk`` (a clause);
* ``exists``: ``exists y. l1 & ... & lr``;
* ``forall_exists``: ``forall x. (l1 | ... | lk | exists y. d1 & ... & dr)``.

The enumerations give one candidate per class of renaming of the variables (sort
by sort), with no tautology or contradiction, at least one fluent literal, and
equality only where it cannot be removed (positive in a clause, negative in an
existential conjunction). Clauses and existential conjunctions are also
condensed: none is equivalent to one with fewer literals.

``k`` bounds the literals of a clause, ``n`` the variables, ``r`` the literals of
an existential conjunction and ``m`` its variables. For a clause, ``a``
**subsumes** ``b`` when some substitution of the variables of ``a`` (by variables
of ``b`` or constants) maps its literals into those of ``b``; then ``a`` implies
``b``. Two literals of ``a`` may have the same image, so ``a`` may be the longer one:
``R(x, y) | R(y, x)`` subsumes ``R(x, x)``. The **weakenings** of a clause are the clauses one step weaker: one more
literal, or two variables identified, or a variable replaced by a constant.
Every clause of the language that ``a`` subsumes is reached from ``a`` by
weakenings (Ind on the subsumption-minimal clauses, weakening those it drops,
gives the same invariant as Ind on all of them).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations, product
from time import perf_counter
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .finite import DeadlineReached
from .formulas import And, Eq, Exists, Forall, Formula, Not, Or, Predicate, SuppressedPredicateFluent
from .terms import Const, Sort, Var

__all__ = ["EQ", "Vocabulary", "Candidate", "clauses", "existentials", "forall_exists", "subsumes",
           "minimal", "weakenings", "condense", "canonical_clause"]

EQ = "="
_SKIP = ("Reaction", "Number")


@dataclass(frozen=True)
class Vocabulary:
    """The symbols of the candidates: name -> (argument sorts, is a fluent), and the
    constants by sort."""
    symbols: Mapping[str, Tuple[Tuple[str, ...], bool]]
    constants: Mapping[str, Tuple[str, ...]]

    @staticmethod
    def of(theory, objects: Optional[Mapping[str, Sequence[str]]] = None) -> "Vocabulary":
        """The fluents and rigid predicates of ``theory``, its constants and, when
        given, the ``objects`` of an instance as more constants."""
        symbols = {n: (tuple(s.name for s in f.arg_sorts), True) for n, f in theory.fluents.items()}
        symbols.update({n: (tuple(s.name for s in ss), False)
                        for n, ss in getattr(theory, "predicates", {}).items()})
        symbols = {n: v for n, v in symbols.items() if not set(v[0]) & set(_SKIP)}
        constants: Dict[str, list] = {}
        for c in getattr(theory, "constants", {}).values():
            constants.setdefault(c.sort.name, []).append(c.name)
        for sort, names in (objects or {}).items():
            for name in names:
                if name not in constants.setdefault(sort, []):
                    constants[sort].append(name)
        return Vocabulary(dict(sorted(symbols.items())),
                          {s: tuple(sorted(v)) for s, v in sorted(constants.items()) if s not in _SKIP})

    @property
    def sorts(self) -> List[str]:
        names = {s for ss, _ in self.symbols.values() for s in ss}
        return sorted(names)

    def is_fluent(self, symbol: str) -> bool:
        return symbol != EQ and self.symbols[symbol][1]


@dataclass(frozen=True)
class Candidate:
    """A candidate invariant (see the module). ``universal`` are the literals of
    the clause part, ``existential`` those of the conjunction."""
    kind: str
    universal: Tuple[tuple, ...] = ()
    existential: Tuple[tuple, ...] = ()

    def variables(self, kind: str) -> List[tuple]:
        return sorted({t for _, _, args in self.universal + self.existential for t in args if t[0] == kind})

    def size(self) -> int:
        return len(self.universal) + len(self.existential)

    def formula(self, theory) -> Formula:
        """The closed formula, with variables ``x1, x2, ...`` and ``y1, y2, ...``."""
        names = {}
        for kind in ("x", "y"):
            for i, t in enumerate(self.variables(kind), 1):
                names[t] = Var(f"{kind}{i}", _sort(theory, t[1]))
        lit = lambda l: _literal(l, theory, names)
        xs = tuple(names[t] for t in self.variables("x"))
        ys = tuple(names[t] for t in self.variables("y"))
        if self.kind == "forall":
            return _forall(xs, _or([lit(l) for l in self.universal]))
        if self.kind == "exists":
            return _exists(ys, _and([lit(l) for l in self.existential]))
        d = _exists(ys, _and([lit(l) for l in self.existential]))
        return _forall(xs, _or([lit(l) for l in self.universal] + [d]))


def _sort(theory, name: str) -> Sort:
    sorts = getattr(theory, "sorts", {}) or {}
    return sorts.get(name, Sort(name))


def _literal(l, theory, names) -> Formula:
    positive, symbol, args = l
    terms = tuple(names[t] if t[0] != "c" else Const(t[2], _sort(theory, t[1])) for t in args)
    if symbol == EQ:
        f = Eq(*terms)
    elif symbol in theory.fluents:
        f = SuppressedPredicateFluent(symbol, terms)
    else:
        f = Predicate(symbol, terms)
    return f if positive else Not(f)


def _or(parts):
    return parts[0] if len(parts) == 1 else Or(tuple(parts))


def _and(parts):
    return parts[0] if len(parts) == 1 else And(tuple(parts))


def _forall(xs, body):
    return Forall(xs, body) if xs else body


def _exists(ys, body):
    return Exists(ys, body) if ys else body


# --- literals, renamings, substitutions --------------------------------------------

def _norm(l) -> tuple:
    positive, symbol, args = l
    if symbol == EQ:
        args = tuple(sorted(args))
    return (positive, symbol, args)


def _apply(lits, theta) -> tuple:
    return tuple(_norm((p, s, tuple(theta.get(a, a) for a in args))) for p, s, args in lits)


def _by_sort(terms) -> Dict[str, list]:
    out: Dict[str, list] = {}
    for t in terms:
        out.setdefault(t[1], []).append(t)
    return out


def _renamings(variables) -> Iterator[dict]:
    """Permutations of ``variables`` that keep their kind and sort."""
    groups = {(k, s): sorted(v for v in variables if v[0] == k and v[1] == s) for k, s in
              {(v[0], v[1]) for v in variables}}
    keys = sorted(groups)
    for perms in product(*(permutations(groups[k]) for k in keys)):
        yield {old: new for k, p in zip(keys, perms) for old, new in zip(groups[k], p)}


def _variables(lits) -> List[tuple]:
    return sorted({t for _, _, args in lits for t in args if t[0] != "c"})


def _tautology(lits) -> bool:
    keys = {}
    for p, s, args in lits:
        if s == EQ and args[0] == args[1]:
            return True
        if keys.get((s, args), p) != p:
            return True
        keys[(s, args)] = p
    return False


def _contradiction(lits) -> bool:
    return _tautology([(not p, s, a) for p, s, a in lits])


def _canonical(lits) -> tuple:
    lits = tuple(sorted(set(_norm(l) for l in lits)))
    variables = _variables(lits)
    if not variables:
        return lits
    return min(tuple(sorted(_apply(lits, theta))) for theta in _renamings(variables))


def _renumber(lits) -> tuple:
    """Variables renumbered 0, 1, ... in each kind and sort, then canonical."""
    out = {}
    for kind in ("x", "y"):
        for sort, vs in sorted(_by_sort([v for v in _variables(lits) if v[0] == kind]).items()):
            for i, v in enumerate(vs):
                out[v] = (kind, sort, i)
    return _canonical(_apply(lits, out))


def _maps_down(variables, constants, injective_ok=False) -> Iterator[dict]:
    """Substitutions of ``variables`` by variables of the same kind and sort or by
    constants of their sort that are not renamings."""
    choices = [[w for w in variables if w[0] == v[0] and w[1] == v[1]] +
               [("c", v[1], c) for c in constants.get(v[1], ())] for v in variables]
    for image in product(*choices):
        theta = dict(zip(variables, image))
        if injective_ok or len(set(image)) < len(image) or any(t[0] == "c" for t in image):
            yield theta


def _condensable(lits, constants) -> bool:
    s = set(lits)
    for theta in _maps_down(_variables(lits), constants):
        image = set(_apply(lits, theta))
        if _tautology(image):
            continue
        if image < s:
            return True
    return False


def condense(lits, constants) -> tuple:
    """A clause (or conjunction) equivalent to ``lits`` with no equivalent smaller
    one, canonical."""
    lits = _renumber(lits)
    changed = True
    while changed:
        changed = False
        s = set(lits)
        for theta in _maps_down(_variables(lits), constants):
            image = set(_apply(lits, theta))
            if not _tautology(image) and image < s:
                lits = _renumber(tuple(image))
                changed = True
                break
    return lits


def canonical_clause(lits) -> tuple:
    return _renumber(lits)


# --- enumeration --------------------------------------------------------------------

def _pools(sorts, n, kind) -> Iterator[list]:
    for size in range(0, n + 1):
        for counts in product(range(size + 1), repeat=len(sorts)):
            if sum(counts) == size:
                yield [(kind, s, i) for s, c in zip(sorts, counts) for i in range(c)]


def _atoms(vocab: Vocabulary, terms) -> List[tuple]:
    groups = _by_sort(terms)
    out = []
    for name, (sorts, _) in vocab.symbols.items():
        for args in product(*(groups.get(s, []) for s in sorts)):
            out.append((name, tuple(args)))
    return out


def _literals(vocab: Vocabulary, pool, eq_positive: bool, need=()) -> List[tuple]:
    """Literals over ``pool`` and the constants; with ``need``, only those that
    mention a term of ``need``."""
    consts = [("c", s, c) for s, cs in vocab.constants.items() for c in cs]
    terms = list(pool) + consts
    lits = [(p, name, args) for name, args in _atoms(vocab, terms) for p in (True, False)]
    for sort, ts in _by_sort(terms).items():
        for a, b in combinations(ts, 2):
            if a[0] == "c" and b[0] == "c":
                continue
            lits.append(_norm((eq_positive, EQ, (a, b))))
    if need:
        need = set(need)
        lits = [l for l in lits if set(l[2]) & need]
    return lits


def _enumerate(vocab: Vocabulary, k: int, n: int, eq_positive: bool, kind: str,
               limit: Optional[int], deadline: Optional[float] = None) -> Tuple[List[tuple], bool]:
    seen, out = set(), []
    for pool in _pools(vocab.sorts, n, kind):
        lits = _literals(vocab, pool, eq_positive)
        for size in range(1, k + 1):
            for combo in combinations(lits, size):
                if deadline is not None and perf_counter() > deadline:
                    return out, False
                if set(_variables(combo)) != set(pool):
                    continue
                if not any(vocab.is_fluent(s) for _, s, _ in combo):
                    continue
                if _tautology(combo):
                    continue
                c = _canonical(combo)
                if c in seen:
                    continue
                seen.add(c)
                if _condensable(c, vocab.constants):
                    continue
                out.append(c)
                if limit is not None and len(out) >= limit:
                    return out, False
    return out, True


def clauses(vocab: Vocabulary, k: int, n: int, *, limit: Optional[int] = None,
            deadline: Optional[float] = None) -> Tuple[List[Candidate], bool]:
    """``L_forall(k, n)``: ``(candidates, complete)``; ``complete`` is false when
    ``limit`` (candidates) or ``deadline`` (a ``time.perf_counter()`` value) stopped
    the enumeration."""
    out, complete = _enumerate(vocab, k, n, True, "x", limit, deadline)
    return [Candidate("forall", c) for c in out], complete


def existentials(vocab: Vocabulary, r: int, n: int, *, limit: Optional[int] = None,
                 deadline: Optional[float] = None) -> Tuple[List[Candidate], bool]:
    """``L_exists(r, n)``: closed existential conjunctions (negations of clauses)."""
    out, complete = _enumerate(vocab, r, n, True, "y", limit, deadline)
    return [Candidate("exists", (), _canonical([(not p, s, a) for p, s, a in c])) for c in out], complete


def forall_exists(vocab: Vocabulary, k: int, n: int, r: int, m: int, *,
                  limit: Optional[int] = None,
                  deadline: Optional[float] = None) -> Tuple[List[Candidate], bool]:
    """``forall x. (C | exists y. D)``: ``C`` at most ``k`` literals, ``1..n``
    universal variables, ``D`` a conjunction of ``1..r`` literals that each mention
    an existential variable, exactly ``m`` existential variables."""
    sorts = vocab.sorts
    seen, out = set(), []
    for xs in _pools(sorts, n, "x"):
        if not xs:
            continue
        cl = _literals(vocab, xs, True)
        for ys in _pools(sorts, m, "y"):
            if len(ys) != m:
                continue
            dl = [l for l in _literals(vocab, xs + ys, False, need=ys)]
            for kc in range(0, k + 1):
                for cc in combinations(cl, kc):
                    if _tautology(cc):
                        continue
                    for rd in range(1, r + 1):
                        for dd in combinations(dl, rd):
                            if deadline is not None and perf_counter() > deadline:
                                return out, False
                            if set(_variables(cc + dd)) != set(xs + ys):
                                continue
                            if not any(vocab.is_fluent(s) for _, s, _ in cc + dd):
                                continue
                            if _contradiction(dd):
                                continue
                            key = min((tuple(sorted(_apply(cc, t))), tuple(sorted(_apply(dd, t))))
                                      for t in _renamings(xs + ys))
                            if key in seen:
                                continue
                            seen.add(key)
                            out.append(Candidate("forall_exists", key[0], key[1]))
                            if limit is not None and len(out) >= limit:
                                return out, False
    return out, True


# --- subsumption and weakening -------------------------------------------------------

def subsumes(a: Candidate, b: Candidate, constants: Mapping[str, Sequence[str]] = {}) -> bool:
    """Clause ``a`` subsumes clause ``b`` (so ``a`` implies ``b``)."""
    target = set(b.universal)
    # not the lengths: a substitution may send two literals of a to the same one
    if not {l[:2] for l in a.universal} <= {l[:2] for l in target}:
        return False
    va = _variables(a.universal)
    vb = _variables(b.universal)
    choices = [[w for w in vb if w[1] == v[1]] + [("c", v[1], c) for c in constants.get(v[1], ())] for v in va]
    for image in product(*choices):
        if set(_apply(a.universal, dict(zip(va, image)))) <= target:
            return True
    return False


def minimal(candidates: Iterable[Candidate], constants: Mapping[str, Sequence[str]] = {}, *,
            deadline: Optional[float] = None) -> List[Candidate]:
    """The clauses that no other clause of ``candidates`` subsumes (one of each
    group of equivalent ones), in a fixed order: by length, then by number of
    variables. A clause may be subsumed by one that comes later, longer than it, so
    those already kept are looked at again when a clause joins them.

    The time is quadratic in the number of clauses. After ``deadline`` (a
    ``time.perf_counter()`` value) it raises :class:`sitkit.sitcalc.finite.DeadlineReached`: the
    clauses kept so far are not the answer."""
    out: List[Candidate] = []
    for c in sorted(candidates, key=lambda c: (len(c.universal), -len(_variables(c.universal)), c.universal)):
        if deadline is not None and perf_counter() > deadline:
            raise DeadlineReached
        if any(subsumes(d, c, constants) for d in out):
            continue
        out = [d for d in out if not subsumes(c, d, constants)]
        out.append(c)
    return out


def weakenings(c: Candidate, vocab: Vocabulary, k: int, n: int) -> List[Candidate]:
    """The clauses one step weaker than ``c`` within ``L_forall(k, n)``: one more
    literal (over the variables of ``c``, a new variable, and the constants), two
    variables of a sort identified, or a variable replaced by a constant. Each is
    condensed; tautologies are left out."""
    lits = c.universal
    variables = _variables(lits)
    out = set()
    if len(lits) < k:
        free = n - len(variables)
        for extra in _pools(vocab.sorts, free, "new"):
            # new variables, numbered after those of their sort
            new = []
            for sort, group in sorted(_by_sort(extra).items()):
                top = 1 + max([v[2] for v in variables if v[1] == sort], default=-1)
                new += [("x", sort, top + j) for j in range(len(group))]
            for l in _literals(vocab, variables + new, True, need=new):
                if new and not set(new) <= set(l[2]):
                    continue
                d = lits + (l,)
                if _tautology(d):
                    continue
                out.add(condense(d, vocab.constants))
    for theta in _maps_down(variables, vocab.constants):
        if sum(1 for v, w in theta.items() if v != w) != 1:
            continue                       # one identification at a time
        d = _apply(lits, theta)
        if _tautology(d):
            continue
        out.add(condense(d, vocab.constants))
    return [Candidate("forall", d) for d in sorted(out)
            if len(d) <= k and len(_variables(d)) <= n and any(vocab.is_fluent(s) for _, s, _ in d)
            and d != _renumber(lits)]
