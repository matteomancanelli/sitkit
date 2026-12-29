"""Translate a lifted PDDL domain into a basic action theory (or an NDBAT).

The translation builds the same data as a YAML theory and loads it with
:func:`sitkit.io.loader.load_theory`, so a PDDL domain and a YAML file give the
same kind of object, checked in the same way. :func:`domain_to_data` returns
that data, and :func:`sitkit.io.serialize` can write it back as YAML.

The semantics:

* **Sorts.** Each type belongs to a sort (:func:`sitkit.pddl.types.type_components`).
  Inside a sort, the types of the domain that are not the whole sort are rigid
  unary predicates named after the type. A parameter of such a type adds the
  guard ``t(x)`` to the precondition; a ``forall`` variable adds it to the
  condition of its effects.
* **Typing axioms** (YAML key ``typing``), kept apart from the initial axioms:
  inclusion of a type in its parent, disjointness of sibling types, the
  top types covering their sort, ``P(x1, ..., xn) -> t1(x1) & ...`` for every
  predicate whose arguments have such types, and ``t(c)`` for a constant.
* **Fluents and rigids.** A predicate that some action adds or deletes is a
  fluent; the others are rigid predicates, unless named in ``fluents`` (a type
  named there makes its predicate a fluent: a level that has a type the other
  level lacks defines it through the mapping).
* **Effects.** An atom both added and deleted is added: the successor state
  axiom is ``F(x, do(a, s)) == g+ | (F(x, s) & ~g-)``. Conditions of ``when``
  are evaluated in the situation before the action, as in every effect axiom.
* **Constants** become object constants (unique names are part of every
  solver query). Problem objects are not part of the theory.
* **oneof.** An action whose effect has ``(oneof B1 ... Bk)`` gets a last
  parameter ``e:Reaction`` with reactions ``r1 ... rk``; its agent precondition
  is the PDDL precondition, and the effects of branch ``i`` have the condition
  ``e = ri``.

Names: hyphens become underscores; a name that is not then an identifier, or
that two symbols share, is an error. Variables lose their ``?``, and a variable
named like a keyword, a symbol or the situation variable ``s`` gets a ``_``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from sitkit.io.loader import load_theory
from sitkit.io.parsing.lexer import KEYWORDS

from .lifted import LiftedDomain, LiftedProblem, PDDLInputError
from .types import type_components

__all__ = ["domain_to_theory", "domain_to_data", "identifier", "TypeInfo", "initial_state",
           "problem_to_instance_data"]

_IDENT_OK = __import__("re").compile(r"[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_VARS = set(KEYWORDS) | {"s", "S0"}


def identifier(spelling: str) -> str:
    """The identifier of a PDDL name: hyphens become underscores."""
    return spelling.replace("-", "_")


class TypeInfo:
    """Sorts and type predicates of one domain, given the sort of each type key.

    A type is a rigid unary predicate unless it is the whole sort. It is the
    whole sort when it is the only top type of the domain in that sort, the
    domain covers the sort, and no ``partner`` domain gives a type of that name
    a predicate (a type shared by two levels is one predicate). A domain covers
    a sort when its objects are all the objects (``universe``, the low level),
    or when every type of the sort is a type of the domain or, in a partner, a
    subtype of one of its top types (``sorts`` may list types of other domains:
    a high level that lacks some describes only part of the sort). Top types
    with predicates cover their sort only in a domain that covers it.

    ``predicate`` gives the predicate of each type that has one; ``whole`` gives the
    sort of each other type, under the identifier of the type."""

    def __init__(self, domain: LiftedDomain, sorts: Dict[str, str], partners=(), universe=True,
                 _shared=True):
        self.domain, self.sorts = domain, sorts
        keys = self._keys(domain, sorts)
        self.keys = keys
        self.by_sort: Dict[str, List[str]] = {}
        for k in keys:
            self.by_sort.setdefault(self.sort(k), []).append(k)
        self.roots: Dict[str, List[str]] = {
            sort: [k for k in members if self.parent(k) is None] for sort, members in self.by_sort.items()}
        self.complete = {}
        for sort, members in self.by_sort.items():
            roots = self.roots[sort]
            self.complete[sort] = universe or all(
                k in members or any(k in other.types and set(roots) & set(other.ancestors(k))
                                    for other in partners)
                for k, v in sorts.items() if v == sort)
        shared = set()
        for other in partners if _shared else ():
            shared |= TypeInfo(other, sorts, (domain,), not universe, _shared=False).predicate.keys()
        self.predicate: Dict[str, str] = {}     # type key -> predicate identifier
        for sort, members in self.by_sort.items():
            roots = self.roots[sort]
            whole = roots[0] if self.complete[sort] and len(roots) == 1 else None
            for k in members:
                if k != whole or k in shared:
                    self.predicate[k] = identifier(self.spelling(k))
        self.whole: Dict[str, str] = {
            identifier(self.spelling(k)): self.sort(k) for k in keys if k not in self.predicate}

    @staticmethod
    def _keys(domain, sorts):
        keys = list(domain.types)
        if "object" in sorts and any(t == "object" for t in TypeInfo._used(domain)):
            keys.append("object")
        return keys

    @staticmethod
    def _used(d):
        for p in d.predicates.values():
            yield from (t for _, t in p.params)
        for a in d.actions.values():
            yield from (t for _, t in a.params)
            yield from (t for e in a.effects for _, t in e.vars)
        yield from (t for _, t in d.constants.values())

    def sort(self, type_key: str) -> str:
        if type_key not in self.sorts:
            raise PDDLInputError(f"type {type_key} has no sort", file=self.domain.file)
        return self.sorts[type_key]

    def spelling(self, type_key: str) -> str:
        return "object" if type_key == "object" else self.domain.types[type_key].name

    def parent(self, type_key: str) -> Optional[str]:
        """The parent type inside the domain, ``None`` for a top type."""
        if type_key == "object":
            return None
        parent = self.domain.types[type_key].parent
        if parent == "object" and "object" not in self.keys:
            return None
        return parent

    def guard(self, type_key: str, var: str) -> Optional[str]:
        pred = self.predicate.get(type_key)
        return f"{pred}({var})" if pred else None

    def axioms(self) -> List[str]:
        out = []
        for k in self.keys:
            pred = self.predicate.get(k)
            parent = self.parent(k)
            if pred and parent and parent in self.predicate:
                out.append(f"forall x:{self.sort(k)}. {pred}(x) -> {self.predicate[parent]}(x)")
        for sort, members in self.by_sort.items():
            groups: Dict[Optional[str], List[str]] = {}
            for k in members:
                groups.setdefault(self.parent(k), []).append(k)
            for siblings in groups.values():
                preds = [self.predicate[k] for k in siblings if k in self.predicate]
                for i, a in enumerate(preds):
                    for b in preds[i + 1:]:
                        out.append(f"forall x:{sort}. ~({a}(x) & {b}(x))")
            roots = self.roots[sort]
            if self.complete[sort] and all(r in self.predicate for r in roots):
                out.append(f"forall x:{sort}. " + " | ".join(f"{self.predicate[r]}(x)" for r in roots))
        return out


class _Names:
    def __init__(self, domain: LiftedDomain, info: TypeInfo):
        self.domain = domain
        self.symbols: Dict[str, str] = {}
        owner: Dict[str, str] = {}

        def claim(ident: str, what: str, offset=None):
            if not _IDENT_OK.match(ident) or ident in KEYWORDS:
                raise domain.error(f"{what} is not usable as a name in a theory", offset)
            if ident in owner and owner[ident] != what:
                raise domain.error(f"{what} and {owner[ident]} have the same name {ident!r} in a "
                                   "theory (actions, predicates, types and constants need distinct "
                                   "names; hyphens become underscores)", offset)
            owner[ident] = what

        for key, pred in info.predicate.items():
            decl = domain.types.get(key)
            claim(pred, f"type {info.spelling(key)}", decl.offset if decl else None)
        for key, decl in domain.predicates.items():
            claim(identifier(decl.name), f"predicate {decl.name}", decl.offset)
        for key, decl in domain.actions.items():
            claim(identifier(decl.name), f"action {decl.name}", decl.offset)
        for key, (spelling, _) in domain.constants.items():
            claim(identifier(spelling), f"constant {spelling}")
        self.taken = set(owner)

    def pred(self, key: str) -> str:
        return identifier(self.domain.predicates[key].name)

    def const(self, key: str) -> str:
        return identifier(self.domain.constants[key][0])

    def variables(self, keys: Iterable[str], used: Optional[set] = None) -> Dict[str, str]:
        out, used = {}, set(used or ())
        for key in keys:
            name = identifier(key.lstrip("?"))
            while name in _RESERVED_VARS or name in self.taken or name in used:
                name += "_"
            out[key] = name
            used.add(name)
        return out


def _fmt(tree, names: _Names, var: Dict[str, str]) -> str:
    def term(k):
        return var[k] if k.startswith("?") else names.const(k)

    def go(f, top=False):
        tag = f[0]
        if tag == "atom":
            args = ", ".join(term(a) for a in f[2])
            return f"{names.pred(f[1])}({args})" if f[2] else f"{names.pred(f[1])}()"
        if tag == "=":
            return f"{term(f[1])} = {term(f[2])}"
        if tag == "not":
            inner = go(f[1])
            return f"~({inner})" if f[1][0] == "=" else f"~{inner}"
        parts = [go(p) for p in f[1]]
        if not parts:
            return "true" if tag == "and" else "false"
        if len(parts) == 1:
            return parts[0]
        joined = (" & " if tag == "and" else " | ").join(
            f"({p})" if (" | " in p or " & " in p) else p for p in parts)
        return joined if top else f"({joined})"
    return go(tree, top=True)


def _conj(parts: List[str]) -> str:
    parts = [p for p in parts if p and p != "true"]
    if not parts:
        return "true"
    return " & ".join(f"({p})" if " | " in p else p for p in parts)


def domain_to_data(domain: LiftedDomain, *, sorts: Optional[Dict[str, str]] = None,
                   fluents: Iterable[str] = (), name: Optional[str] = None,
                   partners: Iterable[LiftedDomain] = (), universe: bool = True) -> dict:
    """The YAML-shaped data of :func:`domain_to_theory`."""
    sorts = sorts if sorts is not None else type_components(domain)
    info = TypeInfo(domain, sorts, tuple(partners), universe)
    names = _Names(domain, info)
    forced = {f.lower() for f in fluents}
    changed = domain.changed_predicates() | {k for k in domain.predicates if k in forced}
    type_fluents = {k for k in info.predicate if k in forced and k not in domain.predicates}
    unknown = forced - set(domain.predicates) - type_fluents
    if unknown:
        raise PDDLInputError(f"no predicate {sorted(unknown)[0]} to make a fluent", file=domain.file)

    sort_names = sorted({info.sort(k) for k in info.keys} or {"Object"})
    data: dict = {"theory": identifier(name or domain.name), "sorts": sort_names,
                  "default_sort": sort_names[0]}

    def sort_of(type_key):
        return info.sort(type_key) if info.keys else "Object"

    def params_of(params, var):
        return [f"{var[v]}:{sort_of(t)}" for v, t in params]

    def guards(params, var):
        return [g for v, t in params if (g := info.guard(t, var[v]))]

    rigid, fluent = [], []
    for key, pred in info.predicate.items():
        (fluent if key in type_fluents else rigid).append({"name": pred, "params": [f"x:{info.sort(key)}"]})
    typing = info.axioms()
    for key, decl in domain.predicates.items():
        var = {v: f"x{i}" for i, (v, _) in enumerate(decl.params, 1)}
        entry = {"name": names.pred(key), "params": params_of(decl.params, var)}
        (fluent if key in changed else rigid).append(entry)
        gs = guards(decl.params, var)
        if gs:
            head = f"{names.pred(key)}({', '.join(var[v] for v, _ in decl.params)})"
            quant = ", ".join(params_of(decl.params, var))
            typing.append(f"forall {quant}. {head} -> {_conj(gs)}")
    constants = []
    for key, (spelling, type_key) in domain.constants.items():
        constants.append({"name": names.const(key), "sort": sort_of(type_key)})
        g = info.guard(type_key, names.const(key))
        if g:
            typing.append(g)
    if constants:
        data["constants"] = constants
    if rigid:
        data["predicates"] = rigid
    data["actions"], data["fluents"] = [], fluent
    data["preconditions"], data["effects"] = {}, []
    agent = {}
    for key, act in domain.actions.items():
        var = names.variables([v for v, _ in act.params])
        aname = identifier(act.name)
        entry = {"name": aname, "params": params_of(act.params, var)}
        pre = _conj(guards(act.params, var) + [_fmt(act.precondition, names, var)])
        reaction = None
        if act.branches:
            reaction = names.variables(["?e"], used=set(var.values()))["?e"]
            entry["params"].append(f"{reaction}:Reaction")
            entry["reactions"] = [f"r{i}" for i in range(1, act.branches + 1)]
            agent[aname] = pre
        data["actions"].append(entry)
        data["preconditions"][aname] = pre
        fresh = 0
        for eff in act.effects:
            evar = {**var, **names.variables([v for v, _ in eff.vars], used=set(var.values()))}
            decl = domain.predicates[eff.atom[0]]
            head, conds, used = [], [], set()
            for arg, (_, ptype) in zip(eff.atom[1], decl.params):
                if arg.startswith("?") and arg not in used:
                    head.append(evar[arg])
                    used.add(arg)
                    continue
                fresh += 1
                v = f"v{fresh}"
                while v in evar.values() or v in names.taken:
                    fresh += 1
                    v = f"v{fresh}"
                head.append(v)
                conds.append(f"{v} = {evar[arg] if arg.startswith('?') else names.const(arg)}")
            in_head = {a for a in eff.atom[1] if a.startswith("?")}
            extra = [(v, t) for v, t in eff.vars if v not in in_head]
            conds = guards(eff.vars, evar) + conds
            if eff.condition is not None:
                conds.append(_fmt(eff.condition, names, evar))
            if eff.branch is not None:
                conds.append(f"{reaction} = r{eff.branch}")
            item = {"action": aname, "fluent": f"{names.pred(eff.atom[0])}({', '.join(head)})"}
            if not eff.positive:
                item["sign"] = "-"
            cond = _conj(conds)
            if cond != "true":
                item["condition"] = cond
            if extra:
                item["vars"] = params_of(extra, evar)
            data["effects"].append(item)
    if agent:
        data["agent_preconditions"] = agent
    if typing:
        data["typing"] = typing
    return data


def domain_to_theory(domain: LiftedDomain, *, sorts: Optional[Dict[str, str]] = None,
                     fluents: Iterable[str] = (), name: Optional[str] = None,
                     partners: Iterable[LiftedDomain] = (), universe: bool = True):
    """The theory of ``domain``: a BAT, or an NDBAT if some action has ``oneof``.

    ``sorts`` gives the sort of each type key (default: the components of the
    domain alone); ``fluents`` names predicates, or types with a predicate, to
    keep as fluents even if no action changes them; ``partners`` are the
    domains that share the sorts; ``universe`` is false for a level whose
    objects are some of the objects of another (see :class:`TypeInfo`)."""
    return load_theory(domain_to_data(domain, sorts=sorts, fluents=fluents, name=name,
                                      partners=partners, universe=universe), strict=True)


def initial_state(domain: LiftedDomain, problem: LiftedProblem, *, sorts: Optional[Dict[str, str]] = None,
                  partners: Iterable[LiftedDomain] = (), universe: bool = True):
    """The initial state of ``problem`` in the names of :func:`domain_to_theory`
    (same ``sorts``, ``partners`` and ``universe``): the objects of each sort and
    the true atoms, type predicates included, as :func:`sitkit.sitcalc.finite.holds`
    takes them. Objects and constants keep their spelling."""
    sorts = sorts if sorts is not None else type_components(domain)
    info = TypeInfo(domain, sorts, tuple(partners), universe)
    names = {**{k: identifier(sp) for k, (sp, _) in domain.constants.items()},
             **{k: sp for k, (sp, _) in problem.objects.items()}}
    typed = {**domain.constants, **problem.objects}
    objects: Dict[str, List[str]] = {}
    atoms = set()
    for key, (_, type_key) in typed.items():
        objects.setdefault(info.sort(type_key) if info.keys else "Object", []).append(names[key])
        for t, pred in info.predicate.items():
            if t == "object" or domain.subtype(type_key, t):
                atoms.add((pred, names[key]))
    for pred, args in problem.init:
        atoms.add((identifier(domain.predicates[pred].name), *(names[a] for a in args)))
    return objects, atoms


def problem_to_instance_data(domain: LiftedDomain, problem: LiftedProblem, *,
                             sorts: Optional[Dict[str, str]] = None,
                             partners: Iterable[LiftedDomain] = (), universe: bool = True,
                             goal_key: str = "goal",
                             object_names: Optional[Dict[str, str]] = None) -> Tuple[dict, Dict[str, str]]:
    """The instance of ``problem``, as data for :func:`sitkit.ground.load_instance`
    over the theory of :func:`domain_to_theory` (same ``sorts``, ``partners`` and
    ``universe``), and the name of each object.

    Objects get identifiers (hyphens become underscores; a name already used by
    a symbol of the theory gets ``_``). The true atoms include the type
    predicates; the goal, under ``goal_key``, is in the same names. The objects of
    the domain's constants are the constants of the theory and are not listed.
    ``object_names`` fixes the names of some objects (by key), e.g. those another
    level gave them."""
    sorts = sorts if sorts is not None else type_components(domain)
    info = TypeInfo(domain, sorts, tuple(partners), universe)
    names = _Names(domain, info)
    taken = set(names.taken) | set(KEYWORDS) | {"s", "S0"}
    fixed = dict(object_names or {})
    object_names = {}
    used = set(fixed.values())
    for key, (spelling, _) in problem.objects.items():
        if key in fixed:
            object_names[key] = fixed[key]
            continue
        name = identifier(spelling)
        while name in taken or name in used:
            name += "_"
        if not _IDENT_OK.match(name):
            raise PDDLInputError(f"object {spelling} is not usable as a name in a theory", file=problem.file)
        object_names[key] = name
        used.add(name)
    term_names = {**{k: names.const(k) for k in domain.constants}, **object_names}
    objects: Dict[str, List[str]] = {}
    atoms = set()
    for key, (_, type_key) in {**domain.constants, **problem.objects}.items():
        if key in problem.objects:
            objects.setdefault(info.sort(type_key) if info.keys else "Object", []).append(term_names[key])
        for t, pred in info.predicate.items():
            if t == "object" or domain.subtype(type_key, t):
                atoms.add((pred, term_names[key]))
    for pred, args in problem.init:
        atoms.add((identifier(domain.predicates[pred].name), *(term_names[a] for a in args)))

    def go(f):
        tag = f[0]
        if tag == "atom":
            return f"{names.pred(f[1])}({', '.join(term_names[a] for a in f[2])})"
        if tag == "=":
            return f"{term_names[f[1]]} = {term_names[f[2]]}"
        if tag == "not":
            return f"~({go(f[1])})"
        parts = [go(p) for p in f[1]]
        if not parts:
            return "true" if tag == "and" else "false"
        return "(" + (" & " if tag == "and" else " | ").join(parts) + ")"

    data = {"objects": objects,
            "init": [f"{a[0]}({', '.join(a[1:])})" for a in sorted(atoms)],
            goal_key: go(problem.goal)}
    return data, object_names
