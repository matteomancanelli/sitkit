"""Instances: the objects and the complete initial state of one problem.

An instance gives the objects of each sort, the atoms that are true in the
initial situation (fluents and rigid predicates alike, closed world: an atom not
listed is false) and, optionally, a goal. In YAML::

    objects: {Board: [b1], Memory: [n1, n2]}
    init: [AvailB(b1), AvailM(n1), AvailM(n2), Compat(b1, n1), Compat(b1, n2)]
    goal: ~AvailM(n1)            # optional, a formula over the objects

Object names are identifiers and are used as constants in the goal. The
constants of the theory are objects of their sort without being listed, and the
reactions of an NDBAT are the objects of the sort ``Reaction``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from ..io.loader import LoadError, _Input
from ..io.parsing.lexer import NO_NUMBERS, ParseError
from ..io.parsing.formula_parser import parse_formula
from ..io.parsing.signature import Signature
from ..sitcalc.finite import holds
from ..sitcalc.formulas import Formula
from ..sitcalc.terms import NUMBER, Const, Sort

__all__ = ["Instance", "load_instance", "instance_to_dict", "dump_instance", "instance_objects",
           "violated_axioms"]

_ATOM = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Instance:
    objects: Dict[str, Tuple[str, ...]]          # sort name -> object names, as listed
    atoms: frozenset                             # true atoms (name, arg1, ..., argn)
    goal: Optional[Formula] = None
    hl_goal: Optional[Formula] = None            # a goal for the high level, over the same objects
    goal_text: Optional[str] = field(default=None, compare=False)
    hl_goal_text: Optional[str] = field(default=None, compare=False)
    file: Optional[str] = field(default=None, compare=False)


def instance_objects(theory, instance: Instance) -> Dict[str, List[str]]:
    """The objects of each sort: those listed, the constants of the theory, and
    the reactions (sort ``Reaction``) of an NDBAT."""
    objects = {sort: list(names) for sort, names in instance.objects.items()}
    for const in theory.constants.values():
        names = objects.setdefault(const.sort.name, [])
        if const.name not in names:
            names.append(const.name)
    for const in getattr(theory, "reaction_constants", lambda: {})().values():
        names = objects.setdefault(const.sort.name, [])
        if const.name not in names:
            names.append(const.name)
    for sort in theory.sorts:
        objects.setdefault(sort, [])
    return objects


def _signature(theory, instance_objects_: Dict[str, List[str]]) -> Signature:
    sig = Signature.from_theory(theory)
    constants = dict(sig.constants)
    for sort, names in instance_objects_.items():
        for name in names:
            constants.setdefault(name, Const(name, sig.sorts.get(sort, Sort(sort))))
    sig.constants = constants
    return sig


def load_instance(source, theory, *, high=None) -> Instance:
    """Read an instance of ``theory`` (a file, a dict or a Located). ``high``, if
    given, is the high-level theory that ``hl_goal`` is written in.

    Raises :class:`~sitkit.io.loader.LoadError` with the position of the error."""
    inp = _Input(source)
    if isinstance(inp.data, dict) and True in inp.data:
        spelled = next((k for k in getattr(inp.src, "keys", {}) if len(k) == 1 and str(k[0]).lower()
                        in ("true", "yes", "on", "y")), ("true",))
        raise inp.error(spelled, "YAML reads this key as a boolean: the true atoms go under init",
                        key=True)
    inp.keys((), inp.data, {"objects"}, {"init", "goal", "hl_goal"}, strict=True)
    raw = inp.data["objects"]
    if not isinstance(raw, dict):
        raise inp.error(("objects",), "expected a mapping from sorts to lists of objects")
    objects: Dict[str, Tuple[str, ...]] = {}
    sort_of: Dict[str, str] = {}
    for sort, names in raw.items():
        path = ("objects", sort)
        if sort not in theory.sorts:
            raise inp.error(path, f"{NO_NUMBERS}: the sort {sort}" if sort == NUMBER.name
                            else f"unknown sort {sort!r}", key=True)
        if not isinstance(names, list):
            raise inp.error(path, "expected a list of objects")
        for i, name in enumerate(names):
            name = str(name)
            if not _NAME.match(name):
                raise inp.error(path + (i,), f"an object name must be an identifier, got {name!r}")
            if name in sort_of or name in theory.constants:
                raise inp.error(path + (i,), f"object {name!r} is declared twice")
            sort_of[name] = sort
        objects[sort] = tuple(str(n) for n in names)
    for const in theory.constants.values():
        sort_of[const.name] = const.sort.name
    symbols = {**{n: f.arg_sorts for n, f in theory.fluents.items()}, **theory.predicates}
    atoms = set()
    for i, text in enumerate(inp.section("init", list, [])):
        path = ("init", i)
        match = _ATOM.match(str(text))
        if not match:
            raise inp.error(path, f"expected an atom such as P(a, b), got {text!r}")
        name, args = match.group(1), match.group(2)
        args = tuple(a.strip() for a in args.split(",")) if args and args.strip() else ()
        if name not in symbols:
            raise inp.error(path, f"unknown fluent or predicate {name!r}")
        sorts = symbols[name]
        if len(args) != len(sorts):
            raise inp.error(path, f"{name} takes {len(sorts)} arguments, got {len(args)}")
        for arg, sort in zip(args, sorts):
            if arg not in sort_of:
                raise inp.error(path, f"unknown object {arg!r}")
            if sort_of[arg] != sort.name:
                raise inp.error(path, f"{arg} is a {sort_of[arg]}, {name} expects a {sort.name}")
        atoms.add((name, *args))
    instance = Instance(objects, frozenset(atoms), file=inp.src.file)
    for key, level in (("goal", theory), ("hl_goal", high)):
        if key not in inp.data:
            continue
        if level is None:
            raise inp.error((key,), "a goal for the high level needs the high-level theory")
        text = inp.text((key,), inp.data[key])
        sig = _signature(level, instance_objects(level, instance))
        try:
            formula = parse_formula(text, sig, {})
        except ParseError as exc:
            raise inp.error((key,), str(exc), exc.offset) from None
        setattr(instance, key, formula)
        setattr(instance, key + "_text", text)
    return instance


def instance_to_dict(instance: Instance) -> dict:
    data = {"objects": {sort: list(names) for sort, names in instance.objects.items()},
            "init": [f"{a[0]}({', '.join(a[1:])})" if len(a) > 1 else f"{a[0]}()"
                     for a in sorted(instance.atoms)]}
    if instance.goal_text is not None:
        data["goal"] = instance.goal_text
    if instance.hl_goal_text is not None:
        data["hl_goal"] = instance.hl_goal_text
    return data


def dump_instance(instance: Instance, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(instance_to_dict(instance), sort_keys=False, width=100),
                          encoding="utf-8")


def violated_axioms(theory, instance: Instance) -> List[Tuple[str, Formula]]:
    """The initial and typing axioms of ``theory`` that the initial state of
    ``instance`` violates, as ``("initial" | "typing", axiom)``."""
    objects = instance_objects(theory, instance)
    out = []
    for kind, axioms in (("typing", theory.typing_axioms), ("initial", theory.initial_axioms)):
        for axiom in axioms:
            if not holds(axiom, objects, instance.atoms):
                out.append((kind, axiom))
    return out
