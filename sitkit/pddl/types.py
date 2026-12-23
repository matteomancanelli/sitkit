"""From PDDL types to sorts.

Every connected component of the type graph becomes one sort. The graph has an
edge from each type to its parent, for every domain given; types with the same
name in two domains are the same type; ``links`` adds further edges (for
instance from a mapping that defines one type by others). ``object`` is a node
only where it is used as the type of an argument, a parameter or a constant: it
then joins every type into one sort. Untyped domains have the single sort
``Object``.

A sort is named after the top types of its component, capitalised (``room`` ->
``Room``, ``bread-portion`` -> ``Bread_portion``), joined by ``_`` in
alphabetical order when there are several.
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

from .lifted import LiftedDomain

__all__ = ["type_components", "sort_name", "uses_object"]


def sort_name(type_spelling: str) -> str:
    name = type_spelling.replace("-", "_")
    return name[:1].upper() + name[1:]


def uses_object(domain: LiftedDomain) -> bool:
    """Is ``object`` the type of some argument, parameter or constant?"""
    typed = [t for p in domain.predicates.values() for _, t in p.params]
    for a in domain.actions.values():
        typed += [t for _, t in a.params]
        typed += [t for e in a.effects for _, t in e.vars]
    typed += [t for _, t in domain.constants.values()]
    return "object" in typed or not domain.types


def type_components(*domains: LiftedDomain,
                    links: Iterable[Tuple[str, str]] = ()) -> Dict[str, str]:
    """The sort name of every type key of ``domains`` (``object`` included when used)."""
    parent: Dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    spelling: Dict[str, str] = {}
    children_of_object = set()
    is_child = set()
    for d in domains:
        for key, decl in d.types.items():
            spelling.setdefault(key, decl.name)
            find(key)
            if decl.parent == "object":
                children_of_object.add(key)
            else:
                union(key, decl.parent)
                is_child.add(key)
        if uses_object(d):
            spelling.setdefault("object", "object")
            find("object")
            for key in d.types:
                union(key, "object")
    for a, b in links:
        union(a.lower(), b.lower())
    components: Dict[str, list] = {}
    for key in parent:
        components.setdefault(find(key), []).append(key)
    out: Dict[str, str] = {}
    for members in components.values():
        if "object" in members:
            name = "Object"
        else:
            tops = sorted({spelling[k] for k in members if k not in is_child} or
                          {spelling[k] for k in members})
            name = "_".join(sort_name(t) for t in tops)
        for key in members:
            out[key] = name
    return out
