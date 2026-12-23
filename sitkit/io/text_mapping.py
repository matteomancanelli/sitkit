"""Refinement mappings written in text: the notation of the abstraction corpus.

A file has sections ``Types``, ``Predicates`` and ``Actions``. Each entry is
``m(Name(x, y)) = body`` and may continue on the following lines. In
``Actions``, ``ma(A(x)) = ...`` gives the agent program and ``ms(A(x)) = ...``
(or ``ms(A(x), r) = ...``, one per reaction ``r`` of the HL action) the system
program; ``m(A(x)) = ...`` gives one program for both. Bodies are formulas
(``Types``, ``Predicates``) or programs (``Actions``) in SitKit's syntax, with
the corpus spellings accepted too: ``\\land``, ``\\lor``, ``\\lnot``,
``\\exists``, ``\\forall``, ``\\pi`` and their Unicode symbols; names are
matched without case against ``names`` and hyphens become underscores. A bound
variable written without a sort gets the sort of the first argument where it
occurs, from ``arg_sorts``. A variable named ``s`` (the situation variable)
becomes ``s_``.

The result is the data of a YAML mapping block (``fluents``, ``actions``,
``agent_actions``, ``system_actions``) plus ``types``, with the position of
every character, so that :func:`sitkit.io.loader.load_mapping` checks it and
reports errors at their place in the text file. ``types`` is not a key of a
mapping block: the caller uses it (to relate the types of the two levels) and
removes it before loading.

Tolerated for the corpus, and documented: lines before the first section that
start with ``Mapping``, label lines in brackets (``[Disjunction]``), comments
starting with ``#`` or ``%``, and everything after a line of ten or more
``-`` (drafts kept in some files). Anything else outside an entry is an error.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .located import Located
from .loader import LoadError
from .parsing.lexer import KEYWORDS

__all__ = ["read_text_mapping", "parse_text_mapping", "theory_names"]

_SECTIONS = {"types": "types", "predicates": "fluents", "fluents": "fluents",
             "actions": "actions", "action": "actions"}
_HEAD = re.compile(r"(m|ma|ms)\(\s*([A-Za-z_][\w-]*)\s*(?:\(([^()]*)\))?\s*(?:,\s*([A-Za-z_]\w*)\s*)?\)\s*=")
_TOKEN = re.compile(
    r"\\land|\\lor|\\lnot|\\neg|\\exists|\\forall|\\pi|[∧∨¬∃∀π]|\?[A-Za-z][\w-]*|"
    r"[A-Za-z_][\w-]*|<->|->|!=|\s+|.", re.S)
_SPELL = {"\\land": "&", "∧": "&", "\\lor": "|", "∨": "|", "\\lnot": "~", "\\neg": "~", "¬": "~",
          "\\exists": "exists ", "∃": "exists ", "\\forall": "forall ", "∀": "forall ",
          "\\pi": "pi ", "π": "pi "}
_BINDERS = ("exists", "forall", "pi")


def theory_names(*theories) -> List[str]:
    """The names of the symbols of ``theories``, to resolve a text mapping."""
    out = []
    for t in theories:
        out += list(t.actions) + list(t.fluents) + list(getattr(t, "functional_fluents", {}))
        out += list(getattr(t, "predicates", {})) + list(getattr(t, "constants", {}))
        for consts in getattr(t, "reactions", {}).values():
            out += [c.name for c in consts]
    return out


def read_text_mapping(path: str | Path, *, names: Iterable[str] = (),
                      arg_sorts: Mapping[str, Sequence[str]] = {}) -> Located:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise LoadError(f"cannot read the file: {exc.strerror}", file=str(path)) from None
    return parse_text_mapping(text, file=str(path), names=names, arg_sorts=arg_sorts)


class _Out:
    """Text with the source position of each character."""

    def __init__(self):
        self.text, self.pos = [], []

    def add(self, s: str, where: Tuple[int, int]):
        self.text.append(s)
        self.pos.extend([where] * len(s))

    def value(self) -> str:
        return "".join(self.text)


def parse_text_mapping(text: str, *, file: str | None = None, names: Iterable[str] = (),
                       arg_sorts: Mapping[str, Sequence[str]] = {}) -> Located:
    canon: Dict[str, str] = {}
    for n in names:
        canon.setdefault(n.lower(), n)
    exact = set(names)
    canon.update({f"\0{n}": n for n in exact})
    entries: List[dict] = []
    section: Optional[str] = None
    current: Optional[dict] = None

    def err(message, line, column=1):
        return LoadError(message, file=file, line=line, column=column)

    for line_no, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if re.match(r"^-{10,}", stripped):
            break
        if not stripped or stripped.startswith(("#", "%")):
            continue
        heading = _SECTIONS.get(stripped.rstrip(":").strip().lower())
        if heading:
            section, current = heading, None
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            continue
        if section is None and stripped.lower().startswith("mapping"):
            continue
        indent = len(raw) - len(raw.lstrip())
        match = _HEAD.match(stripped)
        if match:
            if section is None:
                raise err("a mapping entry before any section (Types, Predicates or Actions)",
                          line_no, indent + 1)
            kind, name, params, reaction = match.groups()
            if kind != "m" and section != "actions":
                raise err(f"{kind}(...) is only for actions", line_no, indent + 1)
            if reaction and kind != "ms":
                raise err("only ms(...) names a reaction", line_no, indent + 1)
            current = {"section": section, "kind": kind, "name": name,
                       "params": [p.strip() for p in (params or "").split(",") if p.strip()],
                       "reaction": reaction, "line": line_no, "column": indent + 1,
                       "body": [(stripped[match.end():], line_no, indent + match.end() + 1)]}
            entries.append(current)
            continue
        if current is not None:
            current["body"].append((stripped, line_no, indent + 1))
            continue
        if stripped.startswith(("m(", "ma(", "ms(")):
            raise err("malformed mapping head: expected m(Name(x, ...)) = ...", line_no, indent + 1)
        raise err(f"unexpected text outside a mapping entry: {stripped[:40]!r}", line_no, indent + 1)

    data: Dict[str, dict] = {}
    spans: Dict[tuple, list] = {}
    key_spans: Dict[tuple, Tuple[int, int]] = {}
    for e in entries:
        head_name = _canonical(e["name"], canon)
        params = [_variable(p, canon) for p in e["params"]]
        head = f"{head_name}({', '.join(params)})" if params else head_name
        out = _Out()
        first = True
        for chunk, line, column in e["body"]:
            if not first:
                out.add(" ", (line, column))
            first = False
            for m in _TOKEN.finditer(chunk):
                tok, where = m.group(), (line, column + m.start())
                if tok in _SPELL:
                    out.add(_SPELL[tok], where)
                elif re.match(r"\??[A-Za-z_]", tok):
                    out.add(_canonical(tok.lstrip("?"), canon), where)
                elif tok.isspace():
                    if not out.value().endswith(" "):
                        out.add(" ", where)
                else:
                    out.add(tok, where)
        body = out.value().strip()
        lead = len(out.value()) - len(out.value().lstrip())
        positions = out.pos[lead:lead + len(body)]
        if not body:
            raise err(f"the entry of {e['name']} has no body", e["line"], e["column"])
        body, positions = _annotate(body, positions, arg_sorts, set(e["params"]) & {"s", "S0"})
        if e["section"] == "actions":
            key = {"m": "actions", "ma": "agent_actions", "ms": "system_actions"}[e["kind"]]
        else:
            key = e["section"]
        block = data.setdefault(key, {})
        if e["kind"] == "ms" and e["reaction"]:
            inner = block.setdefault(head, {})
            if not isinstance(inner, dict) or e["reaction"] in inner:
                raise err(f"a second ms entry for {head}, reaction {e['reaction']}", e["line"],
                          e["column"])
            inner[e["reaction"]] = body
            path = (key, head, e["reaction"])
        else:
            if head in block:
                raise err(f"a second entry for {head}", e["line"], e["column"])
            block[head] = body
            path = (key, head)
        spans[path] = positions
        key_spans[path[:2]] = (e["line"], e["column"])
    for head in data.get("actions", {}):
        if head in data.get("agent_actions", {}) or head in data.get("system_actions", {}):
            raise LoadError(f"{head} has both m(...) and ma/ms(...) entries", file=file)
    return Located(data, file, text, spans=spans, key_spans=key_spans)


def _canonical(name: str, canon: Dict[str, str]) -> str:
    ident = name.replace("-", "_")
    if ident in canon.values():
        return ident
    return canon.get(ident.lower(), canon.get(name.lower(), ident))


def _variable(name: str, canon: Dict[str, str]) -> str:
    ident = _canonical(name.lstrip("?"), canon)
    return ident + "_" if ident in ("s", "S0") else ident


def _annotate(body: str, positions: list, arg_sorts: Mapping[str, Sequence[str]], variables=frozenset()):
    """Rename the variable ``s`` and add ``:Sort`` to bound variables written without one.

    ``s`` (or ``S0``) is a variable when it is a parameter of the head
    (``variables``) or bound in the body; otherwise it is a symbol, such as a
    proposition named ``s``, and is kept."""
    tokens = [(m.group(), m.start()) for m in re.finditer(r"[A-Za-z_]\w*|\S", body)]
    variables = set(variables)
    for i, (tok, _) in enumerate(tokens):
        if tok in _BINDERS:
            for name, _ in itertools.takewhile(lambda t: t[0] != ".", tokens[i + 1:]):
                if name in ("s", "S0"):
                    variables.add(name)
    # Rename s -> s_ where it is a variable (not followed by '(').
    out, pos, last = [], [], 0
    insert: Dict[int, str] = {}
    renames = set()
    for i, (tok, start) in enumerate(tokens):
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        if tok in variables and nxt != "(":
            renames.add(start + len(tok))
    # Bound variables without sort.
    for i, (tok, start) in enumerate(tokens):
        if tok not in _BINDERS:
            continue
        j = i + 1
        bound = []
        while j < len(tokens) and re.match(r"[A-Za-z_]", tokens[j][0]):
            var, vstart = tokens[j]
            has_sort = j + 1 < len(tokens) and tokens[j + 1][0] == ":"
            if has_sort:
                j += 3
            else:
                bound.append((var, vstart + len(var)))
                j += 1
            if j < len(tokens) and tokens[j][0] == ",":
                j += 1
                continue
            break
        for var, end in bound:
            sort = _sort_of(var, tokens[j:], arg_sorts)
            if sort:
                insert[end] = f":{sort}"
    for start_end in sorted(set(insert) | renames):
        out.append(body[last:start_end])
        pos.extend(positions[last:start_end])
        anchor = positions[start_end - 1] if start_end else positions[0]
        if start_end in renames:
            out.append("_")
            pos.append(anchor)
        if start_end in insert:
            out.append(insert[start_end])
            pos.extend([anchor] * len(insert[start_end]))
        last = start_end
    out.append(body[last:])
    pos.extend(positions[last:])
    return "".join(out), pos


def _sort_of(var: str, tokens, arg_sorts) -> Optional[str]:
    """The sort of the first argument position of a known symbol where ``var`` occurs."""
    stack = []
    for i, (tok, _) in enumerate(tokens):
        if tok == "(":
            prev = tokens[i - 1][0] if i else ""
            stack.append([prev, 0])
        elif tok == ")":
            if stack:
                stack.pop()
        elif tok == ",":
            if stack:
                stack[-1][1] += 1
        elif tok == var and stack:
            symbol, index = stack[-1]
            sorts = arg_sorts.get(symbol)
            if sorts and index < len(sorts):
                return sorts[index]
    return None
