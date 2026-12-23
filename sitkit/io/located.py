"""YAML with positions: where each value of a file is, for error messages.

:func:`read_yaml` returns a :class:`Located`: the plain data that ``yaml.safe_load``
would give, plus the line and column of every key and value, addressed by its
path (a tuple of keys and list indices). :meth:`Located.where` also locates a
character offset *inside* a string value, such as the token of a formula where a
parse error was found. A plain ``dict`` can be wrapped too, without positions,
so the same code serves files and data built in memory.

Lines and columns are 1-based.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

__all__ = ["YAMLError", "Located", "read_yaml", "located", "field_name"]

Path_ = Tuple[Any, ...]


class YAMLError(ValueError):
    """A file that is not valid YAML, or that repeats a key, with its position."""

    def __init__(self, message: str, file: str | None, line: int | None, column: int | None):
        super().__init__(message)
        self.message, self.file, self.line, self.column = message, file, line, column


def field_name(path: Path_) -> str:
    """``("effects", 2, "condition")`` -> ``effects[2].condition``."""
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


@dataclass
class Located:
    data: Any
    file: str | None = None
    text: str | None = None
    values: Dict[Path_, yaml.Node] = field(default_factory=dict)
    keys: Dict[Path_, yaml.Node] = field(default_factory=dict)
    # For data read from other formats (such as a text mapping): the line and
    # column of every character of a string value, and the position of a key.
    spans: Dict[Path_, list] = field(default_factory=dict)
    key_spans: Dict[Path_, Tuple[int, int]] = field(default_factory=dict)

    def get(self, path: Path_, default: Any = None) -> Any:
        """The value at ``path``, or ``default`` if a step is missing."""
        value = self.data
        for part in path:
            try:
                value = value[part]
            except (KeyError, IndexError, TypeError):
                return default
        return value

    def where(self, path: Path_, offset: int | None = None,
              key: bool = False) -> Tuple[int | None, int | None]:
        """Line and column of the value at ``path`` (of its key, with ``key``).

        With ``offset``, the position of that character of a string value. When
        ``path`` has no position, the nearest enclosing value that has one."""
        if self.spans or self.key_spans:
            if not key and self.spans.get(path):
                chars = self.spans[path]
                return chars[min(offset or 0, len(chars) - 1)]
            for cut in range(len(path), -1, -1):
                sub_path = path[:cut]
                if sub_path in self.key_spans:
                    return self.key_spans[sub_path]
                if self.spans.get(sub_path):
                    return self.spans[sub_path][0]
            return None, None
        nodes = self.keys if key else self.values
        node = nodes.get(path)
        if node is None:
            for cut in range(len(path) - 1, -1, -1):
                node = self.values.get(path[:cut])
                if node is not None:
                    offset = None
                    break
        if node is None:
            return None, None
        if offset is not None and isinstance(node, yaml.ScalarNode):
            return self._inside(node, offset)
        return node.start_mark.line + 1, node.start_mark.column + 1

    def _inside(self, node: yaml.ScalarNode, offset: int) -> Tuple[int, int]:
        start = node.start_mark
        if node.style in ("|", ">"):
            # A block scalar: the text starts on the line after the header.
            lines = self.text[start.index:node.end_mark.index].split("\n")[1:]
            return _walk(lines, start.line + 1, offset)
        lines = self.text[start.index:node.end_mark.index].split("\n")
        quote = 1 if node.style in ("'", '"') else 0
        if len(lines) == 1:
            return start.line + 1, start.column + 1 + quote + offset
        first = len(lines[0]) - quote
        if offset < first:
            return start.line + 1, start.column + 1 + quote + offset
        line, column = _walk(lines[1:], start.line + 1, offset - first - 1)
        return line, column


def _walk(lines: list[str], first_line: int, offset: int) -> Tuple[int, int]:
    """Position of character ``offset`` of the folded text of ``lines``: each line
    without its indentation, joined by one character."""
    for i, raw in enumerate(lines):
        stripped = raw.lstrip()
        indent = len(raw) - len(stripped)
        if offset <= len(stripped) or i == len(lines) - 1:
            return first_line + i + 1, indent + offset + 1
        offset -= len(stripped) + 1
    return first_line + 1, 1


def located(source: "str | Path | dict | Located") -> Located:
    """A :class:`Located` for a file name, a dict (no positions) or a Located."""
    if isinstance(source, Located):
        return source
    if isinstance(source, dict):
        return Located(source)
    return read_yaml(source)


def read_yaml(path: str | Path) -> Located:
    text = Path(path).read_text(encoding="utf-8")
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return Located({}, str(path), text)
        values: Dict[Path_, yaml.Node] = {}
        keys: Dict[Path_, yaml.Node] = {}
        _index(node, (), values, keys, str(path))
        data = loader.construct_document(node)
    except yaml.MarkedYAMLError as exc:
        mark = exc.problem_mark or exc.context_mark
        line = mark.line + 1 if mark else None
        column = mark.column + 1 if mark else None
        raise YAMLError(f"not valid YAML: {exc.problem or exc}", str(path), line, column) from None
    finally:
        loader.dispose()
    return Located(data, str(path), text, values, keys)


def _index(node: yaml.Node, path: Path_, values, keys, file: str) -> None:
    values[path] = node
    if isinstance(node, yaml.MappingNode):
        seen = set()
        for key_node, value_node in node.value:
            key = key_node.value
            if key in seen:
                raise YAMLError(f"duplicate key {key!r}", file,
                                key_node.start_mark.line + 1, key_node.start_mark.column + 1)
            seen.add(key)
            keys[path + (key,)] = key_node
            _index(value_node, path + (key,), values, keys, file)
    elif isinstance(node, yaml.SequenceNode):
        for i, item in enumerate(node.value):
            _index(item, path + (i,), values, keys, file)
