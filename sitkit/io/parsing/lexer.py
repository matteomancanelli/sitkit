"""Tokenizer for the situation-calculus formula / Golog-program surface syntax.

The same token stream feeds both the formula parser and the program parser. We
match multi-character operators before single-character ones, recognize integer
literals (for the NUMBER sort), and keep a small set of keywords. As a sanity
check we reassemble the tokens and compare
against the whitespace-stripped input, so a stray character can't be silently
dropped.
"""

from __future__ import annotations

import re

__all__ = [
    "ParseError", "clearest", "KEYWORDS", "tokenize", "tokenize_spans", "is_identifier", "is_integer",
]


class ParseError(ValueError):
    """Raised on any lexing or parsing failure.

    ``offset`` is the character offset in the parsed text of the token where the
    error was found, or ``None`` when it is not known."""

    def __init__(self, message: str, offset: int | None = None):
        super().__init__(message)
        self.offset = offset


def clearest(first: ParseError, second: ParseError) -> ParseError:
    """The error to report when a text fails in both of its two readings: the one that
    got further, or the first reading when they stop at the same place."""
    return second if (second.offset or 0) > (first.offset or 0) else first


NO_NUMBERS = "numbers are not supported here"


class NumberError(ParseError):
    """A number in a formula or a program over a signature without numbers. It is an
    error in every reading of the text, so the parsers do not try another one."""

    def __init__(self, what: str, offset: int | None = None):
        super().__init__(f"{NO_NUMBERS}: {what}", offset)



# Keywords are matched as whole identifiers (see the alternation below). They are
# returned as ordinary tokens; the parsers branch on their text.
KEYWORDS = frozenset({
    "forall", "exists", "true", "false", "Poss", "do", "nil", "pi",
    "if", "then", "else", "endif", "while", "endwhile",
})

# Order matters: longer operators first so e.g. "<->" is not read as "<" "-" ">".
_TOKEN_RE = re.compile(
    r"""\s*(
          <->        # iff
        | ->         # implies
        | <=         # le
        | >=         # ge
        | !=         # neq
        | [0-9]+     # integer literal
        | [A-Za-z_][A-Za-z0-9_]*   # identifier / keyword
        | [()\[\],.;:?=<>+\-&|~*]  # single-char punctuation / operators
    )""",
    re.VERBOSE,
)


def tokenize(text: str) -> list[str]:
    return [token for token, _ in tokenize_spans(text)]


def tokenize_spans(text: str) -> list[tuple[str, int]]:
    """The tokens of ``text`` with the character offset where each one starts."""
    spans: list[tuple[str, int]] = []
    end = 0
    for match in _TOKEN_RE.finditer(text):
        if match.start() != end:
            break
        spans.append((match.group(1), match.start(1)))
        end = match.end()
    rest = text[end:]
    if rest.strip():
        offset = end + len(rest) - len(rest.lstrip())
        raise ParseError(f"Could not tokenize input near: {text[offset:offset + 20]!r}", offset)
    return spans


def is_identifier(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))


def is_integer(token: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+", token))
