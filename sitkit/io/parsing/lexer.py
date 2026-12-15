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

__all__ = ["ParseError", "KEYWORDS", "tokenize", "is_identifier", "is_integer"]


class ParseError(ValueError):
    """Raised on any lexing or parsing failure."""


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
    tokens = _TOKEN_RE.findall(text)

    rebuilt = "".join(tokens).replace(" ", "")
    original = re.sub(r"\s+", "", text)
    if rebuilt != original:
        raise ParseError(f"Could not tokenize input near: {text!r}")

    return tokens


def is_identifier(token: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))


def is_integer(token: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+", token))
