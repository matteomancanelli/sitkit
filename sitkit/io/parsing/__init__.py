"""Signature-aware surface-syntax parsing.

A text front-end for the situation-calculus / Golog AST, used by the YAML loader
and by command-line tools built on sitkit. Symbol resolution is driven by a
``signature.Signature`` built from the theory under construction, so fluents,
functional fluents, actions, predicates, constants and variables are
disambiguated by lookup rather than by casing. ``lexer`` tokenizes the text,
``formula_parser`` parses formulas, terms and symbol heads, and
``program_parser`` parses Golog programs.
"""
