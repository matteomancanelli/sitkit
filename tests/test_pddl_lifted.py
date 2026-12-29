"""Lifted PDDL: the reader and its errors, types and sorts, the translation into
a theory (add/delete, rigids, constants, conditional effects, oneof), typing
axioms, text mappings, the comparison of theories and mappings, and finite
evaluation."""

import re
from pathlib import Path

import pytest
import yaml
import z3

from sitkit.compare import compare_mappings, compare_theories
from sitkit.golog.programs import PrimAction
from sitkit.io.loader import LoadError, load_mapping, load_theory
from sitkit.io.printing import pp_bat, pp_formula
from sitkit.io.serialize import theory_to_dict
from sitkit.io.text_mapping import parse_text_mapping, read_text_mapping, theory_names
from sitkit.pddl import reader as old_reader
from sitkit.pddl.lifted import PDDLInputError, parse_domain, parse_problem, read_domain
from sitkit.pddl.theory import TypeInfo, domain_to_data, domain_to_theory, initial_state
from sitkit.pddl.types import type_components
from sitkit.sitcalc.finite import holds
from sitkit.sitcalc.formulas import (
    And, Eq, Exists, Implies, Not, Predicate, SuppressedPredicateFluent, Top,
)
from sitkit.sitcalc.ndbat import NondeterministicActionTheory
from sitkit.sitcalc.regression import regress_through_program
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.sitcalc.terms import Const, Sort, SituationVar, Var
from sitkit.smt.verifier import Verifier

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def position(text, marker, nth=0):
    """1-based line and column of the nth occurrence of ``marker`` in ``text``."""
    at = -1
    for _ in range(nth + 1):
        at = text.index(marker, at + 1)
    return text.count("\n", 0, at) + 1, at - text.rfind("\n", 0, at)


def domain(body, requirements=":strips :typing :negative-preconditions :equality"):
    return f"(define (domain d)\n  (:requirements {requirements})\n{body})\n"


MOVE = domain("""  (:types place)
  (:predicates (at ?p - place) (link ?a ?b - place))
  (:action move
    :parameters (?from ?to - place)
    :precondition (and (at ?from) (link ?from ?to))
    :effect (and (at ?to) (not (at ?from))))""")


# ----------------------------------------------------------------- reader

ERRORS = [
    # (domain text, marker of the offending token, nth occurrence, part of the message)
    (domain("(:predicates (p))", ":strips:typing"), ":strips:typing", 0, "a space is missing"),
    (domain("(:predicates (p))", ":strips :adl"), ":adl", 0, "unsupported requirement :adl"),
    (domain("(:types a b)\n(:predicates (p ?x - (either a b)))"), "(either", 0, "either types"),
    (domain("(:types a)\n(:predicates (p ?r -a))"), "-a", 0, "a space is missing after '-'"),
    (domain("(:predicates (p ?x - room))"), "room", 0, "unknown type room"),
    (domain("(:types a - b)\n(:predicates (p))"), "a - b", 0, "unknown parent type b"),
    (domain("(:predicates (p ?x) (p ?y))"), "p ?y", 0, "predicate p is declared twice"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :precondition (or (p ?x) (p ?x)) "
            ":effect (p ?x))"), "or", 0, "or in a precondition is not supported"),
    (domain("(:predicates (p ?x))\n(:action a :parameters () :precondition (exists (?x) (p ?x)) "
            ":effect ())"), "exists", 0, "exists in a precondition"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :precondition (imply (p ?x) (p ?x)) "
            ":effect (p ?x))"), "imply", 0, "imply in a precondition"),
    (domain("(:predicates (p ?x))\n(:functions (cost))"), ":functions", 0, "numeric fluents"),
    (domain("(:predicates (p ?x))\n(:derived (p ?x) (p ?x))"), ":derived", 0, "derived predicates"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (increase (cost) 1))"),
     "increase", 0, "numeric effects"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (q ?x))"), "q ?x", 0,
     "unknown predicate q"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (p ?x ?x))"), "p ?x ?x", 0,
     "takes 1 arguments, got 2"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (p ?y))"), "?y", 0,
     "undeclared variable ?y"),
    (domain("(:predicates (p ?x))\n(:action a :parameters () :effect (p k))"), "k)", 0,
     "unknown constant k"),
    (domain("(:types a b)\n(:predicates (p ?x - a))\n(:action f :parameters (?y - b) :effect (p ?y))"),
     "?y)", 0, "?y has type b, but p expects a"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x ?y) :effect (= ?x ?y))"), "(= ?x", 0,
     "an equality cannot be an effect"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (oneof (p ?x) (oneof (p ?x) "
            "(not (p ?x)))))", ":strips :non-deterministic"), "oneof (p ?x) (not", 0,
     "oneof must be at the top level"),
    (domain("(:predicates (p ?x))\n(:action a :parameters () :effect (forall (?x) (oneof (p ?x) "
            "(not (p ?x)))))", ":strips :non-deterministic :conditional-effects"), "oneof", 0,
     "oneof must be at the top level"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (and (oneof (p ?x) (not (p ?x))) "
            "(oneof (p ?x) (not (p ?x)))))", ":strips :non-deterministic"), "oneof", 1,
     "has two oneof"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (when (p ?x) (when (p ?x) "
            "(not (p ?x)))))", ":strips :conditional-effects"), "when (p ?x) (not", 0,
     "when inside a when"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (when (exists (?y) (p ?y)) "
            "(not (p ?x))))", ":strips :conditional-effects"), "exists", 0, "quantifier-free"),
    (domain("(:predicates (p ?x))\n(:action a :parameters (?x) :effect (p ?x)"), "(define", 0,
     "unclosed parenthesis"),
    (domain("(:predicates (on-table ?x) (on_table ?x))\n(:action a :parameters (?x) :effect "
            "(on-table ?x))"), "on_table", 0, "have the same name 'on_table'"),
    (domain("(:predicates (read ?x))\n(:action read :parameters (?x) :effect (read ?x))"), "read :p",
     0, "action read and predicate read have the same name"),
]


@pytest.mark.parametrize("text, marker, nth, message", ERRORS)
def test_reader_errors_have_their_position(text, marker, nth, message):
    with pytest.raises(PDDLInputError) as info:
        domain_to_theory(parse_domain(text, file="d.pddl"))
    err = info.value
    assert message in err.message
    assert (err.file, err.line, err.column) == ("d.pddl", *position(text, marker, nth))


def test_unmatched_parenthesis():
    with pytest.raises(PDDLInputError, match="unmatched closing parenthesis"):
        parse_domain(MOVE + ")")


PROBLEM_ERRORS = [
    ("(define (problem p) (:domain other) (:objects a - place) (:init) (:goal (and)))", "other",
     "for domain other, not d"),
    ("(define (problem p) (:domain d) (:objects a a - place) (:init) (:goal (and)))", "a - place",
     "a appears twice in the list"),
    ("(define (problem p) (:domain d) (:objects a - place) (:init (at a) (not (at a))) "
     "(:goal (and)))", "(:init", "both true and false"),
    ("(define (problem p) (:domain d) (:objects a - place) (:init (at b)) (:goal (and)))", "b)",
     "unknown constant b"),
]


@pytest.mark.parametrize("text, marker, message", PROBLEM_ERRORS)
def test_problem_errors(text, marker, message):
    with pytest.raises(PDDLInputError) as info:
        parse_problem(text, parse_domain(MOVE), file="p.pddl")
    assert message in info.value.message
    assert (info.value.line, info.value.column) == position(text, marker)


def test_problem_is_read():
    p = parse_problem("(define (problem p) (:domain D) (:objects a b - place) "
                      "(:init (at a) (link a b)) (:goal (at b)))", parse_domain(MOVE))
    assert p.objects == {"a": ("a", "place"), "b": ("b", "place")}
    assert ("at", ("a",)) in p.init and p.goal == ("atom", "at", ("b",))


def test_names_keep_their_spelling_and_match_without_case():
    d = parse_domain(domain("""(:types Board)
  (:predicates (AvailB ?b - Board))
  (:action chooseBoard :parameters (?B - board) :precondition (availb ?b) :effect (not (AVAILB ?B)))"""))
    t = domain_to_theory(d)
    assert set(t.actions) == {"chooseBoard"} and set(t.fluents) == {"AvailB"}
    assert set(t.sorts) == {"Board", "Number"}


# ------------------------------------------------------------- types and sorts

def test_flat_types_are_separate_sorts():
    t = domain_to_theory(parse_domain(MOVE))
    assert set(t.sorts) == {"Place", "Number"} and not t.typing_axioms
    assert t.predicates == {"link": (Sort("Place"), Sort("Place"))}


HIERARCHY = domain("""(:types truck plane - vehicle vehicle place)
  (:constants t1 - truck)
  (:predicates (at ?v - vehicle ?p - place) (loaded ?t - truck))
  (:action drive :parameters (?t - truck ?a ?b - place)
    :precondition (at ?t ?a) :effect (and (at ?t ?b) (not (at ?t ?a))))
  (:action fill :parameters (?t - truck) :effect (forall (?p - plane) (when (at ?p ?p2) (loaded ?t))))""")


def test_a_hierarchy_is_one_sort_with_type_predicates():
    text = HIERARCHY.replace("(at ?p ?p2)", "(loaded ?t)")
    data = domain_to_data(parse_domain(text))
    t = load_theory(data, strict=True)
    assert set(t.sorts) == {"Vehicle", "Place", "Number"}
    assert t.predicates == {"truck": (Sort("Vehicle"),), "plane": (Sort("Vehicle"),)}
    assert data["preconditions"]["drive"] == "truck(t) & at(t, a)"
    assert "forall x:Vehicle. ~(truck(x) & plane(x))" in data["typing"]
    assert "forall x1:Vehicle. loaded(x1) -> truck(x1)" in data["typing"]
    assert "truck(t1)" in data["typing"]
    fill = [e for e in data["effects"] if e["action"] == "fill"][0]
    assert fill["condition"] == "plane(p) & loaded(t)" and fill["vars"] == ["p:Vehicle"]
    assert len(t.typing_axioms) == len(data["typing"])


def test_object_as_a_type_joins_every_type():
    d = parse_domain(domain("""(:types a b)
  (:predicates (p ?x - a) (q ?y - b) (r ?z))"""))
    assert set(type_components(d).values()) == {"Object"}
    t = domain_to_theory(d)
    assert set(t.predicates) == {"a", "b"} or {"a", "b"} <= set(t.predicates)


def test_untyped_domain_has_one_sort():
    t = domain_to_theory(old_text_domain())
    assert set(t.sorts) == {"Object", "Number"} and not t.typing_axioms


def old_text_domain():
    return parse_domain(domain("""(:predicates (at ?x) (room ?r))
  (:action go :parameters (?a ?b) :precondition (and (room ?b) (at ?a)) :effect (and (at ?b) (not (at ?a))))""",
                               ":strips"))


def test_links_join_types_of_two_domains_and_several_tops_cover_the_sort():
    low = parse_domain(domain("""(:types tshirt polo size)
  (:predicates (stock ?x - tshirt) (stockp ?x - polo) (fits ?s - size))"""))
    high = parse_domain(domain("""(:types shirt size)
  (:predicates (inStock ?x - shirt))"""))
    sorts = type_components(low, high, links=[("shirt", "tshirt"), ("shirt", "polo")])
    assert sorts["tshirt"] == sorts["polo"] == sorts["shirt"] == "Polo_Shirt_Tshirt"
    assert sorts["size"] == "Size"
    data = domain_to_data(low, sorts=sorts)
    assert "forall x:Polo_Shirt_Tshirt. tshirt(x) | polo(x)" in data["typing"]
    # The HL lacks tshirt and polo: shirt is only part of the sort for it, a
    # predicate with no covering axiom; made a fluent, the mapping defines it.
    high_t = domain_to_theory(high, sorts=sorts, universe=False)
    assert set(high_t.predicates) == {"shirt", "inStock"}
    assert [pp_formula(f) for f in high_t.typing_axioms] == [
        "(forall x1. (inStock(x1) -> shirt(x1)))"]
    high_t = domain_to_theory(high, sorts=sorts, fluents=["shirt"], universe=False)
    assert set(high_t.fluents) == {"shirt"} and set(high_t.predicates) == {"inStock"}


def test_a_domain_that_lacks_types_of_a_sort_describes_only_part_of_it():
    # The LL uses ``object``, so every type is in one sort; the HL knows only rooms.
    low = parse_domain(domain("""(:types room ball)
  (:predicates (at ?b - ball ?r - room) (here ?x - object))"""))
    high = parse_domain(domain("""(:types room)
  (:predicates (lit ?r - room))"""))
    sorts = type_components(low, high)
    assert set(sorts.values()) == {"Object"}
    high_data = domain_to_data(high, sorts=sorts, partners=[low], universe=False)
    assert [p["name"] for p in high_data["predicates"]] == ["room", "lit"]
    assert high_data["preconditions"] == {} and high_data["typing"] == [
        "forall x1:Object. lit(x1) -> room(x1)"]          # no "forall x. room(x)"
    low_data = domain_to_data(low, sorts=sorts, partners=[high])
    assert low_data["typing"][0] == "forall x:Object. ~(room(x) & ball(x))"   # object is the sort


def test_a_type_shared_by_two_levels_is_one_predicate():
    # In the low level room is the whole sort; the high level adds the type
    # hall, so room is a predicate there, and the low level gets the same
    # predicate, with the axiom that it covers the sort.
    low = parse_domain(domain("""(:types room)
  (:predicates (lit ?r - room))"""))
    high = parse_domain(domain("""(:types room hall)
  (:predicates (lit ?r - room))"""))
    sorts = type_components(low, high, links=[("hall", "room")])
    assert TypeInfo(low, sorts).predicate == {}
    assert TypeInfo(high, sorts, (low,), universe=False).predicate == {"room": "room", "hall": "hall"}
    info = TypeInfo(low, sorts, (high,))
    assert info.predicate == {"room": "room"}
    assert "forall x:Hall_Room. room(x)" in info.axioms()


def test_an_empty_type_is_possible_but_a_sort_is_never_empty():
    """A type is a predicate and can be empty; a sort is not: some object of
    each sort exists in every model."""
    t = load_theory(domain_to_data(parse_domain(HIERARCHY.replace("(at ?p ?p2)", "(loaded ?t)"))),
                    strict=True)
    v = Verifier(t)
    x = Var("x", Sort("Vehicle"))
    assert v.is_sat(Not(Exists((x,), Predicate("plane", (x,)))))
    assert v.is_valid(Exists((x,), Top()))


# ------------------------------------------------------------- semantics

def _after(theory, action, args, atom):
    """Is ``atom`` true after ``action(args)`` wherever the action is possible?"""
    s = SituationVar("s")
    program = PrimAction(action, tuple(args))
    possible = regress_through_program(Top(), program, s, theory)
    after = regress_through_program(atom, program, s, theory)
    return Verifier(theory).is_valid(Implies(suppress_situation(possible), suppress_situation(after)))


def test_an_atom_added_and_deleted_is_added():
    t = domain_to_theory(parse_domain(MOVE))
    c = Const("c", Sort("Place"))
    t.constants["c"] = c
    assert _after(t, "move", (c, c), SuppressedPredicateFluent("at", (c,)))


def test_static_predicates_are_rigid_unless_named_as_fluents():
    d = parse_domain(MOVE)
    assert "link" in domain_to_theory(d).predicates
    t = domain_to_theory(d, fluents=["LINK"])
    assert "link" in t.fluents and "link" not in t.predicates
    assert t.successor_state_axioms["link"] is not None


def test_constants_and_constant_arguments_of_effects():
    d = parse_domain(domain("""(:types tray place)
  (:constants kitchen - place)
  (:predicates (at ?t - tray ?p - place))
  (:action back :parameters (?t - tray) :effect (at ?t kitchen))"""))
    data = domain_to_data(d)
    assert data["constants"] == [{"name": "kitchen", "sort": "Place"}]
    assert data["effects"] == [{"action": "back", "fluent": "at(t, v1)", "condition": "v1 = kitchen"}]
    t = load_theory(data, strict=True)
    tray = Const("t1", Sort("Tray"))
    t.constants["t1"] = tray
    assert _after(t, "back", (tray,), SuppressedPredicateFluent("at", (tray, Const("kitchen", Sort("Place")))))


CONDITIONAL = domain("""(:types light room)
  (:predicates (in ?l - light ?r - room) (lit ?l - light) (dark ?r - room))
  (:action switchOff :parameters (?r - room)
    :effect (and (dark ?r) (forall (?l - light) (when (in ?l ?r) (not (lit ?l))))))""",
                     ":strips :typing :conditional-effects")

CONDITIONAL_YAML = """
theory: d
sorts: [Light, Room]
default_sort: Light
predicates:
  - {name: in, params: [l, r:Room]}
actions:
  - {name: switchOff, params: [r:Room]}
fluents:
  - {name: lit, params: [l]}
  - {name: dark, params: [r:Room]}
preconditions:
  switchOff: "true"
effects:
  - {action: switchOff, fluent: dark(r)}
  - {action: switchOff, fluent: lit(l), sign: "-", condition: "in(l, r)"}
"""


def test_conditional_effects_give_the_theory_written_in_yaml():
    pddl = domain_to_theory(parse_domain(CONDITIONAL))
    assert compare_theories(pddl, load_theory(yaml.safe_load(CONDITIONAL_YAML))) == []
    changed = yaml.safe_load(CONDITIONAL_YAML)
    changed["effects"][1]["condition"] = "~in(l, r)"
    assert compare_theories(pddl, load_theory(changed)) == ["successor state axiom of lit: not equivalent"]


def test_oneof_gives_the_ndbat_written_in_yaml():
    pddl = domain_to_theory(read_domain(EXAMPLES / "pddl" / "jam_ll.pddl"))
    assert isinstance(pddl, NondeterministicActionTheory)
    assert [c.name for c in pddl.reactions["push"]] == ["r1", "r2"]
    yaml_t = load_theory(EXAMPLES / "yaml" / "jam_ll.yaml")
    yaml_t.initial_axioms.clear()
    assert compare_theories(pddl, yaml_t, reactions={"ok": "r1", "jam": "r2"}) == []
    assert compare_theories(pddl, yaml_t, reactions={"ok": "r2", "jam": "r1"}) != []
    assert compare_theories(pddl, yaml_t)[0].startswith("reactions differ")


def test_translation_dumps_and_reloads_to_the_same_theory(tmp_path):
    for text in (MOVE, CONDITIONAL, HIERARCHY.replace("(at ?p ?p2)", "(loaded ?t)")):
        t = domain_to_theory(parse_domain(text))
        path = tmp_path / "t.yaml"
        path.write_text(yaml.safe_dump(theory_to_dict(t), sort_keys=False))
        assert load_theory(path, strict=True) == t
    t = domain_to_theory(read_domain(EXAMPLES / "pddl" / "jam_ll.pddl"))
    path.write_text(yaml.safe_dump(theory_to_dict(t), sort_keys=False))
    assert load_theory(path, strict=True) == t


def test_typing_axioms_in_yaml_are_kept_apart_and_printed():
    data = yaml.safe_load(CONDITIONAL_YAML)
    data["typing"] = ["forall l, r:Room. in(l, r) -> ~dark(r) | dark(r)"]
    t = load_theory(data, strict=True)
    assert len(t.typing_axioms) == 1 and not t.initial_axioms
    assert "Typing Axioms" in pp_bat(t)
    assert load_theory(theory_to_dict(t), strict=True) == t


def test_the_old_reader_is_unchanged():
    d = old_reader.parse_domain(MOVE.replace("(:types place)", "(:types Place)"))
    assert "place" in d.types       # still lowercased, still STRIPS only
    with pytest.raises(old_reader.PDDLError):
        old_reader.parse_domain(CONDITIONAL)


# ---------------------------------------------------------- text mappings

def jam():
    low = domain_to_theory(read_domain(EXAMPLES / "pddl" / "jam_ll.pddl"))
    high = domain_to_theory(read_domain(EXAMPLES / "pddl" / "jam_hl.pddl"))
    arg = {n: [s.name for s in a.arg_sorts] for n, a in {**low.actions, **low.fluents}.items()}
    return low, high, arg


def test_text_mapping_with_agent_and_system_programs_equals_the_yaml_mapping():
    low, high, arg = jam()
    block = read_text_mapping(EXAMPLES / "pddl" / "jam_mapping.txt",
                              names=theory_names(low, high), arg_sorts=arg)
    assert "pi e:Reaction. push(d, e)" in block.data["system_actions"]["open(d)"]
    m = load_mapping(block, low, high=high, strict=True)
    yl = load_theory(EXAMPLES / "yaml" / "jam_ll.yaml")
    yh = load_theory(EXAMPLES / "yaml" / "jam_hl.yaml")
    ym = load_mapping(EXAMPLES / "yaml" / "jam_mapping.yaml", yl, high=yh)
    assert compare_mappings(m, low, high, ym, yl, yh, reactions={"ok": "r1", "jam": "r2"}) == []
    broken = load_mapping(parse_text_mapping(
        (EXAMPLES / "pddl" / "jam_mapping.txt").read_text().replace("(e = r2?; kick(d) | e = r1?)",
                                                                     "(e = r1?; kick(d) | e = r2?)"),
        names=theory_names(low, high), arg_sorts=arg), low, high=high, strict=True)
    assert compare_mappings(broken, low, high, ym, yl, yh, reactions={"ok": "r1", "jam": "r2"})


CORPUS_STYLE = """Mapping follows SitCalc Style

Types
m(place(p)) = place(p)

Predicates
[Identity]
m(At(x)) = \\exists y. at(y) \\land link(y, x)

Actions
m(Go(a, b)) = \\pi c. Move(a, c); move(c, b)
----------
this draft is ignored m(
"""


def test_corpus_notation_names_and_sorts_of_bound_variables():
    block = parse_text_mapping(CORPUS_STYLE, names=["at", "link", "move", "At", "Go"],
                               arg_sorts={"at": ["Place"], "move": ["Place", "Place"]})
    assert block.data["fluents"] == {"At(x)": "exists y:Place. at(y) & link(y, x)"}
    assert block.data["actions"] == {"Go(a, b)": "pi c:Place. move(a, c); move(c, b)"}
    assert block.data["types"] == {"place(p)": "place(p)"}


TEXT_ERRORS = [
    ("m(At(x)) = at(x)\n", "m(At", "before any section"),
    ("Predicates\nm(At(x) = at(x)\n", "m(At", "malformed mapping head"),
    ("Predicates\nhello\n", "hello", "unexpected text outside a mapping entry"),
    ("Predicates\nma(At(x)) = at(x)\n", "ma(", "only for actions"),
    ("Predicates\nm(At(x)) = at(x)\nm(At(x)) = at(x)\n", "m(At", "a second entry"),
    ("Predicates\nm(At(x)) =\n\nActions\n", "m(At", "has no body"),
]


@pytest.mark.parametrize("text, marker, message", TEXT_ERRORS)
def test_text_mapping_syntax_errors(text, marker, message):
    nth = 1 if "second" in message else 0
    with pytest.raises(LoadError) as info:
        parse_text_mapping(text, file="m.txt")
    assert message in info.value.message
    assert (info.value.file, info.value.line, info.value.column) == ("m.txt", *position(text, marker, nth))


def test_text_mapping_errors_from_the_loader_point_into_the_text():
    low, high, arg = jam()
    text = "Actions\nma(try(d)) = push(d)\nms(try(d), r1) = push(d, r1)\nms(try(d), r2) = puhs(d, r2)\n" \
           "ma(open(d)) = push(d)\nms(open(d)) = push(d, r1)\n"
    block = parse_text_mapping(text, file="m.txt", names=theory_names(low, high), arg_sorts=arg)
    with pytest.raises(LoadError) as info:
        load_mapping(block, low, high=high, strict=True)
    assert (info.value.line, info.value.column) == position(text, "puhs")


TYPED_LL = """(define (domain low) (:requirements :strips :typing)
  (:types vehicle place - object truck - vehicle) (:constants depot - place)
  (:predicates (at ?v - vehicle ?p - place) (free ?p - place))
  (:action go :parameters (?v - vehicle ?p ?q - place) :precondition (at ?v ?p)
    :effect (and (at ?v ?q) (not (at ?v ?p)) (free ?p) (not (free ?q)))))"""
TYPED_HL = """(define (domain high) (:requirements :strips :typing) (:types vehicle place)
  (:predicates (Parked ?v - vehicle) (Taken ?p - place))
  (:action Return :parameters (?v - vehicle ?p - place) :precondition (Taken ?p)
    :effect (and (Parked ?v) (not (Taken ?p)))))"""


def typed_mapping(parked, taken, program, low_text=TYPED_LL, given=True):
    """A mapping between the two domains above, read with the whole sorts of the low one."""
    ld, hd = parse_domain(low_text), parse_domain(TYPED_HL)
    sorts = type_components(ld, hd)
    low = domain_to_theory(ld, sorts=sorts, partners=[hd])
    high = domain_to_theory(hd, sorts=sorts, partners=[ld], universe=False)
    types = TypeInfo(ld, sorts, (hd,)).whole
    arg = {**{n: [s] for n, s in types.items()},
           **{n: [s.name for s in a.arg_sorts] for n, a in {**low.actions, **low.fluents}.items()}}
    text = (f"Predicates\nm(Parked(v)) = {parked}\nm(Taken(p)) = {taken}\n"
            f"Actions\nm(Return(v, p)) = {program}\n")
    block = parse_text_mapping(text, file="m.txt", names=[*theory_names(low, high), *types], arg_sorts=arg)
    return load_mapping(block, low, high=high, strict=True, whole_sorts=types if given else None), types


def test_a_type_that_is_a_whole_sort_is_a_predicate_that_holds_on_it():
    m, types = typed_mapping("VEHICLE(v) & truck(v)", "exists k. place(k) & ~(k = p) & place(depot)",
                                "\\pi q. (place(q) & ~vehicle(v))?; go(v, q, p)")
    assert types == {"vehicle": "Vehicle", "place": "Place"}     # truck is part of a sort: a predicate, as before
    v, k = Var("v", Sort("Vehicle")), Var("k", Sort("Place"))
    assert m.fluents["Parked"].formula == And((Top(), Predicate("truck", (v,))))
    taken = m.fluents["Taken"].formula
    assert taken.vars == (k,)                                    # the type gives the sort of a bound variable
    assert taken.body == And((Top(), Not(Eq(k, Var("p", Sort("Place")))), Top()))
    pick = m.actions["Return"].program
    assert pick.body.first.condition == And((Top(), Not(Top())))


def test_a_whole_sort_as_a_predicate_checks_its_argument():
    for parked, message in (("vehicle(depot)", "'vehicle' is the whole sort Vehicle, but its argument has sort Place"),
                            ("vehicle(v, v)", "it takes 1 argument, got 2"), ("vehicle(w)", "Unknown symbol 'w'")):
        with pytest.raises(LoadError, match=re.escape(message)) as info:
            typed_mapping(parked, "free(p)", "go(v, p, p)")
        assert (info.value.file, info.value.line) == ("m.txt", 2)
    with pytest.raises(LoadError, match="Unknown function symbol 'vehicle'"):
        typed_mapping("vehicle(v)", "free(p)", "go(v, p, p)", given=False)


def test_a_symbol_of_the_theory_comes_before_a_type_of_the_same_name():
    low = TYPED_LL.replace("(free ?p - place)", "(free ?p - place) (vehicle ?v - vehicle ?p - place)")
    m, types = typed_mapping("exists q. vehicle(v, q)", "free(p)", "go(v, p, p)", low)
    assert "vehicle" in types
    v, q = Var("v", Sort("Vehicle")), Var("q", Sort("Place"))
    assert m.fluents["Parked"].formula == Exists((q,), Predicate("vehicle", (v, q)))


# --------------------------------------------------------------- compare

def test_compare_reports_signature_and_axiom_differences():
    a = domain_to_theory(parse_domain(MOVE))
    b = domain_to_theory(parse_domain(MOVE.replace("(link ?from ?to)", "(link ?to ?from)")))
    assert compare_theories(a, b) == ["precondition of move: not equivalent"]
    c = domain_to_theory(parse_domain(MOVE.replace("(:types place)", "(:types spot)")
                                      .replace("place", "spot")))
    assert compare_theories(a, c)[0].startswith("sorts differ")


def test_compare_counts_unknown_as_a_difference(monkeypatch):
    a = domain_to_theory(parse_domain(MOVE))
    monkeypatch.setattr(z3.Solver, "check", lambda self, *args: z3.unknown)
    assert all("unknown" in d for d in compare_theories(a, a))


# ---------------------------------------------------------- finite states

def test_holds_in_a_finite_state():
    t = domain_to_theory(parse_domain(MOVE))
    from sitkit.io.parsing.formula_parser import parse_formula
    from sitkit.io.parsing.signature import Signature
    sig = Signature.from_theory(t)
    f = parse_formula("forall a:Place. at(a) -> exists b:Place. link(a, b) & ~(a = b)", sig, {})
    objects = {"Place": ["p", "q"]}
    assert holds(f, objects, {("at", "p"), ("link", "p", "q")})
    assert not holds(f, objects, {("at", "p"), ("link", "p", "p")})
    assert holds(f, objects, set())


def test_s_is_renamed_only_where_it_is_a_variable():
    text = "Predicates\nm(s) = s\nm(at(s)) = exists t, s. here(s) & at(s)\n"
    data = parse_text_mapping(text, names=["s", "at", "here"]).data
    assert data["fluents"] == {"s": "s", "at(s_)": "exists t, s_. here(s_) & at(s_)"}


def test_the_initial_state_of_a_problem_in_theory_names():
    d = parse_domain(HIERARCHY.replace("(at ?p ?p2)", "(loaded ?t)"))
    p = parse_problem("""(define (problem p) (:domain d)
  (:objects T2 - truck P1 - plane home - place)
  (:init (at T2 home) (at P1 home) (loaded t1)))""", d)
    objects, atoms = initial_state(d, p)
    assert objects == {"Vehicle": ["t1", "T2", "P1"], "Place": ["home"]}
    assert atoms == {("truck", "t1"), ("truck", "T2"), ("plane", "P1"),
                     ("at", "T2", "home"), ("at", "P1", "home"), ("loaded", "t1")}
    t = domain_to_theory(d)
    assert all(holds(f, objects, atoms) for f in t.typing_axioms)


def test_a_level_without_the_subtypes_of_a_type_still_covers_its_sort():
    low = parse_domain(domain("""(:types airport - location location)
  (:predicates (at ?l - location) (runway ?a - airport))"""))
    high = parse_domain(domain("""(:types location)
  (:predicates (at ?l - location))"""))
    sorts = type_components(low, high)
    assert TypeInfo(high, sorts, (low,), universe=False).predicate == {}
    assert TypeInfo(low, sorts, (high,)).predicate == {"airport": "airport"}
