"""Serializing a theory back to the loader's YAML schema (`sitkit.io.serialize`).

The contract is a *semantic* round-trip: dumping a theory and loading it again
yields a theory with the same signature whose axioms are SMT-equivalent to the
originals. It is deliberately not a byte-for-byte round-trip -- successor state
axioms are re-derived from the effect axioms on load.
"""

from pathlib import Path

import pytest
import yaml

from sitkit.io.loader import load_theory
from sitkit.io.serialize import theory_to_dict, dump_theory, SerializationError
from sitkit.smt.verifier import Verifier
from sitkit.sitcalc.situation_ops import suppress_situation
from sitkit.sitcalc.terms import Var, Sort, NUMBER
from sitkit.sitcalc.formulas import Exists, Comparison, SuppressedFunctionalFluent
from sitkit.io.printing import pp_formula


YAML_DIR = Path(__file__).resolve().parent.parent / "examples" / "yaml"
THEORIES = ["door.yaml", "travel.yaml", "nondet.yaml"]


def reload_through_yaml(theory):
    """Dump to the schema and load back (via a real YAML string, not just a dict)."""
    text = yaml.safe_dump(theory_to_dict(theory), sort_keys=False)
    return load_theory(yaml.safe_load(text))


@pytest.mark.parametrize("name", THEORIES)
def test_roundtrip_preserves_signature(name):
    orig = load_theory(YAML_DIR / name)
    back = reload_through_yaml(orig)
    assert set(back.actions) == set(orig.actions)
    assert set(back.fluents) == set(orig.fluents)
    assert set(back.functional_fluents) == set(orig.functional_fluents)
    assert back.name == orig.name


@pytest.mark.parametrize("name", THEORIES)
def test_roundtrip_axioms_are_equivalent(name):
    """Every precondition and (re-derived) SSA is equivalent to the original's."""
    orig = load_theory(YAML_DIR / name)
    back = reload_through_yaml(orig)
    v = Verifier(orig)

    for action, axiom in orig.precondition_axioms.items():
        assert v.equivalent(suppress_situation(axiom.rhs),
                            suppress_situation(back.precondition_axioms[action].rhs)), action
    for fluent, axiom in orig.successor_state_axioms.items():
        assert v.equivalent(suppress_situation(axiom.rhs),
                            suppress_situation(back.successor_state_axioms[fluent].rhs)), fluent
    for fluent, axiom in orig.functional_ssas.items():
        assert v.equivalent(suppress_situation(axiom.rhs),
                            suppress_situation(back.functional_ssas[fluent].rhs)), fluent


@pytest.mark.parametrize("name", THEORIES)
def test_roundtrip_revalidates(name):
    reload_through_yaml(load_theory(YAML_DIR / name)).assert_valid()




def test_constants_are_rediscovered():
    """`door1` occurs only inside an initial axiom; it must be re-declared."""
    data = theory_to_dict(load_theory(YAML_DIR / "door.yaml"))
    assert {c["name"] for c in data["constants"]} == {"door1"}
    assert any("door1" in text for text in data["initial"])


def test_number_sorted_binders_are_annotated():
    """A quantifier over a Number variable must print its sort, or the parser
    would re-read it as an object variable (the default sort)."""
    p = Var("p", NUMBER)
    rb = SuppressedFunctionalFluent("rewardPointsBalance", (), NUMBER)
    formula = Exists((p,), Comparison(">=", rb, p))

    assert pp_formula(formula) == "(exists p. rewardPointsBalance() >= p)"
    assert pp_formula(formula, Sort("Object")) == "(exists p:Number. rewardPointsBalance() >= p)"
    # a binder already of the default sort is left unannotated
    assert pp_formula(formula, NUMBER) == "(exists p. rewardPointsBalance() >= p)"


def test_functional_effect_roundtrips_with_its_value():
    data = theory_to_dict(load_theory(YAML_DIR / "travel.yaml"))
    [effect] = data["functional_effects"]
    assert effect["action"] == "applyHotelReward"
    assert effect["fluent"].startswith("rewardPointsBalance(")
    # the new value is carried across, and the result variable is declared
    assert "value" in effect and "vars" in effect


def test_dump_theory_writes_loadable_file(tmp_path):
    theory = load_theory(YAML_DIR / "door.yaml")
    out = tmp_path / "door_out.yaml"
    dump_theory(theory, out, header="a header line")

    text = out.read_text()
    assert text.startswith("# a header line")
    again = load_theory(out)
    again.assert_valid()
    assert set(again.fluents) == set(theory.fluents)


def test_true_and_false_print_as_parseable_keywords():
    """`pp` output has to be valid input: the surface keywords are lower case."""
    from sitkit.sitcalc.formulas import Top, Bottom
    assert pp_formula(Top()) == "true"
    assert pp_formula(Bottom()) == "false"
