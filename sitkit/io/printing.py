from __future__ import annotations

from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.terms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.theory import *
from sitkit.golog.programs import *

__all__ = [
    "pp_term", "pp_binder", "pp_formula", "pp_program", "pp_action_pattern",
    "pp_predicate_fluent_pattern", "pp_precondition_axiom", "pp_agent_precondition_axiom",
    "pp_mapping",
    "pp_successor_state_axiom", "pp_functional_successor_state_axiom",
    "pp_effect_axiom", "pp_functional_effect_axiom", "pp_bat", "pp"
]


def pp_term(term: Term) -> str:
    if isinstance(term, Var) or isinstance(term, SituationVar) or isinstance(term, ActionVar):
        return term.name
    if isinstance(term, S0):
        return "S0"
    if isinstance(term, Const):
        return term.name
    if isinstance(term, Func):
        return f"{term.name}({', '.join(pp_term(arg) for arg in term.args)})"
    if isinstance(term, IntLiteral):
        return str(term.value)
    if isinstance(term, Plus):
        return f"({pp_term(term.left)} + {pp_term(term.right)})"
    if isinstance(term, Minus):
        return f"({pp_term(term.left)} - {pp_term(term.right)})"
    if isinstance(term, SuppressedFunctionalFluent):
        return f"{term.name}({', '.join(pp_term(arg) for arg in term.args)})"
    if isinstance(term, FunctionalFluentTerm):
        inner = ', '.join(pp_term(arg) for arg in term.args)
        sep = ', ' if term.args else ''
        return f"{term.name}({inner}{sep}{pp_term(term.situation)})"
    if isinstance(term, ActionConst):
        return f"{term.name}({', '.join(pp_term(arg) for arg in term.args)})"
    if isinstance(term, DoTerm):
        return f"do({pp_term(term.action)}, {pp_term(term.situation)})"
    raise TypeError(type(term))


def pp_binder(var: Var, default_sort: Sort | None) -> str:
    """A quantifier binder. With a ``default_sort`` given, a variable of any other
    sort is annotated ``name:Sort`` -- which is what makes printed quantifiers
    re-parseable (the parser sorts an unannotated binder by the default sort)."""
    if default_sort is not None and var.sort != default_sort:
        return f"{var.name}:{var.sort.name}"
    return var.name


def pp_formula(formula: Formula, default_sort: Sort | None = None) -> str:
    # Lower case, so that printed output is also *parseable* input: `true` /
    # `false` are the surface-syntax keywords (sitkit.io.parsing.lexer).
    if isinstance(formula, Top):
        return "true"
    if isinstance(formula, Bottom):
        return "false"
    if isinstance(formula, Predicate):
        return f"{formula.name}({', '.join(pp_term(arg) for arg in formula.args)})"
    if isinstance(formula, SuppressedPredicateFluent):
        return f"{formula.name}({', '.join(pp_term(arg) for arg in formula.args)})"
    if isinstance(formula, PredicateFluent):
        return f"{formula.name}({', '.join(pp_term(arg) for arg in formula.args)}, {pp_term(formula.situation)})"
    if isinstance(formula, Poss):
        return f"Poss({pp_term(formula.action)}, {pp_term(formula.situation)})"
    if isinstance(formula, Eq):
        return f"{pp_term(formula.left)} = {pp_term(formula.right)}"
    if isinstance(formula, Comparison):
        return f"{pp_term(formula.left)} {formula.op} {pp_term(formula.right)}"
    ds = default_sort
    if isinstance(formula, Not):
        return f"~({pp_formula(formula.body, ds)})"
    if isinstance(formula, And):
        return "(" + " & ".join(pp_formula(p, ds) for p in formula.parts) + ")"
    if isinstance(formula, Or):
        return "(" + " | ".join(pp_formula(p, ds) for p in formula.parts) + ")"
    if isinstance(formula, Implies):
        return f"({pp_formula(formula.left, ds)} -> {pp_formula(formula.right, ds)})"
    if isinstance(formula, Iff):
        return f"({pp_formula(formula.left, ds)} <-> {pp_formula(formula.right, ds)})"
    if isinstance(formula, Forall):
        binders = ', '.join(pp_binder(v, ds) for v in formula.vars)
        return f"(forall {binders}. {pp_formula(formula.body, ds)})"
    if isinstance(formula, Exists):
        binders = ', '.join(pp_binder(v, ds) for v in formula.vars)
        return f"(exists {binders}. {pp_formula(formula.body, ds)})"
    raise TypeError(type(formula))


def _open_pick(program: Program) -> bool:
    """Whether the text of ``program`` ends inside the body of a pick, which
    would swallow what follows it."""
    if isinstance(program, Pick):
        return True
    if isinstance(program, Seq):
        return _open_pick(program.second)
    return False


def pp_program(program: Program, default_sort: Sort | None = None) -> str:
    """A program in the surface syntax. With a ``default_sort``, binders of other
    sorts are annotated (see :func:`pp_binder`), so the text parses back."""
    ds = default_sort
    if isinstance(program, Nil):
        return "nil"
    if isinstance(program, PrimAction):
        return f"{program.name}({', '.join(pp_term(arg) for arg in program.args)})"
    if isinstance(program, TestFormula):
        return f"{pp_formula(program.condition, ds)}?"
    if isinstance(program, Seq):
        first = pp_program(program.first, ds)
        if _open_pick(program.first):
            # A pick extends as far as possible: keep it to the first part.
            first = f"({first})"
        return f"{first} ; {pp_program(program.second, ds)}"
    if isinstance(program, Choice):
        left = pp_program(program.left, ds)
        if _open_pick(program.left):
            left = f"({left})"
        return f"({left} | {pp_program(program.right, ds)})"
    if isinstance(program, IfThenElse):
        return (f"if {pp_formula(program.condition, ds)} then {pp_program(program.then_branch, ds)} "
                f"else {pp_program(program.else_branch, ds)} endif")
    if isinstance(program, Pick):
        binders = ', '.join(pp_binder(v, ds) if ds is not None else v.name for v in program.vars)
        return f"pi {binders}. {pp_program(program.body, ds)}"
    if isinstance(program, Star):
        raise NotImplementedError("iteration (Star) is unsupported")
    raise TypeError(type(program))


def pp_action_pattern(pattern: ActionPattern) -> str:
    return f"{pattern.name}({', '.join(v.name for v in pattern.params)})"

def pp_predicate_fluent_pattern(pattern: PredicateFluentPattern) -> str:
    return f"{pattern.name}({', '.join(v.name for v in pattern.params)})"


def pp_precondition_axiom(axiom: ActionPreconditionAxiom) -> str:
    return f"Poss({pp_action_pattern(axiom.action)}, {pp_term(axiom.situation)}) <-> {pp_formula(axiom.rhs)}"

def pp_agent_precondition_axiom(axiom: AgentPreconditionAxiom) -> str:
    return f"Poss_ag({pp_action_pattern(axiom.action)}, {pp_term(axiom.situation)}) <-> {pp_formula(axiom.rhs)}"

def pp_successor_state_axiom(axiom: SuccessorStateAxiom) -> str:
    return f"{pp_formula(axiom.lhs())} <-> {pp_formula(axiom.rhs)}"

def pp_functional_successor_state_axiom(axiom: FunctionalSuccessorStateAxiom) -> str:
    return f"{pp_formula(axiom.lhs())} <-> {pp_formula(axiom.rhs)}"

def pp_effect_axiom(axiom: EffectAxiom) -> str:
    sign = "" if axiom.positive else "~"
    return f"({pp_formula(axiom.condition)}) -> {sign}{pp_formula(axiom.lhs())}"

def pp_functional_effect_axiom(axiom: FunctionalEffectAxiom) -> str:
    return f"({pp_formula(axiom.condition)}) -> {pp_formula(axiom.lhs())}"

def pp_bat(theory: BasicActionTheory) -> str:
    res = "Initial Theory: \n"
    for formula in theory.initial_axioms:
        res += pp_formula(formula) + "\n"

    typing = getattr(theory, "typing_axioms", [])
    if typing:
        res += "\nTyping Axioms: \n"
        for formula in typing:
            res += pp_formula(formula) + "\n"
    
    reactions = getattr(theory, "reactions", {})
    if reactions:
        res += "\nReactions: \n"
        for name, consts in reactions.items():
            res += f"{name}: {', '.join(c.name for c in consts)}\n"

    res += "\nAction Precondition Axioms: \n"
    for axiom in theory.precondition_axioms.values():
        res += pp_precondition_axiom(axiom) + "\n"

    if reactions:
        res += "\nAgent Precondition Axioms: \n"
        for axiom in theory.agent_precondition_axioms.values():
            res += pp_agent_precondition_axiom(axiom) + "\n"

    if theory.effect_axioms or theory.functional_effect_axioms:
        res += "\nEffect Axioms: \n"
        for axiom in theory.effect_axioms:
            res += pp_effect_axiom(axiom) + "\n"
        for axiom in theory.functional_effect_axioms:
            res += pp_functional_effect_axiom(axiom) + "\n"

    res += "\nSuccessor State Axioms: \n"
    for axiom in theory.successor_state_axioms.values():
        res += pp_successor_state_axiom(axiom) + "\n"
    for axiom in theory.functional_ssas.values():
        res += pp_functional_successor_state_axiom(axiom) + "\n"
    return res


def _pp_head(name: str, params) -> str:
    return f"{name}({', '.join(v.name for v in params)})"


def pp_mapping(mapping, high: BasicActionTheory | None = None) -> str:
    """A refinement mapping, one line per image: ``m(A(x)) = ...`` for an action
    with one image, ``m_a(A(x))`` and ``m_s(A(x, r))`` for agent and system
    images, ``m(F(x)) = ...`` for a fluent. With the HL theory ``high`` (and the LL
    theory ``low``), the HL symbols without an entry are listed too, as implicit
    identities: they denote the LL symbol with the same name."""
    lines = []
    for name, entry in mapping.actions.items():
        lines.append(f"m({_pp_head(name, entry.params)}) = {pp_program(entry.program)}")
    for name, entry in mapping.agent_actions.items():
        lines.append(f"m_a({_pp_head(name, entry.params)}) = {pp_program(entry.program)}")
        images = mapping.system_actions.get(name)
        if isinstance(images, dict):
            for reaction, image in images.items():
                head = _pp_head(name, (*image.params, Var(reaction, Sort("Reaction"))))
                lines.append(f"m_s({head}) = {pp_program(image.program)}")
        elif images is not None:
            lines.append(f"m_s({_pp_head(name, images.params)}) = {pp_program(images.program)}")
    for name, entry in mapping.fluents.items():
        lines.append(f"m({_pp_head(name, entry.params)}) = {pp_formula(entry.formula)}")
    if high is not None:
        for name, symbol in high.actions.items():
            if name not in mapping.actions and name not in mapping.agent_actions:
                params = tuple(Var(f"x{i + 1}", s) for i, s in enumerate(symbol.arg_sorts))
                lines.append(f"m({_pp_head(name, params)}) = {_pp_head(name, params)}   (implicit)")
        for name, symbol in high.fluents.items():
            if name not in mapping.fluents:
                params = tuple(Var(f"x{i + 1}", s) for i, s in enumerate(symbol.arg_sorts))
                lines.append(f"m({_pp_head(name, params)}) = {_pp_head(name, params)}   (implicit)")
    return "\n".join(lines) + ("\n" if lines else "")


def pp(object) -> str:
    string = ""

    if isinstance(object, Formula):
        string = pp_formula(simplify(object))
    if isinstance(object, Term):
        string = pp_term(object)
    if isinstance(object, Program):
        string = pp_program(object)
    if isinstance(object, ActionPattern):
        string = pp_action_pattern(object)
    if isinstance(object, PredicateFluentPattern):
        string = pp_predicate_fluent_pattern(object)
    if isinstance(object, ActionPreconditionAxiom):
        string = pp_precondition_axiom(object)
    if isinstance(object, SuccessorStateAxiom):
        string = pp_successor_state_axiom(object)
    if isinstance(object, FunctionalSuccessorStateAxiom):
        string = pp_functional_successor_state_axiom(object)
    if isinstance(object, EffectAxiom):
        string = pp_effect_axiom(object)
    if isinstance(object, FunctionalEffectAxiom):
        string = pp_functional_effect_axiom(object)
    if isinstance(object, BasicActionTheory):
        string = pp_bat(object)

    if not string:
        raise TypeError(f"Unsupported type for pretty printing: {type(object)}")
    
    print(string)
