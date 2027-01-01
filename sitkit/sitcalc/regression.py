from __future__ import annotations

from .formulas import *
from .terms import *
from .theory import *
from .instantiate import *
from .situation_ops import *
from .simplification import *
from .substitution import free_object_vars, free_object_vars_term, fresh_var_like, subst_formula
from .traversal import (
    immediate_terms, immediate_subterms, map_immediate_terms, map_immediate_subterms,
    map_immediate_subformulas,
)
from sitkit.golog.programs import *
from sitkit.golog.substitution import free_object_vars_program, subst_program

__all__ = ["regress_through_program", "regress_through_agent_program", "regress_for_every_reaction", "regress",
           "regress_to_S0"]


_ATOM_TYPES = (Predicate, PredicateFluent, Poss, Eq, Comparison)


def _find_innermost_ff_at_do(term: Term):
    """An innermost functional-fluent term evaluated at a ``do`` situation
    inside ``term`` (children are inspected before the term itself), or None."""
    for sub in immediate_subterms(term):
        found = _find_innermost_ff_at_do(sub)
        if found is not None:
            return found
    if isinstance(term, FunctionalFluentTerm) and isinstance(term.situation, DoTerm):
        return term
    return None


def _find_ff_at_do(formula: Formula):
    """A functional fluent at a ``do`` situation occurring in an atom's terms."""
    for t in immediate_terms(formula):
        found = _find_innermost_ff_at_do(t)
        if found is not None:
            return found
    return None


def _replace_term(term: Term, old: Term, new: Term) -> Term:
    if term == old:
        return new
    return map_immediate_subterms(term, lambda t: _replace_term(t, old, new))


def _replace_term_in_formula(formula: Formula, old: Term, new: Term) -> Formula:
    formula = map_immediate_terms(formula, lambda t: _replace_term(t, old, new))
    return map_immediate_subformulas(formula, lambda g: _replace_term_in_formula(g, old, new))


def _lift_functional_fluent(formula: Formula, ff: FunctionalFluentTerm, theory) -> Formula:
    """Reiter's functional regression step: an atom ``A[...f(t,do(a,s))...]``
    becomes ``exists y. ( f(t,do(a,s)) = y )_via-SSA & A[...f.../y]``."""
    y = fresh_var_like(Var("v", ff.result_sort), free_object_vars(formula))
    ssa = theory.get_functional_ssa(ff.name)
    phi = instantiate_functional_ssa(ssa, ff, y)
    replaced = _replace_term_in_formula(formula, ff, y)
    return Exists((y,), And((phi, replaced)))


def regress_through_program(
    formula: Formula,
    program: Program,
    situation: SituationTerm,
    theory: BasicActionTheory,
) -> Formula:
    """Existentially-extended regression R[phi, delta] (Luo et al. 2020, Def. 20).

    Given a situation-suppressed goal ``formula`` (or one already uniform in
    ``situation``) and an iteration-free Golog program ``program``, returns a
    formula uniform in ``situation`` expressing that there is an execution of
    ``program`` from ``situation`` after which the goal holds. Formally
    (Prop. 8): ``D |= R[phi, delta] == exists s'. Do(delta, situation, s') & phi[s']``.

    The result is always a state formula uniform in ``situation``, regardless of
    the shape of ``program``.
    """
    return _regress_through(_uniform_goal(formula, situation), program, situation, theory)


def regress_through_agent_program(
    formula: Formula,
    program: Program,
    situation: SituationTerm,
    theory: BasicActionTheory,
) -> Formula:
    """:func:`regress_through_program` for an agent program of an NDBAT: each call
    ``B(x)`` of an action with reactions, without its reaction, is read as
    ``pi e. B(x, e)`` (:func:`sitkit.golog.restriction.system_program`). The
    agent precondition is not used: under reaction independence and reaction
    existence, ``Poss_ag(B(x))`` is ``exists e. Poss(B(x, e))``."""
    from sitkit.golog.restriction import system_program
    return regress_through_program(formula, system_program(program, theory), situation, theory)


def regress_for_every_reaction(
    formula: Formula,
    program: Program,
    situation: SituationTerm,
    theory: BasicActionTheory,
) -> Formula:
    """``W[phi, delta]``: the agent can execute the iteration-free agent program ``delta`` of an NDBAT to its end,
    and reach a state where ``phi`` holds, whatever the reactions of the environment are.

    It is :func:`regress_through_program`, except for a call ``B(x)`` of an action with reactions, without its reaction:

        W[phi, B(x)] = R_D[Poss_ag(B(x), s) & forall e. (Poss(B(x, e), s) -> phi(do(B(x, e), s)))]

    The choices and the picks of the program stay with the agent, who makes each of them before the reactions that
    follow it. So the formula is a sufficient condition, and also a necessary one when the program is
    situation-determined: otherwise, with ``(b; phi?; c) | (b; ~phi?; d)``, an agent that chooses after the reaction
    of ``b`` can do more. An action without reactions, or with its reaction written, is regressed as usual."""
    return _regress_through(_uniform_goal(formula, situation), program, situation, theory, every_reaction=True)


def _uniform_goal(formula: Formula, situation: SituationTerm) -> Formula:
    if is_situation_suppressed(formula):
        return restore_situation(formula, situation)
    if is_uniform_in(formula, situation):
        return formula
    raise ValueError("Goal must be situation-suppressed or uniform in the given situation.")


def _regress_agent_call(goal: Formula, call: PrimAction, situation: SituationTerm, theory) -> Formula:
    """``W[goal, B(x)]`` for a call without its reaction."""
    from sitkit.sitcalc.ndbat import REACTION
    given = {v for t in call.args for v in free_object_vars_term(t)}
    e = fresh_var_like(Var("e", REACTION), given | free_object_vars(goal))
    a = ActionConst(call.name, call.args + (e,))
    goal = _rename_bound(goal, given | {e})
    after = restore_situation(suppress_situation(goal), DoTerm(a, situation))
    axiom = theory.agent_precondition_axioms[call.name]
    possible = subst_formula(axiom.rhs, {**dict(zip(axiom.action.params, call.args)), axiom.situation: situation})
    return regress(And((possible, Forall((e,), Implies(Poss(a, situation), after)))), theory)


def _regress_through(
    goal: Formula,
    program: Program,
    situation: SituationTerm,
    theory: BasicActionTheory,
    every_reaction: bool = False,
) -> Formula:
    # Invariant: ``goal`` is uniform in ``situation``; the result is too.

    if isinstance(program, Nil):
        # R[phi, nil] = phi[situation]
        return goal

    if isinstance(program, PrimAction):
        if every_reaction:
            from sitkit.golog.restriction import is_agent_call
            if is_agent_call(program, theory):
                return _regress_agent_call(goal, program, situation, theory)
        # R[phi, alpha] = R_D[Poss(alpha, s) & phi(do(alpha, s))]
        # The goal is moved under do(a, s): its binders must not capture the
        # variables of the action (a goal "exists x. ~F(x)" through a(x)).
        a = as_action_term(program)
        goal = _rename_bound(goal, free_object_vars_term(a))
        shifted_goal = restore_situation(suppress_situation(goal), DoTerm(a, situation))
        return regress(And((Poss(a, situation), shifted_goal)), theory)

    if isinstance(program, TestFormula):
        # R[phi, psi?] = psi[situation] & phi[situation]
        condition = program.condition
        if is_situation_suppressed(condition):
            condition = restore_situation(condition, situation)
        return And((condition, goal))

    if isinstance(program, Seq):
        # R[phi, d1; d2] = R[R[phi, d2], d1]
        inner = _regress_through(goal, program.second, situation, theory, every_reaction)
        return _regress_through(inner, program.first, situation, theory, every_reaction)

    if isinstance(program, Choice):
        # R[phi, d1 | d2] = R[phi, d1] | R[phi, d2]
        return Or((
            _regress_through(goal, program.left, situation, theory, every_reaction),
            _regress_through(goal, program.right, situation, theory, every_reaction),
        ))

    if isinstance(program, IfThenElse):
        # R[phi, if psi then d1 else d2] = R[phi, (psi?; d1) | (~psi?; d2)];
        # the deterministic conditional regresses as the disjunction it stands for.
        desugared = Choice(
            Seq(TestFormula(program.condition), program.then_branch),
            Seq(TestFormula(Not(program.condition)), program.else_branch),
        )
        return _regress_through(goal, desugared, situation, theory, every_reaction)

    if isinstance(program, Pick):
        # R[phi, (pi x) d(x)] = (exists x) R[phi, d(x)], with x renamed if it is
        # free in phi (the binder would capture it).
        variables, body = program.vars, program.body
        clash = set(variables) & free_object_vars(goal)
        if clash:
            taken = free_object_vars(goal) | free_object_vars_program(body) | set(variables)
            renaming = {}
            for v in variables:
                if v in clash:
                    renaming[v] = fresh_var_like(v, taken)
                    taken.add(renaming[v])
            variables = tuple(renaming.get(v, v) for v in variables)
            body = subst_program(body, renaming)
        return Exists(variables, _regress_through(goal, body, situation, theory, every_reaction))

    raise NotImplementedError(f"Unsupported program type: {type(program)}")


def _rename_bound(formula: Formula, avoid) -> Formula:
    """``formula`` with every bound variable in ``avoid`` renamed apart."""
    if not avoid:
        return formula
    if isinstance(formula, (Forall, Exists)):
        variables, body = formula.vars, formula.body
        clash = set(variables) & set(avoid)
        if clash:
            taken = set(avoid) | free_object_vars(body) | set(variables)
            renaming = {}
            for v in variables:
                if v in clash:
                    renaming[v] = fresh_var_like(v, taken)
                    taken.add(renaming[v])
            variables = tuple(renaming.get(v, v) for v in variables)
            body = subst_formula(body, renaming)
        return type(formula)(variables, _rename_bound(body, avoid))
    return map_immediate_subformulas(formula, lambda f: _rename_bound(f, avoid))


def _eq_functional_side(formula: Eq):
    """If ``formula`` is ``f(t, do(a, s)) = u`` (or ``u = f(...)``) with a single
    top-level functional fluent at a do situation and the other side free of any
    functional fluent at a do situation, return ``(ff, other)``; else ``None``."""
    left, right = formula.left, formula.right
    for ff, other in ((left, right), (right, left)):
        if (isinstance(ff, FunctionalFluentTerm) and isinstance(ff.situation, DoTerm)
                and _find_innermost_ff_at_do(other) is None):
            return ff, other
    return None


def regress(formula: Formula, theory: BasicActionTheory,) -> Formula:
    # Direct case f(t, do(a, s)) = u: substitute u for the value variable in the
    # functional successor state axiom (no existential needed -- this keeps the
    # common case, including inertial fluents, from accumulating redundant lifts).
    if isinstance(formula, Eq):
        pair = _eq_functional_side(formula)
        if pair is not None:
            ff, other = pair
            ssa = theory.get_functional_ssa(ff.name)
            return regress(instantiate_functional_ssa(ssa, ff, other), theory)

    # General functional-fluent lifting: an atom carrying a functional fluent at a
    # do situation (e.g. inside arithmetic or an order atom) is regressed by
    # introducing an existential for its value and replacing it via the SSA.
    if isinstance(formula, _ATOM_TYPES):
        ff = _find_ff_at_do(formula)
        if ff is not None:
            return regress(_lift_functional_fluent(formula, ff, theory), theory)

    if isinstance(formula, (Top, Bottom, Predicate, Eq, Comparison)):
        return formula

    if isinstance(formula, PredicateFluent) and not isinstance(formula.situation, DoTerm):
        return formula

    if isinstance(formula, PredicateFluent) and isinstance(formula.situation, DoTerm):
        rhs = instantiate_ssa(
            theory.get_ssa(formula.name),
            formula
        )

        return regress(rhs, theory)

    if isinstance(formula, Poss):
        rhs = instantiate_precondition_axiom(
                theory.get_precondition_axiom(formula.action.name),
                formula.action,
                formula.situation,
            )

        return regress(rhs, theory)

    if isinstance(formula, Not):
        return Not(regress(formula.body, theory))

    if isinstance(formula, And):
        return And(tuple(regress(part, theory) for part in formula.parts))

    if isinstance(formula, Or):
        return Or(tuple(regress(part, theory) for part in formula.parts))

    if isinstance(formula, Implies):
        return Implies(
            regress(formula.left, theory),
            regress(formula.right, theory),
        )

    if isinstance(formula, Iff):
        return Iff(
            regress(formula.left, theory),
            regress(formula.right, theory),
        )

    if isinstance(formula, Forall):
        return Forall(
            formula.vars,
            regress(formula.body, theory),
        )

    if isinstance(formula, Exists):
        return Exists(
            formula.vars,
            regress(formula.body, theory),
        )

    raise NotImplementedError(f"Unsupported formula type: {type(formula)}")


def regress_to_S0(formula: Formula, theory: BasicActionTheory) -> Formula:
    while not is_uniform_in_S0(formula):
        formula = regress(formula, theory)
        formula = simplify(formula)
    return formula
