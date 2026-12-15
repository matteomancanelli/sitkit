from sitkit.io.printing import *
from sitkit.sitcalc.symbols import ActionSymbol, PredicateFluentSymbol
from sitkit.sitcalc.terms import *
from sitkit.sitcalc.formulas import *
from sitkit.sitcalc.axioms import *
from sitkit.sitcalc.theory import BasicActionTheory
from sitkit.sitcalc.instantiate import *
from sitkit.sitcalc.simplification import simplify
from sitkit.sitcalc.regression import regress_through_program, regress_to_S0
from sitkit.golog.programs import Nil, PrimAction, Seq


obj = Sort("Object")

door1 = Const("door1", obj)

x = Var("x", obj)
s = SituationVar("s")
a = ActionVar("a")

theory = BasicActionTheory("door")

# Symbols
theory.register_action(ActionSymbol("unlock", (obj,)))
theory.register_action(ActionSymbol("push", (obj,)))

theory.register_fluent(PredicateFluentSymbol("HasKey", (obj,)))
theory.register_fluent(PredicateFluentSymbol("Unlocked", (obj,)))
theory.register_fluent(PredicateFluentSymbol("Open", (obj,)))

# Initial state
theory.add_initial_axiom(PredicateFluent("HasKey", (door1,), S0()))
theory.add_initial_axiom(Not(PredicateFluent("Unlocked", (door1,), S0())))
theory.add_initial_axiom(Not(PredicateFluent("Open", (door1,), S0())))

# Preconditions
theory.add_precondition_axiom(
    ActionPreconditionAxiom(
        action=ActionPattern("unlock", (x,)),
        situation=s,
        rhs=PredicateFluent("HasKey", (x,), s),
    )
)

theory.add_precondition_axiom(
    ActionPreconditionAxiom(
        action=ActionPattern("push", (x,)),
        situation=s,
        rhs=PredicateFluent("Unlocked", (x,), s),
    )
)

# SSA for Unlocked
theory.add_successor_state_axiom(
    SuccessorStateAxiom(
        fluent=PredicateFluentPattern(name="Unlocked", params=(x,)),
        action=a,
        situation=s,
        rhs=Or((
            Eq(a, ActionConst("unlock", (x,))),
            PredicateFluent("Unlocked", (x,), s),
        )),
    )
)

# SSA for Open
theory.add_successor_state_axiom(
    SuccessorStateAxiom(
        fluent=PredicateFluentPattern(name="Open", params=(x,)),
        action=a,
        situation=s,
        rhs=Or((
            Eq(a, ActionConst("push", (x,))),
            PredicateFluent("Open", (x,), s),
        )),
    )
)

# Inertial SSA for HasKey
theory.add_successor_state_axiom(
    SuccessorStateAxiom(
        fluent=PredicateFluentPattern(name="HasKey", params=(x,)),
        action=a,
        situation=s,
        rhs=PredicateFluent("HasKey", (x,), s),
    )
)

program = Seq(
    PrimAction("unlock", (door1,)),
    PrimAction("push", (door1,))
)

goal = SuppressedPredicateFluent("Open", (door1,))

result = regress_through_program(goal, program, S0(), theory)
result = simplify(result)

pp(theory)

print("\nFormula:")
pp(goal)

print("\nProgram: ")
pp(program)

print("\nRegressed formula:")
pp(result)

#################
goal2 = Not(SuppressedPredicateFluent("Open", (door1,)))

result = regress_through_program(goal2, program, S0(), theory)
result = simplify(result)

print("\nFormula:")
pp(goal2)

print("\nProgram: ")
pp(program)

print("\nRegressed formula:")
pp(result)


##################
program2 = Seq(
    PrimAction("unlock", (door1,)),
    Nil()
)

result = regress_through_program(goal, program2, S0(), theory)
result = simplify(result)

print("\nFormula:")
pp(goal)

print("\nProgram: ")
pp(program2)

print("\nRegressed formula:")
pp(result)

