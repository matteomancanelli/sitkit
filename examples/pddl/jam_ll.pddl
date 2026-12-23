; The door that may jam (examples/yaml/jam_ll.yaml) in PDDL with oneof:
; push has two outcomes, r1 (the door opens) and r2 (it jams).
(define (domain jam-ll)
  (:requirements :strips :typing :negative-preconditions :non-deterministic)
  (:types door)
  (:constants door1 - door)
  (:predicates (Open ?d - door) (Jammed ?d - door))
  (:action push
    :parameters (?d - door)
    :precondition (and (not (Open ?d)) (not (Jammed ?d)))
    :effect (oneof (Open ?d) (Jammed ?d)))
  (:action kick
    :parameters (?d - door)
    :precondition (Jammed ?d)
    :effect (and (not (Jammed ?d)) (Open ?d))))
