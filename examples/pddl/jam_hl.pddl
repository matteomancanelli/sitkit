; The high level of the door that may jam (examples/yaml/jam_hl.yaml).
(define (domain jam-hl)
  (:requirements :strips :typing :negative-preconditions :non-deterministic)
  (:types door)
  (:constants door1 - door)
  (:predicates (Open ?d - door) (Jammed ?d - door))
  (:action open
    :parameters (?d - door)
    :precondition (and (not (Open ?d)) (not (Jammed ?d)))
    :effect (Open ?d))
  (:action try
    :parameters (?d - door)
    :precondition (and (not (Open ?d)) (not (Jammed ?d)))
    :effect (oneof (Open ?d) (Jammed ?d))))
