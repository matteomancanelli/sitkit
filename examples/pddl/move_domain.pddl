; A small typed STRIPS domain: move between places, remembering the visited ones.
; See the PDDL section of the README.
(define (domain move)
  (:requirements :strips :typing)
  (:types place)
  (:predicates (at ?p - place) (visited ?p - place))
  (:action go
    :parameters (?from - place ?to - place)
    :precondition (at ?from)
    :effect (and (not (at ?from)) (at ?to) (visited ?to))))
