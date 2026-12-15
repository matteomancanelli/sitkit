; Two places; start at a, visit b.
(define (problem move-p)
  (:domain move)
  (:objects a b - place)
  (:init (at a))
  (:goal (visited b)))
