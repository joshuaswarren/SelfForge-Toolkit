; Training proof obligation: ReLU(0) = 0 for the signed 32-bit kernel.
; The assertion is the negation of the property, so UNSAT proves it.
(set-logic QF_BV)
(define-fun relu ((v (_ BitVec 32))) (_ BitVec 32)
  (ite (bvslt v #x00000000) #x00000000 v))
(assert (not (= (relu #x00000000) #x00000000)))
