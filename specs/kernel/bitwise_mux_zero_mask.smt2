; Training proof obligation: a zero mask selects the false-path operand.
; The assertion is the negation of the property, so UNSAT proves it.
(set-logic QF_BV)
(declare-fun a () (_ BitVec 32))
(declare-fun b () (_ BitVec 32))
(define-fun bitwise_mux ((x (_ BitVec 32)) (y (_ BitVec 32)) (m (_ BitVec 32))) (_ BitVec 32)
  (bvor (bvand x m) (bvand y (bvnot m))))
(assert (distinct (bitwise_mux a b #x00000000) b))
