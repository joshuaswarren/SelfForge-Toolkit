; Verification proof obligation for the signed 32-bit ReLU kernel.
; If x is negative the kernel emits zero; otherwise it emits x. There is no
; input whose output is signed-negative, so this negated property is UNSAT.
(set-logic QF_BV)
(declare-fun x () (_ BitVec 32))
(define-fun relu ((v (_ BitVec 32))) (_ BitVec 32)
  (ite (bvslt v #x00000000) #x00000000 v))
(assert (bvslt (relu x) #x00000000))
