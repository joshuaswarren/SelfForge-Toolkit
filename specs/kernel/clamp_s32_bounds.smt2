; Verification proof obligation for a signed clamp kernel with lower=-5
; (0xfffffffb as two's-complement bits) and upper=7. The assertion asks for
; a counterexample outside the interval; UNSAT proves the bounds contract.
(set-logic QF_BV)
(declare-fun x () (_ BitVec 32))
(define-fun clamp_s32 ((v (_ BitVec 32))) (_ BitVec 32)
  (ite (bvslt v #xfffffffb)
       #xfffffffb
       (ite (bvsgt v #x00000007) #x00000007 v)))
(assert (or (bvslt (clamp_s32 x) #xfffffffb)
            (bvsgt (clamp_s32 x) #x00000007)))
