; Verification proof obligation for an overflow-safe unsigned average.
; fast_uavg uses (a & b) + ((a ^ b) >> 1); exact_uavg widens both operands
; to 33 bits before addition and unsigned division by two. A mismatch would
; be a counterexample, so DISTINCT being UNSAT proves bit-exact equality.
(set-logic QF_BV)
(declare-fun x () (_ BitVec 32))
(declare-fun y () (_ BitVec 32))
(define-fun fast_uavg ((a (_ BitVec 32)) (b (_ BitVec 32))) (_ BitVec 32)
  (bvadd (bvand a b) (bvlshr (bvxor a b) #x00000001)))
(define-fun exact_uavg ((a (_ BitVec 32)) (b (_ BitVec 32))) (_ BitVec 32)
  ((_ extract 31 0)
    (bvudiv (bvadd ((_ zero_extend 1) a) ((_ zero_extend 1) b))
            ((_ zero_extend 1) #x00000002))))
(assert (distinct (fast_uavg x y) (exact_uavg x y)))
