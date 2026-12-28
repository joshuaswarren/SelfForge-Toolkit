; Verification proof obligation for a bitwise mux/select kernel.
; Under the stated mask invariant (all-zero or all-one), the select must be
; b for zero and a for all-one. The final assertion asks whether that
; contract can fail; UNSAT proves no counterexample exists.
(set-logic QF_BV)
(declare-fun a () (_ BitVec 32))
(declare-fun b () (_ BitVec 32))
(declare-fun mask () (_ BitVec 32))
(define-fun bitwise_mux ((x (_ BitVec 32)) (y (_ BitVec 32)) (m (_ BitVec 32))) (_ BitVec 32)
  (bvor (bvand x m) (bvand y (bvnot m))))
(assert (or (= mask #x00000000) (= mask #xffffffff)))
(assert (not (or (and (= mask #x00000000) (= (bitwise_mux a b mask) b))
                 (and (= mask #xffffffff) (= (bitwise_mux a b mask) a)))))
