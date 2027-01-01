/-
Kernel spec: `uavg_widened_no_overflow` (verification split).

Lean 4 companion to `specs/kernel/uavg_exact_no_overflow.smt2`, covering the
widening premise of the exact unsigned average: the exact path zero-extends
both 32-bit operands to 33 bits before adding, so the widened sum must fit in
33 bits without wrapping. Bit-exact equality with the fast
`(a & b) + ((a ^ b) >> 1)` path stays z3-verified in the SMT track — proving it
needs a bit-vector library this pinned core-only toolchain does not ship.

The file is deliberately self-contained — no `import`, no Lake workspace — so
the pinned Lean toolchain alone can check it and `scripts/lean_kernel_spec_prover.py`
can hash exactly the bytes it compiles.
-/

def wordModulus : Nat := 2 ^ 32

def widenedModulus : Nat := 2 ^ 33

/-- Verification obligation: two 32-bit words widen and add without overflow. -/
theorem uavg_widened_sum_no_overflow (a b : Nat) (ha : a < wordModulus) (hb : b < wordModulus) :
    a + b < widenedModulus := by
  have h : a + b < wordModulus + wordModulus := Nat.add_lt_add ha hb
  have heq : wordModulus + wordModulus = widenedModulus := by decide
  rw [heq] at h
  exact h

#print axioms uavg_widened_sum_no_overflow
#check @uavg_widened_sum_no_overflow
