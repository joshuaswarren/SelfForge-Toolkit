/-
SelfForge Lean proof SFT export fixture: accepted training proof.
It is intentionally separate from the Coreglass held-out arithmetic problems.
-/

/-- Adding zero on the right preserves a natural number. -/
theorem add_zero_right (n : Nat) : n + 0 = n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg Nat.succ ih


#print axioms add_zero_right
#check @add_zero_right
