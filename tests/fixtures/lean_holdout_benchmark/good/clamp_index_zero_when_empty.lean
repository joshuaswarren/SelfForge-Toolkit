/-- Clamping into an empty range stays at zero. -/

def clampIndex (i n : Nat) : Nat := min i (n - 1)

theorem clamp_index_zero_when_empty (i : Nat) : clampIndex i 0 = 0 := by
  rw [clampIndex, Nat.min_def, Nat.zero_sub]
  match Nat.decLe i 0 with
  | isTrue h => rw [if_pos h, Nat.eq_zero_of_le_zero h]
  | isFalse h => rw [if_neg h]

#print axioms clamp_index_zero_when_empty
#check @clamp_index_zero_when_empty
