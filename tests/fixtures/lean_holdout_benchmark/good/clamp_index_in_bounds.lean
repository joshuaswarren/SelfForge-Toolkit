/-- Index clamping keeps an index inside a non-empty range. -/

def clampIndex (i n : Nat) : Nat := min i (n - 1)

theorem clamp_index_in_bounds (i n : Nat) : 0 < n → clampIndex i n < n := by
  intro hn
  simp only [clampIndex, Nat.min_def]
  match Nat.decLe i (n - 1) with
  | isTrue h => rw [if_pos h]; exact Nat.lt_of_le_of_lt h (Nat.sub_lt hn (by decide))
  | isFalse h => rw [if_neg h]; exact Nat.sub_lt hn (by decide)

#print axioms clamp_index_in_bounds
#check @clamp_index_in_bounds
