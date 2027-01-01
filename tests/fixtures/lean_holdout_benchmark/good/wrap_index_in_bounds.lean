/-- Wrapping an index with a modulus stays inside the range. -/

def wrapIndex (i n : Nat) : Nat := i % n

theorem wrap_index_in_bounds (i n : Nat) : 0 < n → wrapIndex i n < n := by
  intro hn
  simp only [wrapIndex]
  exact Nat.mod_lt i hn

#print axioms wrap_index_in_bounds
#check @wrap_index_in_bounds
