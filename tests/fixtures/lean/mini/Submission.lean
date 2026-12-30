namespace Mini

theorem one_add_one : 1 + 1 = 2 := by
  decide

theorem add_zero_mini (n : Nat) : n + 0 = n := by
  exact Nat.add_zero n

end Mini
