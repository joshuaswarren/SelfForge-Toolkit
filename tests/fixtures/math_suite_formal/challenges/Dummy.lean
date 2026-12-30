namespace Dummy

def double (n : Nat) : Nat := n + n

theorem double_two : double 2 = 4 := by
  sorry

theorem double_eq (n : Nat) : double n = n + n := by
  sorry

end Dummy
