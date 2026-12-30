import Mathlib.Data.Nat.Basic

namespace OAI

namespace Demo

/-- Doubling, defined the slow way. -/
def double (n : Nat) : Nat := n + n

theorem double_zero : double 0 = 0 := by
  sorry

theorem double_pos (n : Nat) : 0 < double (n + 1) := by
  sorry

end Demo

end OAI
