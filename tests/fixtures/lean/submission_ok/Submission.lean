import Mathlib.Data.Nat.Basic
import Submission.Helper

namespace OAI

namespace Demo

/-- Doubling, defined the slow way. -/
def double (n : Nat) : Nat := n + n

theorem double_zero : double 0 = 0 := by
  simp [double]

theorem double_pos (n : Nat) : 0 < double (n + 1) := by
  simp [double]
  omega

end Demo

end OAI
