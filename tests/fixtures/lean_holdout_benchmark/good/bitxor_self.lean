/-- XOR with itself annihilates. -/

inductive Bit | zero | one

def zero : Bit := Bit.zero

def bitXor : Bit → Bit → Bit
  | .zero, b => b
  | .one, .zero => .one
  | .one, .one => .zero

theorem bitxor_self (a : Bit) : bitXor a a = zero := by
  cases a <;> rfl

#print axioms bitxor_self
#check @bitxor_self
