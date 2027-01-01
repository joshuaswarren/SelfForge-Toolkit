/-- zero is the right identity of XOR. -/

inductive Bit | zero | one

def zero : Bit := Bit.zero

def bitXor : Bit → Bit → Bit
  | .zero, b => b
  | .one, .zero => .one
  | .one, .one => .zero

theorem bitxor_zero (a : Bit) : bitXor a zero = a := by
  cases a <;> rfl

#print axioms bitxor_zero
#check @bitxor_zero
