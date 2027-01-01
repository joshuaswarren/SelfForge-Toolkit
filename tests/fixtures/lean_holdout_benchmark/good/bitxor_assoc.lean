/-- XOR associates. -/

inductive Bit | zero | one

def zero : Bit := Bit.zero

def bitXor : Bit → Bit → Bit
  | .zero, b => b
  | .one, .zero => .one
  | .one, .one => .zero

theorem bitxor_assoc (a b c : Bit) : bitXor (bitXor a b) c = bitXor a (bitXor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

#print axioms bitxor_assoc
#check @bitxor_assoc
