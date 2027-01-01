/- Two-bit XOR algebra for the held-out kernel-spec benchmark.
   The definitions are the candidate's own; the pinned statements only
   constrain the theorem types. -/

inductive Bit | zero | one

def zero : Bit := Bit.zero

def bitXor : Bit → Bit → Bit
  | .zero, b => b
  | .one, .zero => .one
  | .one, .one => .zero

theorem bitxor_comm (a b : Bit) : bitXor a b = bitXor b a := by
  cases a <;> cases b <;> rfl

#print axioms bitxor_comm
#check @bitxor_comm
