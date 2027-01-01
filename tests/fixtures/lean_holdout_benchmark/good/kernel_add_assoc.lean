/-- Nat addition associates. -/
theorem kernel_add_assoc (a b c : Nat) : a + b + c = a + (b + c) :=
  Nat.add_assoc a b c

#print axioms kernel_add_assoc
#check @kernel_add_assoc
