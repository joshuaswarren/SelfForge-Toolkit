/-- Nat addition commutes. -/
theorem kernel_add_comm (a b : Nat) : a + b = b + a := Nat.add_comm a b

#print axioms kernel_add_comm
#check @kernel_add_comm
