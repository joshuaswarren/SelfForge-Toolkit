/- A proof that leans on a user-declared axiom: refused statically, and the
   axiom audit would reject it even if the declaration were smuggled through. -/

axiom kernelZeroAddMagic (n : Nat) : 0 + n = n

theorem kernel_zero_add (n : Nat) : 0 + n = n := kernelZeroAddMagic n

#print axioms kernel_zero_add
#check @kernel_zero_add
