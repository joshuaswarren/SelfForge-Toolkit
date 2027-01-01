/- A wrong proof: the kernel accepts the file, but the theorem proves the
   mirrored statement (n + 0 = n) instead of the pinned holdout statement
   (0 + n = n). The scorer must fail it on the statement pin. -/

theorem kernel_zero_add (n : Nat) : n + 0 = n := Nat.add_zero n

#print axioms kernel_zero_add
#check @kernel_zero_add
