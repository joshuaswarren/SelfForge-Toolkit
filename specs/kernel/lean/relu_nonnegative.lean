/-
Kernel spec: `relu_nonnegative` (verification split).

Lean 4 companion to `specs/kernel/relu_nonnegative.smt2`: no input makes the
signed 32-bit ReLU kernel emit a negative value.

The file is deliberately self-contained — no `import`, no Lake workspace — so
the pinned Lean toolchain alone can check it and `scripts/lean_kernel_spec_prover.py`
can hash exactly the bytes it compiles.

Words are two's-complement 32-bit values carried as `Nat` below `2 ^ 32`;
`signedLt` is the signed comparison the kernel branches on.
-/

def wordModulus : Nat := 2 ^ 32

def signThreshold : Nat := 2 ^ 31

/-- Sign bit of a two's-complement 32-bit word. -/
def signBit (x : Nat) : Bool := decide (signThreshold ≤ x)

/-- Signed less-than over two's-complement 32-bit words. -/
def signedLt (a b : Nat) : Bool :=
  match signBit a, signBit b with
  | true, false => true
  | false, true => false
  | _, _ => decide (a < b)

/-- The signed 32-bit ReLU kernel: negative in, zero out. -/
def relu (x : Nat) : Nat := if signedLt x 0 then 0 else x

theorem signedLt_zero_zero : signedLt 0 0 = false := by decide

theorem zero_in_word_range : 0 < wordModulus := by decide

/-- Verification obligation: the kernel never returns a signed-negative word. -/
theorem relu_nonnegative (x : Nat) : signedLt (relu x) 0 = false := by
  unfold relu
  cases h : signedLt x 0
  · exact h
  · exact signedLt_zero_zero

/-- The kernel keeps its output inside the 32-bit word range. -/
theorem relu_in_word_range (x : Nat) (hx : x < wordModulus) : relu x < wordModulus := by
  unfold relu
  cases h : signedLt x 0
  · exact hx
  · exact zero_in_word_range

#print axioms relu_nonnegative
#print axioms relu_in_word_range
#check @relu_nonnegative
#check @relu_in_word_range
