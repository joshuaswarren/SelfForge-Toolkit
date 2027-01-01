/-
Kernel spec: `clamp_s32_bounds` (verification split).

Lean 4 companion to `specs/kernel/clamp_s32_bounds.smt2`: the signed clamp to
[-5, 7] never returns a word outside that interval.

The file is deliberately self-contained — no `import`, no Lake workspace — so
the pinned Lean toolchain alone can check it and `scripts/lean_kernel_spec_prover.py`
can hash exactly the bytes it compiles.

Words are two's-complement 32-bit values carried as `Nat` below `2 ^ 32`;
`signedLt` is the signed comparison the kernel branches on. `-5` is
`0xfffffffb = 4294967291` and `7` is `0x00000007`.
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

/-- Lower clamp bound: `-5` as a two's-complement 32-bit word. -/
def lowerBound : Nat := 4294967291

/-- Upper clamp bound: `7` as a two's-complement 32-bit word. -/
def upperBound : Nat := 7

/-- The signed clamp kernel. -/
def clampS32 (x : Nat) : Nat :=
  if signedLt x lowerBound then lowerBound
  else if signedLt upperBound x then upperBound
  else x

theorem signedLt_lower_lower : signedLt lowerBound lowerBound = false := by decide

theorem signedLt_upper_lower : signedLt upperBound lowerBound = false := by decide

theorem signedLt_upper_upper : signedLt upperBound upperBound = false := by decide

theorem lowerBound_in_word_range : lowerBound < wordModulus := by decide

theorem upperBound_in_word_range : upperBound < wordModulus := by decide

/-- Verification obligation: the output is neither below `-5` nor above `7`. -/
theorem clamp_s32_bounds (x : Nat) :
    signedLt (clampS32 x) lowerBound = false ∧ signedLt upperBound (clampS32 x) = false := by
  unfold clampS32
  cases h1 : signedLt x lowerBound
  · cases h2 : signedLt upperBound x
    · simp [h1, h2]
    · exact ⟨signedLt_upper_lower, signedLt_upper_upper⟩
  · exact ⟨signedLt_lower_lower, signedLt_upper_lower⟩

/-- The kernel keeps its output inside the 32-bit word range. -/
theorem clamp_s32_in_word_range (x : Nat) (hx : x < wordModulus) : clampS32 x < wordModulus := by
  unfold clampS32
  cases h1 : signedLt x lowerBound
  · cases h2 : signedLt upperBound x
    · simp [h1, h2]
      exact hx
    · exact upperBound_in_word_range
  · exact lowerBound_in_word_range

#print axioms clamp_s32_bounds
#print axioms clamp_s32_in_word_range
#check @clamp_s32_bounds
#check @clamp_s32_in_word_range
