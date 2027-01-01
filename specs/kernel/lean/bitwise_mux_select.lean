/-
Kernel spec: `bitwise_mux_select` (verification split).

Lean 4 companion to `specs/kernel/bitwise_mux_select.smt2`: under the mask
invariant (all-zero or all-one), the bitwise mux selects the false-path
operand for zero and the true-path operand for all-one.

The file is deliberately self-contained — no `import`, no Lake workspace — so
the pinned Lean toolchain alone can check it and `scripts/lean_kernel_spec_prover.py`
can hash exactly the bytes it compiles.

Words are 32-bit vectors carried as bit functions `Fin 32 → Bool`, so the
bitwise operators are pointwise and the obligations reduce to `Bool` facts.
-/

/-- A 32-bit word, bit `i` being `w i`. -/
abbrev Word := Fin 32 → Bool

def bitAnd (a b : Word) : Word := fun i => a i && b i

def bitOr (a b : Word) : Word := fun i => a i || b i

def bitNot (a : Word) : Word := fun i => !a i

/-- `(a && m) || (b && !m)`: the kernel's branch-free select. -/
def bitwiseMux (a b m : Word) : Word :=
  bitOr (bitAnd a m) (bitAnd b (bitNot m))

def zeroMask : Word := fun _ => false

def onesMask : Word := fun _ => true

/-- An all-zero mask selects the false-path operand. -/
theorem bitwise_mux_zero_mask (a b : Word) : bitwiseMux a b zeroMask = b := by
  funext i
  dsimp [bitwiseMux, bitOr, bitAnd, bitNot, zeroMask]
  cases a i <;> cases b i <;> decide

/-- An all-one mask selects the true-path operand. -/
theorem bitwise_mux_ones_mask (a b : Word) : bitwiseMux a b onesMask = a := by
  funext i
  dsimp [bitwiseMux, bitOr, bitAnd, bitNot, onesMask]
  cases a i <;> cases b i <;> decide

/-- Verification obligation: the mask invariant gives the select contract. -/
theorem bitwise_mux_select (a b m : Word) (hm : m = zeroMask ∨ m = onesMask) :
    (m = zeroMask ∧ bitwiseMux a b m = b) ∨ (m = onesMask ∧ bitwiseMux a b m = a) := by
  cases hm with
  | inl h => exact Or.inl ⟨h, by rw [h]; exact bitwise_mux_zero_mask a b⟩
  | inr h => exact Or.inr ⟨h, by rw [h]; exact bitwise_mux_ones_mask a b⟩

#print axioms bitwise_mux_select
#check @bitwise_mux_select
