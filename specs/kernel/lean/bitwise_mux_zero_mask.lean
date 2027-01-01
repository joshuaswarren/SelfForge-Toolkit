/-
Kernel spec: `bitwise_mux_zero_mask` (training split).

Lean 4 companion to `specs/kernel/bitwise_mux_zero_mask.smt2`: a bitwise mux
with an all-zero mask selects its false-path operand.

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

/-- Training obligation: an all-zero mask selects the false-path operand. -/
theorem bitwise_mux_zero_mask (a b : Word) : bitwiseMux a b zeroMask = b := by
  funext i
  dsimp [bitwiseMux, bitOr, bitAnd, bitNot, zeroMask]
  cases a i <;> cases b i <;> decide

#print axioms bitwise_mux_zero_mask
#check @bitwise_mux_zero_mask
