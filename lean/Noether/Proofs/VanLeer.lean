import Noether
import Noether.Generated.VanLeer

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: van_leer_bounded stmt-hash=2b9c7b4cbf34
theorem van_leer_bounded {n : ℕ} (r : Tensor [n]) (hdom0 : ∀ i, (((Tensor.replicate (1 : ℝ)) + (Tensor.map₂ min (Tensor.replicate (1e+20 : ℝ)) (Tensor.map₂ max (Tensor.replicate (0 : ℝ)) r))) : Tensor [n]) i ≠ 0) :
    ∀ i0, ((0 : ℝ) ≤ (((van_leer r) : Tensor [n]) i0)) ∧ ((((van_leer r) : Tensor [n]) i0) ≤ (2 : ℝ)) := by
  intro i
  -- a = min(1e20, max(0, r)) is what the kernel divides by 1 + a
  have a : (0:ℝ) ≤ min (1e20:ℝ) (max 0 (r i)) := le_min (by norm_num) (le_max_left _ _)
  have h : (van_leer r) i = 2 * min (1e20:ℝ) (max 0 (r i)) / (1 + min (1e20:ℝ) (max 0 (r i))) := by
    simp only [noether_simp]; rfl
  rw [h]
  constructor
  · positivity
  · rw [div_le_iff₀ (by linarith)]; linarith

end Noether.Generated
