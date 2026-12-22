import Noether
import Noether.Generated.VerticalDiffusionTotal

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: vertical_diffusion_total_is_zero stmt-hash=e81a6abd2bad
theorem vertical_diffusion_total_is_zero (f0 : ℝ) (f1 : ℝ) (f2 : ℝ) (f3 : ℝ) (k0 : ℝ) (k1 : ℝ) (k2 : ℝ) (k3 : ℝ) (z0 : ℝ) (z1 : ℝ) (z2 : ℝ) (z3 : ℝ) (hdom0 : ((((0.5 : ℝ) * (z1 + z2)) - ((0.5 : ℝ) * (z0 + z1)))) ≠ 0) (hdom1 : ((z2 - z1)) ≠ 0) (hdom2 : ((((0.5 : ℝ) * (z2 + z3)) - ((0.5 : ℝ) * (z1 + z2)))) ≠ 0) :
    (((((0 : ℝ) * (z1 - z0)) + (((((((0.5 : ℝ) * (k2 + k1)) * (f2 - f1)) / (z2 - z1)) - (0 : ℝ)) / (((0.5 : ℝ) * (z1 + z2)) - ((0.5 : ℝ) * (z0 + z1)))) * (((0.5 : ℝ) * (z1 + z2)) - ((0.5 : ℝ) * (z0 + z1))))) + ((((0 : ℝ) - ((((0.5 : ℝ) * (k2 + k1)) * (f2 - f1)) / (z2 - z1))) / (((0.5 : ℝ) * (z2 + z3)) - ((0.5 : ℝ) * (z1 + z2)))) * (((0.5 : ℝ) * (z2 + z3)) - ((0.5 : ℝ) * (z1 + z2))))) + ((0 : ℝ) * ((z3 + ((0.5 : ℝ) * (z3 - z2))) - ((0.5 : ℝ) * (z2 + z3))))) = (0 : ℝ) := by
  -- a thickness cancels the one in the divergence, and the one flux left telescopes
  rw [div_mul_cancel₀ _ hdom0, div_mul_cancel₀ _ hdom2]
  ring

end Noether.Generated
