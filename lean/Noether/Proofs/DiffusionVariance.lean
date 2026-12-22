import Noether
import Noether.Generated.DiffusionVariance

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: diffusion_variance_never_positive stmt-hash=40ec69d8bd37
theorem diffusion_variance_never_positive (f0 : ℝ) (f1 : ℝ) (f2 : ℝ) (f3 : ℝ) (k : ℝ) (lx : ℝ) (ly : ℝ) (hyp0 : lx > (0 : ℝ)) (hyp1 : ly > (0 : ℝ)) (hyp2 : k > (0 : ℝ)) (hdom0 : ((lx / (2 : ℝ))) ≠ 0) (hdom1 : ((2 : ℝ)) ≠ 0) (hdom2 : ((ly / (2 : ℝ))) ≠ 0) :
    ((((((((((((((((0 : ℝ) + (0 : ℝ)) + (0 : ℝ)) + (0 : ℝ)) + (0 : ℝ)) + (f0 * (((((k * (f1 - f0)) / (lx / (2 : ℝ))) - (0 : ℝ)) / (lx / (2 : ℝ))) + ((((k * (f2 - f0)) / (ly / (2 : ℝ))) - (0 : ℝ)) / (ly / (2 : ℝ)))))) + (f1 * ((((0 : ℝ) - ((k * (f1 - f0)) / (lx / (2 : ℝ)))) / (lx / (2 : ℝ))) + ((((k * (f3 - f1)) / (ly / (2 : ℝ))) - (0 : ℝ)) / (ly / (2 : ℝ)))))) + (0 : ℝ)) + (0 : ℝ)) + (f2 * (((((k * (f3 - f2)) / (lx / (2 : ℝ))) - (0 : ℝ)) / (lx / (2 : ℝ))) + (((0 : ℝ) - ((k * (f2 - f0)) / (ly / (2 : ℝ)))) / (ly / (2 : ℝ)))))) + (f3 * ((((0 : ℝ) - ((k * (f3 - f2)) / (lx / (2 : ℝ)))) / (lx / (2 : ℝ))) + (((0 : ℝ) - ((k * (f3 - f1)) / (ly / (2 : ℝ)))) / (ly / (2 : ℝ)))))) + (0 : ℝ)) + (0 : ℝ)) + (0 : ℝ)) + (0 : ℝ)) + (0 : ℝ)) ≤ (0 : ℝ) := by
  have hx : lx ≠ 0 := ne_of_gt hyp0
  have hy : ly ≠ 0 := ne_of_gt hyp1
  -- summation by parts: minus the squared differences across the faces
  have key : ∀ A : ℝ, A = -(4 * k * (((f1 - f0) / lx) ^ 2 + ((f3 - f2) / lx) ^ 2 + ((f2 - f0) / ly) ^ 2 + ((f3 - f1) / ly) ^ 2)) → A ≤ 0 := by
    intro A h; rw [h]; have hk : (0:ℝ) ≤ k := le_of_lt hyp2
    have : 0 ≤ 4 * k * (((f1 - f0) / lx) ^ 2 + ((f3 - f2) / lx) ^ 2 + ((f2 - f0) / ly) ^ 2 + ((f3 - f1) / ly) ^ 2) := by positivity
    linarith
  apply key
  field_simp
  ring

end Noether.Generated
