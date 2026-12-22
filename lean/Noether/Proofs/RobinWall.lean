import Noether
import Noether.Generated.RobinWall

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: robin_wall_is_zero stmt-hash=94e2b334ab25
theorem robin_wall_is_zero (f0 : ℝ) (f1 : ℝ) (f2 : ℝ) (a : ℝ) (b : ℝ) (c : ℝ) (lx : ℝ) (w0 : ℝ) (w1 : ℝ) (hyp0 : lx > (0 : ℝ)) (hdom0 : (((a / (2 : ℝ)) + (b / ((1 : ℝ) * (lx / (3 : ℝ)))))) ≠ 0) (hdom1 : ((2 : ℝ)) ≠ 0) (hdom2 : (((1 : ℝ) * (lx / (3 : ℝ)))) ≠ 0) (hdom3 : ((3 : ℝ)) ≠ 0) (hdom4 : ((lx / (3 : ℝ))) ≠ 0) :
    ((w0 * ((((a * (0.5 : ℝ)) * (((c - (f0 * ((a / (2 : ℝ)) - (b / ((1 : ℝ) * (lx / (3 : ℝ))))))) / ((a / (2 : ℝ)) + (b / ((1 : ℝ) * (lx / (3 : ℝ)))))) + f0)) + ((b * (((c - (f0 * ((a / (2 : ℝ)) - (b / ((1 : ℝ) * (lx / (3 : ℝ))))))) / ((a / (2 : ℝ)) + (b / ((1 : ℝ) * (lx / (3 : ℝ)))))) - f0)) / (lx / (3 : ℝ)))) - c)) + (w1 * ((((a * (0.5 : ℝ)) * (((c - (f2 * ((a / (2 : ℝ)) - (b / ((1 : ℝ) * (lx / (3 : ℝ))))))) / ((a / (2 : ℝ)) + (b / ((1 : ℝ) * (lx / (3 : ℝ)))))) + f2)) + ((b * (((c - (f2 * ((a / (2 : ℝ)) - (b / ((1 : ℝ) * (lx / (3 : ℝ))))))) / ((a / (2 : ℝ)) + (b / ((1 : ℝ) * (lx / (3 : ℝ)))))) - f2)) / (lx / (3 : ℝ)))) - c))) = (0 : ℝ) := by
  -- one wall: with B = b / Δx, the ghost value solves a (φ_g + φ) / 2 + B (φ_g - φ) = c
  have key : ∀ f : ℝ, a * 0.5 * ((c - f * (a / 2 - b / (1 * (lx / 3)))) / (a / 2 + b / (1 * (lx / 3))) + f)
      + b * ((c - f * (a / 2 - b / (1 * (lx / 3)))) / (a / 2 + b / (1 * (lx / 3))) - f) / (lx / 3) - c = 0 := by
    intro f
    have hb : ∀ g : ℝ, b * (g - f) / (lx / 3) = b / (1 * (lx / 3)) * (g - f) := by
      intro g; ring
    rw [hb]
    generalize b / (1 * (lx / 3)) = B at hdom0 ⊢
    have hc : (c - f * (a / 2 - B)) / (a / 2 + B) * (a / 2 + B) = c - f * (a / 2 - B) :=
      div_mul_cancel₀ _ hdom0
    linear_combination hc
  rw [key f0, key f2]
  ring

end Noether.Generated
