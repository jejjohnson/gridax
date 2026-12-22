import Noether
import Noether.Generated.RusanovFluxIsMonotone

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: rusanov_flux_is_monotone_never_positive stmt-hash=555c22821536
theorem rusanov_flux_is_monotone_never_positive (q0 : ℝ) (q1 : ℝ) (d0 : ℝ) (d1 : ℝ) (a : ℝ) (hyp0 : d0 > (0 : ℝ)) (hyp1 : d1 > (0 : ℝ)) (hdom0 : ((((a * (1 : ℝ)) * (a * (1 : ℝ))) + (1.0000000000000001e-16 : ℝ))) ≥ 0) :
    (((((0.5 : ℝ) * (a * (1 : ℝ))) * (q0 + q1)) - (((0.5 : ℝ) * (Real.sqrt (((a * (1 : ℝ)) * (a * (1 : ℝ))) + (1.0000000000000001e-16 : ℝ)))) * (q1 - q0))) - ((((0.5 : ℝ) * (a * (1 : ℝ))) * ((q0 + (d0 * (1 : ℝ))) + (q1 + (d1 * ((-1) : ℝ))))) - (((0.5 : ℝ) * (Real.sqrt (((a * (1 : ℝ)) * (a * (1 : ℝ))) + (1.0000000000000001e-16 : ℝ)))) * ((q1 + (d1 * ((-1) : ℝ))) - (q0 + (d0 * (1 : ℝ))))))) ≤ (0 : ℝ) := by
  -- |a| ≤ s for s = √(a² + ε²), and the flux rises by ½ (s + a) d₀ + ½ (s - a) d₁
  have h : |a| ≤ Real.sqrt (a * 1 * (a * 1) + 1.0000000000000001e-16) := by
    apply Real.abs_le_sqrt; nlinarith
  generalize Real.sqrt (a * 1 * (a * 1) + 1.0000000000000001e-16) = s at h ⊢
  obtain ⟨h₀, h₁⟩ := abs_le.mp h
  have p₀ : 0 ≤ (s + a) * d0 := mul_nonneg (by linarith) (le_of_lt hyp0)
  have p₁ : 0 ≤ (s - a) * d1 := mul_nonneg (by linarith) (le_of_lt hyp1)
  nlinarith

end Noether.Generated
