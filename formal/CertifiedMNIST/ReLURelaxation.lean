import CertifiedMNIST.Interval

namespace CertifiedMNIST

theorem relu_stable_positive {z : ℝ} (h : 0 ≤ z) : relu z = z := max_eq_right h

theorem relu_stable_negative {z : ℝ} (h : z ≤ 0) : relu z = 0 := max_eq_left h

theorem relu_triangle {l u z : ℝ} (hl : l < 0) (hu : 0 < u)
    (hzl : l ≤ z) (hzu : z ≤ u) : relu z ≤ u * (z - l) / (u - l) := by
  rw [relu, max_le_iff]
  have hd : 0 < u - l := by linarith
  constructor
  · exact div_nonneg (mul_nonneg hu.le (sub_nonneg.mpr hzl)) hd.le
  · apply (le_div_iff₀ hd).2
    nlinarith [mul_nonneg (neg_nonneg.mpr hl.le) (sub_nonneg.mpr hzu)]

theorem relu_lower {α z : ℝ} (hl : 0 ≤ α) (hu : α ≤ 1) : α * z ≤ relu z := by
  by_cases hz : 0 ≤ z
  · rw [relu_stable_positive hz]
    nlinarith [mul_nonneg (sub_nonneg.mpr hu) hz]
  · rw [relu_stable_negative (le_of_not_ge hz)]
    exact mul_nonpos_of_nonneg_of_nonpos hl (le_of_not_ge hz)

def upperLine (b : Interval) : ℚ × ℚ :=
  if b.hi ≤ 0 then (0, 0)
  else if 0 ≤ b.lo then (1, 0)
  else let m := b.hi / (b.hi - b.lo); (m, -(m * b.lo))

def lowerSlope (b : Interval) (s : ℚ) : ℚ :=
  if b.hi ≤ 0 then 0 else if 0 ≤ b.lo then 1 else max 0 (min 1 s)

theorem upper_line_sound {b : Interval} {z : ℝ} (hz : b.Contains z) :
    relu z ≤ ((upperLine b).1 : ℝ) * z + ((upperLine b).2 : ℝ) := by
  unfold upperLine
  split
  · rename_i h
    rw [relu_stable_negative (hz.2.trans (by exact_mod_cast h))]
    simp
  · rename_i hu
    split
    · rename_i h
      rw [relu_stable_positive ((by exact_mod_cast h : (0 : ℝ) ≤ b.lo).trans hz.1)]
      simp
    · rename_i hl
      have h₁ : (b.lo : ℝ) < 0 := by exact_mod_cast (lt_of_not_ge hl)
      have h₂ : (0 : ℝ) < b.hi := by exact_mod_cast (lt_of_not_ge hu)
      have h₃ : (b.hi : ℝ) - b.lo ≠ 0 := by linarith
      have ht := relu_triangle h₁ h₂ hz.1 hz.2
      push_cast
      convert ht using 1
      field_simp
      ring

theorem lower_line_sound {b : Interval} {z : ℝ} (hz : b.Contains z) (s : ℚ) :
    ((lowerSlope b s : ℚ) : ℝ) * z ≤ relu z := by
  unfold lowerSlope
  split
  · rename_i h
    rw [relu_stable_negative (hz.2.trans (by exact_mod_cast h))]
    simp
  · split
    · rename_i h
      rw [relu_stable_positive ((by exact_mod_cast h : (0 : ℝ) ≤ b.lo).trans hz.1)]
      simp
    · apply relu_lower
      · exact_mod_cast (le_max_left (0 : ℚ) (min 1 s))
      · exact_mod_cast (max_le zero_le_one (min_le_left (1 : ℚ) s))
end CertifiedMNIST
