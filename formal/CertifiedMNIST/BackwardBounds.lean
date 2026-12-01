import CertifiedMNIST.ReLURelaxation

namespace CertifiedMNIST

private def scaleIfNonzero (k : ℚ) (row : Affine) : Affine :=
  if k = 0 then Affine.zero else row.scale k

private theorem eval_scaleIfNonzero (k : ℚ) (row : Affine) (x : List ℝ) :
    (scaleIfNonzero k row).eval x = (k : ℝ) * row.eval x := by
  by_cases h : k = 0 <;> simp [scaleIfNonzero, h]

def contribution (c : ℚ) (row : Affine) (pre : Interval) (slope : ℚ) : Affine :=
  let (m, b) := if 0 ≤ c then upperLine pre else (lowerSlope pre slope, 0)
  (scaleIfNonzero (c * m) row).add ⟨[], c * b⟩

theorem contribution_sound {x : List ℝ} (c : ℚ) (row : Affine) {pre : Interval}
    (hz : pre.Contains (row.eval x)) (slope : ℚ) :
    (c : ℝ) * relu (row.eval x) ≤ (contribution c row pre slope).eval x := by
  unfold contribution
  by_cases hc : 0 ≤ c
  · simp only [hc, ite_true]
    rcases hline : upperLine pre with ⟨m, b⟩
    have h := upper_line_sound hz
    rw [hline] at h
    have hc' : (0 : ℝ) ≤ (c : ℝ) := by exact_mod_cast hc
    have hm := mul_le_mul_of_nonneg_left h hc'
    change _ ≤ ((scaleIfNonzero (c * m) row).add ⟨[], c * b⟩).eval x
    rw [eval_add, eval_scaleIfNonzero]
    change _ ≤ ((↑(c * m) : ℝ) * row.eval x) + (↑(c * b) + 0)
    simpa [Rat.cast_mul, mul_add, mul_assoc] using hm
  · simp only [hc, ite_false]
    have hc' : (c : ℝ) ≤ 0 := by exact_mod_cast (le_of_lt (lt_of_not_ge hc))
    have hm := mul_le_mul_of_nonpos_left (lower_line_sound hz slope) hc'
    change _ ≤ ((scaleIfNonzero (c * lowerSlope pre slope) row).add ⟨[], c * 0⟩).eval x
    rw [eval_add, eval_scaleIfNonzero]
    change _ ≤ ((↑(c * lowerSlope pre slope) : ℝ) * row.eval x) + (↑(c * 0) + 0)
    simpa [Rat.cast_mul, mul_assoc] using hm

structure NeuronWitness where
  pre : Interval
  lowerSlope : ℚ
  deriving Inhabited, DecidableEq

def substituteTerms : List ℚ → List Affine → List NeuronWitness → Affine
  | c :: cs, row :: rows, w :: ws =>
      (contribution c row w.pre w.lowerSlope).add (substituteTerms cs rows ws)
  | _, _, _ => Affine.zero

def substitute (objective : Affine) (rows : List Affine) (w : List NeuronWitness) : Affine :=
  (⟨[], objective.bias⟩ : Affine).add (substituteTerms objective.weights rows w)

abbrev ValidPre (x : List ℝ) (w : List NeuronWitness) (rows : List Affine) :=
  List.Forall₂ (fun v row => v.pre.Contains (row.eval x)) w rows

theorem substitute_terms_sound {x : List ℝ} {rows : List Affine} {w : List NeuronWitness}
    (h : ValidPre x w rows) (cs : List ℚ) :
    dot (cs.map Rat.cast) (hiddenEval rows x) ≤ (substituteTerms cs rows w).eval x := by
  induction h generalizing cs with
  | nil => cases cs <;> simp [hiddenEval, dot, substituteTerms]
  | cons h _ ih =>
    cases cs with
    | nil => simp [dot, substituteTerms]
    | cons c cs =>
      simp only [List.map_cons, hiddenEval, dot, substituteTerms, eval_add]
      exact add_le_add (contribution_sound c _ h _) (ih cs)

theorem affine_substitution {x : List ℝ} {rows : List Affine} {w : List NeuronWitness}
    (h : ValidPre x w rows) (a : Affine) :
    a.eval (hiddenEval rows x) ≤ (substitute a rows w).eval x := by
  change (↑a.bias : ℝ) + dot (a.weights.map Rat.cast) (hiddenEval rows x) ≤ _
  rw [substitute, eval_add]
  simpa [Affine.eval, dot] using add_le_add_left (substitute_terms_sound h a.weights) (a.bias : ℝ)

end CertifiedMNIST
