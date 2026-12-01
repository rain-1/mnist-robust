import CertifiedMNIST.Interval

namespace CertifiedMNIST

/-- A row represents Aᵢz - bᵢ ≤ 0. Variables themselves are unrestricted. -/
def Feasible (rows : List Affine) (z : List ℝ) : Prop :=
  ∀ a ∈ rows, a.eval z ≤ 0

def nonnegative (multipliers : List ℚ) : Bool := multipliers.all fun v => decide (0 ≤ v)

def weightedRows : List ℚ → List Affine → Affine
  | v :: vs, a :: as => if v = 0 then weightedRows vs as else (a.scale v).add (weightedRows vs as)
  | _, _ => Affine.zero

theorem weighted_rows_nonpos {rows : List Affine} {z : List ℝ}
    (hf : Feasible rows z) (multipliers : List ℚ) (hm : nonnegative multipliers = true) :
    (weightedRows multipliers rows).eval z ≤ 0 := by
  induction multipliers generalizing rows with
  | nil => simp [weightedRows]
  | cons v vs ih =>
    cases rows with
    | nil => simp [weightedRows]
    | cons a as =>
      simp only [nonnegative, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hm
      have ht := ih (fun b hb => hf b (List.mem_cons_of_mem _ hb)) hm.2
      by_cases hv0 : v = 0
      · simpa only [weightedRows, hv0, ite_true] using ht
      simp only [weightedRows, hv0, ite_false, eval_add, eval_scale]
      have hv : (0 : ℝ) ≤ (v : ℝ) := by exact_mod_cast hm.1
      exact add_nonpos
        (mul_nonpos_of_nonneg_of_nonpos hv (hf a List.mem_cons_self))
        ht

def checkDual (rows : List Affine) (objective : Affine) (multipliers : List ℚ)
    (upper : ℚ) : Bool :=
  let combined := weightedRows multipliers rows
  nonnegative multipliers && decide (multipliers.length = rows.length) &&
    decide (objective.weights = combined.weights ∧ objective.bias - combined.bias ≤ upper)

/-- Exact weak duality with an independent test of Aᵀλ = c. -/
theorem weak_duality {rows : List Affine} {objective : Affine} {multipliers : List ℚ}
    {upper : ℚ} {z : List ℝ}
    (hc : checkDual rows objective multipliers upper = true) (hf : Feasible rows z) :
    objective.eval z ≤ (upper : ℝ) := by
  simp only [checkDual, Bool.and_eq_true, decide_eq_true_eq] at hc
  have hw := weighted_rows_nonpos hf multipliers hc.1.1
  have hb : ((objective.bias : ℚ) : ℝ) - (weightedRows multipliers rows).bias ≤ (upper : ℝ) := by
    exact_mod_cast hc.2.2
  simp only [Affine.eval] at hw ⊢
  rw [hc.2.1]
  linarith

def checkDualResidual (rows : List Affine) (objective : Affine) (multipliers : List ℚ)
    (box : Box) (upper : ℚ) : Bool :=
  let residual := objective.sub (weightedRows multipliers rows)
  nonnegative multipliers && decide (multipliers.length = rows.length) &&
    decide ((residual.interval box).hi ≤ upper)

/-- The bias of the residual is d + bᵀλ. The box term corrects Aᵀλ ≠ c. -/
theorem residual_weak_duality {rows : List Affine} {objective : Affine}
    {multipliers : List ℚ} {box : Box} {upper : ℚ} {z : List ℝ}
    (hc : checkDualResidual rows objective multipliers box upper = true)
    (hf : Feasible rows z) (hx : InBox box z) : objective.eval z ≤ (upper : ℝ) := by
  simp only [checkDualResidual, Bool.and_eq_true, decide_eq_true_eq] at hc
  have hw := weighted_rows_nonpos hf multipliers hc.1.1
  have h := box_maximisation hx (objective.sub (weightedRows multipliers rows))
  have hb : (((objective.sub (weightedRows multipliers rows)).interval box).hi : ℝ) ≤
      (upper : ℝ) := by exact_mod_cast hc.2
  rw [eval_sub] at h
  linarith

end CertifiedMNIST
