import CertifiedMNIST.Certificate

namespace CertifiedMNIST

theorem check_pre_sound {box : Box} {x : List ℝ} (hx : InBox box x)
    {rows : List Affine} {w : List NeuronWitness} (hc : checkPre box rows w = true) :
    ValidPre x w rows := by
  induction rows generalizing w with
  | nil =>
    cases w with
    | nil => exact .nil
    | cons => simp [checkPre] at hc
  | cons a as ih =>
    cases w with
    | nil => simp [checkPre] at hc
    | cons v vs =>
      simp only [checkPre, Bool.and_eq_true] at hc
      exact .cons (encloses_sound hc.1.1 (affine_interval hx a)) (ih hc.2)

theorem activation_box_sound {x : List ℝ} {rows : List Affine} {w : List NeuronWitness}
    (hv : ValidPre x w rows) : InBox (activationBox w) (hiddenEval rows x) := by
  induction hv with
  | nil => exact .nil
  | cons h _ ih => exact .cons (relu_interval h) ih

theorem eval_get (rows : List Affine) (x : List ℝ) (j : Nat) :
    ((rows.map (·.eval x))[j]?.getD 0) = (rows[j]?.getD Affine.zero).eval x := by
  rw [List.getElem?_map]
  cases rows[j]? <;> simp

theorem check_layers_sound (net : Network) (label : Fin 10) (box : Box) (x : List ℝ)
    (hx : InBox box x) (bound : Affine → Bool)
    (hb : ∀ a, bound a = true → a.eval x < 0) (w : List (List NeuronWitness))
    (hc : checkLayers label box bound net w = true) :
    ∀ j : Fin 10, j ≠ label → (net.eval x)[j.val]?.getD 0 < (net.eval x)[label.val]?.getD 0 := by
  induction net generalizing box x bound w with
  | output rows =>
    cases w with
    | cons => simp [checkLayers] at hc
    | nil =>
      simp only [checkLayers, Bool.and_eq_true, checkMargins, List.all_eq_true] at hc
      intro j hj
      have hne : j.val ≠ label.val := fun h => hj (Fin.ext h)
      have h := hc.2 j.val (List.mem_range.mpr j.isLt)
      simp only [hne, ite_false] at h
      have hs := hb _ h
      simp only [eval_sub] at hs
      rw [Network.eval, eval_get, eval_get]
      linarith
  | hidden rows next ih =>
    cases w with
    | nil => simp [checkLayers] at hc
    | cons pre tail =>
      simp only [checkLayers, Bool.and_eq_true] at hc
      have hv := check_pre_sound hx hc.1
      exact ih _ _ (activation_box_sound hv) _ (fun a h =>
        (affine_substitution hv a).trans_lt (hb _ h)) tail hc.2

theorem certificate_sound (net : Network) (center : List ℚ) (ε : ℚ) (label : Fin 10)
    (cert : Certificate) (hc : checkCertificate net center ε label cert = true) :
    RobustAt net center ε label := by
  intro x hx
  simp only [checkCertificate, Bool.and_eq_true, decide_eq_true_eq] at hc
  have hx' : InBox cert.inputBounds x := hc.1.2 ▸ hx
  apply check_layers_sound net label cert.inputBounds x hx' _ _ _ hc.2
  intro a h
  have hn : (a.interval cert.inputBounds).hi < 0 := of_decide_eq_true h
  exact (box_maximisation hx' a).trans_lt (by exact_mod_cast hn)

def oneHiddenMargin (hidden output : List Affine) (box : Box)
    (w : List NeuronWitness) (label j : Fin 10) : Bool :=
  let margin := (output[j.val]?.getD Affine.zero).sub (output[label.val]?.getD Affine.zero)
  decide (((substitute margin hidden w).interval box).hi < 0)

/-- Separate exact checks keep kernel evaluation of each output margin independent. -/
theorem one_hidden_certificate_sound (hidden output : List Affine) (image : List ℚ)
    (ε : ℚ) (label : Fin 10) (box : Box) (w : List NeuronWitness)
    (_heps : 0 ≤ ε) (_hsize : output.length = 10)
    (hb : box = inputBox image ε) (hw : checkPre box hidden w = true)
    (hc : ∀ j : Fin 10, j ≠ label → oneHiddenMargin hidden output box w label j = true) :
    RobustAt (.hidden hidden (.output output)) image ε label := by
  intro x hx j hj
  have hx' : InBox box x := hb ▸ hx
  have witness := check_pre_sound hx' hw
  let margin := (output[j.val]?.getD Affine.zero).sub (output[label.val]?.getD Affine.zero)
  have hn : ((substitute margin hidden w).interval box).hi < 0 :=
    of_decide_eq_true (hc j hj)
  have hs := (affine_substitution witness margin).trans (box_maximisation hx' _)
  rw [Network.eval, Network.eval, eval_get, eval_get]
  unfold margin at hs
  rw [eval_sub] at hs
  exact margin_certification hs (by exact_mod_cast hn)

end CertifiedMNIST
