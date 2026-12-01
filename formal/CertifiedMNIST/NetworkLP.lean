import CertifiedMNIST.Soundness
import CertifiedMNIST.WeakDuality

namespace CertifiedMNIST

def Affine.constant (c : ℚ) : Affine := ⟨[], c⟩

@[simp] theorem eval_constant (c : ℚ) (x : List ℝ) :
    (Affine.constant c).eval x = (c : ℝ) := by simp [Affine.constant, Affine.eval, dot]

def Affine.shift (a : Affine) (n : Nat) : Affine := ⟨List.replicate n 0 ++ a.weights, a.bias⟩

theorem eval_shift_append (a : Affine) (x y : List ℝ) :
    (a.shift x.length).eval (x ++ y) = a.eval y := by
  have h (w : List ℚ) : dot ((List.replicate x.length (0 : ℚ) ++ w).map Rat.cast) (x ++ y)
      = dot (w.map Rat.cast) y := by
    induction x with
    | nil => simp
    | cons x xs ih => simpa [dot, List.replicate_succ] using ih
  simp only [Affine.shift, Affine.eval, h]

def wire (i : Nat) : Affine := ⟨List.replicate i 0 ++ [1], 0⟩

@[simp] theorem wire_eval (i : Nat) (x : List ℝ) :
    (wire i).eval x = x[i]?.getD 0 := by
  induction i generalizing x with
  | zero => cases x <;> simp [wire, Affine.eval, dot]
  | succ i ih =>
    cases x with
    | nil => simp [wire, Affine.eval, dot]
    | cons x xs =>
      simpa [wire, Affine.eval, dot, List.replicate_succ] using ih xs

def Affine.restrict (a : Affine) (n : Nat) : Affine := ⟨a.weights.take n, a.bias⟩

theorem eval_restrict_append (a : Affine) (x y : List ℝ) :
    (a.restrict x.length).eval (x ++ y) = a.eval x := by
  have h (w : List ℚ) :
      dot ((w.take x.length).map Rat.cast) (x ++ y) = dot (w.map Rat.cast) x := by
    induction x generalizing w with
    | nil => simp [dot]
    | cons x xs ih =>
      cases w with
      | nil => simp [dot]
      | cons w ws =>
        simp only [List.length_cons, List.take_succ_cons, List.map_cons, List.cons_append, dot, ih]
  simp only [Affine.restrict, Affine.eval, h]

def equation (a b : Affine) : List Affine := [a.sub b, b.sub a]

theorem equation_feasible {a b : Affine} {x : List ℝ} (h : a.eval x = b.eval x) :
    Feasible (equation a b) x := by
  intro row hr
  simp only [equation, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl <;> simp [h]

theorem feasible_append {a b : List Affine} {z : List ℝ}
    (ha : Feasible a z) (hb : Feasible b z) : Feasible (a ++ b) z := by
  intro row hr
  rcases List.mem_append.mp hr with h | h
  · exact ha row h
  · exact hb row h

theorem feasible_flatMap {α : Type} {xs : List α} {f : α → List Affine} {z : List ℝ}
    (h : ∀ x ∈ xs, Feasible (f x) z) : Feasible (xs.flatMap f) z := by
  intro row hr
  obtain ⟨x, hx, hr⟩ := List.mem_flatMap.mp hr
  exact h x hx row hr

theorem within_get {box : Box} {x : List ℝ} (h : InBox box x) (i : Nat)
    (hi : i < box.length) :
    (box[i]?.getD default).Contains (x[i]?.getD 0) := by
  induction h generalizing i with
  | nil => simp at hi
  | cons h _ ih =>
    cases i with
    | zero => exact h
    | succ i => exact ih i (by simpa using hi)

theorem within_length {box : Box} {x : List ℝ} (h : InBox box x) : box.length = x.length :=
  List.Forall₂.length_eq h

theorem within_append {box₁ box₂ : Box} {x₁ x₂ : List ℝ}
    (h₁ : InBox box₁ x₁) (h₂ : InBox box₂ x₂) : InBox (box₁ ++ box₂) (x₁ ++ x₂) := by
  induction h₁ with
  | nil => exact h₂
  | cons h _ ih => exact .cons h ih

def boxRows (box : Box) : List Affine :=
  (List.range box.length).flatMap fun i =>
    let b := box[i]?.getD default
    [(wire i).sub (.constant b.hi), (Affine.constant b.lo).sub (wire i)]

theorem box_rows_feasible {box : Box} {x : List ℝ} (hx : InBox box x) (tail : List ℝ) :
    Feasible (boxRows box) (x ++ tail) := by
  apply feasible_flatMap
  intro i hi
  have hi' := List.mem_range.mp hi
  have h := within_get hx i hi'
  have hw : (wire i).eval (x ++ tail) = x[i]?.getD 0 := by
    rw [wire_eval, List.getElem?_append_left (within_length hx ▸ hi')]
  intro row hr
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl
  · simpa [hw, sub_nonpos] using h.2
  · simpa [hw, sub_nonpos] using h.1

def affineRows (rows : List Affine) (n : Nat) : List Affine :=
  (List.range rows.length).flatMap fun i =>
    equation (wire (n + i)) ((rows[i]?.getD .zero).restrict n)

def preEval (rows : List Affine) (x : List ℝ) : List ℝ := rows.map (·.eval x)

theorem affine_rows_feasible (rows : List Affine) (x tail : List ℝ) :
    Feasible (affineRows rows x.length) (x ++ preEval rows x ++ tail) := by
  apply feasible_flatMap
  intro i hi
  apply equation_feasible
  rw [List.append_assoc, wire_eval, eval_restrict_append]
  have hi' : i < (preEval rows x).length := by simpa [preEval] using List.mem_range.mp hi
  rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
    List.getElem?_append_left hi']
  exact eval_get rows x i

def reluRows (z a : Affine) (b : Interval) : List Affine :=
  if b.hi ≤ 0 then equation a (.constant 0)
  else if 0 ≤ b.lo then equation a z
  else
    let line := upperLine b
    [(Affine.constant 0).sub a, z.sub a, a.sub ((z.scale line.1).add (.constant line.2))]

theorem relu_rows_feasible {z a : Affine} {b : Interval} {x : List ℝ}
    (hz : b.Contains (z.eval x)) (ha : a.eval x = relu (z.eval x)) :
    Feasible (reluRows z a b) x := by
  unfold reluRows
  split
  · rename_i h
    apply equation_feasible
    rw [ha, eval_constant, Rat.cast_zero, relu_stable_negative (hz.2.trans (by exact_mod_cast h))]
  · split
    · rename_i h
      exact equation_feasible (ha.trans (relu_stable_positive
        ((by exact_mod_cast h : (0 : ℝ) ≤ b.lo).trans hz.1)))
    · simp only
      intro row hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl
      · simp [ha, relu]
      · simp [ha, relu]
      · simpa only [eval_sub, eval_add, eval_scale, eval_constant, ha, sub_nonpos]
          using upper_line_sound hz

def activationRows (w : List NeuronWitness) (n : Nat) : List Affine :=
  (List.range w.length).flatMap fun i =>
    reluRows (wire (n + i)) (wire (n + w.length + i)) (w[i]?.getD default).pre

theorem pre_box_sound {x : List ℝ} {rows : List Affine} {w : List NeuronWitness}
    (h : ValidPre x w rows) : InBox (w.map (·.pre)) (preEval rows x) := by
  induction h with
  | nil => exact .nil
  | cons h _ ih => exact .cons h ih

theorem activation_rows_feasible {w : List NeuronWitness} {rows : List Affine}
    {x : List ℝ} (h : ValidPre x w rows) (tail : List ℝ) :
    Feasible (activationRows w x.length) (x ++ preEval rows x ++ hiddenEval rows x ++ tail) := by
  apply feasible_flatMap
  intro i hi
  have hi' := List.mem_range.mp hi
  have hz := within_get (pre_box_sound h) i (by simpa)
  rw [List.getElem?_map] at hz
  have hz' : (w[i]?.getD default).pre.Contains ((preEval rows x)[i]?.getD 0) := by
    simpa only [List.getElem?_eq_getElem hi', Option.getD_some, Option.map_some] using hz
  have hlen := within_length (pre_box_sound h)
  simp only [List.length_map] at hlen
  have hiZ : i < (preEval rows x).length := by omega
  have hiA : i < (hiddenEval rows x).length := by
    simpa [hiddenEval, preEval] using hiZ
  simp only [List.append_assoc]
  apply relu_rows_feasible
  · rw [wire_eval, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
      List.getElem?_append_left hiZ]
    exact hz'
  · simp only [wire_eval]
    rw [List.getElem?_append_right (by omega : x.length ≤ x.length + w.length + i),
      show x.length + w.length + i - x.length = w.length + i by omega,
      List.getElem?_append_right (by omega : (preEval rows x).length ≤ w.length + i),
      show w.length + i - (preEval rows x).length = i by omega,
      List.getElem?_append_left hiA, List.getElem?_append_right (by omega : x.length ≤ x.length + i),
      Nat.add_sub_cancel_left, List.getElem?_append_left hiZ]
    unfold hiddenEval preEval
    rw [List.getElem?_map, List.getElem?_map]
    cases rows[i]? <;> simp [relu]

def Network.extra : Network → List ℝ → List ℝ
  | .output rows, x => preEval rows x
  | .hidden rows next, x =>
      let a := hiddenEval rows x
      preEval rows x ++ a ++ next.extra a

def Network.assignment (net : Network) (x : List ℝ) : List ℝ := x ++ net.extra x

def Network.variableBox : Network → Box → List (List NeuronWitness) → Box
  | .output rows, box, _ => box ++ rows.map (·.interval box)
  | .hidden _ next, box, w :: ws =>
      box ++ w.map (·.pre) ++ next.variableBox (activationBox w) ws
  | .hidden _ _, box, [] => box

def Network.lpRows : Network → Box → List (List NeuronWitness) → List Affine
  | .output rows, box, _ =>
      boxRows (box ++ rows.map (·.interval box)) ++ affineRows rows box.length
  | .hidden rows next, box, w :: ws =>
      boxRows (box ++ w.map (·.pre)) ++ affineRows rows box.length ++
        activationRows w box.length ++
        (next.lpRows (activationBox w) ws).map (fun row => row.shift (box.length + rows.length))
  | .hidden _ _, box, [] => boxRows box

def Network.checkLPIntervals : Network → Box → List (List NeuronWitness) → Bool
  | .output _, _, [] => true
  | .hidden rows next, box, w :: ws =>
      checkPre box rows w && next.checkLPIntervals (activationBox w) ws
  | _, _, _ => false

theorem pre_eval_in_box {box : Box} {x : List ℝ} (hx : InBox box x) (rows : List Affine) :
    InBox (rows.map (·.interval box)) (preEval rows x) := by
  induction rows with
  | nil => exact .nil
  | cons row _ ih => exact .cons (affine_interval hx row) ih

theorem network_lp_feasible (net : Network) {box : Box} {x : List ℝ} (hx : InBox box x)
    {w : List (List NeuronWitness)} (hc : net.checkLPIntervals box w = true) :
    InBox (net.variableBox box w) (net.assignment x) ∧
      Feasible (net.lpRows box w) (net.assignment x) := by
  induction net generalizing box x w with
  | output rows =>
    have hb := within_append hx (pre_eval_in_box hx rows)
    constructor
    · exact hb
    · simp only [Network.lpRows, Network.assignment, Network.extra]
      apply feasible_append
      · simpa using box_rows_feasible hb []
      · simpa [within_length hx] using affine_rows_feasible rows x []
  | hidden rows next ih =>
    cases w with
    | nil => simp [Network.checkLPIntervals] at hc
    | cons pre tail =>
      simp only [Network.checkLPIntervals, Bool.and_eq_true] at hc
      have hv := check_pre_sound hx hc.1
      have hz := pre_box_sound hv
      have ha := activation_box_sound hv
      have hr := ih ha hc.2
      have hb := within_append hx hz
      have hlen : box.length + rows.length = (x ++ preEval rows x).length := by
        simp [within_length hx, preEval]
      constructor
      · simpa [Network.variableBox, Network.assignment, Network.extra, List.append_assoc]
          using within_append hb hr.1
      · simp only [Network.lpRows]
        apply feasible_append
        · apply feasible_append
          · apply feasible_append
            · simpa [Network.assignment, Network.extra, List.append_assoc] using
                box_rows_feasible hb (next.assignment (hiddenEval rows x))
            · simpa [Network.assignment, Network.extra, List.append_assoc, within_length hx]
                using affine_rows_feasible rows x (next.assignment (hiddenEval rows x))
          · simpa [Network.assignment, Network.extra, List.append_assoc, within_length hx]
              using activation_rows_feasible hv (next.extra (hiddenEval rows x))
        · intro row hrow
          obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hrow
          rw [hlen]
          have he : (Network.hidden rows next).assignment x =
              (x ++ preEval rows x) ++ next.assignment (hiddenEval rows x) := by
            simp [Network.assignment, Network.extra, List.append_assoc]
          rw [he, eval_shift_append]
          exact hr.2 row hm

theorem network_residual_duality (net : Network) {box : Box} {x : List ℝ}
    (hx : InBox box x) {w : List (List NeuronWitness)}
    (hi : net.checkLPIntervals box w = true) {objective : Affine} {multipliers : List ℚ} {upper : ℚ}
    (hd : checkDualResidual (net.lpRows box w) objective multipliers
      (net.variableBox box w) upper = true) :
    objective.eval (net.assignment x) ≤ (upper : ℝ) :=
  let h := network_lp_feasible net hx hi
  residual_weak_duality hd h.2 h.1

theorem network_exact_duality (net : Network) {box : Box} {x : List ℝ}
    (hx : InBox box x) {w : List (List NeuronWitness)}
    (hi : net.checkLPIntervals box w = true) {objective : Affine} {multipliers : List ℚ} {upper : ℚ}
    (hd : checkDual (net.lpRows box w) objective multipliers upper = true) :
    objective.eval (net.assignment x) ≤ (upper : ℝ) :=
  weak_duality hd (network_lp_feasible net hx hi).2

def Network.logitForm : Network → Nat → Nat → Affine
  | .output _, n, j => wire (n + j)
  | .hidden rows next, n, j => (next.logitForm rows.length j).shift (n + rows.length)

theorem logit_form_eval (net : Network) (x : List ℝ) (j : Nat) :
    (net.logitForm x.length j).eval (net.assignment x) = (net.eval x)[j]?.getD 0 := by
  induction net generalizing x with
  | output rows =>
    rw [Network.logitForm, wire_eval, Network.assignment, Network.extra, Network.eval,
      List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
    rfl
  | hidden rows next ih =>
    have hp : x.length + rows.length = (x ++ preEval rows x).length := by simp [preEval]
    have ha : rows.length = (hiddenEval rows x).length := by simp [hiddenEval]
    have h : (Network.hidden rows next).assignment x =
        (x ++ preEval rows x) ++ next.assignment (hiddenEval rows x) := by
      simp [Network.assignment, Network.extra, List.append_assoc]
    rw [Network.logitForm, hp, h, eval_shift_append, ha, Network.eval]
    exact ih _

structure LPMarginWitness where
  multipliers : List ℚ
  upper : ℚ
  residual : Bool

instance : Inhabited LPMarginWitness := ⟨⟨[], 0, false⟩⟩

structure LPCertificate where
  inputBounds : Box
  layers : List (List NeuronWitness)
  classWitnesses : List LPMarginWitness

def checkLPMargin (net : Network) (box : Box) (w : List (List NeuronWitness))
    (label j : Nat) (witness : LPMarginWitness) : Bool :=
  let rows := net.lpRows box w
  let objective := (net.logitForm box.length j).sub (net.logitForm box.length label)
  decide (witness.upper < 0) && if witness.residual then
    checkDualResidual rows objective witness.multipliers (net.variableBox box w) witness.upper
  else checkDual rows objective witness.multipliers witness.upper

def checkLPCertificate (net : Network) (center : List ℚ) (ε : ℚ) (label : Fin 10)
    (cert : LPCertificate) : Bool :=
  decide (0 ≤ ε) && decide (cert.inputBounds = inputBox center ε) &&
    decide (net.outputSize = 10) && net.checkLPIntervals cert.inputBounds cert.layers &&
    (List.range 10).all (fun j => if j = label.val then true
      else checkLPMargin net cert.inputBounds cert.layers label.val j
        (cert.classWitnesses[j]?.getD default))

theorem lp_certificate_sound (net : Network) (center : List ℚ) (ε : ℚ) (label : Fin 10)
    (cert : LPCertificate) (hc : checkLPCertificate net center ε label cert = true) :
    RobustAt net center ε label := by
  simp only [checkLPCertificate, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hc
  intro x hx j hj
  have hx' : InBox cert.inputBounds x := hc.1.1.1.2 ▸ hx
  have hi := hc.1.2
  have hn : j.val ≠ label.val := fun h => hj (Fin.ext h)
  have hm := hc.2 j.val (List.mem_range.mpr j.isLt)
  simp only [hn, ite_false, checkLPMargin, Bool.and_eq_true, decide_eq_true_eq] at hm
  let witness := cert.classWitnesses[j.val]?.getD default
  let objective := (net.logitForm cert.inputBounds.length j.val).sub
    (net.logitForm cert.inputBounds.length label.val)
  have hb : objective.eval (net.assignment x) ≤ (witness.upper : ℝ) := by
    have h := hm.2
    change (if witness.residual = true then _ else _) = true at h
    split at h
    · exact network_residual_duality net hx' hi h
    · exact network_exact_duality net hx' hi h
  have hupper : (witness.upper : ℝ) < 0 := by exact_mod_cast hm.1
  apply margin_certification _ hupper
  simpa [objective, within_length hx', logit_form_eval] using hb

end CertifiedMNIST
