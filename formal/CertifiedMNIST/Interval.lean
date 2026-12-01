import CertifiedMNIST.InputBox

namespace CertifiedMNIST

def Interval.term (a : ℚ) (b : Interval) : Interval :=
  if 0 ≤ a then ⟨a * b.lo, a * b.hi⟩ else ⟨a * b.hi, a * b.lo⟩

theorem term_contains (a : ℚ) {b : Interval} {x : ℝ} (hx : b.Contains x) :
    (b.term a).Contains ((a : ℝ) * x) := by
  rcases hx with ⟨hl, hu⟩
  by_cases h : 0 ≤ a
  · simp [Interval.term, h, Interval.Contains]
    have hp : (0 : ℝ) ≤ (a : ℝ) := by exact_mod_cast h
    exact ⟨mul_le_mul_of_nonneg_left hl hp, mul_le_mul_of_nonneg_left hu hp⟩
  · simp [Interval.term, h, Interval.Contains]
    have hn : (a : ℝ) ≤ 0 := by exact_mod_cast (le_of_lt (lt_of_not_ge h))
    exact ⟨mul_le_mul_of_nonpos_left hu hn, mul_le_mul_of_nonpos_left hl hn⟩

def Interval.add (a b : Interval) : Interval := ⟨a.lo + b.lo, a.hi + b.hi⟩

theorem interval_add {a b : Interval} {x y : ℝ}
    (hx : a.Contains x) (hy : b.Contains y) : (a.add b).Contains (x + y) := by
  simp only [Interval.Contains, Interval.add, Rat.cast_add]
  exact ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

def dotInterval : List ℚ → Box → Interval
  | a :: as, b :: bs => (b.term a).add (dotInterval as bs)
  | _, _ => ⟨0, 0⟩

theorem dot_interval {box : Box} {x : List ℝ} (hx : InBox box x) (w : List ℚ) :
    (dotInterval w box).Contains (dot (w.map Rat.cast) x) := by
  induction hx generalizing w with
  | nil =>
    cases w <;> simp [dotInterval, dot, Interval.Contains]
  | cons h _ ih =>
    cases w with
    | nil => simp [dotInterval, dot, Interval.Contains]
    | cons w ws =>
      exact interval_add (term_contains w h) (ih ws)

def Affine.interval (a : Affine) (box : Box) : Interval :=
  (⟨a.bias, a.bias⟩ : Interval).add (dotInterval a.weights box)

theorem affine_interval {box : Box} {x : List ℝ} (hx : InBox box x) (a : Affine) :
    (a.interval box).Contains (a.eval x) :=
  interval_add ⟨le_rfl, le_rfl⟩ (dot_interval hx a.weights)

theorem box_maximisation {box : Box} {x : List ℝ} (hx : InBox box x) (a : Affine) :
    a.eval x ≤ (a.interval box).hi := (affine_interval hx a).2

/-- An endpoint assignment attaining the affine upper bound on every nonempty box. -/
def maximizingPoint : List ℚ → Box → List ℝ
  | _, [] => []
  | [], b :: bs => (b.lo : ℝ) :: maximizingPoint [] bs
  | a :: as, b :: bs =>
      (if 0 ≤ a then (b.hi : ℝ) else (b.lo : ℝ)) :: maximizingPoint as bs

theorem maximizing_point_in_box (box : Box) (weights : List ℚ)
    (h : ∀ b ∈ box, b.lo ≤ b.hi) : InBox box (maximizingPoint weights box) := by
  induction box generalizing weights with
  | nil => cases weights <;> exact .nil
  | cons b bs ih =>
    have hb : (b.lo : ℝ) ≤ b.hi := Rat.cast_le.mpr (h b List.mem_cons_self)
    have ht := fun v hv => h v (List.mem_cons_of_mem b hv)
    cases weights with
    | nil => exact .cons ⟨le_rfl, hb⟩ (ih [] ht)
    | cons a as =>
      simp only [maximizingPoint]
      split
      · exact .cons ⟨hb, le_rfl⟩ (ih as ht)
      · exact .cons ⟨le_rfl, hb⟩ (ih as ht)

theorem dot_maximizing_point (box : Box) (weights : List ℚ) :
    dot (weights.map Rat.cast) (maximizingPoint weights box) =
      ((dotInterval weights box).hi : ℝ) := by
  induction box generalizing weights with
  | nil => cases weights <;> simp [maximizingPoint, dot, dotInterval]
  | cons b bs ih =>
    cases weights with
    | nil => simp [maximizingPoint, dot, dotInterval]
    | cons a as =>
      simp only [maximizingPoint, dotInterval, List.map_cons, dot, Interval.add, Rat.cast_add, ih]
      by_cases h : 0 ≤ a <;> simp [Interval.term, h, Rat.cast_mul]

theorem affine_maximum_attained (box : Box) (a : Affine)
    (h : ∀ b ∈ box, b.lo ≤ b.hi) :
    ∃ x, InBox box x ∧ a.eval x = ((a.interval box).hi : ℝ) := by
  refine ⟨maximizingPoint a.weights box, maximizing_point_in_box box a.weights h, ?_⟩
  simp only [Affine.eval, Affine.interval, Interval.add, dot_maximizing_point, Rat.cast_add]


def Interval.relu (a : Interval) : Interval := ⟨max 0 a.lo, max 0 a.hi⟩

theorem relu_interval {a : Interval} {x : ℝ} (hx : a.Contains x) :
    a.relu.Contains (relu x) := by
  simp only [Interval.relu, Interval.Contains, relu, Rat.cast_max, Rat.cast_zero]
  exact ⟨max_le_max_left 0 hx.1, max_le_max_left 0 hx.2⟩

def Interval.encloses (outer inner : Interval) : Bool :=
  decide (outer.lo ≤ inner.lo ∧ inner.hi ≤ outer.hi)

theorem encloses_sound {outer inner : Interval} {x : ℝ}
    (h : outer.encloses inner = true) (hx : inner.Contains x) : outer.Contains x := by
  have h' := of_decide_eq_true h
  exact ⟨(Rat.cast_le.mpr h'.1).trans hx.1, hx.2.trans (Rat.cast_le.mpr h'.2)⟩

end CertifiedMNIST
