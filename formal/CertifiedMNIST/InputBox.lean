import CertifiedMNIST.Network

namespace CertifiedMNIST

structure Interval where
  lo : ℚ
  hi : ℚ
  deriving Inhabited, DecidableEq

def Interval.Contains (b : Interval) (x : ℝ) : Prop := b.lo ≤ x ∧ x ≤ b.hi

abbrev Box := List Interval

def InBox (box : Box) (x : List ℝ) : Prop := List.Forall₂ Interval.Contains box x

def inputBox (center : List ℚ) (ε : ℚ) : Box :=
  center.map fun x => ⟨max 0 (x - ε), min 1 (x + ε)⟩

def InInputBox (center : List ℚ) (ε : ℚ) (x : List ℝ) : Prop := InBox (inputBox center ε) x

theorem inputBox_contains (c ε : ℚ) (x : ℝ) :
    Interval.Contains ⟨max 0 (c - ε), min 1 (c + ε)⟩ x ↔
      0 ≤ x ∧ x ≤ 1 ∧ |x - (c : ℝ)| ≤ (ε : ℝ) := by
  change ((↑(max 0 (c - ε)) : ℝ) ≤ x ∧ x ≤ (↑(min 1 (c + ε)) : ℝ)) ↔ _
  push_cast
  rw [max_le_iff, le_min_iff, abs_le]
  constructor <;> intro h
  · exact ⟨h.1.1, h.2.1, by linarith [h.1.2], by linarith [h.2.2]⟩
  · exact ⟨⟨h.1, by linarith [h.2.2.1]⟩, h.2.1, by linarith [h.2.2.2]⟩

end CertifiedMNIST
