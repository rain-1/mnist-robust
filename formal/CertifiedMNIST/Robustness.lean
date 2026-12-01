import CertifiedMNIST.InputBox

namespace CertifiedMNIST

def RobustAt (net : Network) (center : List ℚ) (ε : ℚ) (label : Fin 10) : Prop :=
  ∀ x : List ℝ, InInputBox center ε x → ∀ j : Fin 10, j ≠ label →
    (net.eval x)[j.val]?.getD 0 < (net.eval x)[label.val]?.getD 0

theorem margin_certification {actual correct bound : ℝ}
    (h : actual - correct ≤ bound) (hn : bound < 0) : actual < correct := by linarith

end CertifiedMNIST
