import CertifiedMNIST.BackwardBounds
import CertifiedMNIST.Robustness

namespace CertifiedMNIST

structure Certificate where
  inputBounds : Box
  layers : List (List NeuronWitness)
  deriving Inhabited

def checkPre (box : Box) : List Affine → List NeuronWitness → Bool
  | [], [] => true
  | a :: as, w :: ws =>
    w.pre.encloses (a.interval box) &&
      decide (0 ≤ w.lowerSlope ∧ w.lowerSlope ≤ 1) && checkPre box as ws
  | _, _ => false

def activationBox (w : List NeuronWitness) : Box := w.map (·.pre.relu)

def checkMargins (label : Fin 10) (bound : Affine → Bool) (rows : List Affine) : Bool :=
  (List.range 10).all fun j =>
    if j = label.val then true
    else bound ((rows[j]?.getD Affine.zero).sub (rows[label.val]?.getD Affine.zero))

/-- Accumulate the score transform from each visited hidden layer.
Each final margin travels backwards through the accumulated layer substitutions. -/
def checkLayers (label : Fin 10) (box : Box) (bound : Affine → Bool) :
    Network → List (List NeuronWitness) → Bool
  | .output rows, [] => decide (rows.length = 10) && checkMargins label bound rows
  | .hidden rows next, w :: ws =>
      checkPre box rows w &&
        checkLayers label (activationBox w) (fun a => bound (substitute a rows w)) next ws
  | _, _ => false

def checkCertificate (net : Network) (center : List ℚ) (ε : ℚ) (label : Fin 10)
    (cert : Certificate) : Bool :=
  decide (0 ≤ ε) && decide (cert.inputBounds = inputBox center ε) &&
    checkLayers label cert.inputBounds (fun a => decide ((a.interval cert.inputBounds).hi < 0))
      net cert.layers

end CertifiedMNIST
