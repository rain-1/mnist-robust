import CertifiedMNIST

namespace CertifiedMNIST.Tests

def center : List ℚ := [1 / 2]
def radius : ℚ := 1 / 5

def outputs : List Affine :=
  [Affine.constant 1, ⟨[3 / 5], 0⟩] ++ List.replicate 8 Affine.zero

def net : Network := .hidden [⟨[1], -1 / 2⟩] (.output outputs)
def mutated : Network :=
  .hidden [⟨[1], -1 / 2⟩]
    (.output ([Affine.constant 1, ⟨[3 / 5], 2⟩] ++ List.replicate 8 Affine.zero))
def tied : Network := .output (List.replicate 10 (Affine.constant 1))

def cert : Certificate := ⟨[⟨3 / 10, 7 / 10⟩], [[⟨⟨-1 / 5, 1 / 5⟩, 0⟩]]⟩

theorem valid_example_robust : RobustAt net center radius 0 :=
  certificate_sound _ _ _ _ cert (by decide +kernel)

theorem split_example_robust : RobustAt net center radius 0 := by
  apply one_hidden_certificate_sound [⟨[1], -1 / 2⟩] outputs center radius 0
    cert.inputBounds [⟨⟨-1 / 5, 1 / 5⟩, 0⟩]
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · decide +kernel
  · intro j hj
    fin_cases j <;> first | exact (hj rfl).elim | decide +kernel

example : checkCertificate net center radius 1 cert = false := by decide +kernel
example : checkCertificate mutated center radius 0 cert = false := by decide +kernel
example : checkCertificate tied center radius 0 { cert with layers := [] } = false := by
  decide +kernel
example : checkCertificate net center radius 0 { cert with inputBounds := [⟨1 / 2, 1 / 2⟩] }
    = false := by decide +kernel
example : checkCertificate net center radius 0 { cert with layers := [[⟨⟨0, 0⟩, 0⟩]] }
    = false := by decide +kernel
example : checkCertificate net center radius 0 { cert with layers := [[⟨⟨-1 / 5, 1 / 5⟩, 2⟩]] }
    = false := by decide +kernel

def lp : List Affine := [⟨[1], -1⟩, ⟨[-1], 0⟩]
def objective : Affine := ⟨[1], -2⟩
def box : Box := [⟨0, 1⟩]

example : checkDual lp objective [1, 0] (-1) = true := by decide +kernel
example : checkDual lp objective [1 / 2, 0] (-1) = false := by decide +kernel
example : checkDualResidual lp objective [1 / 2, 0] box (-1) = true := by decide +kernel
example : checkDualResidual lp objective [1 / 2, 0] box (-11 / 10) = false := by decide +kernel
example : checkDualResidual lp objective [-1, 0] box 3 = false := by decide +kernel

def lpMultipliers (a b : Nat) (extras : List (Nat × ℚ) := []) : List ℚ :=
  (List.range 51).map fun i => if i = a ∨ i = b then 1
    else (extras.lookup i).getD 0

def lpCert : LPCertificate := ⟨cert.inputBounds, cert.layers,
  [default, ⟨lpMultipliers 12 33 [(9, 5033165 / 8388608)], -7381975 / 8388608, true⟩] ++
  (List.range 8).map (fun i => ⟨lpMultipliers 12 (15 + 2 * i), -1, true⟩)⟩

theorem lp_example_robust : RobustAt net center radius 0 :=
  lp_certificate_sound _ _ _ _ lpCert (by decide +kernel)

example : checkLPCertificate mutated center radius 0 lpCert = false := by decide +kernel
example : checkLPCertificate net center radius 1 lpCert = false := by decide +kernel

#print axioms valid_example_robust
#print axioms lp_example_robust
#print axioms split_example_robust
#print axioms certificate_sound
#print axioms lp_certificate_sound

end CertifiedMNIST.Tests
