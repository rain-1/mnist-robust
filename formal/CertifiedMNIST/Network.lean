import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.List.Forall2
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CertifiedMNIST

/-- Runtime dimensions are represented by finite lists. Missing dot-product entries are zero. -/
def dot [Add α] [Mul α] [OfNat α 0] : List α → List α → α
  | a :: as, b :: bs => a * b + dot as bs
  | _, _ => 0

def addCoeffs : List ℚ → List ℚ → List ℚ
  | a :: as, b :: bs => (a + b) :: addCoeffs as bs
  | [], bs => bs
  | as, [] => as

structure Affine where
  weights : List ℚ
  bias : ℚ
  deriving Inhabited, DecidableEq

def Affine.eval (a : Affine) (x : List ℝ) : ℝ := a.bias + dot (a.weights.map Rat.cast) x

def Affine.zero : Affine := ⟨[], 0⟩

def Affine.add (a b : Affine) : Affine :=
  ⟨addCoeffs a.weights b.weights, a.bias + b.bias⟩

def Affine.scale (k : ℚ) (a : Affine) : Affine :=
  ⟨a.weights.map (k * ·), k * a.bias⟩

def Affine.sub (a b : Affine) : Affine := a.add (b.scale (-1))

@[simp] theorem eval_zero (x : List ℝ) : Affine.zero.eval x = 0 := by
  simp [Affine.zero, Affine.eval, dot]

theorem dot_addCoeffs (a b : List ℚ) (x : List ℝ) :
    dot ((addCoeffs a b).map Rat.cast) x =
      dot (a.map Rat.cast) x + dot (b.map Rat.cast) x := by
  induction a generalizing b x with
  | nil => simp [addCoeffs, dot]
  | cons a as ih =>
    cases b with
    | nil => simp [addCoeffs, dot]
    | cons b bs =>
      cases x with
      | nil => simp [addCoeffs, dot]
      | cons x xs =>
        simp only [addCoeffs, List.map_cons, dot, Rat.cast_add, ih]
        ring

theorem dot_scale (k : ℚ) (a : List ℚ) (x : List ℝ) :
    dot ((a.map (k * ·)).map Rat.cast) x = (k : ℝ) * dot (a.map Rat.cast) x := by
  induction a generalizing x with
  | nil => simp [dot]
  | cons a as ih =>
    cases x with
    | nil => simp [dot]
    | cons x xs =>
      simp only [List.map_cons, dot, Rat.cast_mul, ih]
      ring

@[simp] theorem eval_add (a b : Affine) (x : List ℝ) :
    (a.add b).eval x = a.eval x + b.eval x := by
  simp [Affine.add, Affine.eval, dot_addCoeffs]
  ring

@[simp] theorem eval_scale (k : ℚ) (a : Affine) (x : List ℝ) :
    (a.scale k).eval x = (k : ℝ) * a.eval x := by
  simp only [Affine.scale, Affine.eval, Rat.cast_mul, dot_scale, mul_add]

@[simp] theorem eval_sub (a b : Affine) (x : List ℝ) :
    (a.sub b).eval x = a.eval x - b.eval x := by
  simp [Affine.sub, sub_eq_add_neg]

def relu (z : ℝ) : ℝ := max 0 z

def hiddenEval (rows : List Affine) (x : List ℝ) : List ℝ :=
  rows.map fun a => relu (a.eval x)

inductive Network where
  | output (rows : List Affine)
  | hidden (rows : List Affine) (next : Network)

def Network.eval : Network → List ℝ → List ℝ
  | .output rows, x => rows.map (·.eval x)
  | .hidden rows next, x => next.eval (hiddenEval rows x)

def Network.outputSize : Network → Nat
  | .output rows => rows.length
  | .hidden _ next => next.outputSize

theorem Network.length_eval (net : Network) (x : List ℝ) :
    (net.eval x).length = net.outputSize := by
  induction net generalizing x <;> simp [Network.eval, Network.outputSize, *]

end CertifiedMNIST
