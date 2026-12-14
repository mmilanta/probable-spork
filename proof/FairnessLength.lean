import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Fairness and match length

Fix a scoring rule. Let `q(p)` be Player 1's match-win probability when each
point is won independently with probability `p`. Write `F = q'(1/2)` for
fairness and `E_{1/2}[τ]` for expected match length at equal strength.

* `Game.fairnessLengthBound` proves existence of the slope and `F² ≤ E_{1/2}[τ]`.
* `deltaSharpness` gives equality when the first player to lead by `d` wins.

The definitions below follow the notation in `FairnessLength.md`.
-/

namespace Proby

/-! ## Scoring and finished histories -/

/-- The match result from Player 1's perspective, either `W` or `L`. -/
inductive Outcome where
  | win
  | loss
  deriving DecidableEq

/-- A sequence of points in play order. `true` is a point won by Player 1
(+1) and `false` is a point won by Player 2 (−1). -/
abbrev History := List Bool

/-- A scoring rule `G = (s₀, T)`. Each step gives the next state or a result. -/
structure Game (State : Type*) where
  start : State
  step : State → Bool → State ⊕ Outcome

namespace Game

variable {State : Type*}

private def finishFrom (game : Game State) (state : State) : History → Option Outcome
  | [] => none
  | point :: rest =>
    match game.step state point with
    | .inl next => finishFrom game next rest
    | .inr outcome => if rest.isEmpty then some outcome else none

/-- A history belongs to `H_W` or `H_L` when its last point first decides the
match from the initial state. Return `some .win` or `some .loss` respectively,
and `none` for every other history. -/
def finish (game : Game State) (history : History) : Option Outcome :=
  game.finishFrom game.start history

noncomputable section

/-! ## Probabilities and mean length -/

/-- `wₚ(h)`, the probability of a particular sequence of independent points. -/
def historyWeight (p : ℝ) (history : History) : ℝ :=
  p ^ history.count true * (1 - p) ^ history.count false

/-- `Pₒ(p)` sums the weights of histories that finish with outcome `o`.
For `0 ≤ p ≤ 1` this is the probability of eventually reaching that outcome. -/
def outcomeProbability (game : Game State) (outcome : Outcome) (p : ℝ) : ℝ :=
  ∑' h : History, if game.finish h = some outcome then historyWeight p h else 0

/-- `q(p)`, Player 1's chance of winning the match. -/
def winProbability (game : Game State) (p : ℝ) : ℝ :=
  game.outcomeProbability .win p

/-- At equal strength, Player 1 wins half the matches. -/
def Balanced (game : Game State) : Prop :=
  game.winProbability (1 / 2) = 1 / 2

/-- At equal strength, the match ends with probability one. -/
def FinishesAtFair (game : Game State) : Prop :=
  game.winProbability (1 / 2) + game.outcomeProbability .loss (1 / 2) = 1

private def prepend (point : Bool) : History ↪ History :=
  ⟨List.cons point, fun _ _ h => (List.cons.inj h).2⟩

private def histories : ℕ → Finset History
  | 0 => {[]}
  | n + 1 => insert [] ((histories n).map (prepend false) ∪
                        (histories n).map (prepend true))

/-- A finished history of length `n` contributes `n / 2^n` to the mean at equal strength. -/
def fairLengthWeight (game : Game State) (history : History) : ℝ :=
  if (game.finish history).isSome then
    history.length * historyWeight (1 / 2) history
  else 0

/-- The mean of min(τ, n). Every match still in progress counts for n points,
including a match that never finishes. -/
def cappedMeanAtFair (game : Game State) (n : ℕ) : ℝ :=
  let finished := ∑ h ∈ histories n,
    if (game.finish h).isSome then historyWeight (1 / 2) h else 0
  let played := ∑ h ∈ histories n, game.fairLengthWeight h
  played + n * (1 - finished)

/-- E_{1/2}[τ] < ∞, expressed by a uniform bound on E_{1/2}[min(τ, n)]. -/
def HasFiniteMeanAtFair (game : Game State) : Prop :=
  ∃ C : ℝ, ∀ n : ℕ, game.cappedMeanAtFair n ≤ C

/-- `E_{1/2}[τ]`, the expected number of points at equal strength, assuming almost-sure
termination and summability of the length contributions. -/
def expectedLengthAtFair (game : Game State) : ℝ :=
  ∑' h : History, game.fairLengthWeight h

/-! ## Fairness and the bound -/

/-- `F = q'(1/2)`, including the assertion that the derivative exists. -/
def HasFairness (game : Game State) (F : ℝ) : Prop :=
  HasDerivAt game.winProbability F (1 / 2)

/-- Finite expected length at equal strength implies that the ordinary
derivative exists and its square is at most the expected length. -/
def FairnessLengthBound (game : Game State) : Prop :=
  game.HasFiniteMeanAtFair →
  ∃ F : ℝ, game.HasFairness F ∧ F ^ 2 ≤ game.expectedLengthAtFair

end

end Game

/-! ## The Δ match -/

/-- Starting from a tie, the first player to lead by `d` points wins (`d > 0`). -/
def deltaGame (d : ℕ) : Game ℤ where
  start := 0
  step lead point :=
    let next := if point then lead + 1 else lead - 1
    if next = (d : ℤ) then .inr .win
    else if next = -(d : ℤ) then .inr .loss
    else .inl next

/-- Every positive threshold gives a balanced game attaining `F² = E_{1/2}[τ] = d²`. -/
def DeltaSharpness (d : ℕ) : Prop :=
  0 < d →
  let game := deltaGame d
  game.Balanced ∧
    game.HasFiniteMeanAtFair ∧
    game.HasFairness d ∧
    game.expectedLengthAtFair = (d : ℝ) ^ 2

/-! ## Proofs -/

namespace Game

variable {State : Type*}

noncomputable section

open Filter Finset Asymptotics
open scoped Topology

/-! ### Finite horizons -/

@[simp] private theorem mem_histories {h : History} {n : ℕ} :
    h ∈ histories n ↔ h.length ≤ n := by
  induction n generalizing h with
  | zero => simp [histories]
  | succ n ih =>
    cases h with
    | nil => simp [histories]
    | cons point rest =>
      cases point <;> simp [histories, prepend, ih]

private theorem sum_histories_succ (n : ℕ) (f : History → ℝ) :
    ∑ h ∈ histories (n + 1), f h =
      f [] + ((∑ h ∈ histories n, f (false :: h)) +
        (∑ h ∈ histories n, f (true :: h))) := by
  rw [histories, Finset.sum_insert, Finset.sum_union, Finset.sum_map, Finset.sum_map]
  · rfl
  · simp [Finset.disjoint_left, prepend]
  · simp [prepend]

private theorem sum_histories_tendsto {f : History → ℝ} (hf : Summable f) :
    Tendsto (fun n => ∑ h ∈ histories n, f h) atTop (𝓝 (∑' h, f h)) := by
  apply hf.hasSum.comp
  apply tendsto_atTop_atTop.mpr
  intro s
  refine ⟨s.sup List.length, ?_⟩
  intro n hn h hh
  exact mem_histories.mpr ((Finset.le_sup hh).trans hn)

private theorem summable_from_horizons {f : History → ℝ} {C : ℝ}
    (hf : ∀ h, 0 ≤ f h) (hC : ∀ n, ∑ h ∈ histories n, f h ≤ C) :
    Summable f := by
  apply summable_of_sum_le hf
  intro s
  apply le_trans _ (hC (s.sup List.length))
  exact Finset.sum_le_sum_of_subset_of_nonneg
    (fun _ hh => mem_histories.mpr (Finset.le_sup hh)) (fun h _ _ => hf h)

private def terminal (g : Game State) (s : State) (h : History) : Bool :=
  (g.finishFrom s h).isSome

private def active (g : Game State) (s : State) : History → Bool
  | [] => true
  | b :: h =>
    match g.step s b with
    | .inl t => active g t h
    | .inr _ => false

private def pointWeight (p : ℝ) (b : Bool) : ℝ :=
  if b then p else 1 - p

@[simp] private theorem historyWeight_nil (p : ℝ) : historyWeight p [] = 1 := by
  simp [historyWeight]

private theorem historyWeight_cons (p : ℝ) (b : Bool) (h : History) :
    historyWeight p (b :: h) = pointWeight p b * historyWeight p h := by
  cases b <;> simp [historyWeight, pointWeight, pow_succ] <;> ring

private theorem historyWeight_nonneg {p : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1)
    (h : History) : 0 ≤ historyWeight p h :=
  mul_nonneg (pow_nonneg hp _) (pow_nonneg (sub_nonneg.mpr hp') _)

private def terminalWeight (g : Game State) (s : State) (p : ℝ)
    (f : History → ℝ) (h : History) : ℝ :=
  if terminal g s h then historyWeight p h * f h else 0

private def activeWeight (g : Game State) (s : State) (p : ℝ)
    (f : History → ℝ) (n : ℕ) (h : History) : ℝ :=
  if h.length = n ∧ active g s h = true then historyWeight p h * f h else 0

private def stoppedSum (g : Game State) (s : State) (p : ℝ)
    (f : History → ℝ) (n : ℕ) : ℝ :=
  ∑ h ∈ histories n, (terminalWeight g s p f h + activeWeight g s p f n h)

private theorem prefix_sum (g : Game State) (s : State) (p : ℝ)
    (f : History → ℝ) (n : ℕ) (b : Bool) :
    (∑ h ∈ histories n, (terminalWeight g s p f (b :: h) +
      activeWeight g s p f (n + 1) (b :: h))) =
      pointWeight p b * (match g.step s b with
        | .inl t => stoppedSum g t p (fun h => f (b :: h)) n
        | .inr _ => f [b]) := by
  cases hs : g.step s b with
  | inl t =>
    simp only [stoppedSum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro h _
    simp only [terminalWeight, activeWeight, terminal, finishFrom, active, hs,
      List.length_cons, Nat.succ.injEq, historyWeight_cons]
    split <;> split <;> ring
  | inr o =>
    simp only [terminalWeight, activeWeight, terminal, finishFrom, active, hs,
      Bool.false_eq_true, and_false, if_false, add_zero, historyWeight_cons]
    rw [Finset.sum_eq_single []]
    · simp
    · intro h _ hne
      cases h with
      | nil => contradiction
      | cons => simp
    · simp

/-- Averaging a harmonic function over finished histories and histories still
active at the horizon preserves its initial value. -/
private theorem stoppedSum_eq (g : Game State) (p : ℝ) (n : ℕ)
    (s : State) (f : History → ℝ)
    (harmonic : ∀ h, pointWeight p false * f (h ++ [false]) +
      pointWeight p true * f (h ++ [true]) = f h) :
    stoppedSum g s p f n = f [] := by
  induction n generalizing s f with
  | zero =>
    simp [stoppedSum, histories, terminalWeight, activeWeight, terminal, finishFrom, active]
  | succ n ih =>
    rw [stoppedSum, sum_histories_succ, prefix_sum, prefix_sum]
    have reduce (b : Bool) :
        (match g.step s b with
         | .inl t => stoppedSum g t p (fun h => f (b :: h)) n
         | .inr _ => f [b]) = f [b] := by
      cases g.step s b
      · exact ih _ _ (fun h => harmonic (b :: h))
      · rfl
    simp only [reduce, terminalWeight, activeWeight, terminal, finishFrom, List.length_nil,
      Nat.zero_ne_add_one, false_and, if_false, Option.isSome_none, Bool.false_eq_true,
      add_zero, zero_add]
    exact harmonic []

private def terminalSum (g : Game State) (p : ℝ) (f : History → ℝ) (n : ℕ) : ℝ :=
  ∑ h ∈ histories n, terminalWeight g g.start p f h

private def activeSum (g : Game State) (p : ℝ) (f : History → ℝ) (n : ℕ) : ℝ :=
  ∑ h ∈ histories n, activeWeight g g.start p f n h

private theorem terminal_add_active (g : Game State) (p : ℝ) (n : ℕ)
    (f : History → ℝ)
    (hf : ∀ h, pointWeight p false * f (h ++ [false]) +
      pointWeight p true * f (h ++ [true]) = f h) :
    terminalSum g p f n + activeSum g p f n = f [] := by
  unfold terminalSum activeSum
  rw [← Finset.sum_add_distrib]
  exact stoppedSum_eq g p n g.start f hf

private theorem terminal_mass (g : Game State) (p : ℝ) (n : ℕ) :
    terminalSum g p (fun _ => 1) n + activeSum g p (fun _ => 1) n = 1 := by
  apply terminal_add_active
  intro h
  simp [pointWeight]

private theorem activeSum_nonneg (g : Game State) {p : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1)
    {f : History → ℝ} (hf : ∀ h, 0 ≤ f h) (n : ℕ) :
    0 ≤ activeSum g p f n := by
  apply Finset.sum_nonneg
  intro h _
  unfold activeWeight
  split
  · exact mul_nonneg (historyWeight_nonneg hp hp' h) (hf h)
  · exact le_rfl

private theorem terminal_mass_summable (g : Game State) {p : ℝ}
    (hp : 0 ≤ p) (hp' : p ≤ 1) :
    Summable (terminalWeight g g.start p (fun _ => 1)) := by
  apply summable_from_horizons (C := 1)
  · intro h
    unfold terminalWeight
    split
    · simpa using historyWeight_nonneg hp hp' h
    · exact le_rfl
  · intro n
    change terminalSum g p (fun _ => 1) n ≤ 1
    linarith [terminal_mass g p n, activeSum_nonneg g hp hp' (fun _ => zero_le_one) n]

/-! ### Moments of the stopped point lead -/

private def score (h : History) : ℝ := (h.count true : ℝ) - (h.count false : ℝ)
private def length (h : History) : ℝ := h.length

private theorem score_cons (b : Bool) (h : History) :
    score (b :: h) = score h + (if b then 1 else -1) := by
  cases b <;> simp [score, Nat.cast_add] <;> ring

private theorem score_append (b : Bool) (h : History) :
    score (h ++ [b]) = score h + (if b then 1 else -1) := by
  cases b <;> simp [score, List.count_append, Nat.cast_add] <;> ring

private theorem abs_score_le_length (h : History) : |score h| ≤ length h := by
  change |(h.count true : ℝ) - (h.count false : ℝ)| ≤ (h.length : ℝ)
  rw [abs_le]
  have ht : (h.count true : ℝ) ≤ (h.length : ℝ) := by
    exact_mod_cast List.count_le_length (a := true) (l := h)
  have hf : (h.count false : ℝ) ≤ (h.length : ℝ) := by
    exact_mod_cast List.count_le_length (a := false) (l := h)
  constructor <;> linarith [Nat.cast_nonneg (α := ℝ) (h.count true),
    Nat.cast_nonneg (α := ℝ) (h.count false)]

private theorem first_moment_horizon (g : Game State) (n : ℕ) :
    terminalSum g (1/2) score n + activeSum g (1/2) score n = 0 := by
  have hh := terminal_add_active g (1/2) n score (by
    intro h
    simp only [pointWeight, Bool.false_eq_true, if_false, if_true, score_append]
    ring)
  simpa [score] using hh

private theorem second_moment_horizon (g : Game State) (n : ℕ) :
    terminalSum g (1/2) (fun h => score h ^ 2) n +
      activeSum g (1/2) (fun h => score h ^ 2) n =
    terminalSum g (1/2) length n + (n : ℝ) * activeSum g (1/2) (fun _ => 1) n := by
  have harm := terminal_add_active g (1/2) n (fun h => score h ^ 2 - length h) (by
    intro h
    simp only [pointWeight, Bool.false_eq_true, if_false, if_true, score_append,
      length, List.length_append, List.length_cons, List.length_nil, Nat.zero_add, Nat.cast_add,
      Nat.cast_one]
    ring)
  have ts : terminalSum g (1/2) (fun h => score h ^ 2 - length h) n =
      terminalSum g (1/2) (fun h => score h ^ 2) n - terminalSum g (1/2) length n := by
    unfold terminalSum
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro h _
    unfold terminalWeight
    split <;> ring
  have ac : activeSum g (1/2) (fun h => score h ^ 2 - length h) n =
      activeSum g (1/2) (fun h => score h ^ 2) n -
        (n : ℝ) * activeSum g (1/2) (fun _ => 1) n := by
    unfold activeSum
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro h _
    unfold activeWeight
    split
    · rename_i hh
      simp only [length, hh.1]
      ring
    · ring
  rw [ts, ac] at harm
  have empty : score [] ^ 2 - length [] = 0 := by simp [score, length]
  linarith

private theorem terminalLength_eq (g : Game State) :
    terminalWeight g g.start (1/2) length = g.fairLengthWeight := by
  funext h
  simp [terminalWeight, terminal, fairLengthWeight, finish, length, mul_comm]

private def eventWeight (g : Game State) (o : Outcome) (p : ℝ)
    (f : History → ℝ) (h : History) : ℝ :=
  if g.finish h = some o then historyWeight p h * f h else 0

private theorem event_partition (g : Game State) (p : ℝ) (f : History → ℝ)
    (h : History) :
    eventWeight g .win p f h + eventWeight g .loss p f h =
      terminalWeight g g.start p f h := by
  unfold eventWeight terminalWeight terminal
  change _ = if (g.finish h).isSome then _ else 0
  cases g.finish h with
  | none => simp
  | some o => cases o <;> simp

private theorem event_mass_eq (g : Game State) (o : Outcome) (p : ℝ) :
    (∑' h, eventWeight g o p (fun _ => 1) h) = g.outcomeProbability o p := by
  simp only [eventWeight, mul_one, outcomeProbability]

private theorem event_mass_summable (g : Game State) (o : Outcome) {p : ℝ}
    (hp : 0 ≤ p) (hp' : p ≤ 1) : Summable (eventWeight g o p (fun _ => 1)) := by
  apply (terminal_mass_summable g hp hp').of_nonneg_of_le
  · intro h
    unfold eventWeight
    split
    · simpa using historyWeight_nonneg hp hp' h
    · exact le_rfl
  · intro h
    have he := event_partition g p (fun _ => 1) h
    have hnonneg (r : Outcome) : 0 ≤ eventWeight g r p (fun _ => 1) h := by
      unfold eventWeight
      split
      · simpa using historyWeight_nonneg hp hp' h
      · exact le_rfl
    cases o <;> linarith [hnonneg .win, hnonneg .loss]

private theorem outcomeWeight_sum (g : Game State) {p : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1) :
    (∑' h, terminalWeight g g.start p (fun _ => 1) h) =
      g.winProbability p + g.outcomeProbability .loss p := by
  unfold winProbability
  rw [← event_mass_eq g .win p, ← event_mass_eq g .loss p,
    ← (event_mass_summable g .win hp hp').tsum_add (event_mass_summable g .loss hp hp')]
  simp only [event_partition]

/-! ### Finite mean implies almost-sure termination -/

private theorem cappedMean_eq (g : Game State) (n : ℕ) :
    g.cappedMeanAtFair n = terminalSum g (1/2) length n +
      (n : ℝ) * activeSum g (1/2) (fun _ => 1) n := by
  have hm : activeSum g (1/2) (fun _ => 1) n =
      1 - terminalSum g (1/2) (fun _ => 1) n := by
    linarith [terminal_mass g (1/2) n]
  rw [hm, terminalSum, terminalLength_eq]
  simp only [cappedMeanAtFair, terminalSum, terminalWeight,
    terminal, finish, mul_one]

private theorem capped_bound (g : Game State) (hmean : g.HasFiniteMeanAtFair) :
    ∃ C : ℝ, ∀ n : ℕ, terminalSum g (1/2) length n +
      (n : ℝ) * activeSum g (1/2) (fun _ => 1) n ≤ C := by
  simpa only [HasFiniteMeanAtFair, cappedMean_eq] using hmean

theorem HasFiniteMeanAtFair.summable {g : Game State} (hmean : g.HasFiniteMeanAtFair) :
    Summable g.fairLengthWeight := by
  obtain ⟨C, bound⟩ := capped_bound g hmean
  rw [← terminalLength_eq]
  apply summable_from_horizons (C := C)
  · intro h
    unfold terminalWeight
    split
    · exact mul_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h) (Nat.cast_nonneg _)
    · exact le_rfl
  · intro n
    change terminalSum g (1/2) length n ≤ _
    have h := activeSum_nonneg g (p := 1/2) (by norm_num) (by norm_num)
      (fun _ => zero_le_one) n
    linarith [bound n, mul_nonneg (Nat.cast_nonneg (α := ℝ) n) h]

private theorem active_mass_zero (g : Game State) (hmean : g.HasFiniteMeanAtFair) :
    Tendsto (activeSum g (1/2) (fun _ => 1)) atTop (𝓝 0) := by
  obtain ⟨C, bound⟩ := capped_bound g hmean
  have hlim : Tendsto (fun n : ℕ => C * (n : ℝ)⁻¹) atTop (𝓝 0) := by
    simpa using
      (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop (R := ℝ))).const_mul C
  apply squeeze_zero' _ _ hlim
  · exact Eventually.of_forall (activeSum_nonneg g (p := 1/2)
      (by norm_num) (by norm_num) (fun _ => zero_le_one))
  · filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
    rw [← div_eq_mul_inv, le_div_iff₀ (by exact_mod_cast hn)]
    have hnonneg : 0 ≤ terminalSum g (1/2) length n := by
      apply Finset.sum_nonneg
      intro h _
      unfold terminalWeight
      split
      · exact mul_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h) (Nat.cast_nonneg _)
      · exact le_rfl
    linarith [bound n]

/-- A finite mean rules out positive probability of playing forever. -/
theorem HasFiniteMeanAtFair.finishes {g : Game State} (hmean : g.HasFiniteMeanAtFair) :
    g.FinishesAtFair := by
  have hm := sum_histories_tendsto (terminal_mass_summable g (p := 1/2)
    (by norm_num) (by norm_num))
  rw [outcomeWeight_sum g (by norm_num) (by norm_num)] at hm
  have hlim := hm.add (active_mass_zero g hmean)
  have he (n : ℕ) : terminalSum g (1/2) (fun _ => 1) n +
      activeSum g (1/2) (fun _ => 1) n = 1 := terminal_mass _ _ _
  rw [add_zero] at hlim
  exact tendsto_nhds_unique hlim
    ((tendsto_const_nhds (x := (1:ℝ))).congr (fun n => (he n).symm))

/-- At horizon `n`, the contribution of the unfinished paths to the truncated
mean length is bounded by the length contribution of paths finishing later. -/
private theorem horizon_length_tail (g : Game State)
    (hfin : g.FinishesAtFair) (hlen : Summable g.fairLengthWeight) (n : ℕ) :
    (n : ℝ) * activeSum g (1/2) (fun _ => 1) n ≤
      g.expectedLengthAtFair - terminalSum g (1/2) length n := by
  have hm := sum_histories_tendsto (terminal_mass_summable g (p := 1/2) (by norm_num) (by norm_num))
  rw [outcomeWeight_sum g (by norm_num) (by norm_num), hfin] at hm
  rw [← terminalLength_eq] at hlen
  have hl := sum_histories_tendsto hlen
  have hlim₁ := (hm.sub (tendsto_const_nhds (x := terminalSum g (1/2) (fun _ => 1) n))).const_mul (n : ℝ)
  have hlim₂ := hl.sub (tendsto_const_nhds (x := terminalSum g (1/2) length n))
  have hh := le_of_tendsto_of_tendsto hlim₁ hlim₂ (by
    filter_upwards [eventually_ge_atTop n] with m hnm
    have hsub : histories n ⊆ histories m :=
      fun _ hh => mem_histories.mpr ((mem_histories.mp hh).trans hnm)
    change (n : ℝ) * (terminalSum g (1/2) (fun _ => 1) m - terminalSum g (1/2) (fun _ => 1) n)
      ≤ terminalSum g (1/2) length m - terminalSum g (1/2) length n
    unfold terminalSum
    simp only [← Finset.sum_sdiff hsub, add_sub_cancel_right]
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro h hh
    have hn : (n : ℝ) ≤ length h := by
      have hne := (Finset.mem_sdiff.mp hh).2
      rw [mem_histories, not_le] at hne
      change (n : ℝ) ≤ (h.length : ℝ)
      exact_mod_cast (Nat.le_of_lt hne)
    unfold terminalWeight
    split
    · rw [mul_one, mul_comm (n : ℝ)]
      exact mul_le_mul_of_nonneg_left hn (historyWeight_nonneg (by norm_num) (by norm_num) h)
    · simp)
  change (n : ℝ) * (1 - terminalSum g (1/2) (fun _ => 1) n) ≤
    (∑' h, terminalWeight g g.start (1/2) length h) - terminalSum g (1/2) length n at hh
  rw [terminalLength_eq, ← expectedLengthAtFair] at hh
  convert hh using 2
  linarith [terminal_mass g (1/2) n]

/-- The mean of min(τ, n) converges to the sum over finished histories. -/
theorem HasFiniteMeanAtFair.tendsto_cappedMean {g : Game State} (hmean : g.HasFiniteMeanAtFair) :
    Tendsto g.cappedMeanAtFair atTop (𝓝 g.expectedLengthAtFair) := by
  have hf := hmean.finishes
  have hl := hmean.summable
  have hl' := hl
  rw [← terminalLength_eq] at hl'
  have hL : Tendsto (terminalSum g (1/2) length) atTop (𝓝 g.expectedLengthAtFair) := by
    have hh := sum_histories_tendsto hl'
    change Tendsto (terminalSum g (1/2) length) atTop
      (𝓝 (∑' h, terminalWeight g g.start (1/2) length h)) at hh
    rwa [terminalLength_eq, ← expectedLengthAtFair] at hh
  have htail := tendsto_const_nhds (x := g.expectedLengthAtFair) |>.sub hL
  rw [sub_self] at htail
  have hremaining : Tendsto (fun n : ℕ => (n : ℝ) * activeSum g (1/2) (fun _ => 1) n)
      atTop (𝓝 0) :=
    squeeze_zero (fun n => mul_nonneg (Nat.cast_nonneg _) (activeSum_nonneg g (p := 1/2)
      (by norm_num) (by norm_num) (fun _ => zero_le_one) n)) (horizon_length_tail g hf hl) htail
  have total := hL.add hremaining
  rw [add_zero] at total
  exact total.congr (fun n => (cappedMean_eq g n).symm)

private theorem terminal_score_summable (g : Game State)
    (hlen : Summable g.fairLengthWeight) :
    Summable (terminalWeight g g.start (1/2) score) := by
  apply Summable.of_norm
  apply hlen.of_nonneg_of_le (fun _ => norm_nonneg _)
  intro h
  rw [← terminalLength_eq]
  unfold terminalWeight
  split
  · rw [norm_mul, Real.norm_of_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h),
      Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (abs_score_le_length h)
      (historyWeight_nonneg (by norm_num) (by norm_num) h)
  · simp

private theorem terminal_score_mean (g : Game State)
    (hfin : g.FinishesAtFair) (hlen : Summable g.fairLengthWeight) :
    (∑' h, terminalWeight g g.start (1/2) score h) = 0 := by
  have hu := sum_histories_tendsto (terminal_score_summable g hlen)
  have hs : Summable (terminalWeight g g.start (1/2) length) := by
    rwa [terminalLength_eq]
  have hv : Tendsto (fun n => g.expectedLengthAtFair - terminalSum g (1/2) length n)
      atTop (𝓝 0) := by
    have h := tendsto_const_nhds (x := g.expectedLengthAtFair) |>.sub (sum_histories_tendsto hs)
    change Tendsto (fun n => g.expectedLengthAtFair - terminalSum g (1/2) length n)
      atTop (𝓝 (g.expectedLengthAtFair - ∑' h, terminalWeight g g.start (1/2) length h)) at h
    rwa [terminalLength_eq, ← expectedLengthAtFair, sub_self] at h
  have hb (n : ℕ) :
      |terminalSum g (1/2) score n| ≤
        g.expectedLengthAtFair - terminalSum g (1/2) length n := by
    rw [← neg_eq_of_add_eq_zero_left (first_moment_horizon g n), abs_neg]
    apply (le_trans _ (horizon_length_tail g hfin hlen n))
    unfold activeSum
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    rw [Finset.mul_sum]
    apply Finset.sum_le_sum
    intro h _
    unfold activeWeight
    split
    · rename_i hh
      rw [mul_one, abs_mul, abs_of_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h),
        mul_comm (n : ℝ)]
      exact mul_le_mul_of_nonneg_left (by simpa [length, hh.1] using abs_score_le_length h)
        (historyWeight_nonneg (by norm_num) (by norm_num) h)
    · simp
  have habs := squeeze_zero (fun n => abs_nonneg (terminalSum g (1/2) score n)) hb hv
  simpa using tendsto_nhds_unique hu.abs habs

private theorem terminal_square_bound (g : Game State)
    (hfin : g.FinishesAtFair) (hlen : Summable g.fairLengthWeight) :
    ∀ n, terminalSum g (1/2) (fun h => score h ^ 2) n ≤ g.expectedLengthAtFair := by
  intro n
  linarith [second_moment_horizon g n, horizon_length_tail g hfin hlen n,
    activeSum_nonneg g (p := 1/2) (by norm_num) (by norm_num) (fun h => sq_nonneg (score h)) n]

private theorem event_score_summable (g : Game State) (o : Outcome)
    (hlen : Summable g.fairLengthWeight) : Summable (eventWeight g o (1/2) score) := by
  apply Summable.of_norm
  apply hlen.of_nonneg_of_le (fun _ => norm_nonneg _)
  intro h
  unfold eventWeight fairLengthWeight
  split
  · rename_i hh
    rw [hh]
    simp only [Option.isSome_some, if_true]
    rw [norm_mul, Real.norm_of_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h),
      Real.norm_eq_abs, mul_comm (h.length : ℝ)]
    exact mul_le_mul_of_nonneg_left (abs_score_le_length h)
      (historyWeight_nonneg (by norm_num) (by norm_num) h)
  · split
    · simp only [norm_zero]
      exact mul_nonneg (Nat.cast_nonneg _) (historyWeight_nonneg (by norm_num) (by norm_num) h)
    · simp

private def scoreAtOutcome (g : Game State) (o : Outcome) : ℝ :=
  ∑' h, eventWeight g o (1/2) score h

private theorem scoreAtOutcome_add (g : Game State) (hfin : g.FinishesAtFair)
    (hlen : Summable g.fairLengthWeight) :
    scoreAtOutcome g .win + scoreAtOutcome g .loss = 0 := by
  unfold scoreAtOutcome
  rw [← (event_score_summable g .win hlen).tsum_add (event_score_summable g .loss hlen)]
  simpa only [event_partition] using terminal_score_mean g hfin hlen

private theorem outcome_mass_le_one (g : Game State) {p : ℝ}
    (hp : 0 ≤ p) (hp' : p ≤ 1) :
    g.winProbability p + g.outcomeProbability .loss p ≤ 1 := by
  rw [← outcomeWeight_sum g hp hp']
  apply le_of_tendsto (sum_histories_tendsto (terminal_mass_summable g hp hp'))
  apply Eventually.of_forall
  intro n
  change terminalSum g p (fun _ => 1) n ≤ 1
  linarith [terminal_mass g p n, activeSum_nonneg g hp hp' (fun _ => zero_le_one) n]

/-! ### Differentiating the win probability -/

private theorem log_lower (x : ℝ) (hx : |x| ≤ 1/2) :
    x - 2 * x ^ 2 ≤ Real.log (1 + x) := by
  obtain ⟨hl, hu⟩ := abs_le.mp hx
  have hpos : 0 < 1 + x := by linarith
  apply le_trans _ (Real.one_sub_inv_le_log_of_pos hpos)
  have he : (1 : ℝ) - (1 + x)⁻¹ = x / (1 + x) := by
    field_simp
    ring
  rw [he, le_div_iff₀ hpos]
  nlinarith [mul_nonneg (sq_nonneg x) (show 0 ≤ 1 + 2*x by linarith)]

private theorem count_both (h : History) : h.count true + h.count false = h.length := by
  induction h with
  | nil => rfl
  | cons b h ih => cases b <;> simp <;> omega

/-- A one-sided estimate for every history, with error proportional to its
length. Applying it to both outcomes gives the two-sided derivative estimate. -/
private theorem historyWeight_lower (e : ℝ) (he : |e| ≤ 1/4) (h : History) :
    historyWeight (1/2) h * (1 + 2 * e * score h - 8 * e^2 * length h)
      ≤ historyWeight (1/2 + e) h := by
  obtain ⟨hel, heu⟩ := abs_le.mp he
  have h₁ : 0 < 1 + 2 * e := by linarith
  have h₂ : 0 < 1 - 2 * e := by linarith
  have hlog₁ := log_lower (2*e) (by rw [abs_mul, abs_of_nonneg (by norm_num : (0:ℝ) ≤ 2)]; linarith)
  have hlog₂ := log_lower (-2*e) (by rw [abs_mul, abs_of_nonpos (by norm_num : (-2:ℝ) ≤ 0)]; linarith)
  have hb := mul_le_mul_of_nonneg_left hlog₁ (Nat.cast_nonneg (α := ℝ) (h.count true))
  have hc := mul_le_mul_of_nonneg_left hlog₂ (Nat.cast_nonneg (α := ℝ) (h.count false))
  rw [show 1 + -2 * e = 1 - 2 * e by ring] at hc
  have hn : (h.length : ℝ) = (h.count true : ℝ) + (h.count false : ℝ) := by
    exact_mod_cast (count_both h).symm
  let r := (1 + 2 * e)^h.count true * (1 - 2*e)^h.count false
  have hr : 0 < r := mul_pos (pow_pos h₁ _) (pow_pos h₂ _)
  have hlog : 2 * e * score h - 8 * e^2 * length h ≤ Real.log r := by
    rw [show length h = _ from hn]
    unfold r score
    rw [Real.log_mul (pow_pos h₁ _).ne' (pow_pos h₂ _).ne', Real.log_pow, Real.log_pow]
    nlinarith only [hb, hc]
  have hratio : historyWeight (1/2) h * r = historyWeight (1/2 + e) h := by
    unfold historyWeight r
    rw [mul_mul_mul_comm, ← mul_pow, ← mul_pow]
    congr 1 <;> congr 1 <;> ring
  rw [← hratio]
  apply mul_le_mul_of_nonneg_left _ (historyWeight_nonneg (by norm_num) (by norm_num) h)
  rw [← Real.exp_log hr]
  linarith [Real.add_one_le_exp (Real.log r)]

private theorem outcome_lower (g : Game State) (o : Outcome)
    (hlen : Summable g.fairLengthWeight) (e : ℝ) (he : |e| ≤ 1/4) :
    g.outcomeProbability o (1/2) + 2 * e * scoreAtOutcome g o -
      8 * e^2 * g.expectedLengthAtFair ≤ g.outcomeProbability o (1/2 + e) := by
  obtain ⟨hel, heu⟩ := abs_le.mp he
  have hs₁ := event_mass_summable g o (p := 1/2) (by norm_num) (by norm_num)
  have hs₂ := (event_score_summable g o hlen).mul_left (2*e)
  have hs₃ := hlen.mul_left (8 * e^2)
  have hs₄ := event_mass_summable g o (p := 1/2 + e) (by linarith) (by linarith)
  have hh := Summable.tsum_le_tsum (fun h => show
      eventWeight g o (1/2) (fun _ => 1) h + (2*e) * eventWeight g o (1/2) score h -
        (8*e^2) * g.fairLengthWeight h ≤ eventWeight g o (1/2 + e) (fun _ => 1) h from by
    unfold fairLengthWeight eventWeight
    by_cases hp : g.finish h = some o
    · simp only [hp, if_true, Option.isSome_some, mul_one]
      have hh := historyWeight_lower e he h
      unfold length at hh
      convert hh using 1
      ring
    · simp only [hp, if_false, mul_zero, add_zero, zero_sub, neg_nonpos]
      split
      · exact mul_nonneg (by positivity) (mul_nonneg (Nat.cast_nonneg _)
          (historyWeight_nonneg (by norm_num) (by norm_num) h))
      · simp) ((hs₁.add hs₂).sub hs₃) hs₄
  rw [Summable.tsum_sub (hs₁.add hs₂) hs₃, Summable.tsum_add hs₁ hs₂,
    tsum_mul_left, tsum_mul_left, event_mass_eq, event_mass_eq] at hh
  exact hh

private theorem fairness_derivative (g : Game State)
    (hfin : g.FinishesAtFair) (hlen : Summable g.fairLengthWeight) :
    HasDerivAt g.winProbability (2 * scoreAtOutcome g .win) (1/2) := by
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  have hbig :
      (fun e => g.winProbability (1/2 + e) - g.winProbability (1/2) -
        e • (2 * scoreAtOutcome g .win)) =O[𝓝 0] (fun e : ℝ => e ^ 2) := by
    apply IsBigO.of_bound (8 * g.expectedLengthAtFair)
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) (by norm_num : (0:ℝ) < 1/4)] with e he
    have habs : |e| ≤ 1/4 := by
      simpa [Metric.mem_ball, Real.dist_eq] using (le_of_lt (show dist e 0 < 1/4 from he))
    obtain ⟨hel, heu⟩ := abs_le.mp habs
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg e), abs_le]
    have h₁ := outcome_lower g .win hlen e habs
    have h₂ := outcome_lower g .loss hlen e habs
    have h₃ := outcome_mass_le_one g (p := 1/2 + e) (by linarith) (by linarith)
    have h₄ := scoreAtOutcome_add g hfin hlen
    unfold FinishesAtFair at hfin
    change g.winProbability (1/2) + _ - _ ≤ g.winProbability (1/2 + e) at h₁
    simp only [smul_eq_mul]
    constructor <;> nlinarith only [h₁, h₂, h₃, congrArg (fun x : ℝ => 2 * e * x) h₄, hfin]
  exact hbig.trans_isLittleO ((isLittleO_pow_pow (by decide : 1 < 2)).congr_right (fun e => pow_one e))

/-! ### The fairness–length bound -/

private theorem fairness_square_bound (g : Game State)
    (hfin : g.FinishesAtFair) (hlen : Summable g.fairLengthWeight) :
    (2 * scoreAtOutcome g .win)^2 ≤ g.expectedLengthAtFair := by
  let signed (h : History) :=
    eventWeight g .win (1/2) score h - eventWeight g .loss (1/2) score h
  have hs : Summable signed := (event_score_summable g .win hlen).sub
    (event_score_summable g .loss hlen)
  have hsum : (∑' h, signed h) = 2 * scoreAtOutcome g .win := by
    unfold signed
    rw [Summable.tsum_sub (event_score_summable g .win hlen) (event_score_summable g .loss hlen)]
    change scoreAtOutcome g .win - scoreAtOutcome g .loss = _
    linarith [scoreAtOutcome_add g hfin hlen]
  have ht := (sum_histories_tendsto hs).pow 2
  rw [hsum] at ht
  apply le_of_tendsto ht
  apply Eventually.of_forall
  intro n
  let mass := terminalWeight g g.start (1/2) (fun _ => 1)
  let second := terminalWeight g g.start (1/2) (fun h => score h ^ 2)
  have hnonneg (f : History → ℝ) (hf : ∀ h, 0 ≤ f h) (h : History) :
      0 ≤ terminalWeight g g.start (1/2) f h := by
    unfold terminalWeight
    split
    · exact mul_nonneg (historyWeight_nonneg (by norm_num) (by norm_num) h) (hf h)
    · exact le_rfl
  have hcs := Finset.sum_sq_le_sum_mul_sum_of_sq_eq_mul (histories n)
    (r := signed) (f := mass) (g := second)
    (fun h _ => hnonneg (fun _ => 1) (fun _ => zero_le_one) h)
    (fun h _ => hnonneg (fun h => score h ^ 2) (fun h => sq_nonneg (score h)) h)
    (by
      intro h _
      unfold signed mass second eventWeight terminalWeight terminal
      change _ = (if (g.finish h).isSome then _ else 0) * (if (g.finish h).isSome then _ else 0)
      cases g.finish h with
      | none => simp
      | some o => cases o <;> simp <;> ring)
  apply hcs.trans
  change terminalSum g (1/2) (fun _ => 1) n *
      terminalSum g (1/2) (fun h => score h ^ 2) n ≤ _
  have hm : terminalSum g (1/2) (fun _ => 1) n ≤ 1 := by
    linarith [terminal_mass g (1/2) n,
      activeSum_nonneg g (p := 1/2) (by norm_num) (by norm_num) (fun _ => zero_le_one) n]
  have hsq : 0 ≤ terminalSum g (1/2) (fun h => score h ^ 2) n :=
    Finset.sum_nonneg (fun h _ => hnonneg (fun h => score h ^ 2) (fun h => sq_nonneg (score h)) h)
  exact (mul_le_of_le_one_left hsq hm).trans (terminal_square_bound g hfin hlen n)

/-- Finite mean length alone suffices for differentiability and the bound. -/
theorem fairnessLengthBound (g : Game State) : g.FairnessLengthBound := by
  intro hmean
  have hfin := hmean.finishes
  have hlen := hmean.summable
  exact ⟨2 * scoreAtOutcome g .win, fairness_derivative g hfin hlen,
    fairness_square_bound g hfin hlen⟩

/-! ### Sharpness for the Δ match -/

private def deltaLead (d : ℕ) (o : Outcome) : ℝ :=
  match o with
  | .win => d
  | .loss => -(d : ℝ)

private def nextLead (s : ℤ) (b : Bool) : ℤ :=
  if b then s + 1 else s - 1

private theorem nextLead_cast (s : ℤ) (b : Bool) :
    (nextLead s b : ℝ) = (s : ℝ) + (if b then 1 else -1) := by
  cases b <;> simp [nextLead, sub_eq_add_neg]

private theorem delta_finishFrom_score (d : ℕ) (s : ℤ) (h : History) (o : Outcome)
    (hf : (deltaGame d).finishFrom s h = some o) :
    (s : ℝ) + score h = deltaLead d o := by
  induction h generalizing s with
  | nil => simp [finishFrom] at hf
  | cons b h ih =>
    have hstep : (deltaGame d).step s b =
        if nextLead s b = (d : ℤ) then .inr .win
        else if nextLead s b = -(d : ℤ) then .inr .loss
        else .inl (nextLead s b) := rfl
    rw [finishFrom, hstep] at hf
    by_cases hp : nextLead s b = (d : ℤ)
    · rw [if_pos hp] at hf
      cases h with
      | nil =>
        have he : Outcome.win = o := by simpa using hf
        subst o
        rw [score_cons]
        have hc := nextLead_cast s b
        rw [hp] at hc
        simp only [Int.cast_natCast] at hc
        simpa [score, deltaLead] using hc.symm
      | cons => simp at hf
    · by_cases hm : nextLead s b = -(d : ℤ)
      · rw [if_neg hp, if_pos hm] at hf
        cases h with
        | nil =>
          have he : Outcome.loss = o := by simpa using hf
          subst o
          rw [score_cons]
          have hc := nextLead_cast s b
          rw [hm] at hc
          simp only [Int.cast_neg, Int.cast_natCast] at hc
          simpa [score, deltaLead] using hc.symm
        | cons => simp at hf
      · rw [if_neg hp, if_neg hm] at hf
        have hr := ih _ hf
        rw [nextLead_cast] at hr
        rw [score_cons]
        linarith only [hr]

private theorem delta_finish_score (d : ℕ) (h : History) (o : Outcome)
    (hf : (deltaGame d).finish h = some o) :
    score h = deltaLead d o := by
  have hh := delta_finishFrom_score d 0 h o hf
  simpa using hh

private theorem delta_active_inside (d : ℕ) (s : ℤ) (h : History)
    (hs : -(d : ℤ) < s ∧ s < (d : ℤ)) (ha : active (deltaGame d) s h = true) :
    -(d : ℝ) < (s : ℝ) + score h ∧ (s : ℝ) + score h < (d : ℝ) := by
  induction h generalizing s with
  | nil =>
    simp only [score, List.count_nil, Nat.cast_zero, sub_self, add_zero]
    exact ⟨by exact_mod_cast hs.1, by exact_mod_cast hs.2⟩
  | cons b h ih =>
    have hstep : (deltaGame d).step s b =
        if nextLead s b = (d : ℤ) then .inr .win
        else if nextLead s b = -(d : ℤ) then .inr .loss
        else .inl (nextLead s b) := rfl
    by_cases hp : nextLead s b = (d : ℤ)
    · rw [active, hstep, if_pos hp] at ha
      contradiction
    · by_cases hm : nextLead s b = -(d : ℤ)
      · rw [active, hstep, if_neg hp, if_pos hm] at ha
        contradiction
      · rw [active, hstep, if_neg hp, if_neg hm] at ha
        have hb : -(d : ℤ) ≤ nextLead s b ∧ nextLead s b ≤ (d : ℤ) := by
          cases b <;> simp [nextLead] <;> omega
        have hi := ih _ ⟨lt_of_le_of_ne hb.1 (Ne.symm hm), lt_of_le_of_ne hb.2 hp⟩ ha
        rw [nextLead_cast] at hi
        rw [score_cons]
        exact ⟨by linarith [hi.1], by linarith [hi.2]⟩

private theorem delta_terminal_square (d : ℕ) (n : ℕ) :
    terminalSum (deltaGame d) (1/2) (fun h => score h ^ 2) n =
      (d : ℝ)^2 * terminalSum (deltaGame d) (1/2) (fun _ => 1) n := by
  unfold terminalSum
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro h _
  unfold terminalWeight terminal
  change (if ((deltaGame d).finish h).isSome then _ else 0) =
    _ * (if ((deltaGame d).finish h).isSome then _ else 0)
  cases hf : (deltaGame d).finish h with
  | none => simp
  | some o =>
    simp only [Option.isSome_some, if_true, mul_one]
    rw [delta_finish_score d h o hf]
    cases o <;> simp [deltaLead] <;> ring

private theorem delta_active_square (d : ℕ) (hd : 0 < d) (n : ℕ) :
    activeSum (deltaGame d) (1/2) (fun h => score h ^ 2) n ≤
      (d : ℝ)^2 * activeSum (deltaGame d) (1/2) (fun _ => 1) n := by
  unfold activeSum
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro h _
  unfold activeWeight
  split
  · rename_i hh
    have hpos : (0 : ℤ) < (d : ℤ) := by exact_mod_cast hd
    have hb := delta_active_inside d 0 h ⟨by omega, hpos⟩ hh.2
    simp only [Int.cast_zero, zero_add] at hb
    have hsq : score h ^ 2 ≤ (d : ℝ)^2 := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hb.2.le)
        (show 0 ≤ (d : ℝ) + score h by linarith [hb.1])]
    rw [mul_one, mul_comm ((d : ℝ)^2)]
    exact mul_le_mul_of_nonneg_left hsq (historyWeight_nonneg (by norm_num) (by norm_num) h)
  · simp

private theorem delta_length_horizon (d : ℕ) (hd : 0 < d) (n : ℕ) :
    terminalSum (deltaGame d) (1/2) length n +
      (n : ℝ) * activeSum (deltaGame d) (1/2) (fun _ => 1) n ≤ (d : ℝ)^2 := by
  have h := second_moment_horizon (deltaGame d) n
  rw [delta_terminal_square] at h
  have hm := congrArg (fun x : ℝ => (d : ℝ)^2 * x) (terminal_mass (deltaGame d) (1/2) n)
  nlinarith only [h, hm, delta_active_square d hd n]

private theorem delta_finiteMean (d : ℕ) (hd : 0 < d) :
    (deltaGame d).HasFiniteMeanAtFair := by
  refine ⟨(d : ℝ)^2, fun n => ?_⟩
  rw [cappedMean_eq]
  exact delta_length_horizon d hd n

private theorem delta_scoreAtOutcome (d : ℕ) (o : Outcome) :
    scoreAtOutcome (deltaGame d) o = deltaLead d o * (deltaGame d).outcomeProbability o (1/2) := by
  unfold scoreAtOutcome
  rw [← event_mass_eq, ← tsum_mul_left]
  apply tsum_congr
  intro h
  unfold eventWeight
  split
  · rename_i hh
    rw [delta_finish_score d h o hh]
    ring
  · simp

private theorem delta_expectedLength (d : ℕ) (hd : 0 < d) :
    (deltaGame d).expectedLengthAtFair = (d : ℝ)^2 := by
  let g := deltaGame d
  have hmean := delta_finiteMean d hd
  have hf := hmean.finishes
  have hx := sum_histories_tendsto (terminal_mass_summable g (p := 1/2) (by norm_num) (by norm_num))
  rw [outcomeWeight_sum g (by norm_num) (by norm_num), hf] at hx
  have hsquare : Tendsto (activeSum g (1/2) (fun h => score h ^ 2)) atTop (𝓝 0) := by
    apply squeeze_zero (activeSum_nonneg g (p := 1/2)
      (by norm_num) (by norm_num) (fun h => sq_nonneg (score h))) (delta_active_square d hd)
    simpa using (active_mass_zero g hmean).const_mul ((d : ℝ)^2)
  have hleft := (hx.const_mul ((d : ℝ)^2)).add hsquare
  simp only [mul_one, add_zero] at hleft
  exact tendsto_nhds_unique hmean.tendsto_cappedMean (hleft.congr (fun n => by
    change (d : ℝ)^2 * terminalSum g (1/2) (fun _ => 1) n + _ = _
    rw [← delta_terminal_square, cappedMean_eq]
    exact second_moment_horizon g n))

end

end Game

/-- For each positive lead threshold, the Δ match attains the bound. -/
theorem deltaSharpness (d : ℕ) : DeltaSharpness d := by
  intro hd
  let g := deltaGame d
  have hmean := Game.delta_finiteMean d hd
  have hf := hmean.finishes
  have hl := hmean.summable
  have hsum := Game.scoreAtOutcome_add g hf hl
  rw [Game.delta_scoreAtOutcome, Game.delta_scoreAtOutcome] at hsum
  change (d : ℝ) * g.winProbability (1/2) + -(d : ℝ) * g.outcomeProbability .loss (1/2) = 0 at hsum
  have heq : g.winProbability (1/2) = g.outcomeProbability .loss (1/2) := by
    have hd' : (d : ℝ) ≠ 0 := ne_of_gt (by exact_mod_cast hd)
    apply mul_left_cancel₀ hd'
    linarith
  have hb : g.Balanced := by
    unfold Game.FinishesAtFair at hf
    change g.winProbability (1/2) = 1/2
    linarith
  have hderiv := Game.fairness_derivative g hf hl
  have hs : 2 * Game.scoreAtOutcome g .win = (d : ℝ) := by
    rw [Game.delta_scoreAtOutcome]
    change 2 * ((d : ℝ) * g.winProbability (1/2)) = _
    rw [hb]
    ring
  rw [hs] at hderiv
  exact ⟨hb, hmean, hderiv, Game.delta_expectedLength d hd⟩

end Proby
