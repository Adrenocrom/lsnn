# Task: break the unigram plateau in the LSNN byte-trainer

## Status (2026-12-11)

The trainer currently converges to exactly the order-0 baseline and nothing beyond:

- loss ≈ 3.0 = the empirical byte-entropy **H1 = 3.0052 nats/byte** of `corpus.txt`
- acc ≈ 0.15 = the unigram argmax ("always predict space") = 0.1577
- Reference baselines: bigram argmax 0.303 (H2 2.17), trigram argmax 0.504 (H3 1.22, optimistic on 1,357 bytes)
- Full stats in `corpus_entropy_stats.txt` (baseline source agent)

Run history:

| run | config | final loss (ppl) | acc | verdict |
|---|---|---|---|---|
| `output.txt` | batch 1, **kp 0.001**, bias off | 3.05 → ppl 21 | 0.156 | at unigram baseline |
| `output2.txt` | batch **16**, kp off, bias on | 5.68 → ppl 292 | 0.084 | worse than uniform (ln 256 = 5.545); throwaway |
| `output3.txt` | batch 1, kp off, bias on | 4.57 → ppl 97 | 0.074 | readout drifting aimlessly; throwaway |

Verified root cause (`shaders.wgsl` `reduce_out`, ~lines 1074–1077): with `--kp on`,
every learn step does `WOUT ← (1−kp_decay)·WOUT − dw` **and the same for FB** —
Kolen–Pollack feedback alignment via multiplicative decay, gradient untouched.
At kp_decay 0.001 the readout is geometrically annihilated within a few hundred
windows; what survives is a bias-only softmax whose CE fixed point is exactly the
byte-frequency table → loss 3.005, acc 0.158. "Convergence" was readout deletion.

Ruled out (source-verified): target/mask bugs (true next-byte at `train.rs:569–572`),
window phase (gcd(64, 1357) = 1, no phase memorization), data scarcity
(5,000 windows × 64 = 320k bytes ≈ 236 epochs — a bigram table would saturate this),
kp gradient-crush formula (applies per step, and mechanism is decay not crush).
Drift L1 0.0000 ≠ frozen weights (print precision; terminal blocks prove motion).

## Rules for all runs from here on

1. **`--batch 1` always.** Batch 16 pools 16 adjacent-phase streams into one signal
   and collapses Adam step size. Do not revisit until after attribution is done.
2. **One knob at a time.** Never change LR, kp, batch, eta-out together.
3. Data: train on `--source test.txt` (same content as `corpus.txt`).
4. Escape criterion: **sustained acc > 0.20 or loss < ~2.7** = plateau broken.
   Realistic ceiling on this 1,357-byte corpus: loss 2.2–2.8, acc 0.25–0.40.
   Goal = beat the frequency table, not build a good LM yet. Next lever after
   that is *data*, not hyperparameters.

## Task ladder (in order)

### T1 — reproduce the 3.0 with full logging (attribution run)
```
lsnn train --source test.txt --hidden 1024,1024 --window 64 --batch 1 \
  --steps 1000 --adam on --kp on --eta 0.01 --eta-out 0.008 \
  --seed 42 --save run_t1.lsnn
```
Expect loss ~= 3.0, acc ~= 0.16, and `init drift WOUT rel_l1` ~= 1.0 — kp decays
the readout TO ZERO, so drift rel_l1 sweeps the full init norm (a pinned readout
would give ~0; that outcome while loss sits at H1 refutes the annihilation
mechanism). t1 (2026-12-16, seed 42): final loss 3.240 / acc 0.144, WOUT rel_l1
1.0123 (readout annihilated, ~1% overshoot), W rel_l1 0.2473, OUT-BIAS drifted
l1 174 (bias-only softmax carrying the empirical frequency).
- PASS → mechanism proven locally; go to T2.
- FAIL → stop, re-diagnose before touching anything else.

### T2 — close the learn-bias confound at the attractor
Same as T1 + `--learn-bias on`.
Expect no meaningful change (flag only gates IBIAS, not readout loss). RESOLVED
t2 (2026-12-16): no delta beyond noise (loss 3.258 vs 3.240, acc 0.142 vs
0.144) EXCEPT an IBIAS-echo BIAS l1 175 vs 174 — the readout is untouched, so
the flag is inert on the plateau. Same conclusion as t3d — see the t3d/f1
RESULT block.

### T3 — first real attempt: living readout
```
lsnn train --source test.txt --hidden 1024,1024 --window 64 --batch 1 \
  --steps 3000 --adam on --kp off --learn-bias off \
  --eta 0.01 --eta-out 0.05 --autosave-k 250 --seed 42 --save run_t3.lsnn
```
Adam's net motion on WOUT is ∝ eta_out (it was ~1e-4 of nominal before).
- If acc/loss stalls at/near baseline → bump `--eta-out 0.1` (T3b), nothing else.
- t3 result recorded 2026-12-16: STALLED, loss 30.712 acc 0.065, WOUT rel_l1
  1.5738, W rel_l1 0.0305 — readout freed by kp-off runs away to
  confidently-wrong; ladder premise "too small eta" falsified (failure is at
  large eta-out). STALLED is the escape gate's only non-escape verdict for a
  completed run (the gate has no RUNAWAY word), hence the paradoxical label.
- t3c: kp off, learn-bias off, eta-out 0.008 — eta-magnitude discriminator for
  t3's runaway (was 0.05); alive readout (WOUT rel_l1 << 1) with loss in [3,6]
  would point to a workable kp-free regime.
- t3b result recorded 2026-12-16: STALLED, loss 45.855 acc 0.065 — WORSE than
  t3 (30.712) at eta-out 0.1; monotone inverse eta scaling = pure runaway, no
  optimization anywhere (loss band 37.1..55.5, WOUT rel_l1 3.4996, BIAS l1 44).
- t3c result recorded 2026-12-16: STALLED, loss 4.758 acc 0.075 flat all 3000
  windows (band 3.68..6.06, straddles the 3.005 plateau) DESPITE WOUT rel_l1
  0.2607. A readout that moved 26% of init yet never approached unigram
  (loss <= 3.005) in 192k steps is not a working gradient. BIAS l1 0.974
  effectively frozen at eta-out 0.008 while t1/t2 (kp ON, eta 0.05) moved it
  l1 174/175 — the readout learning path appears gated by the kp branch.
- 2026-12-16 BUG HUNT RESOLVED (agent "bughunt-kpoff"): H1/H2/H3 all KILLED,
  241->244 tests green (+T37 reduce-kp-off-Adam-exactness, T38 adam_t continuity
  incl. save/load boundary, T39 kp-off+adam 300-window trivial-fit pins).
  (H1) reduce_out kp-off branch applies the same Adam step to WOUT/BIAS; BIAS
  is written by reduce_bias with NO kp gate, feedback-free. (H2) the readout
  path never consumes FB/LJ — update_out's d comes straight from
  loss_delta's softmax; FB frozen-at-init with kp off is by design (T30/T33).
  (H3) adam_t advances only once per encode_window learn step; m/v/v-t zeroed
  only at engine construction + model load (uploaded, never called in train).
  TRUE MECHANISM (GPU twin reproduces t3c.log win 1/25/300 and t1.log exactly):
  kp-off leaves random-init WOUT mass intact -> readout softmax runs SATURATED
  (mean|Y| 12.6 -> 31.3 by win 300, loss floor ~ ln 256); in saturation the
  per-element CE signal (~1/256 coherent) is noise-level against Adam's
  scale-free null-space motion -> WOUT free-walks (rel_l1 0.26/1.57/3.50 for
  eta-out 0.008/0.05/0.10: moved, learned nothing), BIAS tracks the regime
  (frozen l1 ~0.77..0.97 at 0.008; grows ~l1 174 at 0.05). kp-ON escapes ONLY
  because kp-decay annihilates the WOUT mass (L1 2313 -> 152 in 300 windows)
  and de-saturates the readout onto the unigram attractor (loss ~3.0).
  Only code change: banner truth-up at src/train.rs:322 (warm-restart actually
  happens on construction+load, NOT per save/window — print-only).
  FALSIFIABLE PREDICTIONS: t3d (kp off, learn-bias on, eta-out 0.05) -> BIAS
  climbs like t1/t2 but loss still ~4-6, WOUT rel_l1 grows; f1 (kp on, decay 0)
  -> same trivial loss ~3.0 but WOUT stays huge (no annihilation). If any kp-off
  arm suddenly reaches <=3.0 within a few hundred windows, the diagnosis is
  wrong and a hidden causal path exists. t3d/f1 RESOLVED 2026-12-16: both
  written tails are FALSIFIED (t3d loss 31.159 == t3 30.712; the f1 "loss ~3.0"
  was a stale t1-based annotation); the mechanism model's own implications
  (t3d ≈ t3, f1 ≈ t3 with WOUT alive) are CONFIRMED — see the RESULT block
  below (t3d/f1) and the skill ledger.
- t3d: kp off, learn-bias ON, eta-out 0.05 — does learning BIAS damp the runaway?
- t3d RESULT (2026-12-16): STALLED — loss 31.159 acc 0.065 (t3: 30.712/0.065; delta 0.45 ≈ the t1-vs-t2 noise
  scale 0.018-0.05 => --learn-bias CONFIRMED inert on loss; the plateau-BIAS attribution stands). WOUT rel_l1
  1.6188 (t3 1.5738; delta +0.045 ≡ delta BIAS l1 19.78-19.45 = 0.33 at the softmax coupling), W rel_l1 0.0292
  (t3 0.0305) — AGGREGATE W-drift is invariant to readout-plane kicks inside the runaway regime (0.029-0.0305
  across t3/t3d/f1). HBIAS l1 6.90 (t3 0.0000) = the flag's IBIAS echo (cf. t2: 57.11 at eta-out 0.008).
  The written sub-prediction "BIAS climbs like t1/t2, loss ~4-6" is FALSIFIED at eta-out 0.05 — predictions
  must be made within-regime; the mechanism model's own prediction (t3d ≈ t3) is CONFIRMED.
- f1 RESULT (2026-12-16): STALLED — loss 29.878 acc 0.066. The written "loss ~3.0" is FALSIFIED and was a stale
  t1-based annotation contradicting the saturation model; the model's implication (f1 ≈ t3: with kp on and
  kp-decay 0 the strict-SGD branch is w = w − dw, same arithmetic family as t3's kp-off Adam free-walk) is what
  reality matched (wander band 19.2-38.8 overlapping t3's 23-39; WOUT rel_l1 1.5311 vs 1.5738; W rel_l1 0.0304
  vs t3 0.0305 — 4th-decimal aggregate identity despite FB moving under kp-on; HBIAS 0.0000 ✓ learn-bias off).
  MECHANISM MODEL STANDS ON BOTH ARMS; engine exonerated again (a=1.0 branch bit-exact-pinned in T34).
- Runaway-regime W-invariance (new regularity, t3/t3d/f1): W rel_l1 0.0305 / 0.0292 / 0.0304 — recurrent drift
  statistics are pinned by the regime, not the readout flags; at eta-out 0.008 (t1/t2) W rel_l1 was ~10x larger
  (0.238-0.247) AND sensitive to kicks. The eta-out axis had a measured gap: NOTHING run between 0.008 (4.758
  flat, t3c) and 0.05 (30.7 runaway, t3); t3e has since filled the middle (15.8 graded runaway at 0.025 —
  see the t3e RESULT block, which closes the axis entirely).
- t3e (instrumented in run_experiments.sh): t3 + --eta-out 0.025 (midpoint). Predictions: flat ~4-6 =>
  saturation floor is not crossed by eta-out, escalate to the structural on-ramp --init-wout zero; loss 5-10
  with a declining trend => usable regime exists, sweep finer (0.015). -> RESOLVED 2026-12-16: NEITHER
  branch matched — the outcome is a graded runaway (15.8) and the strongest escalation fired (eta-out
  axis CLOSED); full result in the t3e RESULT block below.
- t3e RESULT command block (executed command, verbatim runs/t3e.log line 1; runs/t3e.verdict = STALLED,
  finished 2026-12-16T13:51:41+01:00):

### t3e RESULT (2026-12-16): graded runaway — eta-out axis CLOSED, escalate to --init-wout zero
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.025 --autosave-k 250 --seed 42 --save runs/t3e.lsnn
```
- t3e RESULT (2026-12-16): STALLED — final loss 15.804, final acc 0.068, sustained escape 0/6 both
  (loss < 2.7 and acc > 0.20 over the last 6 evals); WOUT rel_l1 0.6523, W rel_l1 0.0318, BIAS l1 7.4210,
  HBIAS 0.0000 (log's own drift verdict: "weak-to-moderate recurrent drift (W rel_l1 0.0318, inside
  ideas.md's 1-5% reservoir band)"). Trajectory: win1 loss 9.062 -> rises to 17-21 by win ~500 -> wanders
  11-21 through win 3000 with no learning trend; per-window drift L1 drops to 0.0000-0.0001 after win ~925.
- Dose-response across the eta-out axis (kp off family, ALL STALLED; monotone in BOTH final loss and
  WOUT rel_l1):

  | run | eta-out | final loss | WOUT rel_l1 | reading |
  |---|---|---|---|---|
  | t3c | 0.008 | 4.758 | 0.2607 | flat, saturated-but-intact |
  | t3e | 0.025 | 15.804 | 0.6523 | graded runaway |
  | t3 | 0.05 | 30.712 | 1.5738 | runaway |
  | t3b | 0.10 | 45.855 | 3.4996 | hard runaway |

- INTERPRETATION (mechanism model): eta-out sets the steady-state WOUT mass -> mass sets the softmax
  saturation -> saturation sets the loss. More eta-out = worse, perfectly monotone in final loss and
  WOUT rel_l1, with NO usable regime anywhere on [0.008..0.10] — the eta-out axis is CLOSED, not merely
  floored. W-drift signature replicated again: 0.0318 in the saturated regime vs 0.2377-0.2473 on the
  t1/t2 plateau -> W drift tracks readout aliveness, insensitive to eta-out.
- ESCALATION DECISION (2026-12-16): the pre-registered t3e rule ("flat 4-6 -> escalate"; "5-10 declining
  -> sweep 0.015") matched NEITHER branch — the 15.8 graded runaway triggers the strongest version of the
  escalation: the axis is closed, not merely floored. Structural fix chosen: `--init-wout zero` — start
  fresh models with zeroed readout weights so the saturated-softmax dead zone is never reached by
  construction (kp not needed). NEXT run t4, eta-out kept at the smallest measured value (0.008) because
  WOUT now starts from zero; PENDING `--init-wout zero` implementation — the flag does not exist yet (its
  implementation is assigned to a parallel agent), t4 runs only after it lands:

```
lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero --seed 42 --save runs/t4.lsnn
```

- t4 EXPECT: with WOUT starting at zero the readout starts UNsaturated, so loss should begin ~ln 256 = 5.5
  and DESCEND toward/below the 3.005 unigram plateau — a genuine kp-off escape run (sustained acc > 0.20 or
  loss < 2.7). The t3-family signatures (loss wandering 11-21, WOUT rel_l1 >= 0.26 walked off a saturated
  init, BIAS frozen ~l1 1) must NOT reappear. Flat again at ~4-6 => saturation is reached even with zero
  init => move to the remaining on-ramp candidates (L2/decay on WOUT, temperature/clamp). Descent that
  stalls >= 3.0 => partial regime — tune eta inside it.
- t4 contingency: t4b = same command with `--eta-out 0.025` if t4 comes out flat.
- t4 RESULT command block (executed command, verbatim runs/t4.log line 1; runs/t4.verdict = STALLED,
  finished 2026-12-16T14:55:42+01:00, run started 14:46:39+01:00 at git 4ded656; the first attempt
  14:45:45 failed on the old binary (`error: unknown flag '--init-wout'`) and is preserved verbatim
  as runs/t4.log.prev — a stale-binary retry artifact, not run evidence):

### t4 RESULT (2026-12-16): zero-init mechanics CONFIRMED, learning REJECTED — flat branch fired, next t4b (--eta-out 0.025)
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero --seed 42 --save runs/t4.lsnn
```
- t4 RESULT (2026-12-16): STALLED — final loss 4.664, final acc 0.075, sustained escape 0/6 both
  (loss < 2.7 and acc > 0.20 over the last 6 evals); drift block: W l1 8826.8584 rel_l1 0.0316,
  WOUT l1 2605.5173 rel_l1 n/a (zero init => relative metric undefined), BIAS l1 1.1586, HBIAS
  0.0000 (log's own verdict: "weak-to-moderate recurrent drift (W rel_l1 0.0316, inside ideas.md's
  1-5% reservoir band)"). Trajectory: win 1 loss 5.527 (0.018 nats under ln 256 = 5.545 — the
  pre-registered unsaturated start) -> 4.601/4.515 by win 25/50 -> wanders ~3.7-6.1 (min 3.706
  win 175, max 6.120 win 2775) flat through win 3000 with no learning trend; per-window drift L1
  0.0000 from win 225. Final acc 0.075 sits below even the repeat-baseline 0.158 the log itself
  prints.
- MECHANICS CONFIRMED: every mechanical pre-registration held and the load-bearing t3-family
  signatures are ABSENT — no 11-21 runaway band (observed range 3.706-6.120), no saturated-init
  walk-off (W rel_l1 0.0316 vs the family's WOUT rel_l1 0.2607-3.4996 across t3c/t3e/t3/t3b; note
  WOUT rel_l1 is n/a under zero init, so the ">= 0.26" EXPECT marker is inapplicable), W drift in
  the ~0.03 readout-alive family (t3e 0.0318) not the ~0.24 t1/t2 plateau family (0.238-0.247).
  Banner/instrumentation correct: `init-wout: zero (fresh-model readout init; gauss|zero|small)`,
  `state: cold`, full drift block, single save to runs/t4.lsnn (steps_trained 192000); the command
  carried no --autosave-k, so zero autosave lines in the log is correct by construction. ONE
  EXPECT-signature nuance: the EXPECT listed "BIAS frozen ~l1 1" among the must-not-reappear
  t3-family markers, and it DID reappear (1.1586, cf. t3c 0.974) — read here as regime-consistent
  rather than pathological, since BIAS growth is the runaway family's fingerprint (t3e 7.4210,
  t3b 44, t3d 19.78) while the frozen value matches the eta-out 0.008 arm by design
  (--learn-bias off).
- LEARNING REJECTED: zero-init alone does not escape. After the initial descent to ~4.5 by win 50
  the run is a sustained flat plateau — it never approaches the 3.005 attractor (min 3.706) and
  never trips the escape gate. The pre-registered FLAT branch fired. INTERPRETATION: the flat
  branch as written says "saturation is reached even with zero init", but the artifact does not
  confirm re-saturation — WOUT l1 2605.5173 over the 1024x256 readout is derived mean |w| ~0.01,
  i.e. the readout is weak rather than re-saturated, so the outcome is consistent with BOTH
  "saturation re-reached even from zero" and "growth from zero too slow at eta-out 0.008 in 192k
  steps"; t4b at 0.025 (same zero init) is the cheap disambiguator: if IT goes flat too, the
  saturation reading wins; if it descends, the growth-rate reading does.
- NEXT (contingency fired): t4b = t4 with `--eta-out 0.025` (same `--init-wout zero`) per the t4
  contingency line above; flat again => keep the saturation reading and move to the remaining
  on-ramp candidates per the t4 EXPECT (L2/decay on WOUT, temperature/clamp).
- Fallbacks if T3/T3b still stall, one per run:
  - `--kp on --kp-decay 0` (feedback alignment without decay; the a=1 arm is test-pinned)
  - `--adam-eps 1e-4`
  - `--adam-beta2 0.99`
  - `--steps-per-byte 3`
  - `--noise-std 0.01` (batch 1 only — the noise field is shared across stream rows)

### t4b RESULT (2026-12-17): STALLED in the runaway band — init irrelevant, dose decides; BIAS drift row re-attributed (readout bias, always learned)
Executed command, verbatim runs/t4b.log line 1; run started 2026-12-17T12:00:57+01:00 at git b05249d, finished 12:06:51+01:00 (runs/t4b.verdict = STALLED).
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.025 --init-wout zero --seed 42 --save runs/t4b.lsnn
```
- t4b RESULT: STALLED — final loss 15.313, final acc 0.068 (under half the repeat-baseline 0.158), sustained escape 0/6 both; drift block (runs/t4b.log:140-145): W l1 9018.2773 rel_l1 0.0323, WOUT l1 6086.3145 rel_l1 n/a (zero init ⇒ relative metric undefined), BIAS l1 7.5585, HBIAS 0.0000. Trajectory (runs/t4b.log:16-137): win 1 loss 8.440 — already 2.9 nats ABOVE ln 256 = 5.545, the Adam readout walk overshoots within the first window (cf. t4's 5.527 → 4.601 by win 25) → 12.392 win 25, max 22.590 win 2225, min 10.750 win 2600, a sustained 10.7-22.6 wander with no trend: the t3-family 11-21 runaway band, present from the start.
- DOSAGE LAW RESOLVED (the t4 flat-branch disambiguation, now a clean 2x2): eta-out 0.008 → flat-weak ~4.7 for BOTH inits (t4 zero 4.664, t3c gauss 4.76); eta-out 0.025 → runaway ~15-16 for BOTH inits (t4b zero 15.313, t3e gauss 15.8). Init is irrelevant; dose sets the regime. Mechanism: Adam's per-coordinate normalized step (step ∝ eta_out regardless of gradient scale; per-step lr = eta_out/window, shaders.wgsl:1122-1123) makes readout growth init-independent — zero-init t4b lands at the SAME saturation magnitude as gauss t3e (WOUT l1 6086.3 vs 6034.4, mean |w| ~0.023; W rel_l1 0.0323 vs 0.0318). The t4 flat-branch's growth-rate reading is DEAD: lowering eta-out doesn't slow growth toward learnable, it parks it weaker-and-idle. The readout-dose axis is a SEESAW between idle-weak (≤0.008) and saturated-runaway (≥0.025) with no learning window at tested doses.
- BIAS-ROW RE-ATTRIBUTION (source audit 2026-12-17; resolves the t4-vs-t4b BIAS 1.1586-vs-7.5585 puzzle under learn-bias off, identical seed): the drift-row labels are misleading — drift row "BIAS" is the READOUT bias, drift row "HBIAS" is the I_bias tensor that --learn-bias actually gates. src/gpu.rs:2204-2207 dispatches reduce_bias (readout-bias update, step ∝ P.eta_out, shaders.wgsl:1122-1123) OUTSIDE the `if self.learn_bias` guards at src/gpu.rs:2194/2218 ⇒ the readout bias is ALWAYS learned, even with --learn-bias off. The gate itself is sound: HBIAS l1 0.0000 in every kp-off run is its proof (learn-bias-on runs show HBIAS moving: t2 57.1122, t3d 6.9009). Metric sanity: drift l1 IS delta-from-pinned-init (src/train.rs:1056-1074); rel_l1 prints n/a whenever the init is all-zeros (fresh readout bias / zero-init WOUT — src/train.rs:1044-1047). CONSEQUENCE: BIAS l1 grows ∝ eta_out dose mechanically (0.008 → 0.97/1.16, 0.025 → 7.42/7.56, 0.05 → 19.3/19.5, 0.1 → 44.2, across t3c/t4, t3e/t4b, t3/f1, t3b) and is NOT a pathology marker by itself — the t3-family "BIAS growth to 7-44" fingerprint was dose-scaled normal readout-bias learning, incl. retro-actively re-reading the t4 RESULT's "BIAS frozen ~1" nuance (1.1586 = a little learnable bias at 0.008, not a frozen flag). The real runaway markers remain WOUT walk-off + the 11-21 loss band. NO engine bug; hygiene only (unimplemented): rename drift labels in src/train.rs:888-893 (BIAS→OUTBIAS, HBIAS→IBIAS) or add a header note.
- LEARNING STILL REJECTED (10 runs, all STALLED): the 3.005 unigram attractor remains reachable only via the bias+annihilation path, never by wout learning at tested doses. Remaining pre-registered levers (t4 EXPECT) both need small engine features: L2/decay ON WOUT (today's --lambda-reg enters only the hidden path, shaders.wgsl:707-730) and temperature/logit clamp. NEW design idea opened by the re-attribution: since the readout bias always learns and is NOT part of the 1024x256 saturation problem, decoupling it from the WOUT dose (e.g. a separate --eta-bias) is the one lever that could fit the unigram plateau with a readout that stays alive — candidate for t5 discussion. Run-ready fallbacks without engine changes (below): kp on kp-decay 0 / adam-eps 1e-4 / adam-beta2 0.99 / steps-per-byte 3 / noise-std 0.01 — note t1/t2 (kp on, gauss init) already sit nearest the attractor (3.240-3.258 vs 3.005).

### t5 PRE-REGISTRATION (2026-12-17): readout-bias decoupling — t4 (weak-alive WOUT, eta-out 0.008, zero init) with the readout bias free to move at eta-bias 0.05
Command as run_experiments.sh will print it (build_t5, binary form chosen at script startup; the `lsnn train` spelling is the path-on-PATH form, exactly the task.md register tradition):
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05 --init-wout zero --seed 42 --save runs/t5.lsnn
```
- RATIONALE: the readout bias is NOT part of the 1024x256 WOUT saturation problem, and the dose seesaw on the WOUT axis (0.008 idle-weak vs 0.025 runaway, init irrelevant — t4/t4b) has no learning window; the one lever that can fit the 3.005 unigram plateau while the readout stays alive is therefore bias-only learning at a healthy rate — 0.05 = ~6x t4's 0.008; t2 reached 3.24-3.26 with the bias learned at 0.01 under kp-on (the same bias-only pathway, proven live with BIAS l1 ~175).
- ENGINE: `--eta-bias` lands this wave (train-only; falls back to eta_out when absent — the pre-flag behaviour is bit-identical); the hyper banner states the effective `eta_bias` after `eta_out`, and the drift block's readout-bias row prints under its renamed OUTBIAS label (HBIAS -> IBIAS).
- EXPECT: loss descends from the t4-like unsaturated start (~5.5 win 1 — ln 256 = 5.545, WOUT zero-init) toward the 3.005 unigram attractor via the BIAS path; OUTBIAS l1 grows substantially (now meaningful under its renamed label — a healthy 0.05 dose should dwarf t4's 1.16 at 0.008 and approach the t1/t2 ~175 unigram-prior scale); WOUT stays weak (WOUT l1 growth stays small, mean |w| well under the t3e/t4b ~0.023 saturation band — eta-out is still 0.008); sustained escape 4-of-6 (loss < 2.7 or acc > 0.20) possible — plateau-fitting PLUS an alive readout is the combination no tested dose has produced.
- CONTINGENCIES: flat at ~4.6-5 => eta-bias insufficient -> t5b with `--eta-bias 0.15` (register ONLY after t5's verdict, per house pre-registration discipline; build_t5b is NOT created now); runaway band 11-21 => bias dose too high -> the WOUT-axis on-ramps (temperature/clamp) stay next.

### T4 — only after a run beats the escape criterion
Normal tuning: eta, hidden width, window size. Then scale data (see below).

## Source fixes (worth doing once the trainer is a long-term tool)

- Print WOUT norm per window — silent readout death (the kp trap) is currently invisible.
- More digits on the drift line — `0.0000` currently just means "below display precision".

## Data plan (after T3 succeeds)

1,357 bytes = 20 sentences will never sustain a real model. Replace the corpus or
concatenate far more text; expected immediate payoff since no data-size bug remains.

## Knowledge store

Full diagnosis + falsified earlier theories live in the stored skill
`lsnn_unigram_plateau_diagnosis` (search skills before re-diagnosing).
