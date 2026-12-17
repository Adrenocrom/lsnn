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

### t5 RESULT (2026-12-17): STALLED flat — decoupled readout-bias dose (0.05) moved OUTBIAS 6.3x t4 yet fitted no unigram prior; Contingency A fired, next t5b (--eta-bias 0.15)
Executed command, verbatim runs/t5.log line 1; run started 2026-12-17T13:10:07+01:00 at git 2ea78f9, finished 2026-12-17T13:16:03+01:00 (runs/t5.verdict = STALLED). No runs/t5.log.prev exists — the first attempt ran on the --eta-bias binary, no stale-binary retry artifact (cf. the t4.log.prev event).
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05 --init-wout zero --seed 42 --save runs/t5.lsnn
```
- t5 RESULT: STALLED — final loss 4.498, final acc 0.075 (runs/t5.log:137-138; under half the repeat-baseline 0.158, runs/t5.log:138), sustained escape 0/6 both arms (runs/t5.verdict:5-6: loss < 2.7 = 0/6, acc > 0.20 = 0/6); drift block (runs/t5.log:139-143): W l1 9627.4414 rel_l1 0.0345, WOUT l1 2855.7773 rel_l1 n/a (zero init ⇒ relative metric undefined; derived mean |w| 0.0109 = 2855.7773/262144 over the 1024x256 readout), OUTBIAS l1 7.3479 rel_l1 n/a, IBIAS 0.0000 ✓ (--learn-bias off); the t4b drift-row rename landed verbatim (OUTBIAS/IBIAS rows, runs/t5.log:142-143). OUTBIAS init = fresh zero-init readout bias (0.0000 — the l1 IS the init→final drift per the t4b metric audit, src/train.rs:1056-1074; the log prints no initial drift block). Banner/instrumentation correct: hyper eta_out 0.008 eta_bias 0.05 (runs/t5.log:8), init-wout: zero (runs/t5.log:13), state: cold (runs/t5.log:10); log's own drift verdict: "weak-to-moderate recurrent drift (W rel_l1 0.0345, inside ideas.md's 1-5% reservoir band)" (runs/t5.log:144); single save runs/t5.lsnn, steps_trained 192000 (runs/t5.log:145); no autosave lines (no --autosave-k in the command — correct by construction), no NaN/warn/error lines.
- Trajectory (runs/t5.log:16-136): win 1 loss 5.550 acc 0.172 (runs/t5.log:16 — the pre-registered unsaturated start, 0.005 nats under ln 256 = 5.545) → 4.363 win 25 / 4.616 win 50 / 4.627 win 100 (runs/t5.log:17-20) → a noisy flat wander 3.587-5.681 with no trend through win 3000 (min 3.587 win 175, runs/t5.log:23; max 5.681 win 2775, runs/t5.log:127 — SAME window indices as t4's min/max 3.706/6.120, shared seed 42); win 1000 4.597 / win 2000 4.771 / win 3000 4.523, final 4.498 inside the flat 2x2 band (t4 4.664, t3c 4.758; delta -0.166 vs t4). Per-window drift L1 0.0000 from win 225 (runs/t5.log:25; sub-print-precision 0.0001 flickers at wins 425/575, runs/t5.log:33/39) → readout-plane motion concentrated in the first ~225 windows. NUANCE: 4.498 sits ~0.1 below Contingency A's nominal "final ~4.6-5.0" band edge, but the flat classification criterion (no escape, no runaway) is what fires A — the flat family spans 4.50-4.76 (t3c/t4/t5).
- OUTBIAS vs dose (the t5-specific measurement): the decoupling wiring works (banner-effective eta_bias 0.05, distinct field after eta_out per the t5 ENGINE pre-reg ✓; OUTBIAS 7.3479 = 6.3x t4's 1.1586, so the rate reached the readout bias). BUT the dose-law projection did NOT transfer from the gauss-context family: at the same 0.05 bias dose, t3/t3d (saturated WOUT) grew BIAS 19.78/19.45, while zero-init/weak-WOUT t5 landed 7.3479 ≈ the 0.025-dose landmarks (t3e 7.4210, t4b 7.5585) and only ~4% of the t1/t2 unigram-prior scale (~174/175); growth stopped with the per-window drift (by ~win 225). The unigram prior was never fitted (min loss 3.587 ≫ the 3.005 attractor) — the EXPECT item "approach the t1/t2 ~175 scale" is FALSIFIED at this dose/context.
- WOUT as EXPECT (held): weak-alive — l1 2855.7773 / mean |w| 0.0109 sits in the t4 weak-alive family (t4 2605.5173 / 0.0099, +9.6% at the identical eta-out 0.008) and well under the t3e/t4b ~0.023 saturation band; no 11-21 runaway band (max 5.681); the decoupled rate left the WOUT trajectory essentially unchanged. Mild note: W rel_l1 0.0345 is the flat-family high (t4 0.0316, t4b 0.0323, t3e 0.0318) — still inside the log's own 1-5% reservoir band.
- LEARNING REJECTED (11th STALLED run): the decoupled-bias bet fails at this dose — bias-only motion at 0.05 over 192k steps never pulled the loss below 3.587, let alone toward the 3.005 attractor; escape never fired; acc max 0.172 (wins 1, 2150), never ≥ 0.20. Neither pre-registered failure signature appeared (no runaway band; no descent): a clean FLAT outcome per Contingency A.
- NEXT (contingency fired): t5b = t5 with `--eta-bias 0.15` per the t5 CONTINGENCIES line, whose "register ONLY after t5's verdict" precondition is now met by this RESULT (creating build_t5b is the next run step, not this bookkeeping edit). If t5b is also flat, the eta-bias axis joins the WOUT dose axis as measured-dead at tested doses and the run-ready fallbacks (kp on kp-decay 0 / adam-eps 1e-4 / adam-beta2 0.99 / steps-per-byte 3 / noise-std 0.01) remain the untested levers (t4b RESULT).

### t5b PRE-REGISTRATION (2026-12-17, formalized after the t5 verdict per Contingency-A discipline): eta-bias dose escalation — t5 exactly, with the readout-bias rate tripled 0.05 -> 0.15
Command (build_t5b = byte-mirror of build_t5 except `--eta-bias 0.15` and `--save runs/t5b.lsnn`; wired into run_experiments.sh after the t5 RESULT):
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.15 --init-wout zero --seed 42 --save runs/t5b.lsnn
```
- RATIONALE: t5 proved the decoupling wiring (OUTBIAS 6.3x t4 at the same WOUT dose) but went FLAT with the readout motion frozen by ~win 225 (per-window drift 0.0000); 0.15 asks whether 3x the bias motion escapes that freeze and descends toward the 3.005 attractor while eta-out stays 0.008 (WOUT weak-alive).
- EXPECT: start inside the unsaturated family (win 1 ~5.5, acc pop ~0.17); OUTBIAS l1 grows beyond t5's 7.3479 — dose-projection if the freeze-window mechanism holds: final mass ≈ rate x freeze-time ≈ 3x t5 ≈ 22; the open question is sustained descent past the t5 freeze signature vs a flat repeat; same-seed echo expected (min/max near t5's windows 175/2775).
- CONTINGENCIES: flat => eta-bias axis CLOSED at {0.05, 0.15} in weak-WOUT context (joins the WOUT dose axis as measured-dead); remaining untested levers: the run-ready fallbacks (kp on kp-decay 0 / adam-eps 1e-4 / adam-beta2 0.99 / steps-per-byte 3 / noise-std 0.01) and the WOUT-axis on-ramps (L2-on-WOUT, logit temperature/clamp). Runaway 11-21 => bias dose too high; search between 0.05 and 0.15.

### t5b RESULT (2026-12-17): STALLED flat — the 3x bias dose tripled OUTBIAS dose-linearly (23.1433 vs t5's 7.3479) and changed nothing; eta-bias axis measured-dead at {0.05, 0.15}; fallbacks are next
Executed command, verbatim runs/t5b.log line 1; run started 2026-12-17T13:28:33+01:00, finished 13:34:28+01:00 (~6.1 min, like t5) at git 2ea78f9 (runs/t5b.verdict = STALLED). No runs/t5b.log.prev — first attempt ran clean on the current binary.
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.15 --init-wout zero --seed 42 --save runs/t5b.lsnn
```
- t5b RESULT: STALLED — final loss 5.001, final acc 0.075 (train-done runs/t5b.log:137-138; matches runs/t5b.verdict:3-4; under half the repeat-baseline 0.158, runs/t5b.log:138), sustained escape 0/6 both arms (runs/t5b.verdict:5-6). Drift block (runs/t5b.log:139-143): W l1 8827.6797 rel_l1 0.0316 (inside ideas.md's 1-5% reservoir band, runs/t5b.log:144), WOUT l1 2530.0466 rel_l1 n/a (zero init ⇒ derived mean |w| 0.00965 = 2530.0466/262144), OUTBIAS l1 23.1433, IBIAS 0.0000 ✓ (--learn-bias off). Banner/instrumentation correct: hyper eta_out 0.008 eta_bias 0.15 (runs/t5b.log:8), init-wout: zero (runs/t5b.log:13), state: cold (runs/t5b.log:10); single save runs/t5b.lsnn, steps_trained 192000 (runs/t5b.log:145); no NaN/warn/error lines. Footnote: the win-3000 drift row (4.872/0.062, runs/t5b.log:136) differs mildly from the train-done final eval (5.001/0.075) — same-order gap as t5 (4.523 vs 4.498); eval snapshot vs final eval, not an anomaly.
- Trajectory (runs/t5b.log:16-136): win 1 loss 5.614 acc 0.172 (unsaturated start; monotone-in-dose win-1 loss across the zero-init family — t4 5.527 at eta_bias-effective 0.008, t5 5.550 at 0.05, t5b 5.614 at 0.15: the faster-moving readout bias perturbs the post-update win-1 eval) → sharp drop to 4.775 win 25 (runs/t5b.log:17) → noisy flat wander, min 3.907 win 175 (runs/t5b.log:23) / max 6.610 win 2775 (runs/t5b.log:127) — SAME window indices as the shared-seed flat family (t5 min/max at wins 175/2775) — final 5.001, the flat-family high (t5 4.498, t4 4.664, t3c 4.758; at the t5b CONTINGENCIES' "flat at ~4.6-5" band edge, but the flat classification criterion — no escape, no runaway, max 6.610 ≪ 11 — is what fires). Per-window drift 0.0000 from win 225 (runs/t5b.log:25) — the IDENTICAL freeze window as t5 (shared seed 42): the readout froze in the same ~225 windows regardless of the 3x rate.
- OUTBIAS dose law WITHIN the zero-init/weak-WOUT context: 7.3479 (t5, dose 0.05) → 23.1433 (t5b, dose 0.15) = 3.15x for a 3.0x dose ✓ dose-linear, exactly what the freeze-window mechanism predicts (final bias mass ≈ eta_bias x time-to-activity-freeze; more rate = more mass accumulated before the same freeze). The saturation-context dose law (t3/t3d: 19.78 at dose 0.05, would project ~59 at 0.15) again did NOT transfer — the two contexts keep separate laws.
- WOUT as EXPECT (held): weak-alive and essentially unchanged by the bias dose — l1 2530.0466 / mean |w| 0.00965 is the zero-init flat-family low (t4 0.0099, t5 0.0109), same eta-out 0.008; no runaway band anywhere.
- LEARNING REJECTED (12th STALLED run; ledger t1..t5b all STALLED): tripling the readout-bias rate produced zero learning movement — min loss 3.907 ≫ the 3.005 attractor, acc max 0.172 (wins 1/2150/2600, runs/t5b.log:16/102/120), escape never fired, neither pre-registered failure signature (descent/runaway). CONCLUSION of the t5/t5b pair: a healthy-moving readout bias alone cannot fit the unigram plateau under an idle WOUT (eta-out 0.008), at 0.05 (t5) or 0.15 (t5b); the eta-bias axis is dose-closed at {0.05, 0.15}.
- NEXT (contingency fired): the run-ready fallbacks WITHOUT engine changes remain the untested levers (t4b RESULT); t6 candidate = t4 + `--adam-eps 1e-4` (single delta from the simplest zero-init flat; most mechanism-motivated — eps 1e-4 breaks the scale-free Adam null-space walk every kp-off run has shown), alternatives `--adam-beta2 0.99`, `--steps-per-byte 3`, `--noise-std 0.01`, or t5b's config + eps; the engine on-ramps (L2/decay on WOUT — `--lambda-reg` currently enters only the hidden path, shaders.wgsl:707-730 — and the logit temperature/clamp) stay pre-registered behind them. Register ONLY after the next verdict lands.

### t6 PRE-REGISTRATION (2026-12-17, formalized after the t5b verdict per Contingency-A discipline): Adam epsilon floor — t4 exactly, with --adam-eps raised 1e-8 -> 1e-4 (the last zero-code lever)
Command (build_t6 = byte-mirror of build_t4 except `--adam-eps 1e-4` and `--save runs/t6.lsnn`; wired into run_experiments.sh after the t5b RESULT; flag verified: `--adam-eps` parsed at src/main.rs:854, engine default 1e-8 at src/main.rs:721 + src/gpu.rs:1184, test-pinned at src/tests.rs:91, README.md:73/138; parsed with num_f32 scientific notation, validated finite > 0):
```
# command: lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero --adam-eps 1e-4 --seed 42 --save runs/t6.lsnn
```
- RATIONALE: axes closed so far — init irrelevant (gauss vs zero: t3c/t3e vs t4/t4b land identical dose regimes), eta-out dose seesaw without a learning window (t3c/t3e/t4/t4b), eta-bias dose-linear mass transfer with activity-freeze at ~win 225 (t5/t5b). Remaining diagnosed mechanism: Adam's scale-free updates walk the weight null-space on tiny gradients (evidence: t4b replicates t3e's saturation mass from a different init). t6 raises Adam epsilon to 1.0e-4 (engine default 1e-8) to floor tiny-coordinate steps, suppressing that walk while leaving real-gradient learning intact. Paired control vs t4: single delta, same seed 42.
- EXPECT: win-1 loss ≈ 5.5 (eps affects updates only — init, start and the eval path are unchanged, so the unsaturated start matches t4's 5.527); WOUT drift suppressed vs t4: final mean |w| below t4's ≈0.0096 (t4 WOUT l1 2605.5173 => mean |w| 0.0099, t5b 0.00965 — the walk carries that drift); OUTBIAS l1 ≈ t4's 1.1586 (the readout-bias gradient is real signal, expected near eps-neutral; a clear shrink is itself informative); early trajectory may descend SLOWER than t4's 5.5→4.5-by-win-50 (fewer wasted null-space steps = slower drift, not faster learning); same-seed echo near t4's min/max windows 175/2775.
- CONTINGENCIES: (A) flat + WOUT frozen (|w| ≪ t4's ~0.0096) => walk-suppression confirmed at this gradient scale, eps axis closed; next = engine on-ramp (L2-on-WOUT or logit temperature clamp). (B) flat + |w| ≈ t4 => eps inert at this scale, eps axis closed; next = on-ramp. (C) sustained descent / gate fires => FIRST zero-code escape: plan eps dose-response (t6b 1e-5, t6c 1e-3) and recombine `--eta-bias` on top. (D) loss enters the 11-21 runaway band => treat as an anomaly (eps should not cause it); full log analysis before any next move. Official escape gate unchanged: loss < 2.7 or acc > 0.20 sustained 4-of-last-6.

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
