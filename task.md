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
Expect no meaningful change (flag only gates IBIAS, not readout loss).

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
- t3d: kp off, learn-bias ON, eta-out 0.05 — does learning BIAS damp the runaway?
- Fallbacks if T3/T3b still stall, one per run:
  - `--kp on --kp-decay 0` (feedback alignment without decay; the a=1 arm is test-pinned)
  - `--adam-eps 1e-4`
  - `--adam-beta2 0.99`
  - `--steps-per-byte 3`
  - `--noise-std 0.01` (batch 1 only — the noise field is shared across stream rows)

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
