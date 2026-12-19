# lsnn — LSNN byte-level prediction on wgpu

`lsnn` trains and runs liquid state-machine–style networks (**LIF + ALIF**:
adaptive-threshold spiking neurons) entirely on the GPU with
[WGPU 30](https://wgpu.rs) compute shaders. A hidden stack of **≥2
asymmetric hidden layers** (up to 2048 neurons per layer by default) reads a
UTF-8 **byte stream** through 256 input channels, predicts the next byte over
a 256-way readout, and learns online with **e-prop** (Bellec et al., *Nature
Communications* 11:3625, 2020) using the paper's *global-error* variant: the
readout error δ = softmax(y) − onehot(target) is broadcast into the hidden
layers through a fixed random feedback matrix, combined with per-neuron
eligibility traces (tent pseudo-derivative ψ, presyn spike traces x̄ and
adaptive ε_a for ALIF neurons) into a three-factor weight update — all inside
one batched compute submission per temporal window of steps.

```
bytes(256) → H1 ⟷ H2 ⟷ … (each hidden layer recurrent, adjacent layers
             feedforward + learnable feedback) → readout(256)
```

Neuron defaults follow the paper: τ_m = 20 ms, τ_a = 2000 ms (25% ALIF),
β = 0.07, γ_pd = 0.3, refractory 2 steps, rate regulariser λ = 0.001 around a
10 Hz target, dt = 1 ms.

## Build & run

```sh
cargo build --release        # stable Rust; wgpu 30, pollster, bytemuck only
./target/release/lsnn --help # complete flag reference

# train on a UTF-8 corpus (eta values are window-mean rates; see below)
./target/release/lsnn train --source corpus.txt --hidden 1024,2048 \
    --window 32 --steps 400 --batch 1 --eta 0.01 --eta-out 0.004 \
    --save model.lsnn --seed 11

# interactive: learns online per line, prints a byte-prediction tape (. hit, x miss)
./target/release/lsnn run --load model.lsnn --learn on
#   REPL commands: /save [path] /stats /reset /learn on|off /quit

# turn-based chat: learns online on your input, replies are frozen argmax continuations
./target/release/lsnn chat --load model.lsnn
#   chat commands: /help /save [path] /stats /reset /learn on|off /quit

# frozen generation (--temperature 0 argmax; >0 softmax sampling with --seed)
./target/release/lsnn generate --load model.lsnn --prompt "Once " --len 400
```

Useful flags: `--batch B` (1–32 independent streams sharing weights),
`--window T` (timesteps per GPU submission), `--alif-fraction`, `--beta`,
`--tau-a`, `--refrac`, `--r-target`, `--fb-scale`, `--lambda-reg`,
`--autosave-k`, `--allow-big` (layers > 2048), `--load`/`--save`,
`--state on|off` (persist/restore the full network state — default on).

**Learning-rate scale**: the engine applies `ΔW = −eta/T · Σ_t L·e` once per
window (e-prop Alg. 1 episode form), so `--eta`/`--eta-out` are window-MEAN
rates; the defaults (0.005/0.001) as well as 0.01/0.004 train stably at
`--window 32`.

## Parameters

Hand-rolled `--key value` parser (no clap). Flags are **gated per mode**: a
flag outside the chosen mode's accepted set is a usage error (exit 2), never
a silently-ignored no-op. Exit codes: `0` ok, `2` usage/validation, `1`
runtime. `--help`/`-h` is honoured at any argument position; any other
unknown flag, a foreign flag, or a value that is itself a flag
(`--eta --beta 1`) exits 2 — except for `--prompt`, whose value may
legitimately start with `--`. Numbers parse to their declared type
(u32/u64/f32) first, then one shared validation pass applies the ranges
below. Accepted flag sets (exact, per the governance lists in `src/main.rs`):

| mode | accepted flags |
|---|---|
| `train` | `--source` `--hidden` `--batch` `--window` `--steps` `--eta` `--eta-out` `--eta-bias` `--l2-wout` `--reset-rates` `--lambda-reg` `--tau-a` `--beta` `--alif-fraction` `--refrac` `--r-target` `--fb-scale` `--seed` `--load` `--save` `--autosave-k` `--allow-big` `--state` `--burn-in` `--reset-every` `--reset-jitter` `--noise-std` `--init-wout` `--learn-bias` `--steps-per-byte` `--adam` `--adam-beta1` `--adam-beta2` `--adam-eps` `--kp` `--kp-decay` |
| `run` | `--load` `--save` `--learn` `--autosave-k` `--window` `--state` `--steps-per-byte` `--adam` `--adam-beta1` `--adam-beta2` `--adam-eps` `--kp` `--kp-decay` |
| `chat` | `--load` `--save` `--learn` `--autosave-k` `--window` `--state` `--steps-per-byte` `--adam` `--adam-beta1` `--adam-beta2` `--adam-eps` `--kp` `--kp-decay` (same set as `run`) |
| `generate` | `--load` `--prompt` `--source` `--len` `--temperature` `--seed` `--state` `--steps-per-byte` |

### `lsnn train`

Needs `--source PATH` and exactly one model source: a fresh topology via
`--hidden "n1,n2,..."` or a saved model via `--load` (both together are an
error). The corpus must be non-empty valid UTF-8. Batch element `b` of
window step `t` reads `corpus[(pos0 + b + t·B) mod L]` and predicts
`corpus[(pos0 + b + (t+1)·B) mod L]` — the corpus is a RING of length
`L`. `pos0` advances by `B·T` per window (no modulo on `pos0` itself),
window `k`'s targets cover `[pos0+B, pos0+(T+1)·B) mod L` and window `k+1`'s
first target continues exactly at window `k`'s last target offset —
consecutive windows tile the ring seamlessly and the network state carries
over. Any non-empty UTF-8 corpus trains regardless of `--window`/`--batch`;
when the corpus is shorter than one window span (`(T+1)·B` bytes), a
one-time notice — `train: corpus (N bytes) is shorter than one window span
... -- training on the repeating corpus (wrap-around)` — says the corpus
repeats, and the loss/byte-accuracy metrics count each corpus position once
per window (first presentation; the network still learns from every
presentation).
`steps_trained` accumulates `T` per window; loss / byte-accuracy / weight
drift L1 print on the first and every 25th window, as
`win N loss X acc Y drift L1 D wout W`: the drift value uses a MIXED
format (fixed point `{:.4}` at ≥ 9.9995e-4, 3-digit scientific
`{:.3e}` below — sub-display-precision motion such as `5e-5` no longer
collapses into a misleading `0.0000`; exact zero prints `0.000e0`),
and the trailing `wout` column is the readout WOUT matrix's absolute
L1 mass (sum of |w|) per window — a silently decaying readout (the kp
trap), invisible in the W-dominated combined drift metric, is visible
directly in this column (derived from the SAME `read_model()` readback
the drift metric already takes — no second GPU readback is added; zero
mass displays as an exact `0.0000`, never "below precision").
`loss` stays awk-field $4 and `acc` stays $6
(run_experiments.sh escape-gate compatibility; only the drift value's
text and the appended trailing column changed). At the end of the run the
summary additionally prints an ALWAYS-ON **init-relative drift block** (`init
drift (vs pinned init, ideas.md readout-dominance check)` with the per-family
`init drift W|WOUT|OUTBIAS|IBIAS: l1 X rel_l1 Y|n/a` lines and a final
`verdict:` line) — see the B4 bullet under Mechanism below: it answers how
far the recurrent weights moved from the model AS LOADED, distinct from the
per-window RECENT drift line that re-baselines after every state reset.
The init-drift block's WOUT row is the same mass norm as the per-window
`wout` column, as a run-long endpoint record (no duplicate summary line).

| flag | default | type & unit | valid range |
|---|---|---|---|
| `--source PATH` | *required* | path | non-empty, valid UTF-8 file |
| `--hidden "n1,n2,..."` | — | layer sizes | ≥ 2 layers, each ≥ 1 neuron; > 2048/layer needs `--allow-big` |
| `--batch B` | 1 | u32, streams | 1..=32 |
| `--window T` | 32 | u32, steps per window | 1..=4096 |
| `--steps N` | 200 | u32, training windows | 1..=10,000,000 |
| `--eta F` | 0.005 | f32, window-mean rate | finite ≥ 0 |
| `--eta-out F` | 0.001 | f32, window-mean rate | finite ≥ 0 |
| `--eta-bias F` | eta-out | f32, window-mean rate | finite ≥ 0 (0 = bias learning off; train only) |
| `--l2-wout F` | 0.0 = off | f32, decay dose | finite ≥ 0 (decoupled WOUT weight decay: after the WOUT Adam/SGD update, `w ← w·(1 − min(eta_out·F/T, 0.5))` once per learn step (T = `--window`; the window's T-step compound ≈ `min(eta_out·F, 0.5)` is the window-count-invariant dose) — NOT through the gradient; 0 = off; train only) |
| `--reset-rates` | off | boolean (no value) | requires `--load` (usage error otherwise): on a loaded model, each rate explicitly passed on this invocation (`--eta`, `--eta-out`, `--eta-bias`, `--l2-wout`, `--lambda-reg`) overrides the stored meta value; rates not passed keep the stored values; an explicit CLI 0.0 is a real zero rate (the `--eta-bias`/`--l2-wout` 0.0-unset convention is not applied to an explicitly passed 0.0); `--reset-rates` with zero explicitly-passed rates is an accepted no-op; nothing but the five rates is reset (train only) |
| `--lambda-reg F` | 0.001 | f32 | finite ≥ 0 |
| `--tau-a F` | 2000 | f32, ms | finite > 0 |
| `--beta F` | 0.07 | f32 | finite ≥ 0 |
| `--alif-fraction F` | 0.25 | f32, share per layer | 0..=1 |
| `--refrac N` | 2 | u32, steps | any u32 (no cap) |
| `--r-target F` | 10.0 | f32, Hz | finite ≥ 0 |
| `--fb-scale F` | 1.0 | f32 | finite ≥ 0 |
| `--seed N` | 42 | u64 | full u64 range |
| `--load PATH` | — | path | v2 `.lsnn` only (strict load) |
| `--save PATH` | `model.lsnn` | path | atomic write (`.tmp` + rename) |
| `--autosave-k N` | 0 = off | u32, counted windows | save every Nth window |
| `--allow-big` | off | boolean (no value) | lifts the 2048-neuron-per-layer cap |
| `--burn-in B` | 0 | u32, masked steps | any u32 (0 = off; B > T clamps to T) |
| `--reset-every K` | off | u32, windows | K >= 1 |
| `--reset-jitter J` | off | u32, windows | J < K; requires `--reset-every` |
| `--noise-std S` | 0.0 | f32 | finite >= 0 (0 = off, an accepted no-op) |
| `--init-wout <mode>` | `gauss` | literal `gauss`/`zero`/`small` | fresh-model readout WOUT init: gauss = seeded random (unchanged), zero = all zeros, small = gauss × 0.01 |
| `--learn-bias on\|off` | `off` | literal `on`/`off` | LEARN the per-hidden-neuron bias current I_bias (always applied; only learning is gated) |
| `--steps-per-byte K` | 1 | u32, sim steps per input byte | 1..=16 and `K <= --window` (1 = off) |
| `--state on\|off` | `on` | literal `on`/`off` | persist/restore the full network state with the model file |
| `--adam on\|off` | `off` | literal `on`/`off` | Adam adaptive optimizer on the reduce pass (all four learned families; 2 f32/parameter memory) |
| `--adam-beta1 F` | 0.9 | f32 | finite, 0 ≤ β1 < 1 |
| `--adam-beta2 F` | 0.999 | f32 | finite, 0 ≤ β2 < 1 |
| `--adam-eps F` | 1e-8 | f32 | finite > 0 |
| `--kp on\|off` | `off` | literal `on`/`off` | Kolen–Pollack weight mirroring of WOUT into the feedback matrix |
| `--kp-decay F` | 0.001 | f32 | finite, 0 ≤ d < 1 |

Mechanism:

- `--hidden`: byte-level topology, 256 in → H1 ⟷ H2 ⟷ … → 256 out with
  `dt = 1 ms` fixed. Every hidden layer is recurrent, adjacent layers get
  feedforward + learnable-feedback blocks, and the readout is the dense
  `Wout[k][j]` over ALL hidden neurons (the packed blocks end with a single
  readout block over the last layer); layer sizes may be asymmetric
  (dispatch always covers the largest layer). Over-cap layers are reported
  with their exact sizes before the "at least 2 layers" check.
- `--batch`: B independent byte streams share one weight set. The per-stream
  eligibility buffers cost EPSA ≈ 2 B/synapse (f16 pairs) per stream; the
  DELW gradient accumulator is SHARED across all streams at 4 B/synapse
  TOTAL (the dominant memory term, see below). Gradients are batch-MEAN
  averaged, so batch does not scale the effective learning rate, and
  `--batch 1` is numerically identical to the pre-averaging behaviour (now
  up to ≤ 1 ulp fixed-point quantization per element).
- `--eta` / `--eta-out`: per-window rates for the hidden W (and WOUT + bias);
  the engine divides by T before uploading (`meta.eta / window`), applies
  ΔW once per window, and clamps |ΔW| ≤ 0.05 and |W| ≤ 8. Stamped into meta
  and persisted (see below).
- `--lambda-reg` + `--r-target`: rate regulariser folded into the learning
  signal, `C_j = Σ_k FB[k][j]·δ_k + λ·(rate_j − r_target_steps)`. `rate_j`
  is a per-step spike-fraction EMA (τ_r = 100 ms) and the Hz-valued
  `--r-target` is converted per-step (×dt/1000). Firing above target adds a
  POSITIVE term, and `ΔW = −η·C_j·e` then DECREASES the weights — a descent
  term penalising over-fast firing (P4 fixed the old reward sign). λ rides
  the same 1/T-normalised update.
- `--tau-a` / `--beta` / `--alif-fraction`: the ALIF machinery. Adaptation
  state `a_t = ρ·a_{t−1} + z_t` with `ρ = exp(−dt/τ_a)` raises the firing
  threshold to `v_th + β·a` (v_th = 1.0) — slow spike-frequency adaptation
  (~seconds at the 2000 ms default, dt = 1 ms). The adaptive threshold also
  enters the eligibility, `e = ψ_j·(x̄_i − β_j·ε_a)`. Neuron `i` of an
  n-neuron layer is ALIF iff `i/n < alif_fraction` (packed order: adaptive
  neurons come FIRST); β = 0 makes it a plain LIF.
- `--refrac N`: after a spike the neuron cannot fire for N consecutive
  steps; the tent pseudo-derivative ψ is 0 while refractory.
- `--fb-scale`: init scale of the FIXED random feedback matrix (entries
  `gauss(0,1)·fb_scale`) that broadcasts the readout error δ into the
  per-neuron learning signals C_j. Init-time only: the matrix never
  changes, the savefile stores the matrix (not the scale), and `fb_scale`
  in a loaded header has no runtime effect.
- `--seed`: SplitMix64 seed. Per-buffer salted streams initialise weights /
  wout / fb (bias = zeros), so the same seed gives a bit-identical init; it
  also seeds the temperature sampler in `generate`. Not persisted.
- `--burn-in B` / `--reset-every K` / `--reset-jitter J` (P7, all train-only):
  **warm-up masking after periodic randomized state resets.** Training keeps
  the network state across windows (continuous streaming context), so early
  windows train on noise from whatever state the previous trial left behind
  — state leakage across trials that poisons the weights. `--reset-every K`
  (K ≥ 1) clears the FULL network state (the same `reset_state()` the run
  REPL's `/reset` calls) every K windows, with an optional deterministic
  ±J-window jitter (`--reset-jitter`, J < K; SplitMix64 draws from
  `salt(--seed, 0x5EED_0005)`, so the schedule is reproducible per seed);
  each reset is followed by exactly one re-baseline (`read_model()`, run /
  chat `/reset` convention: the drift measures from the post-reset
  snapshot). `--burn-in B` masks the FIRST `min(B, T)` steps of a reset
  window as NO_TARGET: the bytes still feed the engine (the corpus ring
  advances; eligibility traces integrate), but their loss and every e-prop
  gradient are 0 — the cold state's noise contributes compute, not gradient
  — while the remaining `T − B` steps train on real targets normally.
  Defaults (0 / unset / unset) keep the trajectory bit-identical to no
  reset/masking; `--burn-in` alone is an accepted no-op (nothing resets, so
  no window is ever masked); `--reset-jitter` without `--reset-every` is a
  usage error (exit 2). Fully masked reset windows (B ≥ T) print
  `win N loss 0.000 acc 0.000` and score nowhere.
- `--noise-std S` (P7 B2, train-only): **continuous Gaussian state noise
  (perturbation training).** Every training window (and every burn-in
  window — the perturbation hits the DYNAMICS regardless of target masking)
  injects a per-step Gaussian noise current on the hidden neurons,
  `v0 = α·v + delivered current + N(0, S)` per neuron per step (ideas.md §4:
  noise destroys fragile state-carried memory and forces W_rec to build
  robust attractors instead). Determinism is the P7 contract: the payload is
  NOT sampled on the GPU — the host derives it per window from SplitMix64
  (`salt(salt(--seed, 0x5EED_0006), window_index)` Box–Muller pairs × S), so
  the same seed ⇒ the same noise per window index, and any window's noise is
  reproducible in isolation. The train banner prints
  `noise: Gaussian current std S (train+burn-in windows; 0 = off)`. Default
  0 = off: the run then consumes no rng draws and uploads an all-zero payload
  (`+ 0.0` identity ⇒ bit-identical to the pre-B2 engine). With B > 1 all
  streams share the same per-(step, neuron) noise sample (the field is per
  step, not per stream). S rides the same class as `--seed`: not persisted
  with the model file (a resumed run uses the CLI value).
- `Readout init on-ramp` — `--init-wout <mode>` (train-only, default
  `gauss`): **fresh-model readout init, to never reach the saturated-softmax
  dead zone.** A fresh model's random WOUT (`gauss(0, 1/√hidden_total)` per
  synapse) has large mass; multiplied over an entire hidden layer it
  saturates the readout softmax, the per-class gradients collapse, and a
  kp-off run never learns (measured runs t3/t3b/t3c/t3d/t3e: final losses
  4.7–45 across `--eta-out` 0.008–0.10, WOUT free-walking/running away at
  every rate — the eta-out axis is closed, the mass is the cause). The
  modes: `gauss` = the exact pre-flag behaviour (same salted stream, same
  draws, bit-identical for every seed); `zero` = WOUT initialized to all
  zeros, so the readout integrator starts AT the softmax's linear regime
  and saturation is never reached by construction; `small` = the same
  deterministic gauss draws rescaled by 0.01 (a gentler on-ramp with the
  same per-seed reproducibility). Recommended usage: `--init-wout zero`
  with a small `--eta-out` — the t4 ladder run is `--adam on --kp off
  --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero --seed 42
  --steps 3000`. The flag touches ONLY the readout WOUT on the
  fresh-build path: the biases (readout BIAS, hidden HBIAS) are never
  affected, a `--load`ed model keeps its file's WOUT, and the mode is not
  persisted in the savefile (schedule-flag class, like `--noise-std`) —
  the train banner states it per run (`init-wout: <mode> (fresh-model
  readout init; gauss|zero|small)`).
- `Readout-bias dose decoupling` — `--eta-bias <rate>` (train-only, default
  = eta-out): **the readout bias learns at its OWN rate, decoupled from the
  WOUT dose.** The readout bias (`BIASBUF[0..n_out]`, updated by
  `reduce_bias` — ALWAYS learned, outside the `--learn-bias` gate which
  covers only the hidden I_bias) previously shared `--eta-out` with WOUT:
  at the weak-but-alive dose 0.008 (the t4 regime) the bias moved l1 ~1
  over 3000 windows — far too slow to fit the byte-frequency prior — while
  every larger dose (≥ 0.025) runs WOUT into the 11–21 runaway band
  (t3e/t4b). A separate rate breaks that seesaw: `--eta-bias 0.05` drives
  the bias-only path (the same pathway t1/t2's kp annihilation used, BIAS
  l1 ~175) while WOUT keeps its 0.008 dose. Fresh-build models resolve the
  effective rate immediately and stamp it into the savefile meta
  (`eta_bias`, default = eta_out — bit-identical pre-flag behaviour);
  on `--load` a stored `eta_bias > 0` is authoritative, `0.0` (old files)
  is filled from the CLI (flag, else eta-out), and a fresh `--eta-bias 0`
  disables readout-bias learning and is preserved on save. The train
  banner's `hyper:` line states the effective `eta_bias` after `eta_out`.
  (Drift-label hygiene shipped with this flag: the end-of-run block prints
  the readout bias as `OUTBIAS` and the hidden I_bias as `IBIAS` — the old
  `BIAS`/`HBIAS` spellings were routinely misread as the other families;
  historical run logs keep the old spellings.)
- `Decoupled WOUT weight decay` — `--l2-wout <rate>` (train-only, default
  0.0 = OFF): **the readout weight matrix WOUT gets an explicit DECOUPLED
  decay (AdamW-style), applied OUTSIDE the gradient.** Motivation: the
  t-series shows WOUT either stays weak (eta-out 0.008) or accumulates
  saturation mass (eta-out 0.025 reached WOUT l1 ~6086 over 3000 windows
  with the loss running away into the 11–21 band), and Adam's scale-free
  null-space walk on tiny gradients is the mechanism (t6: `--adam-eps 1e-4`
  suppressed the walk ~28 % but froze rather than learned). A decay routed
  THROUGH the gradient would be rescaled away by Adam's per-coordinate
  normalization — the exact pathology — so the decay is a direct multiply
  in `reduce_out`: after the WOUT Adam/SGD update (every branch, all four
  arms), `WOUT ← clamp((updated · (1 − k)), ±8)` with
  `k = min(eta_out · rate / window, 0.5)` once per learn step — `reduce_out`
  dispatches inside the window's step loop (each learn-gated step is one
  optimizer step; Frozen steps run no P8), and since `--eta-out` is a
  window-MEAN rate the per-step factor is 1/window-scaled: the CLI dose's
  window-count invariance is the window's T-step compound,
  (1 − k)^T ≈ 1 − eta_out·rate per window (e.g. eta-out 0.025, rate 0.1,
  window 64 ⇒ k = 3.90625e−5/step, ≈ 0.0025 decay per window — the t7
  convention). The rate is the WOUT rate
  `--eta-out`, NOT `--eta-bias`; the KP matrix FB is NOT decayed (the
  mirror rule keeps its own `--kp-decay`), and the readout bias carries no
  decay. With `rate = 0` (the default) the factor folds to an exact ×1.0 —
  every trajectory bit-identical to the pre-flag engine. Fresh-build
  models stamp the CLI dose into the savefile meta (`l2_wout`, default
  0.0 — bit-identical pre-flag behaviour); on `--load` a stored
  `l2_wout > 0` is authoritative, `0.0` (old files / never-decayed
  models) is filled from the CLI (`--l2-wout` when given, else 0.0), and
  a fresh `--l2-wout 0` is preserved on save (decay stays off). The train
  banner's `hyper:` line states the effective `l2_wout` after `eta_bias`.
  The hidden-side regularization (`--lambda-reg` → the rate regularizer
  λ in `learn_signal`) is untouched: `--l2-wout` is a WOUT-only term.
- `--learn-bias on|off` (P7 B3, train-only): **learnable hidden bias
  current I_bias** (ideas.md §3/§4 `Prevent Baseline Drift with Learnable
  Neuron Biases`). On continuous streams the slow adaptive-threshold state
  `b(t) = β·a(t)` acts as an un-reset "learned" operating point — the ALIF
  a-values reach O(100–700), so `β·a ≈ 1.4 > v_th = 1.0`: the threshold
  state IS the baseline excitability. That knowledge evaporates at every
  state reset (`/reset`, `--reset-every`, or a cold boot of a
  `--state off` file). The fix moves the baseline OUT of the volatile
  state INTO model parameters: every hidden neuron gets a learned constant
  current `I_bias_j` folded into the membrane update,
  `v0 = α·v + I_t + noise + I_bias_j` — exactly ideas.md's
  `+ I_bias_j − b_j(t)·z_j(t)` form (the subtractive `−β·a·z` reset term is
  the existing ALIF threshold machinery; the additive learned `+ I_bias_j`
  is the new parameter). The bias is ALWAYS applied — the buffer exists
  from engine construction, is persisted with the model (savefile v4,
  section 8), survives every reset and is written back on every save — so
  a score built on it survives state resets and cold boots. Only
  LEARNING it is gated: `--learn-bias on` lets e-prop grow it via
  `ΔI_bias_j = −eta/T · mean over streams Σ_t C_j·ψ_j` (the bias's
  eligibility is just the spike pseudo-derivative ψ_j — a bias has no
  presyn trace to trace), driven by the same per-neuron learning signal
  `C_j` (feedback broadcast + rate regulariser) the hidden weights use. A
  fresh model starts at all zeros: with the default `--learn-bias off`
  the trajectory is bit-identical to the pre-B3 engine (`+ 0.0`
  identity), run/chat/generate never learn the bias further (they run
  with the file's saved values), and the train banner prints
  `bias: I_bias always applied (learning on|off; learn gate --learn-bias)`.
  `--reset-every`/`--reset-jitter`/`--burn-in` compose with it: reset
  windows clear the volatile state (the bias deliberately survives) and
  the burn-in mask keeps the data gradient out of the re-warm-up
  while the regularizer drift on the bias stays bounded (contract test
  T19).
- `--adam on|off` + `--adam-beta1` / `--adam-beta2` / `--adam-eps` (3.2,
  train + run + chat; default off = the legacy clamped-SGD path):
  **adaptive optimizer on the per-step gradient reduction.** Every P8
  reduce kernel (packed hidden W, readout WOUT, readout bias, hidden bias)
  replaces `ΔW = −η·g` with the bias-corrected Adam step over that
  parameter's own moment buffers: `m = β1·m + (1−β1)·g`,
  `v = β2·v + (1−β2)·g²`, `ΔW = −η·step` where
  `step = (m/c1) / (sqrt(v/c2) + ε)` and `c1 = 1 − β1^t`, `c2 = 1 − β2^t`
  with t = the engine's learn-step ordinal INCLUDING the current step (the
  first learn step is t = 1 ⇒ c = 1 − β, the standard Adam form). `g` is
  the same batch-mean gradient the legacy path computes (on the hidden side
  that means the fixed-point-quantized DELW mean — Adam accumulates the
  quantized gradient the engine actually has). The per-step bias
  corrections are HOST-computed (`pow` has no WGSL form) and uploaded per
  learn step into a per-step constant slot (`ADAMC`, the dynamic-offset
  slot pattern of LOSS/STEPDATA), keyed by the engine's learn-step counter
  — Frozen (held) steps never count. The ±0.05 per-step and ±8.0 weight
  clamps STILL apply on both paths (safety rails, flagged in the
  trajectory by saturation). Memory cost is 2 f32 per learned parameter
  (weights-proportional, NOT batch streams): hidden W 2×4 B/synapse,
  WOUT 2×4 B/out-synapse plus two small bias vectors. **Adam state
  (m/v + the ordinal) is ENGINE RUNTIME STATE, NOT saved in the model
  file** — see Persistence below (warm-restart semantics). With `--adam
  off` (the default) the reduce kernels take the legacy branch
  bit-identically and the moment buffers are never touched (no memory is
  WRITTEN; they exist regardless).
- `--kp on|off` + `--kp-decay D` (3.3, train + run + chat; default off =
  FB never written): **Kolen–Pollack feedback alignment (weight
  mirroring).** The readout reduce kernel (`reduce_out`, which already
  computes a `dw` for every WOUT element) applies, with `a = 1 − D`, the
  SAME decay and the SAME dw to BOTH matrices:
  `WOUT = clamp(a·WOUT − dw, ±8)`, `FB = clamp(a·FB − dw, ±8)` — the
  feedback matrix becomes learnable and both sides integrate the same
  gradient stream toward their common fixed point, which closes the
  random-init gap between WOUT and FB and moves the e-prop learning
  signals toward BPTT quality. FB's index space is IDENTICAL to WOUT's
  (`[readout × hidden_total]` row-major `[k][j]`), so the mirror is
  element-exact (`FB[g] ←` the same slot WOUT[g] uses). Cadence = exactly
  the reduce_out cadence (once per learn step; on burn-in masked steps the
  rate-regularizer dw is legitimate). Composition with `--adam`: the KP
  branch uses whichever dw the active optimizer path produced.
  One-step staleness: `learn_signal` (P4) reads FB BEFORE `reduce_out`
  (P8) runs, so the learning signal of learn step t uses the FB mirror as
  of learn step t−1 — a one-step lag that is accepted (documented on the
  WGSL kernel; FB is otherwise perfectly synchronized for readback). FB is
  a persisted model parameter (savefile section 3), so the aligned pair
  travels with the file; the `--kp-decay` shrinkage means |a| < 1 pulls
  both matrices toward their common fixed point symmetrically.
  With `--kp off` (the default) the WOUT update expression is the legacy
  one and no kernel ever writes binding 17 (FB stays bit-identical to its
  loaded/init content — pinned by T33).
- Readout-dominance instrumentation (P7 B4, always on — no flag): the
  end-of-run summary prints an **init-relative drift block** answering
  ideas.md's diagnostic "Weight Change (ΔW)" row (`‖W_rec_final −
  W_rec_init‖ / ‖W_rec_init‖`; "if W_rec barely moved (< 1–5% change)
  while W^out changed a lot, W^out solved the task as a reservoir"). Each
  learned parameter family — packed recurrent+input W, readout WOUT,
  readout bias (OUTBIAS, ALWAYS learned, its rate is `--eta-bias`'s
  domain), hidden bias I_bias (IBIAS, gated by `--learn-bias`) — is
  compared against the model AS
  LOADED/BUILT at train startup (the "pinned init"; deterministic per
  `--seed` for a fresh build) with
  `rel_l1 = L1(current − init) / L1(init)` plus the absolute L1; a family
  whose init is all zeros (fresh OUTBIAS, a never-learned IBIAS)
  prints `rel_l1 n/a` (the relative measure is undefined there). The W
  family drives the verdict line: `rel_l1 < 0.01` ⇒
  `reservoir regime (score likely carried by readout)` (the strict end of
  ideas.md's <1–5% rule of thumb), `[0.01, 0.05)` ⇒ a weak-to-moderate
  drift note (inside ideas.md's reservoir band), `≥ 0.05` ⇒ the weights
  moved substantially off init. **Diagnostic, not an error** — the verdict
  never changes the exit code, and the block costs one extra weight
  readback per run. Two distinct drift metrics coexist by design: the
  per-window `drift L1` line measures movement since the LAST RESET or
  logged window (re-baselined by every `--reset-every` reset), while the
  init-drift block is pinned for the whole run and therefore answers
  "did the recurrent weights consolidate anything across the entire run"
  — the ideas.md question about score living in state vs weights.
- Fixed neuron constants (NOT flags): τ_m = 20 ms, γ_pd = 0.3, dt = 1 ms,
  v_th = 1.0, readout integrator τ_out = 20 ms, rate EMA τ_r = 100 ms.
- `--load`: the file wins — see "Persistence & load semantics" below.
- `--state on|off`: persist/restore the full network state (the recurrent +
  adaptive buffers) with the model file — see "Full network state (warm
  reload)" below. `off` forces a cold boot on load and omits the state on
  save.

### `lsnn run`

stdin REPL with online learning, always batch B = 1; requires `--load` (run
never builds a fresh model — `--hidden` is governance-rejected). Network
state persists across lines (continuous streaming context); lines longer
than T bytes are fed in ≤T-step chunks; scoring (tape `.`/`x`, accuracy,
mean window loss) runs regardless of the learn gate.

| flag | default | valid range | what it does |
|---|---|---|---|
| `--load PATH` | *required* | v2 `.lsnn` only | model to run |
| `--save PATH` | `model.lsnn` | path | target of `/save` and of autosaves |
| `--learn on\|off` | `on` | literal `on`/`off` | startup learn gate; runtime `/learn on\|off` |
| `--autosave-k N` | 0 = off | u32, counted learned lines | save every Nth learned line |
| `--window T` | 32 | 1..=4096 | line-chunk length (steps per feed) |
| `--steps-per-byte K` | 1 | u32, sim steps per input byte | 1..=16 and `K <= --window` (1 = off) |
| `--adam on\|off` | `off` | literal `on`/`off` | Adam optimizer for the REPL's online learning (train-schedule flag class — NOT persisted; warm-restarts on load) |
| `--adam-beta1 F` | 0.9 | f32 | finite, 0 ≤ β1 < 1 |
| `--adam-beta2 F` | 0.999 | f32 | finite, 0 ≤ β2 < 1 |
| `--adam-eps F` | 1e-8 | f32 | finite > 0 |
| `--kp on\|off` | `off` | literal `on`/`off` | Kolen–Pollack mirroring during online learning |
| `--kp-decay F` | 0.001 | f32 | finite, 0 ≤ d < 1 |
| `--state on\|off` | `on` | literal `on`/`off` | restore/persist the full network state with the model file |

`/reset` clears state + counters and re-baselines the `/stats` drift
measurement; `/save` writes atomically like a final save.

### `lsnn chat`

Turn-based chat REPL, always batch B = 1; requires `--load` (chat never
builds a fresh model — bare `chat` and `chat --hidden` are usage errors,
exit 2; `--hidden` is governance-rejected as train-only anyway). Each user
message is one TURN: the message is fed as scored learn-window chunks
(≤ `--window` steps; targets = the real next byte in the message, the last
byte's target = the stream's `\n` terminator — no invented labels), ONE
frozen step of the terminator advances the state through it (the seam — its
own successor is the bot's first byte, unknowable when fed), and the reply
is a FROZEN argmax continuation seeded by the seam's prediction: push the
predicted byte, feed it 1-step frozen, take the next prediction, until the
terminator (pushed and fed) or the 160-byte cap. **Learning applies to USER
input only** — replies are never learning targets (training on self-generated
bytes would make scoring self-fulfilling and reinforce attractors). Honest
bound: the network is a byte-LM, so a reply is its learned byte distribution
continued argmax-style (an abcabc… fixture replies with its continuation),
not semantics.

| flag | default | valid range | what it does |
|---|---|---|---|
| `--load PATH` | *required* | v2 `.lsnn` only | model to chat with |
| `--save PATH` | `model.lsnn` | path | target of `/save` and of autosaves |
| `--learn on\|off` | `on` | literal `on`/`off` | startup learn gate (user input only); runtime `/learn on\|off` |
| `--autosave-k N` | 0 = off | u32, counted learned turns | save every Nth learned turn |
| `--window T` | 32 | 1..=4096 | message-chunk length (steps per feed) |
| `--steps-per-byte K` | 1 | u32, sim steps per input byte | 1..=16 and `K <= --window` (1 = off) |
| `--adam on\|off` / `--adam-*` / `--kp on\|off` / `--kp-decay F` | off / 0.9 / 0.999 / 1e-8 / off / 0.001 | as in train | the optimizer plane rides run's flag set exactly (chat shares run's accepted list) |
| `--state on\|off` | `on` | literal `on`/`off` | restore/persist the full network state with the model file |

Commands (`/help` prints this list; `/q` alias for `/quit`; EOF also ends
the chat): `/save [path]` (default `--save`), `/stats`
(`stats: turns T learned LT bytes U hits H acc A steps_trained S drift since
reset L1 D`), `/reset` (clears network state + counters and re-baselines
the drift, same as run), `/learn on|off` (applies to user input only),
`/quit`. Each turn prints `turn N in: {tape} acc … (loss …)` (with
`(frozen)` when learning is off), then `bot: …` and
`turn N out: R bytes (frozen argmax continuation)` (R includes the
terminator). An empty line is the run-mode 1-byte `\n` feed (scored when
learn is on, silent when off) — not a turn, no reply. The final summary is
`chat done: turns T user bytes U hits H acc A`.

### `lsnn generate`

Frozen generation (learn = false, no targets); requires `--load`. Output
prints as one LOSSY UTF-8 line — multibyte characters may split at the
`--len` boundary (rendered as U+FFFD).

| flag | default | valid range | what it does |
|---|---|---|---|
| `--load PATH` | *required* | v2 `.lsnn` only | model to generate from |
| `--prompt STRING` | — | non-empty (explicit `--prompt ""` is a usage error) | prompt text; value may start with `--` |
| `--source PATH` | — | first 64 bytes of the file, trimmed to a UTF-8 boundary | prompt fallback source |
| `--len N` | 64 | u32 bytes, 1..=1,000,000 | number of bytes to generate |
| `--temperature F` | 0.0 | f32, finite ≥ 0 | 0 = engine argmax; > 0 = softmax sampling |
| `--seed N` | 42 | u64 | seeds the temperature sampler |
| `--steps-per-byte K` | 1 | u32, sim steps per input byte | 1..=16 and `K <= --window` (1 = off) |
| `--state on\|off` | `on` | literal `on`/`off` | restore/persist the full network state with the model file |

Prompt precedence: `--prompt` string > `--source` head > a deterministic
1-byte default context (`a`). With `--temperature T > 0` each byte is drawn
from `p_k ∝ exp((y_k − max)/T)` over the readout logits, one SplitMix64 draw
per byte; `--temperature 0` follows the argmax prediction chain.

### `--steps-per-byte K` semantics (Part 2, default 1 = off)

`--steps-per-byte K` (all four modes) feeds each input byte as a group of `K`
simulation steps instead of one: the first `K−1` steps of every byte group are
held **Frozen** (the reduced pass set only — membrane `v/a/z/psi`, readout
integrator `Y`, the rate EMA AND the recurrent eligibility trace `NEUR.x1`
run on every step including held ones (`x1 = α·x1 + z`; the `traces` kernel
is dispatched unconditionally); only the input trace `X1IN` and the adaptive
eligibility `EPSA` pause on held steps, because their kernels (`trace_input`,
`update_eprop`) are learning passes — so the boundary step's eligibility
`e = ψ·(x1^{t−1} − β·ε_a)` includes trace history accumulated ACROSS the held
steps of its group; deterministic, and noise off (`--noise-std 0`, the
default) keeps every K>1 stream deterministic exactly like K=1) and the
group-boundary step is **Scored** when learning (real target column + the
full pass set P0..P8) or Frozen in frozen callers (run/chat/generate). Held
steps are never
`MaskedLearn`: a learn pass on a no-target step consumes stale DELTA and
would re-teach the previous boundary's readout error `K−1` extra times per
group. Burn-in composes at byte-group granularity (`--burn-in B` masks the
first `min(B, T)` byte GROUPS — their whole K-group runs learn passes with
the sentinel target, exactly the pre-2.3 masked-step semantics applied K
times). With K > 1 one training window is still `T` BYTES (= the ring window,
`pos0` advances by `T·B` as today), fed as `ceil(T / (window/K))` engine
calls of `window/K` byte groups each; `window`/`--batch`/savefile format and
`steps_trained` (counted in scored macro-steps = bytes) are all unchanged, and
`K ≤ --window` keeps every engine call within the window grid. The default
`K = 1` is bit-identical to the pre-2.3 engine on every path (pinned by the
gpu-contract K=1 plumbing-identity test); a `K ≠ 1` run against a `K = 1`
-trained model changes the temporal input pattern — the user's explicit
choice, stated in each mode's banner line `steps-per-byte: K …` — and is
never persisted with the model file (`--noise-std` flag class). Noise
substream cadence note (FIX-m2-doc): the seeded noise field keys on the
engine CALL ordinal (`noise_window_index` advances once per `encode_window`);
at K > 1 a window is `ceil(T / (window/K))` calls instead of one, so the
SplitMix64 noise substream advances PER CHUNK, not per window — deterministic
and self-consistent, but a `--noise-std > 0` K = 3 run keys a different
substream schedule than a K = 1 run of the same corpus (K = 1 is identical
to the legacy cadence).

### Learning-rate scaling

Per window, per synapse (the reduce kernels apply once per window):

```
ΔW = −eta/T · mean over batch streams of Σ_t (learning signal × eligibility)
```

- **Window-mean η**: `params_of` uploads `meta.eta / T` (same for
  `eta_out`), matching e-prop Alg. 1's −η/T·Σ_t episode form. The CLI value
  calibrates a MEAN over the window, not a sum, so it is window-count
  invariant: the same `--eta` applies the same per-window update scale at
  T = 32 or T = 64.
- **Batch mean**: `reduce_apply` / `reduce_out` / `reduce_bias` divide the
  accumulated per-stream gradient (shared DELW) or sum by `f32(P.batch)`.
  The B batch streams are independent sequences whose gradients get
  averaged, so increasing `--batch` NO LONGER scales the effective learning
  rate (η×B was the pre-fix behaviour). With the A.2.1 shared fixed-point
  accumulator the batch mean is numerically identical to the old
  ascending-b f32 accumulation up to ≤ 1 ulp fixed-point quantization per
  element (2^-24 absolute for |d| ≤ 8); the run REPL is unaffected (always
  B = 1).
- **Clamps**: per-window update |ΔW| ≤ 0.05 and |W| ≤ 8 (weights, WOUT,
  bias) — oversized η therefore shows up as clamp saturation, not divergence.

### Memory

Per batch element the engine allocates ≈ synapses×2 B for the EPSA
eligibilities (stored as **packed f16 pairs** — batch × ceil(syn/2) u32
words, 2 B/synapse) plus the per-stream state (NEUR 32 B per hidden neuron;
LJ and CUR 4 B each; DELWOUT 256·hidden·4 B) and fixed per-model buffers
(packed W, WOUT, FB). The DELW gradient accumulator (A.2.1) is **shared**
across all batch streams at 4 B/synapse TOTAL (one fixed-point i32 slot per
synapse — a batch-[1024,2048] engine holds 40 MiB of DELW no matter how
wide the batch is; before A.2.1 this was synapses×4 B **per stream**).
STEPDATA/LOSS use one 256 B slot per window step (dynamic offsets `t·256`,
batch rows packed inside); readback stagings are sized once per engine.

- The post-A pre-flight guard in `Engine::from_model` (shared DELW syn×4 B
  + EPSA f16 pairs batch×ceil(syn/2)×4 B + DELWOUT batch×osyn×4 B + the
  always-allocated 3.2/3.3 optimizer buffers — ADAMC window×256 B plus the
  Adam m/v planes 2×(syn×4 B) + 2×(osyn×4 B) + (2·n_out + 2·ht)×4 B —
  ≤ 4 GiB) is **active**: oversized `--batch × --hidden` combinations fail
  early with a CPU-side `GpuError::Memory` instead of a driver-side
  allocation error. On the guard-scale [2048×7] fixture this moves the
  batch breakeven from B = 23 to B = 18 (the six optimizer buffers are
  ~0.63 GiB on that fixture — allocated even with `--adam`/`--kp` off).
  The separate 1 GiB guard on the window×batch×readout readback stagings
  is still active.
- On a 16 GB-class GPU stay moderate: `[1024,2048]` at B = 32 holds
  40 MiB shared DELW + 640 MiB EPSA (f16 pairs) and trains comfortably;
  eligibility memory grows as ~2 B/synapse×batch (EPSA) and stays
  batch-independent for DELW, so prefer growing `--batch` before
  `--hidden`.

### Persistence & load semantics

- Persisted in the header **meta**: `steps_trained`, `eta`, `eta_out`,
  `eta_bias` (the resolved readout-bias rate; OPTIONAL on read — old
  headers without the key load with `eta_bias = 0.0`, the unset sentinel),
  `l2_wout` (the resolved WOUT decay dose; OPTIONAL on read with the same
  0.0-sentinel semantics as `eta_bias`), `lambda_reg`, `batch`, `window`,
  `created`. Persisted in the header
  **topology**: `input` (fixed 256), `hidden[]`, `readout` (fixed 256),
  `dt_ms`, `alif_fraction`, `refrac_steps`, `tau_m_ms`, `tau_a_ms`, `beta`,
  `gamma_pd`, `fb_scale`, `r_target`, and the block list. NOT persisted:
  `--seed`, `--steps`, `--len`, `--temperature`, `--prompt`, `--learn`.
- `--load` strictly validates the file (magic/version, JSON schema, section
  counts, duplicates, trailing bytes, non-finite floats); version-1 files
  are rejected with a retrain/regenerate hint.
- A loaded model overrides the CLI: topology and ALL neuron hyperparameters
  (τ_a, β, alif fraction, refractory, r_target, fb_scale, and λ via meta)
  come from the file. The train-mode neuron flags configure only fresh
  `--hidden` builds.
- NOT persisted (P7 B2): `--noise-std` (train-schedule value, `--seed`
  class) — a resumed/reloaded run uses the CLI's current value; 0 (the
  default) is the exact zero path.
- NOT persisted (P7 B3): the `--learn-bias` GATE (train-schedule flag,
  same `--noise-std` class — run/chat/generate always run with learning
  off). The bias VALUES themselves ARE persisted (savefile v4, section 8,
  zeros for fresh/legacy models), so a learned bias travels with the file
  and survives every reset.
- NOT persisted (3.2, Adam warm-restart caveat): the Adam MOMENT buffers
  and the learn-step ordinal. The v4 savefile is UNCHANGED (no version
  bump, no new section) — the moments are optimizer bookkeeping, not model
  knowledge; every engine construction / model `--load` starts a fresh
  optimizer at m = v = 0, t = 0 (the next learn step is t = 1 ⇒ c = 1 − β,
  the standard Adam warm-restart convention). Consequence: a
  train → save → load → continue sequence re-accumulates moments from
  zero; the first post-load steps therefore take the small-`v` "boosted"
  Adam steps fresh optimizers take until `v` scales to the gradient
  magnitude. The `--adam*`/`--kp*` GATES themselves ride the same
  `--noise-std` flag class (per-run schedule values, not persisted).
- KP: no extra persistence needed — FB is already parameter section 3, so
  the mirrored pair (WOUT section 1 + FB section 3) round-trips exactly.
- CLI learning rates reach a loaded model only when its meta is
  schedule-agnostic: if `meta.eta == 0.0 && meta.eta_out == 0.0`, the CLI
  `--eta`/`--eta-out`/`--lambda-reg` are stamped in (learn windows otherwise
  fail the engine guard "learn=true requires eta/eta_out/eta_bias > 0 in the
  model meta"). A model saved with non-zero rates keeps them on reload —
  CLI rate values are otherwise silently ignored on `--load`; `--reset-rates`
  (below) is the explicit CLI-priority lever for that.
- `--reset-rates` (train-only, boolean; requires `--load` — a usage error
  otherwise): on a loaded model, every rate the user explicitly passed on
  THIS invocation (`--eta`, `--eta-out`, `--eta-bias`, `--l2-wout`,
  `--lambda-reg`) overrides the file's stored meta value — the t11-class
  warm start can re-admit a WOUT dose (`-load runs/t8.lsnn --reset-rates
  --eta-out 0.002`) or freeze one (`--eta-out 0.0`). Rates not passed keep
  the stored values (a partial reset is fine; the eta/eta_out/lambda_reg
  precedence and both sentinel fills otherwise behave exactly as today —
  without the flag nothing changes at bit level). The pass runs BEFORE the
  sentinel fills, and each fill's fallback reads the same CLI value, so an
  explicit CLI 0.0 with `--reset-rates` is a REAL zero (never
  sentinel-substituted: `--reset-rates --eta-bias 0` disables readout-bias
  learning outright, `--reset-rates --l2-wout 0` sets the decay dose to
  off even on a model storing a positive dose). When the reset names eta
  or eta_out, the schedule-agnostic injection above is SUPERSEDED (an
  explicit schedule declaration replaces the bootstrap; notably
  `--reset-rates --eta 0.0` on an eta_out-0.0 file does not re-arm it).
  `--reset-rates` with `--load` but zero explicitly-passed rates is an
  accepted NO-OP. No meta field is added: the savefile format is
  byte-unchanged (only resolved values ride the file, exactly like
  `--eta-bias`/`--l2-wout`).
- `--eta-bias` (train-only) follows the SENTINEL rule on load:
  `meta.eta_bias == 0.0` means UNSET (every savefile written before the
  flag) and is filled from the CLI (`--eta-bias` when given, else the CLI
  `--eta-out`); a stored `meta.eta_bias > 0` is AUTHORITATIVE for the bias
  rate. A fresh-build `--eta-bias 0` legitimately disables readout-bias
  learning and is preserved on save (0.0 is only re-injected into
  models whose stored rates were both zero — the frozen-model class the
  eta/eta_out rule already treats the same way).
- `--l2-wout` (train-only) follows the SAME sentinel shape on load (the
  eta_bias precedent): `meta.l2_wout == 0.0` means UNSET (every savefile
  written before the flag, and any model trained with the decay off) and
  is filled from the CLI (`--l2-wout` when given, else 0.0 = off); a
  stored `meta.l2_wout > 0` is AUTHORITATIVE for the decay dose (the
  optimizer schedule travels with the model, like eta_bias/eta_out). A
  fresh-build `--l2-wout 0` is preserved on save (0.0 stays 0.0 — decay
  off). The decay itself is engine-schedule state applied once per learn
  step (one optimizer step each; reduce_out runs inside the window's step
  loop) as the per-step keep `1 − clamp(P.eta_out · P.l2_wout, 0, 0.5)` —
  with `P.eta_out` the per-window mean, the window's T-step compound
  (1 − k)^T ≈ `1 − eta_out · l2_wout` is the window-count-invariant dose;
  it is never part of the learn-guard
  disjunction (a decay>0 alone does not make a zero-rate meta learnable).

### Full network state (warm reload)

The `.lsnn` file persists the **whole network state**, not just the learned
parameters: the recurrent/adaptive buffers that carry the network's context
across steps — the neuron state `NEUR` (membrane `v`, ALIF adaptation `a`,
presyn spike trace `x1`, spike `z`, pseudo-derivative `psi`, rate EMA `rate`,
refractory counter `refr`), the readout integrator `Y`, the input trace
`X1IN`, and the slow adaptive eligibility `EPSA` (τ_a = 2000 ms).

**Why**: without them a reload is a COLD BOOT. The trained score is carried
by the *state*, not only by the weights — the ALIF adaptation `a` in
particular reaches O(100–700) after training and is gone after a cold boot,
so the network's firing thresholds reset and the score collapses. Measured
on the `abcabc` fixture (400 train windows, then one reload):

| after the reload | trained (never reloaded) | warm restore | cold boot |
|---|---|---|---|
| score on the next window | 32/32 | **32/32** | 9/32 |
| accuracy over the next 100 windows | 1.000 | **1.000** | 0.900 |

A restored engine is **bit-identical** to the original: continuing both for
50 windows produces the same predictions, the same losses and the same
weights (same digest). The restore is therefore not an approximation — it is
the same network, resumed.

- `--state on|off` (default **on**) controls this in all three modes. `off`
  strips the state on load (a deliberate cold boot) and omits it on save.
  The banner prints `state: warm (restored N stream(s))` or `state: cold`.
- `train` additionally persists the **corpus cursor** (the ring position),
  so a resumed run continues where it stopped instead of re-reading the
  corpus from the start. The cursor is trusted only when the corpus length
  still matches the saved one; otherwise the run starts at offset 0 with a
  notice.
- The state layout is batch-major, so a state captured with a different
  batch is restored stream-wise (the first `min(blob, engine)` streams are
  restored, the rest stay cold).
- `run`'s `/reset` still clears the state (that is the cold-start
  operation); `/save` writes the current state back.

## Savefile format

`*.lsnn` (little endian): magic `"LSNNMODL"`, u32 version = **4**, u32 JSON
header length, then the header JSON — topology (`input/hidden[]/readout`,
`dt_ms`, ALIF/tau/beta/gamma hyperparams, `r_target` and per-block
`{kind,rows,cols}` list), meta (`steps_trained`, `eta`, `eta_out`,
`eta_bias` — optional on read, old headers without it load as 0.0 = unset,
`l2_wout` — the WOUT decay dose, optional on read with the same 0.0
= unset sentinel semantics, `lambda_reg`, `batch`, `window`, `created`)
and, when the model carries a state, an optional `state` object (`batch`,
`cursor`, `corpus_len`) —
followed by sections, each `[u32 id][u32 count][…]`: `0` = packed weights in
canonical block order (input, per-layer recurrent/FF/FB, a single readout
main block over the last hidden layer), `1` = dense readout `Wout[k][j]`
over all hidden neurons, `2` = readout bias, `3` = the fixed random
feedback matrix, row-major `[k][j]`
with **`[readout][hidden_total]`** shape (v2; version 1 stored it square in
the hidden neurons and files of that old format are rejected — retrain or
regenerate the model), and the optional state sections `4` = `NEUR` (as
**u32** words — the refractory counter and the pad lane are integers, so a
float round-trip would corrupt them), `5` = `Y`, `6` = `X1IN`, `7` = `EPSA`
(all f32). The four state sections are present **all-or-nothing** and must
agree with the header's `state` object. **Version 4 (P7 B3)** adds the
learnable hidden bias: section `8` = `HBIAS` (f32, one entry per hidden
neuron) is **always written** in v4 files (even all-zeros, appended after
the state sections in id order) and a v4 file without it is rejected as
corruption; version-3 files (which legitimately lack it) load with the
hidden bias filled at **zeros** (the pre-B3 identity), and a section id 8
inside a version < 4 file is rejected the same way v2 rejects ids 4..7.
Files written **before** the readout-skip block removal (still listing a
`readout-skip` block in the header) are rejected at header parse with a
retrain-or-regenerate message — no migration, and no version bump: the
section layout is unchanged.

**Integrity checksum (v4, section `9`)**: the writer ALWAYS appends a
trailing checksum section `9` — exactly 2 u32 words (lo/hi halves of one
FNV-1a 64-bit digest, offset basis `0xcbf29ce484222325`, prime
`0x100000001b3`) computed over the serialized file bytes from the FIRST
section header through the END of the last payload section (the
checksum's own frame is necessarily outside the digest). The loader
treats a MISSING section `9` as the legacy no-verdict shape — pre-checksum
v4 artifacts (older `runs/*.lsnn`) load exactly as before; a PRESENT
`9` is verified by re-hashing the on-disk section bytes and a mismatch
hard-errors naming the file and the section (a spliced/wrong-count/
misplaced checksum section is rejected as corruption too). Older binaries
reading a new file hit "unknown section id 9" (a one-way writer-upgrade,
accepted because only the new binary writes new files).

Strict loader (schema, counts, duplicates, trailing bytes, non-finite
floats incl. section 8); models load onto ANY matching engine. Byte-level
contract: `validate()` requires exactly 256 input channels and a 256-way
readout. Version-2 files (parameters only, no state) still load — they
simply carry no state, so such a reload stays a cold boot; version-3 files
load with a zero hidden bias.

## Tests

`cargo test` runs the full suite — **287** tests green in the
dated 2026-12-19 audit run; per-binary observable counts: 92 unit
+ 64 CPU contract + 108 GPU contract (the kept T3–T43 pins incl. the 3.2/3.3
optimizer contract tests T30–T35: legacy bit-compat with both flags off (OFF-run == OFF-run
bit-exact across all learned families and FB bit-identical to init), the
Adam first-step formula on the reduce_out rig (bit-exact in the
contraction-free β = 0 configuration, ≤ 2 ulp at the default β — GPU fma
contraction, documented on the test), moment accumulation + per-step
bias-correction ordinals via the ADAMC readback, FB bitwise-unchanged while
`--kp` off across learn//frozen/reset windows, the KP mirror formula
(same dw + decay to both matrices; bit-exact at a = 1) and the save/load
round-trip with the Adam warm-restart (moments all-zero + t = 0 after
load), + the fix-wave T36: a Frozen-containing kinded learn window under
`--adam` counts ONLY the non-Frozen learn steps in adam_t and the ADAMC
ordinals, + the readout-descent pins T37–T39, + the new T40: the
`--l2-wout` decoupled WOUT decay is exact on both reduce branches
(Adam/SGD, kp on/off compound), BIT-NEUTRAL at the default-off dose (×1.0
exact — the whole default-off trajectory contract), WOUT-only on the
engine (FB + hidden W bit-identical twins, decayed WOUT l1 strictly
smaller) with the decay OUTSIDE the Adam moment math (M_WOUT keeps the
raw gradient moment), + the learn-bias batch pins T41–T42 (B = 2 IBIAS
determinism on three independently seeded twin walks; batch replication
invariance — d_B8 == d_B1 within the 8-term f32 fold tolerance, SGI and
Adam) and + the T43 albert-fingerprint probe (a batch-16 learn-bias-on
[256,256] run on the corpus.txt ring descends by > 0.25 nats over 60
windows, with IBIAS live off its all-zero init, and the b16 vs b1
last-6-mean ceiling gap ≤ 1.0 — the corrupted-engine anti-fingerprint,
per-arm curves dumped to target/t43_albert_fingerprint.txt))
+ 18 CLI e2e (all in tests/cli_e2e.rs: the a–j run-mode pins —
train→save→run/generate, the REPL learn/stats/quit smoke, learn-off save,
mode-governance exit codes, position-independent --help,
no-model-file-without-save, ring streaming, small-corpus + 1-byte ring,
state-survives-save-load — plus the later waves' pins `n` reset/burn-in,
`o` learn-bias, `t` init-wout zero, `r`/`s` 3.2/3.3 governor + help rows,
`q` the K=3 empty-line REPL pin, `p` the drift-summary smoke and the
2026-12-19 `p_train_eval_row_wout_column_shape`; the 3 chat tests live in
the separate tests/chat_e2e.rs binary, counted as chat below)
+ 3 chat + the 2 empirical validation harnesses (batch_control_e2e, the
batch-mean control; adam_kp_e2e, the 3.2/3.3 three-arm sgd/adam/adam-kp
trajectory experiment, ~35 s). Honesty note: earlier
headline numbers ("240 tests after the 3.2/3.3 fix wave"; then "262
tests after the `--reset-rates` wave") had drifted from the
observable per-binary counts as further waves landed (the
pre-wave totals 254/262 and a late "260 passing tests" reading in
run_experiments.sh became stale with every append); the authoritative
decomposition measured in the 2026-12-19 audit run is
92 unit + 3 chat + 18 CLI + 64 CPU + 108 GPU + 1 adam_kp e2e
(+ 1 batch-control investigation harness) = 287 dev-binary green
(the `--reset-rates` wave added the
two unit tests `reset_rates_parse_default_values_and_governance` and
`reset_rates_cli_priority_merge_default_identity_and_trap` to src/tests.rs;
a headline
number that does not decompose into the harness totals was replaced by these
observable ones rather than kept uncritically — re-measured, not
extrapolated, on every doc edit):
CPU contract (rng streams + salts incl. the P7 B2 SALT_NOISE registry note, topology
packing/validate incl. 3-layer
asymmetric and u32-carry guard, byte-level 256-in/256-out validation pin,
savefile roundtrip incl. cross-topology loading and corrupt-file rejection,
`r_target` persistence, RFC 8259 leading-zero + `f32bits:` marker strictness,
atomic save, JSON f32 bit-exactness, flag/baseline unit tests incl. the
chat/run flagset-equality pins and the `--learn-bias` boolean/governance pins),
GPU contract
T3–T19 (determinism, frozen bit-identity, learning moves weights +
reproduces bit-exactly, save/load identity, batch equivalence, state
snapshot invariants incl. z∈{0,1}, ψ∈[0,γ/vth], partial windows, shader
drift guard, batch-major LJ rows (T12), per-layer dispatch on [512,2048]
(T13), reduce-kernel batch-mean on the real GPU rig incl. b1-vs-b4
identity (T14), engine-level end-to-end batch invariance of the learned
weights (T15), learned-bias-preserving reset (T8b), full-state round-trip
as a warm start (T16), burn-in masking + in-training resets (T17), and
T18 seeded state noise: identical noise runs byte-identical (weights +
tapes), noise vs noise-free final W differ, finite losses with noise on,
the noise_std = 0 zero path bit-identical to the legacy behaviour (the
all-zero payload upload is `v0 + 0.0`), and masked burn-in windows keep
their losses at exactly 0.0 with the noise flowing while the following
window's W movement differs from the no-noise control; T19 learnable
hidden bias: learn-on runs move IBIAS off zero + are bit-identical across
W+WOUT+bias+IBIAS, learn-off runs keep IBIAS at zeros + zero-path
byte-identity, masked windows freeze WOUT/BIAS with the bias inside the
clamped regularizer bound, and the v4 save→load roundtrip is bit-exact
with the spliced-v3 fixture loading zeros; T20/T21 the P7 B5 ideas.md
probe tests: T20 (reset→frozen firing-rate check) verifies the network
fires SANELY from an explicitly zeroed state (finite lanes, z∈{0,1},
rate≥0 per step over a 32-step frozen ring walk), conditional pin that a
fired control keeps firing after the reset (an I_bias-equipped net
recovers firing without a warm reload), and that IBIAS + W + WOUT + BIAS
+ FB survive reset_state bit-identically (with the frozen sweep as the
non-vacuity control; measured: control sweep 38 spikes / rate EMA 1.811e-2
vs the post-reset cold sweep 43 / 9.050e-3 in the composed
hot-start + noise_std 0.5 regime — the noise-free trained equilibrium is
silent on this fixture, a documented design choice); T21 (reset→re-convergence
speed, T11's rig
verbatim) pins that after a full state reset re-training re-crosses the
T11 threshold FAST (measured n2 = 38 < n1 = 57 windows, ratio 0.67) —
the ideas.md fast-recovery reading: the knowledge lives in the weights)
and CLI e2e (18 tests in tests/cli_e2e.rs: the a–j run-mode pins —
train → save → run REPL with learning → generate, mode-governance exit
codes, position-independent --help, no-model-file-without-save, ring
streaming past the corpus end, corpus-smaller-than-one-window-span +
1-byte-corpus ring training, state-survives-save-load — plus the later
waves' `n_train_reset_burnin_smoke`, `o_train_learn_bias_smoke`,
`t_init_wout_zero_train_smoke_and_governance`, the 3.2/3.3
`r_optimizer_flags_e2e_smoke` + `s_optimizer_help_rows_say_chat`,
`q_run_k3_empty_line_does_not_error`, `p_train_drift_summary_smoke` and
the 2026-12-19 `p_train_eval_row_wout_column_shape`). Plus the 3 chat
tests (P6, tests/chat_e2e.rs): two learn turns with
stats/tape/bot pins,
the bare-`chat` and `chat --hidden` exit-2 governance pins, and the
learn-off turn pinning that a frozen turn adds NO steps_trained while
still replying). Every GPU-touching test **soft-skips when no
adapter is present**; all tests serialize on a process mutex to keep driver
crashes attributable. `t11_learning_sanity` is a permanent learning pin
added in P4: 120 learn windows of an abcabc… rotation on a [64,64] engine
must reach a last-30 mean accuracy > 0.5 (majority baseline 0.333,
repeat-prior ceiling 1.0).

## Status (honest)

- **Works end to end**: on the abcabc fixture the mandated experiment
  (`train --hidden 64,64 --window 32 --steps 400 --eta 0.01 --eta-out
  0.004 --seed 11`) climbs from 0.000 accuracy to **1.000 next-byte accuracy
  by window 200** (run mean 0.849, final loss 0.415) against a 0.333
  majority baseline — the repeat prior is genuinely learned, not the byte
  marginal. Measured perf on an AMD 9070 XT (RADV/Vulkan, dev binary):
  [1024,2048] engine learns ≈13 windows/s (32 steps each) with 40 MiB
  SHARED DELW + 20 MiB/stream EPSA (f16 pairs, post-A layout); the post-A
  pre-flight guard (shared DELW + EPSA pairs + DELWOUT + the always-allocated
  3.2/3.3 optimizer buffers ≤ 4 GiB) is active in `src/gpu.rs`, so oversized
  batch×hidden combinations fail early at
  construction with the guard's CPU-side message.
- **P4 fixed e-prop bugs** (details + measured before/after in
  `plan.md` Risks): postsyn-for-presyn eligibility in `update_eprop`,
  one-step-shifted readout eligibility in `update_out` (now the
  κ-trace including the current spike), per-window readback staging that
  reused one pass for all steps, rate-regulariser sign + Hz-vs-fraction
  units, per-step-vs-per-window η scale, host loss clamp mismatch, and
  input-block init that was input-blind (now ×8).
- **P5 review wave fixed batch/dispatch/robustness bugs** (details in
  `plan.md`): batch-major LJ writer (learn windows were only correct at
  batch = 1), per-layer dispatch sized to the LARGEST hidden layer
  (asymmetric topologies silently skipped their deeper layers),
  `reset_state` no longer wipes the learned readout bias, readout
  eligibility leak decoupled from the readout integrator (κ_m ≡ α, exact
  for any τ_m), FB matrix de-squared → `[readout][hidden_total]` with the
  savefile bumped to version 2, `r_target` persisted + dt-correct
  conversion, stricter JSON/float parsing with atomic saves, and
  map/poll error capture with staging-unmap guards.
- **The full network state is persisted (savefile v3)**: a reload is now a
  WARM start, not a cold boot. The recurrent/adaptive buffers (`NEUR`,
  `Y`, `X1IN`, `EPSA`) travel with the model file, and the training corpus
  cursor with them. Measured on the abcabc fixture: the score on the first
  window after a reload goes from **9/32 (cold boot) to 32/32 (warm
  restore)** — equal to the never-reloaded engine — and the accuracy over
  the next 100 windows from 0.900 to 1.000. The restore is bit-exact: the
  original and the restored engine produce identical predictions, losses
  and weights over 50 continued windows. `--state off` restores the old
  cold-boot behaviour on demand.
- **Caveats**: byte-level only (no tokenisation/BPE — 3.1 was explicitly
  declined by owner decision 2026-12-10); Adam moments are NOT saved (a
  reload warm-restarts the optimizer at m = v = 0, t = 0 — see
  Persistence above); KP feedback mirroring is one step stale in the
  learning signal at solve time (learn_signal reads the FB written by the
  PREVIOUS learn step's reduce_out — documented on the WGSL kernel);
  learning is
  demonstrated on small synthetic fixtures, not on large natural corpora;
  generated text may split multibyte characters at `--len` boundaries
  (printed as U+FFFD); deterministic runs rely on fixed-order reductions
  and integer fixed-point atomics (order-independent ⇒ bit-reproducible;
  no floating atomics) and are bit-stable for identical command streams
  (the DELW/EPSA memories are now fixed-point/f16-quantized, which shows
  up as ≤ 1-ulp batch-mean differences vs the pre-A f32 path, covered by
  the T15 tolerance); the
  `RADV is not a conformant Vulkan implementation` warning is expected on
  AMD drivers and harmless.
- **3.2/3.3 optimizer plane (2026-12-10)**: `--adam` folds a bias-corrected
  Adam update into the four P8 reduce kernels (moments weights-
  proportional only; host-computed per-step bias corrections uploaded via
  a dynamic-offset constant-slot grid; moments are runtime state — a load
  warm-restarts m = v = 0) and `--kp` mirrors the WOUT update into the
  feedback matrix (Kolen–Pollack; FB read_write, same dw + same decay, one
  step stale in the learning signal). Both default OFF with the legacy
  reduce branch textually unchanged (bit-identical trajectories, pinned by
  T30/T33 and the full pre-existing suite). Empirical three-arm control
  (`tests/adam_kp_e2e.rs`, abcabc fixture, README experiment config,
  400 windows): all three arms reach final acc 1.000 / tail mean 1.000 —
  sgd first crosses 0.9 at window 75, adam-kp at 75 (early transient dip
  to 0.656 at win 50, faster final approach thereafter), adam at 200 (its
  normalized step is smaller on this fixture's gradient scale); the honest
  contract pinned by the harness is the loose "matches or beats the sgd
  baseline within 0.02", which both optimizer arms satisfy (see the
  trajectories in the adam_kp_e2e data file). Adam/KP hyperparameters and
  gates are train-schedule flags (not persisted); the v4 savefile is
  unchanged.
