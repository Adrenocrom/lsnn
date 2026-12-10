# plan.md — lsnn: LSNN byte-level prediction on WGPU (Rust)

## Goal
Recurrent LSNN (LIF + adaptive-threshold ALIF neurons, ≥2 hidden layers, up to 2048/layer, asym.
sizes) in Rust + wgpu 30. UTF-8 in/out (byte-level next-byte prediction). Online learning via
e-prop (Bellec et al. 2020) with a **global error signal** (readout error broadcast through a
fixed random feedback matrix). Batched learning: whole windows of timesteps are encoded into ONE
GPU submission (zero per-step host syncs, batched readback); optional stream-batching B>1 for
corpus training. `run` mode trains while running with batch size 1.

## Hard decisions (do not relitigate without updating this file)
- **Bytes, not tokens**: corpus/stream treated as raw UTF-8 bytes; 256 input channels, 256-way
  readout; target = next byte. Generation may emit partial multibyte chars (validate lossy on print).
- **Neuron model** (per hidden layer, per neuron, dt=1 ms):
  - `A_t = v_th + beta_j * a` (buffer `a` holds a^{t-1} at threshold time)
  - `V0 = alpha * v + I_t`; `z = (V0 >= A) && !refractory`
  - if z: `v = V0 - A` (subtractive reset); else `v = V0`
  - `psi = refractory ? 0 : gamma_pd / v_th * max(0, 1 - |V0 - A| / v_th)` (tent, γ_pd=0.3)
  - `a = rho * a + z` (after threshold use)
  - alpha = exp(-dt/tau_m), tau_m=20 ms; rho = exp(-dt/tau_a), tau_a=2000 ms (ALIF neurons),
    beta default 0.07; `alif_fraction` sets per-neuron beta (beta=0 ⇒ plain LIF); refractory 2 steps.
- **e-prop eligibility** (per-synapse s=(post j, pre i), delay-1 internal blocks, delay-0 input/readout):
  - presyn traces per neuron: `x1_t = alpha * x1_{t-1} + z_{t-1}` (hidden); input layer x1in uses
    one-hot of current byte (delay 0).
  - `e_t = psi_t(j) * (x1_{t-1}(i) - beta_j * eps_a_{t-1}(s))`
  - `eps_a_t = (rho_j - psi_t(j) * beta_j) * eps_a_{t-1} + psi_t(j) * x1_{t-1}(i)`  (paper Eq. 24/25
    with delay indexing folded; β=0 ⇒ pure LIF branch `e = psi*x1`)
- **Global error signal**: readout δ_k = softmax(y)_k − 1{y*=true next byte} (CE gradient);
  learning signal per hidden neuron `L_j = Σ_k B_kj * δ_k`, B = fixed random N(0,1) matrix per
  hidden layer (--fb-scale), solution-2 e-prop. Rate regularizer folded in:
  `ΔW = -eta * (L_j + lambda_reg*(rate_j - r_target)) * e`, r_target 10 Hz, EMA τ_r=100 ms.
- **Readout**: leaky integrator `y_k = kappa*y_k + Σ Wout*z + b` (κ=exp(-dt/20 ms)); trained by
  same three-factor rule (η_out) with per-syn eligibility = presyn trace (linear ⇒ ψ=1).
- **Topology**: input(256) → H1(n1, recurrent) → H2(n2, recurrent) → … → readout(256).
  Blocks: input→H1; each Hi→Hi recurrent; adjacent Hi→Hi+1 (FF); adjacent Hi+1→Hi (feedback,
  learnable back-projection); H_last→readout (single readout block; the former H1→readout skip
  was removed). All dense f32.
- **Batching**: (a) *temporal*: one command encoder per window of T=32 steps containing all
  dispatches; readback staged once per window (MAP_READ staging sized once; MAP_READ may not be
  COPY_SRC — wgpu 30 rule). (b) *stream batch* B (--batch, default 1): independent streams share
  weights; per-batch ΔW accumulates ATOMICALLY into the SHARED fixed-point DELW accumulator
  (A.2.1: integer `atomicAdd` only — integer add is associative + commutative, so the
  accumulation order is irrelevant ⇒ bit-reproducible; never floating atomics), reduced to the
  batch mean by reduce_apply per step.
  `run` mode: B=1, T=line bytes (online learning). Weights updated only in the reduce/apply pass.
- **Savefile** (`*.lsnn`): magic `LSNNMODL`, u32 version=4 (P7 B3; the
  module contract below carries the authoritative v4 section list), u32
  hdr_len, JSON header
  `{topology:{input,hidden[],readout,dt_ms,alif_fraction,refrac_steps,tau_m_ms,tau_a_ms,beta,
  gamma_pd,fb_scale,r_target,blocks:[{kind,rows,cols}]}, meta:{steps_trained,eta,eta_out,lambda_reg,batch,
  window,created}}`, then sections `[u32 id][u32 count][f32...]`:
  0=W(packed in block order) 1=Wout 2=bias 3=FB([readout][hidden_total] row-major)
  4=NEUR 5=Y 6=X1IN 7=EPSA (full network state, P6/v3, all-or-nothing)
  8=HBIAS (P7 B3, always written in v4 files). Loader rebuilds ANY topology from header.

## Module contracts
- `src/rng.rs`: `SplitMix64` seedable; `next_f32`, `gauss` (Box–Muller). No external crates.
- `src/topology.rs`:
  - `NeuronParams { tau_m_ms, tau_a_ms, beta, gamma_pd, alif_fraction, refrac_steps, r_target,
    lambda_reg, fb_scale }` + `Default` (paper values; defaults above).
  - `BlockKind { Input=0, Recurrent=1, FeedForward=2, Feedback=3, ReadoutMain=4 }`
  - `Topology { input: u32(256), readout: u32(256), hidden: Vec<u32>, blocks: Vec<Block>, neuron:
    NeuronParams, dt_ms: f32 }`, `Block { kind, src_layer, dst_layer, rows, cols, w_off }`.
  - `Topology::from_hidden(&[usize], &NeuronParams) -> Result<Topology>` (≥2 hidden layers,
    each ≤ 2048 by default; `validate()`; warn > 2048 handled by CLI layer).
  - Packing helpers: `synapse_count()`, `block_table_bytes() -> Vec<u32>` (per block 2×vec4u:
    [kind, src_noff, dst_noff, cols | rows, w_off, 0, 0]; hidden neuron offsets only, input/readout
    excluded from NEUR state), `layer_table() -> Vec<f32>` per hidden layer [alpha, rho, v_th, gamma_pd]
    (vec4 per layer), `beta_mask() -> Vec<f32>` per hidden neuron, `fb_offsets()`, `out_shape()`.
- `src/savefile.rs`: `Model { topology, weights: Vec<f32> (packed, block order), wout, bias,
  fb: Vec<f32>, hbias: Vec<f32> (P7 B3: the learnable hidden bias, zeros for fresh/legacy
  models), meta: Meta }`; `Model::save(&Path)`, `Model::load(&Path)` + validation errors.
  Savefile v4 (`*.lsnn`): magic `LSNNMODL`, u32 version=4, u32 hdr_len, JSON header
  `{topology:{...}, meta:{...}, state:{...}?}` then sections `[u32 id][u32 count][f32...]`:
  SEC_WEIGHTS=0=W(packed) 1=WOUT 2=BIAS 3=FB 4=NEUR(u32 words) 5=Y 6=X1IN 7=EPSA
  8=HBIAS (P7 B3, len=hidden_total; the v4 writer ALWAYS writes it — even all-zeros —
  after the state sections in id order; v2/v3 files load with hbias = zeros, section
  id 8 in a version < 4 file is rejected); strict loader (magic/version bounds, strict
  JSON schema+topology validate, section counts, missing/extra/duplicate/trailing
  errors, non-finite rejection incl. section 8, all-four-state-sections-present rule
  — section 8 deliberately NOT part of that all-four rule: it is a parameter section
  legacy files legitimately lack; v2 files load with state=None).
  `Meta { steps_trained: u64, eta, eta_out, lambda_reg, batch, window, created: String }`.
- `src/gpu.rs`: `GpuCtx::new()` (pollster::block_on; HighPerformance; log adapter name; limits:
  max_storage_buffers_per_shader_stage ≥ 24). `Engine::new(topology, NeuronParams-hyper, batch,
  window)`; `Engine::upload_model(&Model)`, `read_model() -> Model`, `reset_state()` (P7: also
  zeroes DELTA; P7 B3: also the DELBIAS scratch, but NEVER IBIAS — a learned parameter),
  `from_model(model, batch, window, noise_std, noise_seed, learn_bias)` (P7 B2/B3 args;
  run/chat/generate pass 0.0 / false), `run_window(&mut self, bytes: &[u8 /*T*B*/],
  targets: Option<&[u8]>, learn: bool)
  -> WindowOut { losses: Vec<f32/*T*B*/, pred: Vec<u8/*T*B argmax*/> }`,
  `run_burnin_window(bytes, targets, learn, masks)` (P7 B1: first min(masks, T) steps as
  NO_TARGET — run.rs/reset-state callers unaffected), `snapshot_state() -> Snapshot { neur,
  delta, y, x1in }` (for tests). Errors: hand-rolled `GpuError` (no anyhow).
- `src/shaders.wgsl` (single file, include_str!): entry points
  `zero_current, deliver_input, deliver, integrate, readout, loss_delta, learn_signal,
  trace_input, update_input, update_eprop, update_out, update_ibias (P7 B3), traces,
  reduce_apply, reduce_out, reduce_bias, reduce_ibias (P7 B3)`. Workgroup 64. Details below.
- `src/train.rs`: corpus load (read_to_string → bytes; reject invalid UTF-8), window loop
  (B streams = strided slices), learn=true, log per window: step, loss mean, byte-accuracy,
  η, W-drift L1; periodic + final `Model::save` (--save default `model.lsnn`).
  P7 B4: the end-of-run summary also prints the ALWAYS-ON init-relative drift
  block vs the PINNED INIT (the model as loaded/built at startup; pure-CPU
  helpers `drift_stats`/`reservoir_verdict`, families W/WOUT/BIAS/HBIAS,
  rel_l1 = L1(cur − init)/L1(init) with the L1(init)==0 ⇒ n/a guard, the
  ideas.md <1% reservoir-regime verdict on the W family — diagnostic, exit 0
  always; the win-line RECENT drift is re-baselined per reset (B1) and stays
  unchanged).
- `src/run.rs`: line REPL (stdin): per line feed bytes as ONE window, B=1, learn=true (targets =
  next byte in line; last byte's target = b'\n'), print `byte-prediction tape` summary: per-byte
  ✓/✗ compact string, window loss, running accuracy; commands `/save /stats /reset /learn on|off
  /quit`; `--autosave-k N`. Keeps network state across lines (continuous streaming context).
- `src/gen.rs`: frozen generation: prompt → argmax loop (targets=None, learn=false), --len,
  optional --temperature (softmax sample with rng.rs seed --seed).
- `src/main.rs`: hand-rolled CLI: `train|run|generate` + `--source --hidden 1024,2048 --batch
  --window --steps --eta --eta-out --lambda-reg --tau-a --beta --alif-fraction --refrac
  --r-target --fb-scale --seed --load --save --autosave-k --len --temperature --allow-big`.
  Prints banner: adapter info, topology line, hyperparams. `--help` complete.

## GPU layout (shaders.wgsl + gpu.rs)
Bind group 0, all COMPUTE; uniform `ParamsStatic` (binding 0, non-dynamic) holding:
n_in, n_out, batch, n_blocks, n_hidden_total, layer_count, plus nothing step-dependent.
Storage read-only: 14 BLOCKTBL (vec4u×2 per block), 15 LAYPAR (vec4f per hidden layer:
alpha, rho, v_th, gamma_pd), 4 BETA (f32 per hidden neuron), 17 FB (f32, [readout][hidden_total]
feedback row-major).
Storage read_write: 3 STEPDATA (u32, **dynamic offset**, stride 256 B/step: [B u32 cur_byte][B u32
target][pad]); 2 LOSS (f32, **dynamic offset**, stride 256 B: loss per batch element at slot t);
16 CUR (per hidden neuron/batch input current); 5 W; 6 DELW (A.2.1: the SHARED fixed-point
gradient accumulator — `array<atomic<i32>>`, ONE i32 per W-packed synapse (syn×4 B, NO batch
factor), scale 2^23, per-contribution clamp ±(2^26−1), B ≤ 32 ⇒ no i32 wrap); 7 EPSAP (A.2.2:
EPSA as packed f16 PAIRS — `array<u32>`, batch × ceil(syn/2) words, low half = even synapse, high
= odd; the recurrence runs in f32 every step, only STORAGE quantizes; manual RTNE pack/unpack
helpers, saturation at ±65504); 8 LJ (per hidden neuron/batch); 9 DELTA (256/batch); 10 Y
(256/batch persistent); 11 WOUT (out_rows×256? layout [k out][j presyn hidden-last]); 12 DELWOUT
(batch × out-syn); 13 BIASBUF ([256 bias][256*batch delbias]); 18 X1IN (256/batch).
P7 B2 state noise: 21 NOISE (**read-only** storage, NOT dynamic — rows are indexed by the kernel)
= per-window payload [window][hidden_total] f32, row t = the noise current for step t of every
hidden neuron (one noise field per STEP; batch streams share the row). The buffer is allocated +
queued-zero-filled in Buffers::new (never empty ⇒ naga's non-empty-storage rule holds) but its
CONTENT is host-derived per window: `Engine::build_noise_buffer(steps, window_index)` derives
`SplitMix64::new(salt(salt(seed, SALT_NOISE), window_index))` (SALT_NOISE = 0x5EED_0006, the next
unused SALT_* value) and fills Box–Muller pairs × noise_std; `encode_window` uploads it once per
window before the steps (single choke point ⇒ the noise flows through plain windows, frozen
windows AND run_burnin_window masked windows — the perturbation hits the DYNAMICS, target masking
only affects the loss math, which host_outputs keeps verbatim). ZERO PATH (documented choice):
--noise-std 0 consumes no rng draws and uploads an all-zero payload (the +0.0 f32 identity) on the
SAME code path as every other run — chosen over unbinding/no-binding so the kernel can never read
uninitialized storage and every run traverses identical command streams (v0 + 0.0 is bit-exact for
finite v0; the pre-B2 T3/T4/T6/T7 pins stayed green unchanged). Payload length follows the
DISPATCHED window length (run_window_steps partial steps read only row t < steps; a full W-length
payload would be an out-of-bounds queue write). Batching note: with B > 1 every stream reads the
same (t, neuron) sample — the noise field is per step, not per (stream, neuron).
3→both STEPDATA+LOSS dyn offsets = t*256 in the same set_bind_group call.
P7 B3 learnable hidden bias (LEARNED-PARAMETER pattern, the deliberate
opposite of the NOISE per-window-payload pattern — a per-window host-refreshed
buffer must never hold learned state): 22 IBIAS (rw f32, n_hidden_total entries,
ONE PER HIDDEN NEURON — the learned current I_bias_j; owned by Buffers::new,
initial content = model.hbias, persisted in savefile section 8, NEVER zeroed by
reset_state) and 23 DELBIAS (rw f32, n_hidden_total × batch, batch-major = the
LJ layout; per-step gradient scratch like DELW, zeroed by reset_state).
`integrate` reads `IBIAS[info.x + j]` on the `v0` line AFTER the noise term
(owner-commented): `v0 = alpha·v + CUR + NOISE[...] + IBIAS[...]`. `update_ibias`
(P5, after update_out, GATED by --learn-bias) accumulates per stream
`DELBIAS[g] = LJ[g] · ψ_j` (g = b·hidden_total + j) — ψ from NEUR (P1), LJ from
learn_signal (P4; includes the rate regularizer, so the bias rides the same
legitimate masked-window path W rides). `reduce_ibias` (P8, after reduce_bias,
same gate) applies `ΔI_bias_j = −(eta/T)·mean_b DELBIAS[:,j]` with the SAME
clamp style as reduce_apply (±0.05 per-window update, ±8 range; fixed batch
order, /f32(P.batch), no atomics).
Masked-window contract (verified in the kernel + T19): on NO_TARGET steps
loss_delta leaves DELTA untouched (δ-path gradient cold) and update_out/
reduce_out/reduce_bias see delbias = δ = 0 ⇒ WOUT + readout BIAS bit-frozen;
learn_signal still writes LJ = 0·FB + λ·(rate − r_target) — the rate term is
real on masked steps (integrate ran) — so reduce_apply DOES move hidden W
slightly on masked steps (T17 (v) comment pins the same fact) and, with
--learn-bias on, update_ibias/reduce_ibias move IBIAS through the identical
rate-term path (≈ 1e-9/window on the T19 fixture; exactly zero iff every
rate == r_target). WOUT/BIAS frozen ⇒ the DATA gradient cannot leak; the
drift is the honest target-independent regularizer prior.
Unbound staging: STAGE_Y (MAP_READ|COPY_DST, window*batch*256 f32), STAGE_LOSS (window*batch f32) —
sized ONCE at construction (predlm lesson: MAP_READ cannot be COPY_SRC; no regrow via migrate).
Per-step pass order (separate compute passes ⇒ ordering):
  P0 zero_current | deliver_input (gather W_in[j*256+cur_byte]) | deliver (kinds 1..3, reads
     z^{t-1} from NEUR)
  P1 integrate per hidden layer (writes z^t, psi^t, v, a, rate) — the ONLY noise touchpoint:
     `v0 = alpha · v + CUR + NOISE[t·n_hidden_total + j]` (P7 B2; the first add beyond the
     pre-P2 file structure — see the Phases P7 note)
  P2 readout (kinds 4/5 accumulate Σ Wout·z^t, then y = kappa*y + sum; writes Y)
  P3 loss_delta (reads STEPDATA targets dyn slot; softmax; DELTA, LOSS[slot])
  P4 learn_signal per layer (LJ = Σ_k FB[k][j]*δ + lambda_reg*(r_target - rate_j) — SIGN: store
     `Cj = L_j - lambda_reg*(rate_j - r_target)`; update kernel uses ΔW = -eta * Cj * e)
  (learn=false ⇒ P4..P8 skipped entirely; δ/loss writes skipped in generate)
  P5 trace_input (X1IN = alpha_in*X1IN + onehot(cur_byte)) THEN update_input (kind-0 eligibility
     uses post-update X1IN: e = psi_h0[j]*X1IN[cur]; A.2.1: atomicAdd into the SHARED fixed-point
     DELW) + update_eprop per hidden block PAIR-VECTORIZED (A.2.2: one lane per EPSAP word = two
     synapses, ceil(span/2)×batch lanes; kinds 1..3:
     e from PRE-update NEUR.x1, psi^t, f16-unpacked EPSAP half; writes DELW via atomicAdd;
     updates EPSAP in one packed store per lane)
  P6 update_out (DELWOUT[b,s] = δ[b,k]*x1_last? x1 via NEUR.x1 pre-update is x1^{t-1} ✓) 
  P7 traces (NEUR.x1 = alpha*x1 + z^t; A.2.2: seeds the EPSAP word 0 = 0u once per run_window)
  P8 reduce_apply (A.2.1: read-mean-reset — mean = f32(atomicLoad(DELW[s])) / (2^23·B), W[s] -=
     clamp(eta*mean, ±0.05), |W|≤8, then atomicStore(DELW[s], 0) = reset-by-reduce) + reduce_out + reduce_bias
  (copy per step: Y → STAGE_Y slot t; per window: LOSS → STAGE_LOSS)
Window = T steps in ONE encoder; ONE submit; ONE map_async + poll for BOTH stagings; host computes
argmax + loss stats. Deterministic; no host sync inside window.
Weight init (CPU, rng.rs): per block w = gauss(0, 1/sqrt(cols)); 20% of presyn are inhibitory ⇒
presyn-column × −4 (input block: no inhibition, gauss(0,1/sqrt(256))); Wout gauss(0,1/sqrt(cols));
FB gauss(0,1)*fb_scale. Init on host, uploaded once.

## Tests (soft-skip GPU when no adapter; `cargo test`)
- CPU: topology packing/validate (incl. 3-layer asymmetric), block table values, savefile
  roundtrip across DIFFERENT topology, meta fields, magic/version errors.
- GPU: T3 determinism (two identical frozen windows byte-identical outputs/weights); T4 frozen
  weights bit-identity (learn=false ⇒ W bytes unchanged); T5 learn moves weights + finite loss +
  determinism under learning; T6 load-model vs rebuild engines produce identical frozen outputs;
  T7 batch equivalence of frozen losses (B=2 elementwise == two frozen B=1 runs); T8 snapshot pins:
  z∈{0,1}, psi∈[0, gamma_pd/v_th], rate≥0, all finite; T9 e2e CLI: train tiny corpus → save →
  `run --load` consumes line with learning ON (drift>0) and prints tape; `generate --load` emits
  len bytes; T17 burn-in masking + in-training resets: masked (NO_TARGET) step losses are exactly
  0.0 while real-step losses are ≥ 0, weights move, the burn-in run's final W differs byte-wise
  from a no-burn-in no-reset run with the same seed, and two identical runs are byte-identical.
  T18 state noise (`--noise-std`, P7 B2): two identical noise runs (same seed, noise_std > 0)
  are byte-identical in final weights AND output tapes; a noise run's final W differs byte-wise
  from the same-seed noise-free run; all losses stay finite with noise on (learn=true); the ZERO
  PATH is bit-identical (noise_std = 0 outputs equal the same-engine window run twice with the
  noise machinery active-but-zeroed, plus an isolated fresh-engine window-0 comparison); masked
  burn-in windows WITH noise keep every masked loss at exactly 0.0 (the GPU column verbatim) while
  a following real window's W movement differs from the no-noise control (STRONG form: the noise
  provably perturbed the masked-window dynamics and the loss math stayed intact).
  T19 learnable hidden bias (`--learn-bias`, P7 B3): with learning ON the IBIAS moves off its
  all-zero init over training (L1 ≫ ulp), all losses stay finite, and two identical runs are
  bit-identical across every learned buffer (W + WOUT + readout bias + IBIAS); with the default
  (off) the IBIAS stays exactly zeros while W still moves (a REAL learn run — not a frozen one),
  and two identical learn-bias-off runs are bit-identical (the zero path = the pre-B3 legacy
  trajectory, all-zeros IBIAS upload + `+ 0.0` identity); a fully masked NO_TARGET window after
  a reset keeps WOUT + readout BIAS bit-frozen while IBIAS stays within the clamped
  regularizer bound (T × CLAMP_DW — the rate term is the ONLY error factor a mask leaves
  standing, verified in learn_signal) and its losses stay exactly 0.0; save→load of a
  learn-bias model is bit-exact (v4 + section 8) and a hand-spliced v3 fixture (v4 bytes
  minus section 8, version word 4→3) loads with hbias = all zeros (e2e mirror:
  `o_train_learn_bias_smoke`).
  P7 B4 readout-dominance instrumentation (NO new GPU test — the drift math is CPU-side
  pure functions in train.rs; the GPU suites run unchanged in the sweep): unit
  `p7b4_drift_stats_exact_values` (exact L1/L2/rel_L1 values on known small vectors, the
  L1(init) == 0 ⇒ rel n/a zero-init guard — the fresh readout BIAS / never-learned HBIAS
  shape —, sign symmetry against L1 cancellation and the length-truncation tolerance) and
  `p7b4_reservoir_verdict_branches` (all three verbal branches + the n/a branch + the
  1%/5% constant pins); e2e `p_train_drift_summary_smoke` (a tiny 3-window train run
  prints the `init drift (vs pinned init, ideas.md readout-dominance check):` block with
  all four family lines `init drift W|WOUT|BIAS|HBIAS: l1 X rel_l1 Y|n/a`, finite
  non-negative rel values, the `verdict: ` line naming one of the ideas.md branches, and
  still exits 0 with the model saved — the verdict never changes the exit code; no
  numeric pins, the values move with seed/driver).
  P7 B5 ideas.md probe tests ("reset→frozen firing-rate check" +
  "reset→re-convergence speed"; tests-only):
  `t20_reset_frozen_firing_probe` — the ZEROED-POTENTIAL firing-rate arm of
  ideas.md's "Sanity test 2" on the production Engine; 12 learn warm-up
  windows with --learn-bias on move hbias off zero (the probe's engine is an
  I_bias-equipped net), then a 32 × 1-step frozen ring walk before AND after
  an explicit reset_state(): every step's snapshot lanes stay finite with
  z ∈ {0,1} and rate ≥ 0 (the cold-boot sanity), the CONTROL sweep's spike
  count > 0 ⇒ the POST-RESET sweep's spike count > 0 (the CONDITIONAL FIRING
  pin: an I_bias-equipped net recovers firing from the zeroed state; the
  noise-free trained equilibrium on this fixture is silent — 0 spikes,
  rate_max 5.975e-3 — so the probe runs the composed hot-start + noise_std 0.5
  regime, a documented one-time design choice), IBIAS survives reset_state
  BIT-IDENTICALLY (T8b shape extended to W + WOUT + BIAS + FB, with the
  frozen-window byte-neutrality as the non-vacuity control) and the
  bias-stripped control (hbias zeroed via the EXISTING upload_model API) is
  a report-only diagnostic (measured: control sweep 38 spikes / rate EMA
  1.811e-2 vs post-reset sweep 43 / 9.050e-3; B = 1-shape stripped control
  18 / 8.823e-3 — firing survives the stripping at this fixture scale, the
  cold firing is noise-driven there);
  `t21_reset_reconvergence_probe` — the "re-convergence after state reset"
  probe on T11's abcabc rig VERBATIM ([64,64], window 32, batch 1, seed 11,
  T11's metric): Phase 1 trains to n1 = 57 windows (first trailing-30 acc
  mean > 0.5; budget 240 = 2× T11's pinned 120), reset_state() + re-baseline
  (W/WOUT/BIAS/IBIAS bit-identical across the reset), Phase 2 re-crosses at
  n2 = 38 windows from the COLD state (n2/n1 = 0.67 — RE-CONVERGENCE IS
  FASTER THAN PHASE 1; pins: the weak direction (Phase-2 losses finite,
  trailing-30 acc crosses the threshold, W-family L1 > 0) and the generous
  bound n2 ≤ max(n1, 240), with n2/n1 reported rather than pinned exactly —
  the ideas.md fast-recovery reading (knowledge in weights, not state)
  SUPPORTED on the reference rig).

## Phases
- [x] P0 planning + contracts (this file)
- [x] P1 foundation: Cargo.toml (+ rust-toolchain decision), rng.rs, topology.rs, savefile.rs, CPU tests
- [x] P2 GPU: shaders.wgsl, gpu.rs, GPU tests T3–T8
- [x] P3 modes/CLI: train.rs, run.rs, gen.rs, main.rs, e2e T9
- [x] P4 review pass: e-prop math diff review + fixes, learning-sanity pin T11,
      perf notes (below), README.md, final test sweep (all suites green,
      110 tests = 36 unit + 30 cpu-contract + 39 gpu-contract incl. T11 + 5 cli-e2e)
- [x] P6 chat mode (src/chat.rs, src/main.rs wiring, tests/chat_e2e.rs, src/tests.rs
      additions, README.md chat docs): turn-based REPL — online learning on the user's
      own bytes, frozen argmax replies, /help /save /stats /reset /learn on|off /quit,
      e2e tests k/l/m (gpu soft-skip), flag governance = run's set + --load usage error.
      All suites green on the 9070 XT (no chat skip): dev-binary totals 176 = 55 unit
      (chat_flagset_matches_run new; run_help_contains_table extended in place)
      + 47 cpu-contract + 61 gpu-contract + 13 cli-e2e (10 kept + 3 new chat),
      plus the batch-control harness run (1) — see the P6 notes below for the design
      (learning on user bytes only), the no-echo/no-train-on-reply rationale, the
      MAX_REPLY_BYTES const and the seam/EOF-fragment stream semantics.
- [x] P7: state-independence of score — burn-in masking, training resets, noise,
      learnable hidden bias (source of truth: ideas.md diagnosis). Sub-items
      B1..B5 — ✴️ COMPLETE (2026-12-08, B5 closed with the ideas.md probe
      tests; sweep 212 tests = 68 unit + 1 batch-control + 3 chat-e2e +
      13 cli-e2e + 54 cpu-contract + 73 gpu-contract); B3 bumped the
      savefile to v4 (see the Phases note and the
      "Module contracts" savefile line).
  - [x] B1 (2026-12-08): burn-in masking + in-training randomized resets — train flags
        `--burn-in B` (default 0 = off; B without --reset-every is an ACCEPTED NO-OP)
        and `--reset-every K`/`--reset-jitter J` (K >= 1, J < K; deterministic
        SplitMix64 ±J interval jitter from the training rng stream, salt 0x5EED_0005).
        CPU-side only (no shader change): each in-training reset calls the chat-/reset
        engine API `reset_state()` (extended to also zero DELTA), re-baselines the
        drift with a fresh `read_model()` — ordering pinned in "GPU layout" — then
        runs the NEXT window via the new `Engine::run_burnin_window(bytes, targets,
        learn, masks)`, whose first `min(B, T)` steps are uploaded as NO_TARGET
        (u32::MAX; loss 0, DELTA untouched, bytes/ring cursor still advance). GPU
        contract test `t17_burnin_masking_and_resets` ([3,6,3], W = 4, B = 2;
        masked-step losses == 0.0, real losses >= 0, weights move, burn-in run !=
        plain run by bytes, identical runs byte-identical).
  - [x] B2 (2026-12-08): state noise `--noise-std` S (f32, finite >= 0; 0 = off, an
        explicitly accepted no-op) — deterministic CPU-side per-window Gaussian current
        noise on the hidden neurons: `build_noise_buffer(steps, window_index)` derives
        `SplitMix64(salt(salt(seed, SALT_NOISE = 0x5EED_0006), window_index))` Box–Muller
        pairs × S and `encode_window` uploads the [steps × hidden_total] payload into the
        new read-only storage binding 21 (NOISE) before the steps — the buffer itself is
        allocated + zero-filled in Buffers::new, so the default (no upload / std 0) path
        is the bit-exact all-zeros identity (`v0 + 0.0`; first engine entry
        `Engine::set_window_noise` at the single encode_window choke point, so plain,
        frozen and run_burnin_window masked windows all carry the perturbation in their
        dynamics while host_outputs stays the verbatim loss authority). FIRST NEW STORAGE
        BINDING + FIRST CHANGE TO THE
        `integrate` STATE EQUATION beyond P2: `integrate` gains `let t = lane0(gid)` +
        `v0 = alpha·v + CUR + NOISE[t·n_hidden_total + j]` (one add + one binding,
        everything else untouched; the P4/P5 review waves edited kernel formulas in place
        — eligibility/loss/etc. — and added a uniform field, but never a new buffer
        binding and never a term in the per-step membrane update). GPU contract test
        `t18_state_noise_seeded_deterministic`
        ([3,6,3], W = 4, B = 2: identical noise runs byte-identical, noise vs zero W
        differ, finite losses, zero path bit-identical, masked windows: losses 0.0 with
        the noise flowing and the following window's W movement noise-dependent).
  - [x] B3 (2026-12-08): learnable hidden bias I_bias — train flag
        `--learn-bias on|off` (boolean value style mirroring `--learn`/
        `--state`; default off; TRAIN-ONLY governance) gates LEARNING of a
        per-hidden-neuron learned current I_bias_j; the IBIAS buffer
        (binding 22) always exists, is always APPLIED and is NEVER gated:
        `integrate` gains the second (and with B2 only third) add on the
        state line, `v0 = alpha·v + CUR + noise + IBIAS[info.x + j]`
        (owner-commented; all-zeros IBIAS ⇒ the bit-exact pre-B3 identity,
        so default flags keep every pre-B3 pin byte-identical). e-prop
        eligibility of the bias is ψ_j ONLY (a bias has no presyn trace /
        ε_a multiplier: ∂v0/∂I_bias = 1, the tent factor is the same ψ the
        DELW kernels multiply), so `update_ibias` (new, after update_out,
        P5 span = n_hidden_total × batch lanes, gated by --learn-bias)
        writes `DELBIAS[j,b] = LJ[j,b]·ψ_j` (binding 23 scratch, batch-major
        LJ layout) and `reduce_ibias` (new, P8 after reduce_bias — the same
        pass-order place the readout bias learn runs) applies
        `IBIAS[j] -= clamp((meta.eta/T)·mean_b(DELBIAS), ±0.05)` (reduce_apply's
        exact coefficient style: the η field the hidden-side learned
        params use, already divided by T in params_of, and the /f32(batch)
        mean — masked NO_TARGET steps: LJ's rate-regularizer term
        λ(rate − r_target) legitimately survives there (δ-path cold), so W
        AND IBIAS float slightly on masked steps while WOUT/readout BIAS
        stay bit-frozen — T19 pins the frozen readout pair and the
        clamped bound on the bias move; T17 (v) already pinned the same
        regularizer path for W). reset_state() zeroes DELBIAS in the
        scratch chunk but NEVER IBIAS (a parameter, like the weights).
        Buffers::new owns both (IBIAS uploaded from model.hbias, DELBIAS
        zero-filled); upload_model/read_model carry hbias; savefile
        VERSION 4 (MIN_VERSION/STATE_VERSION stay 2/3, HBIAS_VERSION = 4):
        the writer ALWAYS appends `SEC_HBIAS: u32 = 8` (even all-zeros, id
        order 0..3 < 4..7 < 8), the loader rejects a missing section 8 in
        v4 files, fills zeros for v2/v3 files and rejects section ids > 7
        in v3 / > 3 in v2 ("section id {id} is not valid in version
        {version}"); section 8 does NOT join the all-four-state-sections
        rule (it is a PARAMETER section that legacy files legitimately
        lack — documented in the layout comment). run/chat/generate
        construct with learn_bias = false (hbias = the model's saved
        values or zeros, never learned further). GPU contract test
        `t19_learnable_hidden_bias` ([3,6,3], W = 4, B = 2: learn-bias on
        moves IBIAS off zero + identical runs bit-identical across
        W+WOUT+bias+IBIAS; off: IBIAS stays zeros + zero-path
        byte-identity; masked window: WOUT/BIAS frozen + IBIAS within the
        clamped regularizer bound; v4 save→load bit-exact + spliced v3
        fixture loads zeros; e2e `o_train_learn_bias_smoke`).
  - [x] B4 (2026-12-08): readout dominance instrumentation (||W_rec −
        W_rec_init|| drift metric vs pinned init) — ALWAYS ON (no flag;
        zero governance surface, deliberate choice over a switchable
        --drift-stats): the train end-of-run summary gains, after the
        `repeat-baseline` line, a compact init-relative drift block that
        answers ideas.md's "Weight Change (ΔW)" diagnostic row ("if W_rec
        barely moved (< 1–5% change) while W^out changed a lot, W^out
        solved the task as a reservoir"). The PINNED INIT is the model AS
        LOADED/BUILT at startup, captured in `run_train` immediately after
        `load_or_build_model(...)` and BEFORE the model is moved into
        `Engine::from_model` (four f32-vector clones into the
        `InitSnapshot` struct: w/wout/bias/hbias — the whole-Model clone
        is avoided deliberately because the state blob can be tens of MB).
        The pin NEVER moves during the run: the in-training reset
        re-baselining (B1) re-snapshots only the RECENT-drift baseline
        (`drift_baseline`, the `win N ... drift L1` metric; renamed from
        `drift_before` — pure host-side rename, readback throttle and
        one-baseline-per-reset order unchanged), so both metrics coexist.
        Pure-CPU helpers in train.rs (testable without a GPU):
        `drift_stats(init, cur) -> DriftStats { l1, l2, rel_l1: Option }`
        with `rel_l1 = L1(cur − init) / L1(init)` per family and the guard
        `L1(init) == 0 ⇒ rel_l1 = None` (printed "n/a"; the fresh readout
        BIAS and a never-learned HBIAS start at deterministic zeros), and
        `reservoir_verdict(w_rel_l1)`: W rel_l1 < 0.01 ⇒ "reservoir regime
        (score likely carried by readout ...)", [0.01, 0.05) ⇒ the softer
        "inside ideas.md's 1-5% reservoir band" note, ≥ 0.05 ⇒ "moved
        substantially off init", None ⇒ "n/a (all-zero W init)" — the
        verdict is DIAGNOSTIC only and never changes the exit code.
        The per-window log lines are unchanged; the block prints once per
        run (skipped entirely for a zero-window run) at a cost of ONE
        extra `read_model()` snapshot. NO engine/shader change and no new
        GPU test (the drift math is CPU-side; the GPU suites run unchanged
        in the sweep). run/chat `/stats` (`param_drift_l1`) stays
        UNTOUCHED — B4 is train-only instrumentation. Unit tests
        `p7b4_drift_stats_exact_values` (exact l1/l2/rel values + the
        zero-init guard + sign symmetry + truncation) and
        `p7b4_reservoir_verdict_branches` (all three verdict branches +
        n/a + the 1% boundary pin); e2e `p_train_drift_summary_smoke`
        (presence/format/finiteness of the four family lines, the verdict
        line, exit 0, saved model — no numeric pins). Sweep on the dev box
        (RTX 5060 Ti, no skip): 210 tests = 68 unit (66 kept + 2 new) + 1
        batch-control + 3 chat-e2e + 14 cli-e2e (13 kept + 1 new) +
        54 cpu-contract + 71 gpu-contract.
  - [x] B5 (2026-12-08): ideas.md probe tests — the two frozen-weight probes
        ideas.md's closing diagnostic checklist prescribes on a
        score-that-looks-good model, as automated GPU contract tests
        (tests-only; NO engine/shader/main.rs/train.rs change):
        `t20_reset_frozen_firing_probe` ("Sanity test 2 — firing-rate check",
        the ZEROED-potential arm; the warm-reload arm is T16's pinned
        machinery) and `t21_reset_reconvergence_probe` (the
        "re-convergence after state reset" probe, T11's abcabc rig verbatim).
        T20 ([3,6,3], W = 4, B = 2, seed 0xB17, the T19 meta; 12 learn
        warm-up windows with learn_bias=true ⇒ hbias off zero; pins:
        swept-state sanity (every NEUR lane finite incl. z ∈ {0,1} and rate
        ≥ 0 per step over a 32 × 1-step frozen ring walk), the CONDITIONAL
        FIRING pin (a fired control ⇒ the same frozen regime fires > 0 from
        the explicitly reset_state()-zeroed state), the B3-mandated IBIAS
        bit-identity across reset_state (T8b shape extended to W + WOUT +
        BIAS + FB) with the frozen-window byte-neutrality as the
        non-vacuity control) runs in the P7-COMPOSED regime
        (Input block ×16 hot start + P7 B2 noise_std 0.5) because the
        noise-free trained equilibrium is SILENT on the 4-step/12-neuron
        fixture (0 z-lanes, rate_max 5.975e-3 — a documented design choice,
        with the noise-free reference measurement preserved; not a retry);
        measured: control sweep 38 z-lanes (mean rate EMA 1.811e-2) vs
        post-reset sweep 43 z-lanes (mean rate EMA 9.050e-3) — the
        I_bias-carrying net fires SANELY from zeroed state (firing
        recovered); the report-only bias-stripped control
        (hbias zeroed via the EXISTING `upload_model` API — no engine API
        added) fired 18 z-lanes (rate EMA 8.823e-3, B = 1 engine shape)
        vs the I_bias-equipped cold arm's 43 — firing survives the
        stripping in the noise regime (at this fixture scale the cold
        firing is noise-driven; the I_bias's distinct contribution needs a
        larger rig; recorded as telemetry, no pass/fail pin). T21 ([64,64], window 32,
        batch 1, seed 11, the T11 meta; learn_bias=true): Phase 1 n1 = 57
        windows to the first trailing-30 acc mean > 0.5 (T21_N_TOTAL = 240 =
        2× T11's 120-window pinned budget per phase), reset_state() +
        re-baseline (W/WOUT/BIAS/IBIAS bit-identical across the reset,
        re-asserted), Phase 2 n2 = 38 windows from the COLD state
        (n2/n1 = 0.67 — re-convergence FASTER than Phase 1; pins: the
        weak direction (Phase-2 losses finite per window, trailing-30 acc
        crosses the threshold, W-family L1 > 0) and the generous n2 bound
        n2 ≤ max(n1, 240) reported, never pinned as an exact value —
        the ideas.md fast-recovery reading SUPPORTED on the reference rig:
        the knowledge lives in the weights, not in the state.
        GPU contract tests: `t20_reset_frozen_firing_probe`,
        `t21_reset_reconvergence_probe`. Sweep on the reference box:
        212 tests = 68 unit + 1 batch-control + 3 chat-e2e + 13 cli-e2e
        + 54 cpu-contract + 73 gpu-contract (71 kept + 2 new).
- [x] A.2 (2026-12-09): Part-1 subtask A — "Memory & VRAM Optimizations"
      items A.2.1 + A.2.2 (subtasks B rank-1 factorization and C sparsity
      are OUT OF SCOPE, not implemented):
  - A.2.1 fused DELW: the DELW buffer is now ONE SHARED fixed-point
    integer-atomic accumulator — shader binding 6 became
    `array<atomic<i32>>` sized syn×4 B (one slot per W-packed synapse, NO
    batch factor; was batch×syn×4 B of f32). update_input/update_eprop
    `atomicAdd(&DELW[slot], dew_quant(contribution))` with the fixed-point
    scale DEW_SCALE = 2^23 and per-contribution clamp DEW_I_CLAMP = 2^26−1
    (overflow-free: MAX_BATCH=32 × (2^26−1) < 2^31, pinned by a plain
    #[test] coupling gpu.rs's mirrored constants so they cannot drift);
    reduce_apply became read-mean-reset (mean = f32(sum)/(2^23·B) — the
    batch SUM arrives via the adds, the divide keeps the batch-mean LR —
    then the unchanged clamp/apply math on W, then
    `atomicStore(DELW[g], 0)`, reset-by-reduce). reduce_out/reduce_bias
    (per-stream f32 delwout/delbias) and update_out are UNCHANGED.
    Determinism: integer atomicAdd is associative+commutative ⇒
    order-independent ⇒ bit-reproducible (stronger than the old no-atomics
    rule: now "integer fixed-point atomics only"); the mean is numerically
    identical to the old ascending-b f32 sum up to ≤ 1 ulp per element
    (2^-24 absolute for |d| ≤ 8 — inside T15's 1.5e-6 tolerance, which
    stayed green).
  - A.2.2 EPSA f16 pairs: shader binding 7 became `array<u32>` EPSAP sized
    batch×ceil(syn/2)×4 B; update_eprop is PAIR-VECTORIZED (one lane owns
    one EPSAP word = one even/odd synapse pair, ceil(span/2)×batch lanes;
    per-half decode_block helper, per-half f32 recurrence, ONE packed
    store per lane — race-free and deterministic; odd-span tails keep
    slots ≥ mend at exactly 0.0). Manual RTNE `f16_pack`/`f16_unpack`
    WGSL helpers (no `enable f16`, saturation at ±65504; exact for f16
    subnormals) mirrored HOST-side bit-for-bit (f16_pack_host/
    f16_unpack_host) for read_state (raw u32 words → unpacked f32 blob)
    / upload_state (f32 blob validated finite & |v| ≤ 65504 → packed
    words; new GpuError::Validation "epsa value out of f16 range") —
    pack∘unpack is the identity for f16-valued f32s, so T16's bit-exact
    warm-start contract stays green. Savefile: NO format/version change
    (section 7 stays f32; f16→f32 is exact).
  - Guards/docs: the previously commented-out 4 GiB pre-flight guard is
    RE-ENABLED with the post-A allocation (shared DELW syn×4 B + EPSA
    pairs batch×ceil(syn/2)×4 B + DELWOUT batch×osyn×4 B ≤ 4 GiB); module
    docs + README/plan wording updated ("integer fixed-point atomics only
    (order-independent ⇒ bit-reproducible)").
  - Tests: T14's rig rebuilt for the new layouts (delw = syn×4 i32 words
    seeded batch-SUMMED via dew_quant_host — 2^-10-grid fixture values
    quantize EXACTLY; epsa = batch×pairs u32; reduce_apply dispatched
    syn lanes; t14_zero_outputs also re-zeroes delw + epsa words);
    contract strings updated (CT_EPSA_SEED → the EPSAP seed, + DELW
    atomic type + DEW_SCALE pins + the host coupling/dew_quant/f16-mirror
    assertions in shader_source_drift_guard); NEW
    `t22_epsa16_pair_boundaries` ([3,6] odd-span topology, B=2: identical
    runs byte-identical, values finite/in-range/|eps| ≤ 15, odd-span
    tail slots ≥ mend exactly 0.0, pack∘unpack bit-exact through
    save/load/warm) and `t22_delw_saturation_pin` (clamped, never
    wrapped; 2^-10 grid exact; RTNE ties; worst-case batch-32 saturated
    mean < 8.0). T15/T16/T17/T18/T19/etc. UNCHANGED and green.
    Batch-control harness re-validated on the A.2 build (b1/b8/b32
    train healthily on the shared fixed-point DELW). Sweep on the
    reference box (RTX 5060 Ti, no skip): 213 dev-binary tests = 68 unit +
    3 chat-e2e + 13 cli-e2e + 54 cpu-contract +
    75 gpu-contract (73 kept + T22's 2 new + the extended drift guard)
    + the batch-control harness (1), all green.

## Risks / gotchas (read before coding)- wgpu 30 API: entry_point Some("..."); get_mapped_range returns Result; PipelineLayoutDescriptor
  bind_group_layouts is bare slice of Options + immediate_size field use ..Default::default();
  request_adapter returns Result<Adapter, _>; dynamic offset alignment 256 for uniforms AND
  storage dynamic offsets; storage buffers must be non-empty (pad!).
- Nightly rustc × thiserror: `fmt_internals` E0658 in naga → prefer rust-toolchain.toml `stable`
  (fall back to the skill's rustflags workaround only if stable toolchain missing).
- naga/WGSL: no `filter` identifier; vec3 16-byte align (use vec4 everywhere); no f32 atomics;
  uniform struct ≤ 64 KB, keep ParamsStatic small; min_binding_size for struct arrays.
- WGSL dynamic indexing of storage arrays with runtime indices is fine; keep loops over
  runtime counts bounded and simple for naga (avoid nested dynamic-heavy loops where possible).
- Determinism: integer fixed-point atomics only (A.2.1: the shared DELW
  accumulator's i32 `atomicAdd`/`atomicLoad`/`atomicStore` — order-independent ⇒
  bit-reproducible; never floating atomics, and no atomics on the weights
  themselves); every other per-batch reduction is a fixed-order loop ⇒ reproducible.
- P1 deviation: stable toolchain (rust-toolchain.toml) compiled clean on the first try; rustup
  auto-installed 1.100.1 — no `fmt_internals`/E0658 hit, so the `.cargo/config.toml` rustflags
  fallback was NOT needed.
- P1 deviation: `Topology::rebuild` (used by the loader) reconstructs blocks strictly from
  (input, readout, hidden) and compares the header block list against the canonical layout —
  order/shapes must match exactly; blocks also carry layer indices with `EXT_LAYER` (=0xFFFFFFFF)
  external markers, so gpu.rs resolves layer→offset via `HiddenInfo::neuron_off` (BLOCKTBL does
  not store neuron offsets directly, offset resolution is a P2 concern).
- P1 deviation: `load()` fills the un-persisted NeuronParams fields (r_target, lambda_reg) with
  structural defaults (10.0 / 0.001); they are training-schedule values, Meta carries the
  per-model trained fields (eta/eta_out/lambda_reg).
- P1 deviation: `[lints.cargo] unused_dependencies = "allow"` keeps the mandated pollster/bytemuck
  deps warning-free until P2 wires them into gpu.rs; main.rs carries a scoped `#![allow(dead_code)]`
  for the same reason, to be dropped in P2/P3.
- P2 deviation (WGSL): the shader-side lane decoder is named `lane0` (`g = gid.x + gid.y * CHUNK`) —
  naga 30 rejects the original `fn flat(...)` with "unexpected token: identifier" (`flat` is a
  reserved WGSL word; never ran before P2). gpu.rs `SHADER_CHUNK`/dispatch math unchanged.
- P2 deviation (WGSL): `syn_total()` indexes BLOCKTBL by SLOT (`BLOCKTBL[2*(n_blocks-1)]`,
  `BLOCKTBL[last+1]`) — the original read `BLOCKTBL[last*2]` as a vec4u slot, i.e. block 0's first
  vec4. Verified on [48,32]: syn_total = 26880 (= ReadoutMain.w_off + 256·32).
- P2 deviation (WGSL): `integrate` clamps the tent pseudo-derivative at 1.0
  (`psi = gamma/v_th * max(0.0, 1.0 − |V0−A|/v_th)`, tent zero-region at |V0−A| ≥ v_th); snapshot
  invariant is psi ∈ [0, 0.3+1e-6] or == 0. `loss_delta` treats targets ≥ n_out (NO_TARGET =
  0xFFFF_FFFF) as no-target (LOSS = 0, DELTA untouched) and the dynamic-offset 256 B slot carries
  DELTA for batch B ≤ 64.
- P7 burn-in semantics (GPU-layout of B1): a RESET window's first `min(B, T)` steps are NO_TARGET
  steps — run_burnin_window uploads 0xFFFF_FFFF into their STEPDATA target columns at host-upload
  time (the bytes feed the engine normally; the ring cursor advances through burn-in) so
  `loss_delta`'s existing no-target branch zeroes their LOSS and leaves DELTA untouched; every
  e-prop gradient of the masked steps is therefore 0 (eligibilities still integrate). RE-BASELINE
  ORDER (fixed): (1) `reset_state()` (the chat-/reset API; since P7 it also zero-fills DELTA so
  the masked prefix's update_out → reduce_out/reduce_bias cannot re-teach a stale pre-reset DELTA),
  (2) fresh `read_model()` drift baseline (exactly as train startup does before its first window
  and run.rs/chat.rs /reset do after their reset), (3) the burn-in-masked window. Exactly ONE
  baseline per reset, before the window steps. `run_window`/`run_window_steps` NEVER mask — the
  mask is per-call (the caller chooses the reset window), so a configured engine without resets is
  behaviourally identical to the pre-P7 engine.
- P7 B2 noise interaction with masking and streaming (GPU-layout of B2): the noise payload rides
  the SAME per-window upload choke point as the STEPDATA encoding (`encode_window`), so a
  run_burnin_window masked window's dynamics are perturbed while its targets stay NO_TARGET (the
  noise flow is INDEPENDENT of the target masking — exactly the ideas.md point: perturb the
  dynamics, never the loss math; host_outputs stays verbatim and masked losses stay exactly 0.0).
  The payload length FOLLOWS the DISPATCHED window length (`steps`, not the engine window) because
  run_window_steps partial windows read only row t < steps. The per-window substream is keyed by
  the ENGINE-LEVEL window ordinal (`noise_window_index`, advanced once per encode_window call —
  the same ordinal train.rs and the tests count), so a `--state`-resumed run reproduces each
  window's payload exactly (with B > 1 every stream reads the same per-(step, neuron) sample; the
  noise field is per STEP, not per batch element).
- P7 B3 gating semantics (GPU-layout of B3): the LEARN gate (--learn-bias) switches ONLY the
  dispatches of update_ibias/reduce_ibias — never the IBIAS read in integrate (always applied)
  and never the buffer construction (Buffers::new uploads model.hbias unconditionally). Both
  gated dispatches switch TOGETHER: applying without accumulating would read a stale DELBIAS,
  accumulating without applying would silently drop the window's gradient. reset_state() zeroes
  DELBIAS in the same scratch chunk as DELW/DELWOUT/DELTA but NEVER IBIAS (parameter).
- P7 B4 init-relative drift metric (GPU-layout of B4): pure HOST-side instrumentation — the
  engine and shaders are UNCHANGED. The pinned init is the host `Model` as returned by
  `load_or_build_model` in `run_train` (four f32-family clones into `InitSnapshot`, captured
  BEFORE the model moves into `Engine::from_model`); the end-of-run summary reads the final
  parameters back with ONE extra `read_model()` and compares families host-side
  (`drift_stats`). The B1 per-reset re-baseline (`drift_baseline`, host-side rename of
  `drift_before`) is untouched and deliberately INDEPENDENT of the init pin: reset_state()
  moves no weights, so re-baselining the recent drift never re-baselines the run-long init
  drift. Diagnostic only — the reservoir verdict never affects the exit code.
- P2 deviation (WGSL), A.2.2-updated: `traces` seeds the kind-0 EPSAP word (`EPSAP[b*eps_pairs()]
  = 0u`, lane (0,0,b)) so EPSA's input-block pair (synapses 0 and 1, both inside the Input
  block's packed span [0, layer0·n_in)) stays 0.0 and frozen windows are stateless across previous
  learn windows (`update_input`'s eps term is identically zero anyway — input-block slots never
  carry eps_a state, so nothing else needs seeding; whole-word zero is safe).
- P2 deviation (gpu.rs): `Buffers::new` sizes every scalar buffer in BYTES (f32 = 4 B, Neur = 32 B)
  — the original passed element counts (e.g. DELW 4 KiB instead of 153 KiB on [48,32]) and
  crashed/reset OOB. Freshly allocated storage is zero-filled via chunked `queue.write_buffer`
  (Vulkan memory is uninitialized and NEUR.z/EPSAP/DELW/LOSS/Y are READ before their first write;
  wgpu 30 `BufferViewMut` offers no slice/fill API for a mapped_at_creation fill).
  A.2 buffer sizes: DELW = syn×4 B (the SHARED fixed-point accumulator, one i32 per synapse —
  NO batch factor), EPSAP = batch×ceil(syn/2)×4 B (packed f16 pairs); `reset_state` chunks them
  with the same element-count convention (delw: syn elements, epsa: batch×pairs words).
- P2 deviation (gpu.rs): dynamic-offset bind-group entries (LOSS/STEPDATA) bind a FIXED 256 B
  window (`BufferSize::new(STEP_STRIDE)`), not `as_entire_binding` — wgpu rejects dynamic offsets
  that shift an entire-buffer binding out of bounds ("maximum the binding can be offset is 0
  bytes"). Readback restages LOSS CONTIGUOUSLY (device `t*STEP_STRIDE` → staging `t*B*4`); Y copies
  always read source offset 0 (window batch rows live at [0, b*n_out) — the original copied from
  `t*b*n_out*4`, out of bounds for t ≥ 1).
- P2 deviation (gpu.rs): `GpuCtx::new` uses `adapter.limits()` as `required_limits` (instead of a
  fixed `max_storage_buffers_per_shader_stage: 32`) — guarantees max storage binding count and
  128+ MiB binding sizes the adapter allows (21 storage bindings in one compute group; DELW/EPSA
  grow with batch × synapses).
- P2 deviation (gpu.rs): dispatch split per task note — `update_eprop` covers the contiguous
  kinds-1..3 span `[BLOCKTBL[3].y, ReadoutMain.w_off)` (1536+1536+2304+1024 = 6400 lanes on
  [48,32], guarded per-synapse in-kernel), `update_input` covers the Input block's own packed span
  `[0, layer0*n_in)` (12288 lanes). `host_outputs` coerces non-finite GPU losses to 0.0 on the
  target-less path so frozen windows always report finite losses.
- P2 deviation (tests): T8 runs with the Input block weights scaled ×16 — plan-init (1/√256 ≈ 0.06
  vs v_th = 1) never spikes in 8 steps, so the z/psi/refractory snapshot lanes need a spiked run to
  be meaningful; all GPU tests serialize behind a process mutex (driver-crash attribution), T5/T8
  use meta eta = 0.005 (`from_model` rejects learn windows with eta = eta_out = 0).
- P3 deviation (gpu.rs): added `Engine::run_window_steps(bytes, targets, learn, steps)` — partial
  windows (1..=window) using only the first `steps` STEPDATA/LOSS dynamic-offset slots + the first
  `steps*batch` staging slots (whole-staging map sliced to exactly the produced readback; stale
  slots from earlier longer windows are never read). `run_window` now delegates with
  `steps = self.window`; every pre-existing public signature is unchanged. Persistence of
  NEUR/Y/X1IN/EPSA across calls is intentional (streaming). Validated by GPU test T10
  (len guards, staged-slot correctness, continuation == single 6-step window). Existing GPU tests
  T3–T8 unchanged and green (now 38 GPU-contract tests incl. the shader drift guard).
- P3 deviation (modes): engine construction must precede the banner (the adapter label exists only
  inside `Engine`), so `GpuCtx::new`'s `lsnn gpu: adapter …` line appears first and the mode banner
  follows with `adapter: …` (main.rs contract kept: `lsnn {mode}` first line, then adapter, topo
  summary, hyper line, mode-specific extras).
- P3 deviation (train.rs): `--load` + schedule-eta==0 models get CLI eta/eta_out/lambda_reg so
  learn windows pass the engine guard (`load_or_build_model`, shared with run/generate).
  steps_trained is bumped host-side at save time (read_model fresh → base + temporal steps added);
  `repeat-baseline` = majority-BYTE frequency of the corpus (honest trivial-predictor ceiling,
  printed in the train summary).
- P3 deviation (run.rs `/stats`): steps_trained is maintained by the HOST (loaded meta base +
  fed temporal steps); the engine's meta snapshot is untouched while running, matching gpu.rs's
  "the HOST maintains steps_trained" contract. Tapes use ASCII `.` (hit) / `x` (miss).
- P3 deviation (gen.rs): `src/gen.rs` cannot be `mod gen;` (`gen` is a Rust 2024 reserved
  keyword) — main.rs declares it as `#[path = "gen.rs"] mod textgen;` with the identical public
  surface (`GenCfg`, `run_generate`). Prompt = `--prompt` string or `--source` file head (first
  ≤64 bytes, trimmed to a UTF-8 boundary); with NEITHER, generation uses a deterministic 1-byte
  prompt `b"a"` instead of erroring — the P3 e2e contract runs `generate --load m.lsnn --len 16
  --seed 3` bare and expects
  exit 0 ("prompt optional when loaded" noted in --help). Temperature>0 samples softmax over the
  LAST batch slot's 256 Y logits with SplitMix64(--seed); temperature 0 uses the engine's argmax
  predictions. Output printed as one LOSSY UTF-8 line (multibyte splits at --len show U+FFFD).
- P3 deviation (main.rs): mode name for the generate module is internal (`textgen`); CLI
  subcommand stays `generate`. `--learn on|off` added as a run-mode flag mapping the default
  runtime learn gate (plan.md run.rs: learn=true default).
- P3 deviation (tests): the crate was binary-only, so P3 adds `src/tests.rs` as a cfg(test) mod
  of main.rs (flags/hidden/baseline unit tests — pure CPU) and tests/cli_e2e.rs drives the real
  binary (env!("CARGO_BIN_EXE_lsnn")). e2e soft-skip greps the child's combined output for
  "no suitable GPU adapter" (GpuError::NoAdapter's canonical message) — no GPU probe import was
  possible; on no-adapter machines all three GPU e2e tests skip instead of failing.
- P3 observation (honest, AMD 9070 XT dev box): tiny-net learning behaviour. On the e2e fixture
  ("abcabcabc"×40, [16,16], window 8): 12 windows ⇒ final acc 0.250 vs repeat-baseline 0.333.
  A longer probe (220 windows, batch 2, eta 0.02, 3600-byte corpus) converged to loss 1.101 ≈
  ln 3 / final acc 0.314: the e-prop loop learns the corpus MARGINAL byte distribution (readout
  bias/δ path) but does not yet beat the majority-byte baseline — with plan init (input weights
  1/√256) spikes are rare in short windows, so hidden e-prop terms stay sparse and the printed
  mean-W drift rounds to 0.0000 at 4 decimals (< 5e-5 mean). T5 independently proves W moves
  under learning; cycle/pattern learning needs longer runs or scaled init (P4 tuning territory).
- P4 finding (math review, shaders.wgsl): THREE genuine gradient bugs fixed, one unit/sign fix.
  (1) update_eprop read the POSTSYN NEUR.x1 for the eligibility of every synapse onto a neuron
  (doc comment said presyn; paper Eq. 22–25 require e = ψ_j·(x̄_i − β_j·ε_a)); every synapse onto
  j shared one eligibility ⇒ hidden e-prop gradient had no per-presyn structure. Now reads
  NEUR[state(pre)] (before/after identical for the Recurrent self-block row j,i=j only).
  (2) update_out used x1^{t-1} as the readout eligibility, but readout consumes z^t
  (y^t = κy^{t-1} + Σ WOUT·z^t + b), so ∂y^t/∂WOUT must be the κ-trace INCLUDING the current
  spike: e_out^t = κ·e_out^{t-1} + z^t (= F_κ(z^t), exact since τ_m = τ_out here). The old form
  omitting z^t taught a ONE-STEP-SHIFTED mapping — the measured driver of the
  predict-previous-byte collapse (probe: pred≈prev 1.000, next 0.000).
  (3) gpu.rs staged Y for the WHOLE window AFTER the single mega compute pass, so every
  readback slot carried the FINAL step's readout state — per-step predictions/host-recomputed
  losses were wrong on every learn window once hidden units spike (T10 3-vs-6-step equivalence
  exposed it). Now one compute pass per step with the Y→STAGE_Y copy inside the loop
  (plan.md P8 "copy per step" contract restored).
  (4) learn_signal applied rate penalty as `LJ = Σ FB·δ − λ(rate − r_target)` (plan's GPU-layout
  line) — that's a REWARD for firing; Hard decisions (paper) require ΔW = −η(L + λ(rate−r_target))·e
  ⇒ sign flipped to `+ λ(rate − r_target)`. Also r_target arrived in Hz (10.0) while NEUR.rate is
  a per-step spike fraction (unit-DC-gain EMA ⇒ 10 Hz ≙ 0.01); params_of now passes
  r_target/1000 (10 Hz → 0.01, matching alpha_r = exp(−dt/100 ms)).
- P4 finding (train dynamics): per-step η of the mandated size acted like window-scaled η·T
  (η·32) because the engine applies ΔW = −η·Σ_t L·e ONCE per window (P8 reduce): measured eta
  0.01/0.004 slams W into the ±8/±0.05 clamps and collapses acc to a predict-previous-byte
  attractor; sweep: eta .01→acc 0.008, .002→0.119, .0005→0.386 (windows 0–40) — but ALL runs
  then collapsed by window 100 while the readout-only ablation provably reached next-byte acc
  0.865 (frozen eval). Root cause: SGD-vs-paper scale mismatch (Alg. 1: −η/T·Σ_t per episode).
  FIX: params_of now passes meta.eta/window (= mean-over-window form); the mandated
  eta 0.01/eta-out 0.004 then trains cleanly (see B numbers).
- P4 finding (init): plan init Input block (std 1/√256 ≈ 0.06 vs v_th 1) is input-blind —
  one-hot byte kicks ~20× below threshold, probes: only 21/128 spikes, byte-selectivity gap 2/19,
  hidden e-prop cannot express the a→b→c transition; acc pinned at the marginal (0.31 vs
  baseline 0.333 pre-fixes). new_random now scales Input-block std by 8× (std 0.5 = half-
  threshold kicks, psi ≈ 0.15 for the active byte; 16× was tried first and saturated W at ±8
  with loss ≈ 70 — see Performance notes). T8's ×16 post-scale is unaffected (test-only hot
  start); e2e/P3 numbers above were pre-fix baselines.
- P4 finding (host): host_outputs recomputed −ln(p) WITHOUT the kernel's pt ≥ 1e-30 clamp ⇒
  infinite loss (hard Validation error) on saturated logits; host formula now matches the
  loss_delta kernel bit-for-bit ("P4 fix" comment in gpu.rs).
- P4 finding (tests, no assertions weakened): T4/T10/T7 relied on the pre-fix no-spikes regime:
  T4/T10 implicitly assumed zero initial state across consecutive frozen windows (now explicit
  reset_state()/fresh engines; assertions unchanged), T7 compared o2.pred (interleaved [t·B+b])
  against stream-concatenated pred — only ever passing when every prediction was a tie constant
  (now de-interleaved; the losses comparison was already correct). Snapshot gained an `lj`
  field (learning-signal readback for learning-sanity diagnostics).
- P4 correction to the P3 observation above: the "does not beat majority baseline" note was the
  compounded effect of bugs (1)+(2)+(3) + input-blind init, not an e-prop capability limit —
  with the fixes, the same [16,16]-class e2e fixture task is learned past 0.9 acc (see B).

## Performance notes (P4, AMD Radeon RX 9070 XT / RADV GFX1201, Vulkan)
- B) Learning sanity (the mandated experiment, real binary):
  corpus "abcabcabc"×4300 (12 900 B; a literal 300-byte corpus only serves 9 windows before
  train.rs's pos0+(T+1)·B early stop), `train --hidden 64,64 --window 32 --steps 400
  --batch 1 --eta 0.01 --eta-out 0.004 --seed 11`: acc trend 0.000 → 0.594 (w25) → 0.625
  (w75) → 0.719 (w100) → 0.875 (w125) → 0.938 (w150) → **1.000 from w200 through w400**
  (final loss 0.415, run-mean acc 0.849) vs repeat-baseline 0.333. The repeat-prior ceiling
  is 1.0: the a→b/b→c/c→a prior is fully learned (loss asymptote ≈0.4 = residual readout
  noise, no longer the marginal ln 3 ≈ 1.10). The permanent GPU-contract twin
  `t11_learning_sanity` pins threshold acc > 0.5 (last-30-window mean over 120 windows of the
  300-byte fixture; soft-skips without adapter).
- C) Perf (engine-level window loop, same code path as train; wall clock via Instant):
  topology 1024,2048 (10 485 760 syn, 7 blocks), B=1, T=32, learn=true:
  engine build 0.255 s; 20 windows: mean 75.0 ms min 74.1 ms max 86.0 ms ⇒ ≈13.3 windows/s
  ≈ 425 time-steps/s ≈ 33× real time at dt=1 ms for the plan-size reference topology.
  A.2 layout: DELW = SHARED syn×4 B = 40 MiB total at this size (was 80 MiB at B=1 and
  2.56 GiB at B=32 pre-A), EPSA = batch×ceil(syn/2)×4 B ≈ 20 MiB per batch element (f16
  pairs); the re-enabled from_model guard (shared DELW syn×4 B + EPSA pairs
  batch×ceil(syn/2)×4 B + DELWOUT batch×osyn×4 B > 4 GiB ⇒ error) allows B=32 at
  1024,2048 with ≈ 680 MiB of eligibility memory (≈ 3.8× less than the pre-A layout).
- 9070-XT-specific advice:
  * batch: B=1 is dispatch/latency-bound (13+ windows/s); B=8..32 multiplies streams at the
    same per-step cost while DELW/EPSA stays in the guard — prefer B 8–32 for corpus training;
    `run` REPL is B=1 by contract.
  * hidden sizes: 1024,2048 is comfortable real-time; beyond 2048/layer use --allow-big and
    expect the batch cap to bind via the 4-GiB guard (syn ≈ 31 M for 2048,2048 ⇒ B ≤ 32 but
    2.5 GiB; for 3 layers totalling > 8 M synapses keep B ≤ 16).
  * window: T=32 amortises the single-submit/readback overhead well; stage buffers are sized
    once at construction so T=64 at B=1 is the practical upper bound without a re-T.
  * RADV "not a conformant Vulkan implementation" warning is harmless; observe ~10–15% jitter
    (min 74.1/max 86.0 ms above) between runs; release build is what all numbers refer to at
    O3 except the engine probe, which ran the dev-profile test binary (expect ±20%).
- eta scale (user-facing): CLI eta/eta_out are WINDOW-MEAN rates — the engine applies
  ΔW = −eta/T·Σ_t L·e (e-prop Alg. 1 episode form). The mandated eta 0.01 / eta-out 0.004 at
  T=32 correspond to per-step 3.1e-4/1.25e-4.
- P5 review-fix wave (verified code-review findings, all with tests): (1) `learn_signal` wrote
  LJ j-major (`LJ[g]`, g = j·B + b) while `update_input`/`update_eprop` read it batch-major —
  only correct for batch = 1; now `LJ[state(j,b)] = b*n_hidden_total + j` (GPU test T12 proves
  the batch rows swap bit-exactly between two engines with swapped streams). (2) `encode_step`
  dispatched `deliver`/`integrate`/`traces` with the LAYER-0 x-extent, so any layer larger
  than hidden[0] advanced only a layer0-sized PREFIX of itself and the rest of its neurons
  stayed at their zero initial state forever on asymmetric topologies ([512,2048]:
  layer-1 neurons 512..2048 dead); now the x-extent covers the largest hidden layer (GPU test
  T13 pins nonzero deep-layer state and a layer-1 spike on [512,2048]). (3) `reset_state` zeroed the WHOLE BIASBUF incl. the learned
  bias prefix that read_model reads back (save-after-reset persisted zeros); now only the
  delbias region [n_out, n_out·(batch+1)) is cleared (GPU test T8b pins the bias across
  reset). (4) ParamsStatic.pad0 → `kappa_m` (membrane leak): the readout eligibility
  `e_out = κ·x1^{t-1} + z^t` was exact only when τ_m = τ_out = 20 ms; with κ_m ≡ α it is the
  post-update presyn trace for ANY τ_m (τ_m = 20 keeps bit-identical behaviour; readout
  integrator keeps its own κ). (5) FB matrix shape fixed from square hidden_total² to
  [readout × hidden_total] — the square shape read out of bounds (naga-clamped, silently
  wrong feedback) whenever readout > hidden_total; savefile bumped to VERSION 2 (header
  gains required `r_target`; v1 square-FB files rejected with a retrain/regenerate hint).
  (6) r_target is now persisted (live CLI training param, was hardcoded 10.0 on load) and
  converted Hz → per-step as r·dt_ms/1000 (the /1000 assumed dt = 1 ms). Savefile strictness:
  RFC 8259 leading-zero rejection, f32bits markers must be exactly 8 lowercase hex digits,
  save() rejects non-finite floats and writes atomically (.tmp + rename). Engine robustness:
  upload_model/Buffers::new validate all four section lengths, run_window_steps validates
  input-byte range and rejects learn=true without targets (stale-DELTA guard), staging sizes
  are checked with a 1 GiB guard. Map/poll hardening: map_async errors are captured into a
  typed GpuError (no more swallowed `|_| {}`) and UnmapGuard drop guards unmap stagings on
  every exit path (a failed map no longer poisons later map_async calls). Dispatch tightening:
  loss_delta gets exactly batch lanes and reduce_bias exactly n_out lanes (new
  dispatch_flat_1d; both kernels decode only lane0). Dead code removed (struct Neur,
  SlotStaging/WholeStaging/NeurStaging) and the module-wide dead_code allow replaced by
  item-scoped ones. Topology::validate now pins the byte-level contract
  (input == 256 && readout == 256).
- P6 chat mode (turn-based REPL in src/chat.rs, self-contained like run.rs — the ~40 REPL
  lines are re-implemented, NOT imported, so run stays byte-for-byte untouched):
  - DESIGN (stream semantics): one user message = one turn. The network LEARNS the user's
    own bytes only — a turn's message is fed as scored learn-window chunks (≤ window steps
    via Engine::run_window_steps), targets = the real next byte inside the message, the
    LAST user byte's target = b'\n' (the stream's real terminator, no invented labels). The
    scoring/tape/loss accounting runs regardless of the learn gate (frozen turns report
    predictions against real targets too, prefix `turn N in (frozen):`).
  - THE SEAM: after a scored feed, ONE frozen step of b'\n' (targets=None, learn=false)
    advances the state through the terminator; the seam's pred seeds the reply. The seam is
    never a learning window (its own successor — the bot's first byte — is unknowable when
    fed). The 1-byte-EOF-fragment turn feeds the final byte frozen the same way (no
    successor exists, no tape symbol) and seeds the reply from its pred.
  - REPLIES: frozen argmax continuation in gen.rs's loop shape — push the predicted byte,
    feed it back 1-step frozen, take the next pred; stop when the pushed byte was b'\n'
    (pushed and fed) or at MAX_REPLY_BYTES = 160 bytes (module const in chat.rs, doc
    commented, deliberately NOT a CLI flag: the reply surface stays uniform; an argmax
    chain that never resolves to b'\n' would loop forever otherwise). Printed as
    `bot: …` (lossy UTF-8 minus the terminator; `bot: (no bytes)` when empty) +
    `turn N out: R bytes (frozen argmax continuation)`, R including the terminator.
  - WHY NO ECHO/TRAIN-ON-REPLY LEARNING: training on the network's own generated bytes
    would make scoring self-fulfilling (the model is scored on predicting what it just
    produced, an accuracy that says nothing about the stream) and would REINFORCE
    attractors — repeated argmax bytes get higher logit targets, so a degenerate loop grows
    itself. Echo learning is excluded for the same reason: replies are never targets, only
    the user's bytes are. Honest caveat: on a byte-LM the "chat" is the INTERFACE — a
    reply is the network's learned byte distribution continued argmax-style (an abcabc…
    model replies with its learned continuation), NOT semantics.
  - LINE/TURN POLICIES (mirrored from run.rs, byte-exact read_until + CR strip + UTF-8
    gate for '/'): single-empty-line policy — an empty line is a legitimate 1-byte b'\n'
    feed (scored learn window with target b'\n' when learn on, printing its 1-byte tape
    line in the plain run format; frozen unscored feed when learn off, printing nothing and
    counted nowhere); an empty line is NOT a turn and gets no reply. EOF-final line without
    newline: the body is fed scored (targets within the body, last body byte targets the
    final byte), the final byte is fed frozen, and the turn IS counted (its reply still
    prints; no in-line when the body is empty — nothing scored).
  - BOOKKEEPING: turns/learned_turns/bytes/hits/loss_sum totals (/reset clears them);
    steps_trained is HOST-maintained (loaded base + scored user bytes fed while learn on;
    the seam and reply feeds are frozen and add no steps); autosave every autosave_k-th
    LEARNED turn, printed `autosave: {path} (turn {T})`, same save semantics as run's
    save_repl (fresh read_model, host steps_trained stamp, full state attach/strip per
    --state, cursor stays 0 — chat has no corpus cursor to continue). /stats line:
    `stats: turns T learned LT bytes U hits H acc A steps_trained S drift since reset L1 D`;
    /reset clears state + counters and re-baselines the drift (same as run); /save prints
    `saved: {path}`; final summary `chat done: turns T user bytes U hits H acc A`.
  - CLI WIRING (main.rs, additive): Mode::Chat ("chat" subcommand), `const CHAT_FLAGS:
    &[&str] = RUN_FLAGS;` — a const ALIAS (the same slice), so chat and run cannot drift;
    no new flags, no Flags/validate_flags changes; Cfg::Chat builds chat::ChatCfg (load/
    save/window/eta/eta_out/lambda_reg/learn/autosave_k/state) and calls chat::run_chat.
    `chat` REQUIRES --load: exit 2 from the new pre-dispatch mode-cfg usage pass
    (`cfg_usage_error` in real_main) with
    `chat requires --load model.lsnn (chat mode builds no fresh model; --hidden is
    train-only)` — classification: a chat session can NEVER start without a model, so the
    missing-model case is a usage error, not a runtime one (deviation from run/generate,
    whose identical wording stays inside dispatch at exit 1 — their classification is
    pinned by the existing suite). SplitError wording updated to "expected train, run,
    chat or generate"; USAGE gains the chat mode line, chat annotations on --save/
    --state/--learn/--autosave-k, a CHAT REPL COMMANDS section (same list as /help + the
    honesty note "Learning applies to USER input only (targets are the real next bytes).
    Replies are frozen argmax continuations of the network (never learning targets).") and
    the `lsnn chat --load model.lsnn` example. Banner extras in chat: save/learn/state
    lines + `reply: frozen argmax, max 160 bytes (learning on user input only)` +
    `commands: /help /save [path] /stats /reset /learn on|off /quit`.
  - TESTS added: src/tests.rs — mode_flagsets_match_contract now includes Mode::Chat; new
    chat_flagset_matches_run (same-slice + contents + train-only --steps/--batch rejected
    in chat + chat's own flags parse); run_help_contains_table extended (usage mentions
    chat + CHAT REPL COMMANDS + the chat example; USAGE_SHORT lists chat). tests/chat_e2e.rs
    (3 tests, cli_e2e conventions copied privately — BIN/temp_dir/run/run_in/skipped/
    train_fixture[16,16 window 8]/stats_steps_trained): k_chat_turns_and_stats (2 learn
    turns, turn in/out lines, bot lines, stats steps_trained >= 7, chat done), l_chat_
    requires_load_and_governance (bare chat exit 2 "chat requires --load"; chat --hidden
    exit 2 "not valid in chat mode"), m_chat_learn_off_frozen_turn (/learn off; the two
    /stats lines show EQUAL steps_trained — a frozen turn adds no steps — while a frozen
    `bot:` reply still prints). all GPU-touching tests soft-skip on "no suitable GPU
    adapter" (same conjunction) and really run on the AMD 9070 XT dev box.
