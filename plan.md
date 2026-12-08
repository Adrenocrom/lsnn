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
  learnable back-projection); H_last→readout + H1→readout skip. All dense f32.
- **Batching**: (a) *temporal*: one command encoder per window of T=32 steps containing all
  dispatches; readback staged once per window (MAP_READ staging sized once; MAP_READ may not be
  COPY_SRC — wgpu 30 rule). (b) *stream batch* B (--batch, default 1): independent streams share
  weights; per-batch ΔW staged then reduced via sum over b (no f32 atomics in WGSL).
  `run` mode: B=1, T=line bytes (online learning). Weights updated only in the reduce/apply pass.
- **Savefile** (`*.lsnn`): magic `LSNNMODL`, u32 version=2, u32 hdr_len, JSON header
  `{topology:{input,hidden[],readout,dt_ms,alif_fraction,refrac_steps,tau_m_ms,tau_a_ms,beta,
  gamma_pd,fb_scale,r_target,blocks:[{kind,rows,cols}]}, meta:{steps_trained,eta,eta_out,lambda_reg,batch,
  window,created}}`, then sections `[u32 id][u32 count][f32...]`:
  0=W(packed in block order) 1=Wout 2=bias 3=FB([readout][hidden_total] row-major). Loader rebuilds ANY topology from header.

## Module contracts
- `src/rng.rs`: `SplitMix64` seedable; `next_f32`, `gauss` (Box–Muller). No external crates.
- `src/topology.rs`:
  - `NeuronParams { tau_m_ms, tau_a_ms, beta, gamma_pd, alif_fraction, refrac_steps, r_target,
    lambda_reg, fb_scale }` + `Default` (paper values; defaults above).
  - `BlockKind { Input=0, Recurrent=1, FeedForward=2, Feedback=3, ReadoutMain=4, ReadoutSkip=5 }`
  - `Topology { input: u32(256), readout: u32(256), hidden: Vec<u32>, blocks: Vec<Block>, neuron:
    NeuronParams, dt_ms: f32 }`, `Block { kind, src_layer, dst_layer, rows, cols, w_off }`.
  - `Topology::from_hidden(&[usize], &NeuronParams) -> Result<Topology>` (≥2 hidden layers,
    each ≤ 2048 by default; `validate()`; warn > 2048 handled by CLI layer).
  - Packing helpers: `synapse_count()`, `block_table_bytes() -> Vec<u32>` (per block 2×vec4u:
    [kind, src_noff, dst_noff, cols | rows, w_off, 0, 0]; hidden neuron offsets only, input/readout
    excluded from NEUR state), `layer_table() -> Vec<f32>` per hidden layer [alpha, rho, v_th, gamma_pd]
    (vec4 per layer), `beta_mask() -> Vec<f32>` per hidden neuron, `fb_offsets()`, `out_shape()`.
- `src/savefile.rs`: `Model { topology, weights: Vec<f32> (packed, block order), wout, bias,
  fb: Vec<f32>, meta: Meta }`; `Model::save(&Path)`, `Model::load(&Path)` + validation errors.
  `Meta { steps_trained: u64, eta, eta_out, lambda_reg, batch, window, created: String }`.
- `src/gpu.rs`: `GpuCtx::new()` (pollster::block_on; HighPerformance; log adapter name; limits:
  max_storage_buffers_per_shader_stage ≥ 24). `Engine::new(topology, NeuronParams-hyper, batch,
  window)`; `Engine::upload_model(&Model)`, `read_model() -> Model`, `reset_state()`,
  `run_window(&mut self, bytes: &[u8 /*T*B*/], targets: Option<&[u8]>, learn: bool) -> WindowOut
  { losses: Vec<f32/*T*B*/, pred: Vec<u8/*T*B argmax*/> }`, `snapshot_state() -> Snapshot { neur,
  delta, y, x1in }` (for tests). Errors: hand-rolled `GpuError` (no anyhow).
- `src/shaders.wgsl` (single file, include_str!): entry points
  `zero_current, deliver_input, deliver, integrate, readout, loss_delta, learn_signal,
  trace_input, update_input, update_eprop, update_out, traces, reduce_apply, reduce_out,
  reduce_bias`. Workgroup 64. Details below.
- `src/train.rs`: corpus load (read_to_string → bytes; reject invalid UTF-8), window loop
  (B streams = strided slices), learn=true, log per window: step, loss mean, byte-accuracy,
  η, W-drift L1; periodic + final `Model::save` (--save default `model.lsnn`).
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
16 CUR (per hidden neuron/batch input current); 5 W; 6 DELW (per batch × synapse, W-packed); 7 EPSA
(per batch × synapse, W-packed); 8 LJ (per hidden neuron/batch); 9 DELTA (256/batch); 10 Y
(256/batch persistent); 11 WOUT (out_rows×256? layout [k out][j presyn hidden-last]); 12 DELWOUT
(batch × out-syn); 13 BIASBUF ([256 bias][256*batch delbias]); 18 X1IN (256/batch);
3→both STEPDATA+LOSS dyn offsets = t*256 in the same set_bind_group call.
Unbound staging: STAGE_Y (MAP_READ|COPY_DST, window*batch*256 f32), STAGE_LOSS (window*batch f32) —
sized ONCE at construction (predlm lesson: MAP_READ cannot be COPY_SRC; no regrow via migrate).
Per-step pass order (separate compute passes ⇒ ordering):
  P0 zero_current | deliver_input (gather W_in[j*256+cur_byte]) | deliver (kinds 1..3, reads
     z^{t-1} from NEUR)
  P1 integrate per hidden layer (writes z^t, psi^t, v, a, rate)
  P2 readout (kinds 4/5 accumulate Σ Wout·z^t, then y = kappa*y + sum; writes Y)
  P3 loss_delta (reads STEPDATA targets dyn slot; softmax; DELTA, LOSS[slot])
  P4 learn_signal per layer (LJ = Σ_k FB[k][j]*δ + lambda_reg*(r_target - rate_j) — SIGN: store
     `Cj = L_j - lambda_reg*(rate_j - r_target)`; update kernel uses ΔW = -eta * Cj * e)
  (learn=false ⇒ P4..P8 skipped entirely; δ/loss writes skipped in generate)
  P5 trace_input (X1IN = alpha_in*X1IN + onehot(cur_byte)) THEN update_input (kind-0 eligibility
     uses post-update X1IN: e = psi_h0[j]*X1IN[cur]) + update_eprop per hidden block (kinds 1..3:
     e from PRE-update NEUR.x1, psi^t, EPSA; writes DELW; updates EPSA in place)
  P6 update_out (DELWOUT[b,s] = δ[b,k]*x1_last? x1 via NEUR.x1 pre-update is x1^{t-1} ✓) 
  P7 traces (NEUR.x1 = alpha*x1 + z^t)
  P8 reduce_apply (W[s] -= eta*Σ_b DELW; clamp |ΔW|≤0.05, |W|≤8) + reduce_out + reduce_bias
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
  len bytes.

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
- Determinism: no atomics on weights; per-batch reduction is fixed-order loop ⇒ reproducible.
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
  vec4. Verified on [48,32]: syn_total = 39264 (= ReadoutSkip.w_off + 256·48).
- P2 deviation (WGSL): `integrate` clamps the tent pseudo-derivative at 1.0
  (`psi = gamma/v_th * max(0.0, 1.0 − |V0−A|/v_th)`, tent zero-region at |V0−A| ≥ v_th); snapshot
  invariant is psi ∈ [0, 0.3+1e-6] or == 0. `loss_delta` treats targets ≥ n_out (NO_TARGET =
  0xFFFF_FFFF) as no-target (LOSS = 0, DELTA untouched) and the dynamic-offset 256 B slot carries
  DELTA for batch B ≤ 64.
- P2 deviation (WGSL): `traces` seeds the kind-0 EPSA slot (`EPSA[b*syn_total()] = 0.0`, lane
  (0,0,b)) so EPSA's input-block entry stays 0.0 and frozen windows are stateless across previous
  learn windows (`update_input`'s eps term is identically zero anyway).
- P2 deviation (gpu.rs): `Buffers::new` sizes every scalar buffer in BYTES (f32 = 4 B, Neur = 32 B)
  — the original passed element counts (e.g. DELW 4 KiB instead of 153 KiB on [48,32]) and
  crashed/reset OOB. Freshly allocated storage is zero-filled via chunked `queue.write_buffer`
  (Vulkan memory is uninitialized and NEUR.z/EPSA/DELW/LOSS/Y are READ before their first write;
  wgpu 30 `BufferViewMut` offers no slice/fill API for a mapped_at_creation fill).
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
  DELW+EPSA = batch×syn×2 f32 = 80 MiB per batch element at this size (B=1); the
  from_model guard (batch×syn×8 B > 4 GiB ⇒ error) allows B=32 at 1024,2048: 2.56 GiB fits;
  4 GiB would hit at syn ≥ 33.5 M (or B=40 at 1024,2048).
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
