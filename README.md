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

# frozen generation (--temperature 0 argmax; >0 softmax sampling with --seed)
./target/release/lsnn generate --load model.lsnn --prompt "Once " --len 400
```

Useful flags: `--batch B` (1–32 independent streams sharing weights),
`--window T` (timesteps per GPU submission), `--alif-fraction`, `--beta`,
`--tau-a`, `--refrac`, `--r-target`, `--fb-scale`, `--lambda-reg`,
`--autosave-k`, `--allow-big` (layers > 2048), `--load`/`--save`.

**Learning-rate scale**: the engine applies `ΔW = −eta/T · Σ_t L·e` once per
window (e-prop Alg. 1 episode form), so `--eta`/`--eta-out` are window-MEAN
rates; the defaults (0.005/0.001) as well as 0.01/0.004 train stably at
`--window 32`.

## Savefile format

`*.lsnn` (little endian): magic `"LSNNMODL"`, u32 version = **2**, u32 JSON
header length, then the header JSON — topology (`input/hidden[]/readout`,
`dt_ms`, ALIF/tau/beta/gamma hyperparams, `r_target` and per-block
`{kind,rows,cols}` list) and meta (`steps_trained`, `eta`, `eta_out`,
`lambda_reg`, `batch`, `window`, `created`) — followed by four sections, each
`[u32 id][u32 count][f32…]`: `0` = packed weights in canonical block order
(input, per-layer recurrent/FF/FB, readout main + skip), `1` = dense readout
`Wout[k][j]` over all hidden neurons, `2` = readout bias, `3` = the fixed
random feedback matrix, row-major `[k][j]` with **`[readout][hidden_total]`**
shape (v2; version 1 stored it square in the hidden neurons and files of that
old format are rejected — retrain or regenerate the model). Strict loader
(schema, counts, duplicates, trailing bytes, non-finite floats); models load
onto ANY matching engine. Byte-level contract: `validate()` requires exactly
256 input channels and a 256-way readout.

## Tests

`cargo test` runs four suites (**138** tests after the P5 review wave: 45 unit
+ 38 CPU contract + 49 GPU contract + 6 CLI e2e):
CPU contract (rng streams + salts, topology packing/validate incl. 3-layer
asymmetric and u32-carry guard, byte-level 256-in/256-out validation pin,
savefile roundtrip incl. cross-topology loading and corrupt-file rejection,
`r_target` persistence, RFC 8259 leading-zero + `f32bits:` marker strictness,
atomic save, JSON f32 bit-exactness, flag/baseline unit tests), GPU contract
T3–T13 (determinism, frozen bit-identity, learning moves weights +
reproduces bit-exactly, save/load identity, batch equivalence, state
snapshot invariants incl. z∈{0,1}, ψ∈[0,γ/vth], partial windows, shader
drift guard, batch-major LJ rows (T12), per-layer dispatch on [512,2048]
(T13), learned-bias-preserving reset (T8b)) and CLI e2e (6 tests: train →
save → run REPL with learning → generate, mode-governance exit codes,
position-independent --help, no-model-file-without-save). Every GPU-touching test **soft-skips when no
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
  [1024,2048] engine learns ≈13 windows/s (32 steps each) with 80 MiB
  DELW+EPSA per batch element; the from_model guard refuses
  batch×synapses×8 B > 4 GiB.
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
- **Caveats**: byte-level only (no tokenisation/BPE); learning is
  demonstrated on small synthetic fixtures, not on large natural corpora;
  generated text may split multibyte characters at `--len` boundaries
  (printed as U+FFFD); deterministic runs rely on fixed-order reductions
  (no atomics) and are only bit-stable for identical command streams; the
  `RADV is not a conformant Vulkan implementation` warning is expected on
  AMD drivers and harmless.
