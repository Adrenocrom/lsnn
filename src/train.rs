//! P3 train mode + shared mode plumbing (banner, model build/load, drift).
//!
//! Corpus training streams the UTF-8 corpus through strided windows over a
//! RING: the corpus is treated as circular and every index is taken modulo
//! the corpus length `L`. Batch element `b` of window step `t` reads
//! `corpus[(pos0 + b + t*B) % L]` and predicts
//! `corpus[(pos0 + b + (t+1)*B) % L]`; `pos0` advances by `window*B` per
//! window. Consecutive windows tile the ring seamlessly: window k's targets
//! cover the positions `[pos0+B, pos0+(T+1)*B) mod L` and window k+1's
//! first target continues exactly at window k's last target offset, so the
//! stream is one continuous walk over the repeating corpus while the
//! network state carries across windows (no reset). ANY non-empty UTF-8
//! corpus trains, whatever `--window`/`--batch` (a 1-byte corpus is a valid
//! ring) — there is no wrap-to-0 special case and no too-small-corpus
//! refusal. When the ring is smaller than one window span (`(T+1)*B`
//! bytes), a single window wraps the ring and revisits positions: a
//! one-time informational notice says the corpus repeats (ring wrap-around)
//! and the printed loss/byte-accuracy metrics count each corpus position
//! once per window (first presentation — the network still learns from
//! every presentation).
//!
//! Every window is ONE learn=true GPU submission; the log line (first +
//! every 25th window) reports loss, byte-accuracy and weight drift.
//!
//! The `windows == 0` epilogue ("nothing trained -- model not saved") is
//! kept as the `--steps 0`-class honesty safety net. Under current ring
//! addressing every requested window always runs, so it is defensive dead
//! code — it fires only if a future change reintroduces runs with zero
//! training windows.
//!
//! The helpers `print_banner` / `load_or_build_model` / `param_drift_l1` are
//! shared with `run.rs` / `gen.rs` so all three modes emit identical header
//! lines and identical `--load`/`--hidden` wiring (plan.md main.rs contract:
//! `--load` → `Model::load`, else `Model::new_random(topology, seed, meta)`).
//!
//! FULL NETWORK STATE: the engine's persistent recurrent/adaptive buffers
//! (NEUR membrane/adaptation/trace/refractory, the readout integrator, the
//! input trace and the slow adaptive eligibility) travel with the model
//! file (`--state on`, the default). A reload is then a WARM start instead
//! of a cold boot. The train mode also persists the CORPUS CURSOR (the ring
//! position of the next window) with the state, so a resumed training run
//! continues at the same corpus position instead of restarting at 0.
//!
//! P7 B1 — IN-TRAINING RANDOMIZED RESETS + BURN-IN MASKING: state leakage
//! across trials. Training historically NEVER reset the network state
//! between windows; the early steps after a cold/truncated start train on
//! noise from stale recurrent state and poison the weights (ideas.md
//! diagnosis). Two flags make state resets explicit and their warm-up
//! harmless:
//!
//! * `--reset-every K` (+ optional `--reset-jitter J`, J < K): every K-th
//!   window (counted between resets; deterministic `SplitMix64` ±J jitter
//!   drawn from the TRAINING rng stream) the engine's full state is
//!   `reset_state()`-ed COLD and the drift baseline is re-snapshotted right
//!   after (the model weights did not move during the reset, but the old
//!   baseline predates the reset — run.rs/chat.rs `/reset` convention:
//!   drift measures from the post-reset snapshot), THEN the next window
//!   runs fully normally. Corrupting neither the corpus cursor nor the
//!   window counters: the ring advances through reset windows exactly like
//!   through any other window.
//! * `--burn-in B`: the FIRST `min(B, T)` STEPS of a reset window run as
//!   NO_TARGET (`Engine::run_burnin_window`): the bytes still feed the
//!   engine (the ring cursor advances through burn-in), loss contribution
//!   is 0 and DELTA stays untouched (hence every TARGET-ERROR e-prop
//!   gradient is 0; the rate-regularizer term stays live and the
//!   eligibility traces still integrate — pinned by T19 (iii)). The
//!   RE-BASELINE ORDER is
//!   fixed: reset_state() FIRST, then the fresh `read_model()` drift
//!   baseline, then the window — documented in plan.md "GPU layout".
//!   `--burn-in` alone (no `--reset-every`) applies to NO window (there is
//!   no reset) and is an ACCEPTED NO-OP: parse/validate it like `--seed`,
//!   never error a valid integer (see the flag-governance note below the
//!   main.rs table).
//!
//! Burn-in applies ONLY to the RESET window itself: the clear runs at the
//! top of that window's iteration, immediately before the window executes,
//! so the masked prefix and the reset share the SAME window index; every
//! other window keeps the plain full-target behaviour, so default flags
//! keep the training trajectory bit-identical to the pre-P7 engine.
//!
//! P7 B4 — READOUT DOMINANCE INSTRUMENTATION (always on, no flag): the
//! end-of-run summary gains an init-relative drift block answering
//! ideas.md's "Weight Change (ΔW)" diagnostic row — how far each learned
//! parameter family (packed W, readout WOUT, readout BIAS, hidden HBIAS)
//! moved from the model AS LOADED/BUILT at startup, as
//! `rel_L1 = L1(cur − init) / L1(init)` (plus the absolute L1). A W-family
//! rel_L1 < 1% (ideas.md: "< 1–5% change") means the recurrent weights
//! barely moved and the readout is likely doing all the work ("reservoir
//! regime") — a DIAGNOSTIC verdict, never an error (exit code stays 0).
//! The metric is deliberately separate from the `win N ... drift L1`
//! RECENT-drift print above: that one is re-baselined after every
//! in-training state reset (`--reset-every`, the run/chat /reset
//! convention) and answers "how much moved recently", while the B4 pin
//! never moves during the run (see `init_snapshot` in `run_train`, the
//! `drift_stats` / `reservoir_verdict` helpers below `param_drift_l1` and
//! the in-run_train summary block before the final `Model::save`).
//!
//! KP-TRAP FIX (task.md "Source fixes"): the per-window eval rows now also
//! print the readout WOUT's absolute L1 mass as a TRAILING `wout` column —
//! a silently decaying readout (the kp trap) was invisible in the
//! W-dominated COMBINED drift column and is now visible per window, the
//! same diagnostic the end-of-run block's `init drift WOUT: l1` endpoint
//! record already gives for the run as a whole (no duplicate
//! train-done summary line for it). The drift VALUE's text moved to the
//! mixed format of `format_drift_l1` so sub-display-precision motion no
//! longer collapses into `0.0000`; the `loss`/`acc` columns stay
//! byte-compatible with run_experiments.sh's escape-gate parsers
//! (`extract_loss_hits`/`extract_acc_hits`, awk fields $4/$6).

use crate::gpu::{Engine, OptimCfg, StepKind};
use crate::rng::{salt, SplitMix64};
use crate::savefile::{Meta, Model, WoutInit};
use crate::topology::{NeuronParams, Topology};
use std::path::{Path, PathBuf};

/// PRNG salt for the P7 in-training reset schedule (`SALT_*` convention of
/// savefile.rs: `SplitMix64::new(salt(seed, SALT_RESET))`). The P7 B2 state
/// noise uses salt `SALT_NOISE` = 0x5EED_0006 of the same registry (rng.rs).
const SALT_RESET: u64 = 0x5EED_0005;

/// CLI wiring for `lsnn train` (see main.rs flag defaults).
pub struct TrainCfg {
    pub source: PathBuf,
    pub load: Option<PathBuf>,
    pub save: PathBuf,
    pub hidden: Option<Vec<usize>>,
    pub allow_big: bool,
    pub neuron: NeuronParams,
    pub batch: u32,
    pub window: u32,
    /// Number of training windows.
    pub steps: u32,
    pub eta: f32,
    pub eta_out: f32,
    /// `--eta-bias` (train): the readout-bias learning rate. `None` =
    /// NOT GIVEN — the effective rate falls back to `eta_out` (the
    /// bit-identical pre-flag behaviour); `Some(v)` overrides the bias rate
    /// only (WOUT keeps `eta_out`). The resolved effective value is stamped
    /// into the model meta (`Meta::eta_bias`) so save/load resumes it.
    pub eta_bias: Option<f32>,
    /// `--l2-wout <rate>` (train): the DECOUPLED weight-decay rate on the
    /// readout WOUT only (AdamW-style: `w ← w · (1 − k)` AFTER the WOUT
    /// update, applied once per learn step of the window with
    /// k = clamp((eta_out/T)·rate, 0, 0.5) per step — the per-window
    /// compound of the T per-step shrinks ≈ 1 − eta_out·rate is the
    /// window-count-invariant dose — NOT routed through the gradient,
    /// where Adam's per-coordinate
    /// normalization would rescale the term away). `None` = NOT GIVEN —
    /// the effective rate is 0.0 (DECAY OFF, the bit-identical pre-flag
    /// behaviour; WOUT mass stays unbounded as before). The resolved
    /// effective value is stamped into the model meta (`Meta::l2_wout`)
    /// so save/load resumes it (sentinel 0.0 = unset on old files).
    pub l2_wout: Option<f32>,
    /// `--reset-rates` (train, default all-None = the bit-identical
    /// pre-flag behaviour): CLI-priority override of the LOADED model's
    /// persisted schedule rates. `None` fields leave the stored values
    /// authoritative (the eta/eta_out/lambda_reg plain-cfg values ride
    /// alongside untouched — they are read here ONLY as the sentinel
    /// fills' fallback data); `Some(v)` fields override the loaded value
    /// (validated at the flag layer: requires `--load`; explicitly-passed
    /// CLI 0.0 is a REAL zero, never sentinel-substituted). See
    /// [`RateReset`] for the full reset-set/exclusions contract.
    pub rate_reset: RateReset,
    pub lambda_reg: f32,
    pub seed: u64,
    /// Autosave interval in windows (0 = off).
    pub autosave_k: u32,
    /// Whether the FULL network state (recurrent + adaptive buffers) is
    /// written to the model file and restored from it. Off ⇒ the saved
    /// model carries no state and a reload is a cold boot.
    pub state: bool,
    /// P7 `--burn-in B`: NO_TARGET-mask the first `min(B, T)` BYTE groups
    /// of the in-training state-reset window itself (the clear runs at the
    /// top of that window's iteration, so the masked prefix and the reset
    /// share the SAME window index; 0 = no masking; B without
    /// --reset-every is an accepted no-op — nothing resets, so no window
    /// is ever a reset window).
    pub burn_in: u32,
    /// P7 `--reset-every K` (K >= 1): randomized in-training state reset
    /// every K windows (None = never reset — the pre-P7 behaviour).
    /// `--reset-every 0` is a hard usage ERROR at the flag layer
    /// (main.rs validate: "--reset-every must be >= 1, got 0" — a K of 0
    /// would fire every window/never, ill-defined; also a u64 underflow
    /// in the schedule's `next = k - 1`), NOT a schedule-math case; the
    /// reject mirrors --reset-jitter's >= 1 discipline (J < K).
    pub reset_every: Option<u32>,
    /// P7 `--reset-jitter J` (J < K): deterministic `SplitMix64` ±J jitter
    /// on the reset interval, drawn from the training rng stream (None = 0).
    pub reset_jitter: Option<u32>,
    /// P7 B2 `--noise-std S` (S >= 0, finite): per-step Gaussian current
    /// noise on the hidden neurons during training windows AND burn-in
    /// windows (the perturbation hits the dynamics regardless of target
    /// masking). 0.0 = off (the exact zero path, bit-identical to the
    /// legacy engine).
    pub noise_std: f32,
    /// `--init-wout <mode>` (default Gauss = the exact pre-flag behaviour):
    /// fresh-model READOUT WOUT init — gauss keeps the seeded random draws
    /// (bit-identical for every seed), zero starts the readout at all
    /// zeros (the saturated-softmax on-ramp; the dead zone is never
    /// reached by construction), small rescales the SAME gauss draws by
    /// 0.01. Applied ONLY on the fresh-build path (`--hidden`);
    /// a `--load`ed model keeps its file's WOUT (the flag is not
    /// persisted — schedule-flag class, like `--noise-std`). BIASES
    /// (readout BIAS, hidden HBIAS) are never affected.
    pub init_wout: WoutInit,
    /// P7 B3 `--learn-bias`: LEARN the per-hidden-neuron bias current
    /// I_bias while training (the buffer is always applied; learning off
    /// leaves it at whatever the model carries — zeros for fresh/legacy
    /// models). Default off: the training trajectory stays bit-identical
    /// to the pre-B3 engine (all-zero IBIAS ⇒ the `+ 0.0` add identity).
    pub learn_bias: bool,
    /// Part 2 (2.3) `--steps-per-byte K` (1..=16, `K <= window`; default 1
    /// = the pre-2.3 engine): each fed byte occupies K simulation steps —
    /// K−1 Frozen (held) steps + 1 Scored group-boundary step per byte;
    /// a burn-in byte's whole K-group is MaskedLearn (§D.1). NOT persisted
    /// in the savefile (train-schedule flag class, like `--noise-std`);
    /// the ring math (`pos0 += T·B`) is unchanged — windows are byte-
    /// windows as today. Default 1 keeps every path bit-identical
    /// (T25 (i)'s plumbing-identity pin).
    pub steps_per_byte: u32,
    /// 3.2/3.3 optimizer-plane configuration (the `--adam*`/`--kp*` CLI
    /// flags): the Adam adaptive-optimizer gate + hyperparameters and the
    /// Kolen–Pollack feedback-mirror gate + decay. Train-schedule flag
    /// class (like `--noise-std`/`--steps-per-byte`): NOT persisted in the
    /// savefile; the Adam moment buffers warm-RESTART (zeros) at every
    /// engine construction / model load. Default (all off) keeps every
    /// reduce kernel on its bit-identical legacy branch.
    pub optim: OptimCfg,
}

/// P7 B4: the PINNED INIT parameter snapshot — the learned-parameter
/// families of the model AS LOADED/BUILT at train startup, cloned once
/// before the model is moved into the engine (`Model` cannot be cheaply
/// cloned whole: the state blob can be tens of MB, so the four small f32
/// vectors the drift summary needs are cloned instead). Fields:
///
/// * `w` — the PACKED block-order weight buffer exactly as `read_model`
///   returns it: blocks in canonical order (Input, Recurrent, FF, FB,
///   ReadoutMain). All of it is compared (the readout block's entries
///   receive no DELW writes during learning, so they sit at init —
///   a property of the current engine, not of this struct; see the
///   update_input/update_eprop kind gates 0..3 in the WGSL).
/// * `wout` — the dense readout weights (dense over all hidden neurons).
/// * `bias` — the readout bias (readout entries; starts at all zeros).
/// * `hbias` — the P7 B3 learnable hidden bias (hidden_total entries;
///   starts at all zeros for fresh/legacy models).
struct InitSnapshot {
    w: Vec<f32>,
    wout: Vec<f32>,
    bias: Vec<f32>,
    hbias: Vec<f32>,
}

/// Train the network on the corpus file, logging/saving per cfg.
pub fn run_train(cfg: &TrainCfg) -> Result<(), String> {
    // read_to_string enforces UTF-8 — the model is byte-level but the corpus
    // contract is valid UTF-8 text (task plan "Bytes, not tokens").
    let text = match std::fs::read_to_string(&cfg.source) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            return Err(format!(
                "corpus {} is not valid UTF-8 (the corpus must be UTF-8 text)",
                cfg.source.display()
            ));
        }
        Err(e) => return Err(format!("reading corpus {}: {e}", cfg.source.display())),
    };
    let corpus = text.into_bytes();
    if corpus.is_empty() {
        return Err(format!("corpus {} is empty", cfg.source.display()));
    }

    let model = load_or_build_model(
        cfg.load.as_deref(),
        cfg.hidden.as_deref(),
        cfg.allow_big,
        cfg.neuron,
        cfg.seed,
        cfg.eta,
        cfg.eta_out,
        cfg.eta_bias,
        cfg.l2_wout,
        cfg.rate_reset,
        cfg.lambda_reg,
        cfg.batch,
        cfg.window,
        cfg.state,
        cfg.init_wout,
    )?;
    // ── P7 B4: the PINNED INIT snapshot ─────────────────────────────────
    //
    // Everything B4 measures is CPU side: the model AS LOADED/BUILT at
    // startup (before any training step) is the init reference of the
    // whole run. A single f32-clone of the model's learned parameter
    // families; the engine never sees or resets it. A fresh build's
    // weights come from `Model::new_random`'s per-buffer salted
    // `SplitMix64` streams (`SALT_WEIGHTS`/`SALT_WOUT`/`SALT_FB`,
    // `0x5EED_0001..0004`): init is DETERMINISTIC per `--seed`, and no
    // init draw or noise draw happens at build time — the B2 noise
    // payload is a per-WINDOW host upload (never touches the model).
    // The readout BIAS and the hidden HBIAS start at all zeros (determin-
    // istic zeros, no draws): for both families the relative measure is
    // undefined and their stats report the absolute norms (rel "n/a").
    //
    // INDEPENDENCE FROM THE B1 RESET RE-BASELINING (the two metrics
    // coexist): the in-training resets re-baseline only the RECENT-drift
    // baseline `drift_baseline` below (the `win N ... drift L1` metric).
    // This pin is captured ONCE and never overwritten for the whole run.
    let init_snapshot = InitSnapshot {
        w: model.weights.clone(),
        wout: model.wout.clone(),
        bias: model.bias.clone(),
        hbias: model.hbias.clone(),
    };
    let topo = model.topology.clone();
    let meta0 = model.meta.clone();
    let base_steps = meta0.steps_trained;
    // The training cursor of the loaded model (how many corpus bytes had
    // been fed when the state was captured) — read BEFORE the model is
    // consumed by the engine, because the engine takes the state blob out
    // of the model. `None` = the loaded model carries no state (a fresh
    // model, a v2 file, or `--state off`).
    let loaded_cursor = model.state.as_ref().map(|st| (st.cursor, st.corpus_len));
    let mut engine = Engine::from_model_cfg(
        model,
        cfg.batch,
        cfg.window,
        cfg.noise_std,
        cfg.seed,
        cfg.learn_bias,
        cfg.optim,
    )
    .map_err(|e| e.to_string())?;

    print_banner(
        "train",
        &engine,
        &topo,
        &meta0,
        cfg.window,
        cfg.batch,
        cfg.seed,
        &[
            format!(
                "source: {} ({} bytes) save: {}",
                cfg.source.display(),
                corpus.len(),
                cfg.save.display()
            ),
            state_line(engine.restored_streams()),
            // P7 B2: the noise line appears for every train run (0.0 = the
            // zero path) — the std is not persisted in the model, so the
            // line is the honest per-run statement of the perturbation.
            format!("noise: Gaussian current std {} (train+burn-in windows; 0 = off)", cfg.noise_std),
            // P7 B3: the bias-learn line mirrors the noise line's
            // always-state-the-schedule honesty: IBIAS is always applied,
            // only learning it is gated.
            format!(
                "bias: I_bias always applied ({}; learn gate --learn-bias)",
                if cfg.learn_bias { "learning on" } else { "learning off" }
            ),
            // --init-wout: the fresh-readout init mode. The flag rides the
            // FRESH-BUILD branch only — a `--load`ed model keeps its file's
            // WOUT (`wout_init` is discarded on the load arm) — so the
            // banner is the honest per-run statement: on the load path it
            // says `none` instead of echoing a mode that never applied
            // (the same not-lying standard `--reset-rates` governance set).
            // On the fresh path: gauss = the default seeded WOUT draw.
            format!(
                "init-wout: {}",
                if cfg.load.is_some() {
                    "none (load keeps the file's WOUT)".to_string()
                } else {
                    format!(
                        "{} (fresh-model readout init; gauss|zero|small)",
                        cfg.init_wout.as_str()
                    )
                }
            ),
            // Part 2 (2.3): the steps-per-byte schedule line (the flag is
            // never persisted in the model — the banner is the honest
            // per-run statement, exactly like the noise/bias lines).
            format!(
                "steps-per-byte: {} (each input byte held {} simulation steps; scored at the group boundary)",
                cfg.steps_per_byte,
                cfg.steps_per_byte
            ),
            // 3.2/3.3: the optimizer-plane line (the flags are never
            // persisted — the banner states the per-run optimizer honestly;
            // "sgd" = the legacy clamped-SGD path).
            {
                let opt = if cfg.optim.adam {
                    format!(
                        "adam(β1 {}, β2 {}, eps {})",
                        cfg.optim.adam_beta1, cfg.optim.adam_beta2, cfg.optim.adam_eps
                    )
                } else {
                    "sgd".to_string()
                };
                let kp = if cfg.optim.kp {
                    format!(" kp({})", cfg.optim.kp_decay)
                } else {
                    String::new()
                };
                format!(
                    "optimizer: {opt}{kp} (adam moments m=v=0 warm-restart on engine construction and model load -- NOT on save, NOT per window/step)"
                )
            },
        ],
    );

    let t = cfg.window as usize;
    let b = cfg.batch as usize;
    // Ring addressing makes every requested window trainable (any non-empty
    // corpus is a ring), so the loop always runs the full `--steps`.
    let steps = cfg.steps as u64;
    // ── P7 B1: the in-training reset + burn-in schedule ─────────────────
    //
    // `reset_at[i]` (a sorted Vec of window indices i, 0-based) holds the
    // window indices i AT WHICH the engine state is cleared — the clear
    // executes at the top of iteration i, right before window i runs, and
    // window i itself is the BURN-IN-eligible ("reset") window (its first
    // `min(B, T)` byte groups are MaskedLearn). Intervals are `K ± jitter`
    // with the jitter drawn from the training rng stream (one SplitMix64
    // seeded `salt(seed, SALT_RESET)`, ONE next_u64() draw per scheduled
    // interval — and ZERO draws when --reset-jitter is unset: the stream
    // is constructed but never advanced; deterministic in --seed exactly
    // like the frozen-sampling stream).
    let mut reset_at: Vec<u64> = Vec::new();
    if steps > 0 {
        if let Some(k) = cfg.reset_every {
            let k = k as u64;
            let mut r = SplitMix64::new(salt(cfg.seed, SALT_RESET));
            // Track the NEXT reset index walking the schedule forward
            // (skipping windows already past `steps`); each iteration draws
            // the jitter even when the reset lands beyond the last window
            // (the stream consumption stays flag-set-deterministic).
            let mut next = k - 1; // windows are 0-based: first reset (clear+mask) window is k-1
            while next < steps {
                reset_at.push(next);
                // Interval = K ± J (never < 1 window, never 0: K >= 1 and
                // J < K ⇒ the drawn interval is in [K-J, K+J], ≥ 1).
                let span = match cfg.reset_jitter {
                    Some(j) => {
                        let j = j as u64;
                        // One draw per reset, independent of the sign:
                        // a raw u64 in [0, 2J] shifted to [-J, +J].
                        let draw = (r.next_u64() % (2 * j + 1)) as i64;
                        (k as i64 + draw - j as i64).max(1) as u64
                    }
                    None => k,
                };
                // Checked arithmetic: a u64 schedule cannot overflow below
                // `steps` (<= 1e7 ≪ u64), but the add stays checked for
                // the pathological u64-sized K.
                next = match next.checked_add(span) {
                    Some(n) => n,
                    None => break,
                };
            }
        }
    }
    // Burn-in length for the reset windows: the clamp is LOCAL to the
    // kinds construction below (masked_steps = burn_bytes; the loop bounds
    // wtt < T) — `Engine::run_burnin_window`'s own min is reached only by
    // the legacy path, never by this kinds path.
    let burn = cfg.burn_in;
    // Part 2 (2.3): the burn-in mask is BYTE-granular — `min(B, T)` BYTE
    // groups of the reset window are MaskedLearn (§D.1: "the first
    // `masked_steps` byte groups become MaskedLearn"). At K = 1 this is
    // exactly the pre-2.3 per-step mask (`min(B, T)` masked steps).
    let burn_bytes = burn.min(cfg.window) as usize;
    // Window footprint: the highest corpus index touched by a window is
    // pos0 + T*B + B - 1 (the last byte's target is one batch row beyond
    // the window), so a window spans (T+1)*B consecutive corpus indices.
    // On the ring those indices are taken modulo L — a window whose span
    // exceeds L simply revisits positions after wrapping the ring, which
    // switches on the dedup metric accounting inside the loop (`dedup`).
    let win_span = (cfg.window as u64 + 1) * cfg.batch as u64;
    let corpus_len = corpus.len() as u64;
    let corpus_len_usize = corpus.len();
    // Ring smaller than one window span ⇒ dedup mode (see the metrics
    // accounting inside the loop).
    let dedup = win_span > corpus_len;
    // One-time informational notice (replaces both the old
    // smaller-than-a-window early-stop error and the old in-loop wrap
    // notice; there is no other notice): the corpus repeats ring-style and
    // every requested window still runs. Guarded by a bool, printed before
    // the loop — exactly once per session.
    let degenerate_notice = dedup;
    if degenerate_notice {
        println!(
            "train: corpus ({corpus_len} bytes) is shorter than one window span \
             ({win_span} = (window+1)*batch bytes) -- \
             training on the repeating corpus (wrap-around)"
        );
    }
    // Dedup bookkeeping, allocated ONLY in dedup mode (a corpus whose ring
    // holds at least one window span allocates nothing and keeps the
    // flat accounting): `seen[i]` marks corpus index `i` as already
    // presented in the CURRENT window, `touched` lists exactly the entries
    // that were set so the per-window reset is O(slots) — `seen.fill(false)`
    // would make a 10M-step run on a ~130 KB ring cost O(corpus_len) per
    // window instead of O(slots).
    let (mut seen, mut touched) = if dedup {
        (vec![false; corpus_len_usize], Vec::new())
    } else {
        (Vec::new(), Vec::new())
    };

    // Resume position: a loaded model that carries a training cursor
    // continues the corpus ring where the previous run stopped (the cursor
    // is the corpus position AFTER the last trained window). The cursor is
    // only trusted when it refers to the SAME corpus — a different corpus
    // length means the offset means nothing, so training restarts at 0.
    let mut pos0: u64 = 0;
    match loaded_cursor {
        Some((cursor, clen)) if cursor > 0 && clen == corpus_len => {
            pos0 = cursor;
            println!("train: resuming at corpus offset {cursor} (warm start)");
        }
        Some((cursor, clen)) if cursor > 0 => {
            // The saved cursor refers to a DIFFERENT corpus — the offset
            // means nothing here, so the run starts from the beginning.
            println!(
                "train: corpus changed (state cursor ignored — saved corpus \
                 {clen} bytes, current {corpus_len} bytes) — starting from \
                 offset 0"
            );
        }
        Some(_) => {
            // A state without a cursor (e.g. a model saved by run mode):
            // nothing to resume from, start at the beginning.
            println!("train: no training cursor in the loaded state — starting from offset 0");
        }
        None => {
            // No state at all (fresh model, v2 file, `--state off`): the run
            // starts cold at offset 0 — no notice needed.
        }
    }
    let mut tot_loss = 0.0f64;
    let mut tot_slots: u64 = 0;
    let mut tot_hits: u64 = 0;
    let mut windows: u64 = 0;
    let mut trained_added: u64 = 0;
    // Circular (ring) corpus streaming: `pos0` stays an u64 that advances by
    // T*B per window exactly as before; the per-window ring base is
    // `(pos0 % L)` (see the loop body). No modulo is applied to `pos0`
    // itself and none is needed for overflow: steps·T·B ≤ 1e7 · 4097 · 32
    // ≈ 1.3e12, far below the u64 range. The ring removes both special
    // cases of the old streaming (the wrap-to-0 branch and the
    // too-small-corpus refusal): consecutive windows tile the ring, so
    // window k's targets `[pos0+B, pos0+(T+1)*B) mod L` are followed
    // exactly by window k+1's targets starting at the same offset, and the
    // network state carries over — no `engine.reset_state()` here on
    // purpose, matching how `run` REPL lines keep continuous streaming
    // context.
    // Drift readback throttle (review fix): read_model used to run TWICE per
    // window on the hot path even though drift is only PRINTED on logged
    // windows (first + every 25th). Now the before/after readback pair
    // exists only around logged windows, and the previous logged window's
    // after-model is REUSED as the next logged window's before-model (so a
    // logged window still compares two full model snapshots, at 1 fresh
    // readback each beyond the first).
    // MEANING of the printed drift: for logged window i it is the mean
    // |Δ| over the windows since the previous logged line (for the FIRST
    // logged window, its own single-window drift) — not the drift of that
    // window alone. Unlogged windows are simply never read back.
    // P7 B1 (reset re-baselining, unchanged): an in-training reset stores a
    // fresh post-reset snapshot HERE, so the `win N ... drift L1` metric
    // measures movement since the LAST RESET or logged window. The B4 INIT
    // pin above is a different, run-long metric — reset_state() moves no
    // weights, so a per-reset re-baseline only shifts the recent window,
    // never the init reference (the pin is not re-baselined by design).
    let mut drift_baseline: Option<Model> = None;

    // ── Part 2 (2.3) K-steps-per-byte constants ─────────────────────────
    //
    // `bytes_per_call = window / K` (floor, ≥ 1 — the CLI guarantees
    // `K ≤ window`), `steps_per_call = bytes_per_call · K ≤ window`: the
    // engine CALL is chunked so no call exceeds the window grid. At K = 1
    // this is exactly ONE call per window (bytes_per_call = T) — the
    // command streams, the noise substream cadence and the slot usage stay
    // bit-identical to the pre-2.3 engine (D.2(5); T25 (i) pins it).
    let k_steps = cfg.steps_per_byte.max(1);
    let bytes_per_call = (cfg.window / k_steps).max(1) as usize;

    for i in 0..steps {
        // ── P7 B1 reset point ────────────────────────────────────────────
        // A reset happens right BEFORE window `i` runs when `reset_at`
        // contains `i` (the schedule stores the at-window indices), so
        // window `i` is the burn-in-eligible reset window and `reset_here`
        // (this same predicate) also keys the burn-in mask below — masking
        // and reset MUST share the same index. The RE-BASELINE ORDER is
        // fixed and documented in plan.md "GPU layout" (GPU-layout
        // "burn-in semantics" paragraph):
        //   1. `reset_state()` — the same call /reset uses in chat —
        //      zeroes NEUR/Y/X1IN/EPSA + the DELW/DELWOUT/delbias scratch
        //      AND (P7) DELTA: a masked no-target step leaves DELTA
        //      untouched, so a stale DELTA from the previous window's last
        //      real step would re-teach that error via update_out →
        //      reduce_out/reduce_bias on the masked prefix (the reset makes
        //      the cold error state complete).
        //   2. `read_model()` — the drift baseline re-snapshot, exactly as
        //      train startup does before its first window and run.rs /
        //      chat.rs /reset do after their reset. (The reset never moves
        //      weights, but the previous baseline predates the reset —
        //      the loss/learn math must measure from the post-reset
        //      snapshot.)
        //   3. the window runs (burn-in-masked when configured).
        // Exactly ONE baseline per reset, BEFORE the window steps; the
        // engine computes no loss/DELTA math in between.
        let reset_here = reset_at.binary_search(&i).is_ok();
        if reset_here {
            engine.reset_state();
            match engine.read_model() {
                Ok(m) => drift_baseline = Some(m),
                Err(e) => println!("drift baseline unavailable: {e}"),
            }
            println!("reset: network state cleared (before window {} of {})", i, steps);
        }
        // Ring addressing: every corpus index in this window is taken
        // modulo L starting from `pos0` — reads that run past the corpus
        // end continue seamlessly at the ring start (the corpus repeats).
        let base = (pos0 % corpus_len) as usize;
        let mut bytes = vec![0u8; t * b];
        let mut targets = vec![0u8; t * b];
        for tt in 0..t {
            for bb in 0..b {
                bytes[tt * b + bb] = corpus[(base + bb + tt * b) % corpus_len_usize];
                targets[tt * b + bb] = corpus[(base + bb + (tt + 1) * b) % corpus_len_usize];
            }
        }
        // Readbacks happen ONLY on logged windows (first + every 25th):
        // `drift_baseline` carries the previous logged window's after-model.
        // P7: a reset just re-established `drift_baseline` (ordering step 2),
        // so a logged reset window keeps that fresh baseline and skips its
        // own extra pre-window readback — one baseline per reset exactly.
        let logged = i == 0 || (i + 1) % 25 == 0;
        if logged && drift_baseline.is_none() {
            drift_baseline = Some(engine.read_model().map_err(|e| e.to_string())?);
        }
        // The window itself: burn-in masking applies ONLY to the reset
        // window — the mask predicate keys the SAME index the reset does
        // (`reset_here`: `reset_at` contains i — the clear runs at the top
        // of iteration i, right before this window). The two MUST share
        // the same index: the old `i − 1` keying trained the reset window
        // fully-scored COLD (mask missed it) and then let window r+1's
        // MaskedLearn prefix re-teach the previous window's last scored
        // DELTA (the NO_TARGET masked steps leave DELTA stale-by-one
        // instead of post-reset-cold — only `reset_state()` at the reset
        // event itself clears DELTA). (2.3: burn-in composes at
        // BYTE-GROUP granularity per §D.1 — the first `min(B, T)` BYTE
        // groups are MaskedLearn, exactly the old min(B, T)-steps
        // masked-prefix semantics at K-group granularity.)
        // The mask clamps to the window length T here; the clamp is LOCAL
        // to the kinds construction (masked_steps = burn_bytes; the loop
        // bounds wtt < T) — `Engine::run_burnin_window`'s own min(B, T) of
        // the plan contract is reached only by the legacy path, never by
        // this kinds path (clamping locally keeps the slot accounting
        // below exact).
        //
        // 2.3 chunking (§D.2(5)): the window's T bytes are split into
        // `ceil(T / bytes_per_call)` engine calls, each carrying
        // `bytes_per_call` byte groups expanded to `steps_per_call`
        // simulation steps (expand_steps_per_byte per stream, batch-major
        // interleave exactly like the fill loop above; one
        // `run_window_steps_kinds`/`run_burnin_window`-kinds call per
        // chunk). At K = 1 this degenerates to ONE call = the old
        // `run_window`/`run_burnin_window` with kind vectors of all-
        // Scored / MaskedLearn-prefix — the byte-identical plumbing
        // T25 (i) pins (`expand_steps_per_byte` at K=1 is the identity).
        let masked_steps = if reset_here {
            burn_bytes
        } else {
            0usize
        };
        let mut losses_all: Vec<f32> = Vec::with_capacity(t * b);
        let mut pred_all: Vec<u8> = Vec::with_capacity(t * b);
        {
            let mut call_start = 0usize;
            while call_start < t {
                let n_bytes = bytes_per_call.min(t - call_start);
                // PHASE-MAJOR expansion (2.3): engine step `ts` of the call
                // is byte group `ts / K`, phase `ts % K` — the step's WHOLE
                // batch row carries every stream's byte of that group, so
                // ONE kind per step (§D.2(2): len == steps, one kind covers
                // the row) applies uniformly to all streams. The expanded
                // row keeps the legacy batch-major interleave in the sense
                // that matters at K = 1 (slot ts·B + b = byte(ts, b)) and
                // the held-step repeat contract of §D.2(4) (each of the K
                // steps of group m carries the group byte in the cur
                // column). (A naïve per-stream group-first emission would
                // mix phases across streams within one engine step at
                // B > 1 — no per-step kind could then describe the row.)
                let k_us = k_steps as usize;
                let steps_call = n_bytes * k_us;
                let mut exp_bytes = Vec::with_capacity(steps_call * b);
                let mut exp_targets = Vec::with_capacity(steps_call * b);
                let mut kinds: Vec<StepKind> = Vec::with_capacity(steps_call);
                for ts in 0..(n_bytes * k_us) {
                    let group = ts / k_us;
                    let boundary = ts % k_us == k_us - 1;
                    let wtt = call_start + group; // window byte-slot index
                    // FIX-M2 (T28): the burn-in kinds patch is gated to the
                    // RESET window exactly as the pre-2.3 loop was
                    // (`if masked_steps > 0 { run_burnin_window(...,
                    // masked_steps) } else { run_window(...) }`): masked_steps
                    // == burn_bytes on a reset window and 0 elsewhere, so
                    // `wtt < masked_steps` reproduces the legacy per-window
                    // mask shape — `wtt < burn_bytes` (the pre-fix text)
                    // leaked the mask into EVERY window whenever
                    // --burn-in > 0 (breaking the K=1 legacy trajectory for
                    // burn-in runs; pinned byte-level no-op by T28's
                    // burn-without-reset arm).
                    let mask_group = wtt < masked_steps;
                    kinds.push(if mask_group {
                        // Burn-in composition (§D.1): the whole K-group of a
                        // burn-in byte is MaskedLearn (learn passes + the
                        // sentinel on ALL K steps — ×K the pre-2.3 masked-
                        // step semantics, deterministic, T17(v)/T19-pinned).
                        StepKind::MaskedLearn
                    } else if boundary {
                        StepKind::Scored
                    } else {
                        StepKind::Frozen
                    });
                    for bb in 0..b {
                        // Held steps repeat the group byte in the cur column
                        // (§D.2(4)); the targets slice carries the real
                        // target byte at the boundary step and an INERT
                        // in-range group byte elsewhere (learn-path Frozen
                        // steps upload the sentinel regardless — §D.2(4) —
                        // and MaskedLearn slots likewise; the entries exist
                        // for the engine's length/range validation only).
                        let byte = bytes[wtt * b + bb];
                        exp_bytes.push(byte);
                        exp_targets.push(if boundary {
                            targets[wtt * b + bb]
                        } else {
                            byte
                        });
                    }
                }
                debug_assert_eq!(exp_bytes.len(), steps_call * b);
                debug_assert_eq!(kinds.len(), steps_call);
                debug_assert_eq!(exp_targets.len(), steps_call * b);
                // ONE kinded engine call per chunk: the kinds vector fully
                // encodes the semantics (Scored boundaries, Frozen held
                // steps, MaskedLearn burn-in groups) — the masked/plain
                // branch of the pre-2.3 loop collapses into it (§D.4: "one
                // encode_window(.., Some(&kinds))-level call"; burn-in is
                // the per-group kinds patch above). `steps` =
                // n_bytes·K ≤ window (the CLI caps K ≤ window and
                // bytes_per_call = window/K floor).
                let out = engine
                    .run_window_steps_kinds(
                        &exp_bytes,
                        Some(&exp_targets),
                        true,
                        &kinds,
                        steps_call as u32,
                    )
                    .map_err(|e| e.to_string())?;
                debug_assert_eq!(out.losses.len(), steps_call * b);
                // Map the call's boundary slots back to window slots:
                // window byte slot (wtt, bb)'s scored loss lives at the
                // group's BOUNDARY step, stream-row slot
                // (group·K + K−1)·B + bb (held steps are not scored).
                for group in 0..n_bytes {
                    let engine_slot =
                        (group * k_us + k_us - 1) * b;
                    for bb in 0..b {
                        losses_all.push(out.losses[engine_slot + bb]);
                        pred_all.push(out.pred[engine_slot + bb]);
                    }
                }
                call_start += n_bytes;
            }
        }
        // The window outputs in the LEGACY slot view (window byte-slot
        // layout, exactly the pre-2.3 shapes): held steps are not scored
        // and appear nowhere in the metrics (per-byte semantics, §D.4).
        let out_losses = losses_all;
        let out_preds = pred_all;
        // Drift meaning (see the throttle comment above the loop): the mean
        // |Δ| between this logged window's after-model and the baseline in
        // `drift_baseline` (the previous logged window's after-model, or the
        // fresh post-reset snapshot). Computed BEFORE `drift_baseline` is
        // overwritten below.
        let mut drift = 0.0f32;
        // KP-TRAP FIX (task.md "Source fixes" bullet 1): the absolute L1 norm
        // of the readout WOUT matrix, printed on every logged window as the
        // row's TRAILING `wout` column. A decaying/killed readout is
        // invisible in the COMBINED drift column — that column is W-dominated
        // (W 90.06% + WOUT 20.0% + bias 0.02% of the learnable floats) and
        // reads sub-print-precision long before every family is still
        // (task.md standing correction; sub-resolution motion now prints in
        // scientific notation, see `format_drift_l1`) — while this column
        // reports the readout's actual mass window-over-window: the kp
        // collapse reads as `wout` sagging toward 0.0000 exactly (zero
        // displays as zero, never as "below precision"). Derived from the
        // SAME `after` snapshot the drift metric already read back —
        // `read_model()` returns the whole `Model` including `wout`, so no
        // second GPU readback is added.
        let mut wout_l1: f64 = 0.0;
        if logged {
            let after = engine.read_model().map_err(|e| e.to_string())?;
            if let Some(prev) = &drift_baseline {
                drift = param_drift_l1(prev, &after);
            }
            wout_l1 = wout_l1_norm(&after.wout);
            drift_baseline = Some(after);
        }

        let n_slots = out_losses.len();
        let mut loss_sum = 0.0f64;
        let mut hits: usize = 0;
        // Slots counted ONCE for this window's per-window loss/acc: all
        // T*B in the flat path, the unique corpus positions in dedup mode.
        // P7: burn-in slots count NOWHERE — a masked BYTE GROUP contributes
        // loss
        // 0 / no hits by construction; counting its (always-missing)
        // targets would drag acc/loss toward meaningless "0 hits, 0 loss"
        // entries. The burn-in steps still advanced the ring + the state.
        let slots: usize;
        // ── Metrics accounting ──────────────────────────────────────────
        //
        // Normal corpora (`dedup == false`): the ring holds at least one
        // full window span, so every (tt, bb) slot maps to a DISTINCT
        // corpus position and the original flat-zip accounting below is
        // kept completely untouched (no per-slot index math, no
        // allocation, no behaviour change).
        //
        // P7 (both paths): slot `tt < masked_steps` is a BURN-IN step —
        // its loss is 0 by construction (the engine's NO_TARGET loss
        // column) and its target byte is NOT a scored prediction, so the
        // slot counts NOWHERE: not in the loss sum (contributes 0 anyway),
        // not in the hits, not in `slots`/`tot_slots`. The burn-in steps
        // still advanced the ring cursor and the engine state. A fully
        // masked window (B >= T on a reset window) contributes ZERO
        // slots: `slots == 0` is handled right after this block (metrics
        // are skipped + flagged for the log line) and `tot_slots` stays
        // honest (nothing was scored).
        //
        // Ring smaller than one window span (`dedup == true`): one window
        // presents some corpus positions MULTIPLE times (different ring
        // wraps). Metrics count each corpus position ONCE per window
        // (first presentation) for hits, loss sum and slots; the network
        // still learns from every presentation — all T*B slots were fed
        // to the engine above. Only the aggregates avoid double counting.
        if dedup {
            let mut unique = 0usize;
            for tt in 0..t {
                for bb in 0..b {
                    // Same ring math as the fill loop above for the target
                    // byte's corpus index.
                    let tidx = (base + bb + (tt + 1) * b) % corpus_len_usize;
                    if seen[tidx] {
                        continue; // repeat presentation inside this window
                    }
                    seen[tidx] = true;
                    touched.push(tidx);
                    let slot = tt * b + bb;
                    if tt < masked_steps {
                        continue; // P7: burn-in slot — not scored anywhere
                    }
                    loss_sum += out_losses[slot] as f64;
                    if out_preds[slot] == targets[slot] {
                        hits += 1;
                    }
                    unique += 1;
                    tot_slots += 1;
                }
            }
            slots = unique;
        } else {
            for (slot, &l) in out_losses.iter().enumerate() {
                if (slot / b) < masked_steps {
                    continue; // P7: burn-in slot — not scored anywhere
                }
                loss_sum += l as f64;
            }
            hits = out_preds
                .iter()
                .zip(targets.iter())
                .enumerate()
                .filter(|(slot, (p, tg))| (slot / b) >= masked_steps && p == tg)
                .count() as usize;
            slots = n_slots - masked_steps * b;
            tot_slots += slots as u64;
        }
        let (w_loss, w_acc) = if slots == 0 {
            // Fully masked window (B >= T burn-in): nothing was scored —
            // the metrics carry the honest all-zero/NaN-free placeholders
            // (a "0.000" class line for the log; the aggregate counters
            // are untouched).
            (0.0f32, 0.0f32)
        } else {
            ((loss_sum / slots as f64) as f32, hits as f32 / slots as f32)
        };
        // Drift meaning is now computed above (`drift` set only on logged
        // windows).
        tot_loss += loss_sum;
        tot_hits += hits as u64;
        windows += 1;
        // 2.3 (§D.4): steps_trained counts SCORED MACRO-STEPS (= BYTES),
        // matching chat's per-byte steps_trained convention — NOT raw sim
        // steps (one byte group = one scored boundary regardless of K).
        // MaskedLearn (burn-in) byte groups contribute NO scored byte, so
        // the reset window's masked prefix is subtracted (0 on every
        // non-reset window — unchanged behavior there).
        trained_added += cfg.window as u64 - masked_steps as u64;

        if i == 0 || (i + 1) % 25 == 0 {
            // `logged` recomputed here stays in lockstep with the readback
            // gate above (same predicate, same window index).
            debug_assert!(logged);
            // Eval-row format contract (run_experiments.sh:664-669 field map,
            // run_experiments.sh:716/722 awk gate parsers): `loss` is $4 and
            // `acc` is $6 — BYTE-COMPATIBLE positions, never reordered or
            // re-formatted. The drift value sits at $9 (after the `drift L1`
            // labels $7/$8) or later; it is NOT parsed by the gate, so its
            // textual shape may grow digits (`format_drift_l1` — the old
            // {:.4} collapsed sub-1e-4 motion into 0.0000, the "sub-print-
            // precision" problem, task.md "Source fixes" bullet 2). The
            // `wout` column ($10/$11) is a NEW TRAILING pair, appended after
            // every existing column — the documented safe extension point
            // ("appending a new trailing column after the current last
            // column is the safe approach").
            println!(
                "win {} loss {:.3} acc {:.3} drift L1 {} wout {:.4}",
                i + 1,
                w_loss,
                w_acc,
                format_drift_l1(drift),
                wout_l1
            );
        }
        if cfg.autosave_k > 0 && (i + 1) % cfg.autosave_k as u64 == 0 {
            // The autosave happens BEFORE the `pos0` increment below, so the
            // cursor stored with the state is the position AFTER the window
            // that just trained (the next window's start).
            let cursor = pos0 + (t * b) as u64;
            let total = save_fresh(
                &engine,
                base_steps,
                trained_added,
                &cfg.save,
                cfg.state,
                cursor,
                corpus_len,
            )?;
            println!("autosave: {} (win {}, steps_trained {})", cfg.save.display(), i + 1, total);
        }
        // Reset ONLY the entries `seen` in this window (never
        // `seen.fill(false)` — see the allocation note): after each window
        // the ring bookkeeping is cleared in O(slots) so the next window's
        // dedup starts from an all-false `seen`. First iteration: `touched`
        // is empty and this is a no-op.
        if dedup {
            for &idx in &touched {
                seen[idx] = false;
            }
            touched.clear();
        }
        pos0 += (t * b) as u64;
    }

    // Honesty epilogue (`--steps 0`-class safety net): saving a
    // never-trained model behind the user's back made zero-window runs LOOK
    // like training happened. `windows == 0` ⇒ no learn window ran ⇒ skip
    // the final save and print the honest line instead of "model saved:".
    // With ring addressing every requested window runs, so this is
    // defensive dead code under the current logic (kept per the module doc
    // as the safety net if zero-window runs ever return).
    let fin_loss = if tot_slots > 0 { (tot_loss / tot_slots as f64) as f32 } else { 0.0 };
    let fin_acc = if tot_slots > 0 { tot_hits as f32 / tot_slots as f32 } else { 0.0 };
    println!(
        "train done: windows {} bytes {} final loss {:.3} final acc {:.3}",
        windows, tot_slots, fin_loss, fin_acc
    );
    println!(
        "repeat-baseline acc {:.3} (always predicting the corpus majority byte)",
        repeat_baseline(&corpus)
    );
    // ── P7 B4: the end-of-run init-relative drift summary ───────────────
    //
    // Compact per-family block AFTER the summary lines, always printed for
    // a run with ≥ 1 training window (a steps-0 run would read all-zero
    // movement — nothing can have moved — so the block is skipped with the
    // plain "nothing trained" line instead). Readback count: ONE extra
    // `read_model()` per run (the final snapshot). Every family is
    // reported ABSOLUTE L1 plus the ideas.md RELATIVE measure
    // `rel_L1 = L1(cur − init) / L1(init)`; a family whose init is all
    // zeros (bias/hbias without learning) prints rel "n/a". NOT A LOG
    // SPAM: the per-window lines are unchanged; this block exists only in
    // the final summary. Diagnostic only — the verdict never fails the
    // run (exit code stays 0).
    if windows > 0 {
        let final_model = engine.read_model().map_err(|e| e.to_string())?;
        println!("init drift (vs pinned init, ideas.md readout-dominance check):");
        // Label hygiene (2026-12-17 re-attribution): the families are
        // READOUT bias ("OUTBIAS", always learned, its rate is --eta-bias's
        // domain) and the I_bias HIDDEN-bias tensor ("IBIAS", gated by
        // --learn-bias). The old labels ("BIAS"/"HBIAS") were routinely
        // misread as the other families; historical logs keep the old
        // spellings (runs/ is never rewritten).
        for (label, init, cur) in [
            ("W", &init_snapshot.w, &final_model.weights),
            ("WOUT", &init_snapshot.wout, &final_model.wout),
            ("OUTBIAS", &init_snapshot.bias, &final_model.bias),
            ("IBIAS", &init_snapshot.hbias, &final_model.hbias),
        ] {
            let st = drift_stats(init, cur);
            let rel = match st.rel_l1 {
                Some(r) => format!("{r:.4}"),
                None => "n/a".to_string(),
            };
            println!(
                "init drift {label}: l1 {:.4} rel_l1 {rel}",
                st.l1
            );
        }
        println!(
            "verdict: {}",
            reservoir_verdict(drift_stats(&init_snapshot.w, &final_model.weights).rel_l1)
        );
    }
    if windows == 0 {
        println!("nothing trained -- model not saved");
        return Ok(());
    }
    let total = save_fresh(
        &engine,
        base_steps,
        trained_added,
        &cfg.save,
        cfg.state,
        pos0,
        corpus_len,
    )?;
    println!(
        "model saved: {} (steps_trained {total})",
        cfg.save.display()
    );
    Ok(())
}

/// Read the model fresh from the engine and save it with the cumulative
/// `steps_trained` (loaded base + temporal steps added in this session).
///
/// When `state` is on, the engine's FULL NETWORK STATE (NEUR / Y / X1IN /
/// EPSA) is read back and attached to the model, so the saved file carries
/// the recurrent + adaptive buffers and a reload is a WARM start. The
/// training cursor (`cursor` = the corpus position of the NEXT window) and
/// the corpus length it refers to (`corpus_len`) are stamped onto the blob
/// AFTER the readback (the engine knows nothing about corpora and leaves
/// both at 0) — a later `train --load` resumes at that offset.
///
/// When `state` is off, the saved model carries NO state: a reload is a
/// cold boot (the old behaviour) and the file stays small.
fn save_fresh(
    engine: &Engine,
    base: u64,
    added: u64,
    path: &Path,
    state: bool,
    cursor: u64,
    corpus_len: u64,
) -> Result<u64, String> {
    let mut m = engine.read_model().map_err(|e| e.to_string())?;
    m.meta.steps_trained = base + added;
    if state {
        let mut blob = engine.read_state().map_err(|e| e.to_string())?;
        // The engine leaves the host-side training position at 0 — stamp it
        // here (the cursor is the corpus offset of the next window).
        blob.cursor = cursor;
        blob.corpus_len = corpus_len;
        m.state = Some(blob);
    } else {
        m.state = None;
    }
    m.save(path)?;
    Ok(m.meta.steps_trained)
}

/// Majority-byte frequency of the corpus: the honest baseline of the
/// trivial "always predict the most common byte" predictor.
pub fn repeat_baseline(corpus: &[u8]) -> f32 {
    let mut counts = [0u64; 256];
    for &byte in corpus {
        counts[byte as usize] += 1;
    }
    let max = counts.iter().max().copied().unwrap_or(0);
    if corpus.is_empty() {
        0.0
    } else {
        max as f32 / corpus.len() as f32
    }
}

/// Mean |after − before| over every learnable float (packed W, WOUT, bias;
/// the FB matrix is fixed random and changes never).
pub fn param_drift_l1(before: &Model, after: &Model) -> f32 {
    let mut sum = 0.0f64;
    let mut n = 0u64;
    let pairs = before
        .weights
        .iter()
        .zip(after.weights.iter())
        .chain(before.wout.iter().zip(after.wout.iter()))
        .chain(before.bias.iter().zip(after.bias.iter()));
    for (a, b) in pairs {
        sum += (a - b).abs() as f64;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        (sum / n as f64) as f32
    }
}

/// Absolute L1 norm (sum of |w| — the house convention, cf. the init-drift
/// block's per-family `l1` print) of the readout WOUT matrix.
///
/// Consumed by the per-window eval row's trailing `wout` column (the
/// kp-trap fix): a decaying/dead readout is invisible in the W-dominated
/// COMBINED drift column, but reads directly off this mass norm — exactly
/// the diagnostic the end-of-run block's `init drift WOUT: l1 X` endpoint
/// already gives, now per window (task.md "Source fixes" bullet 1).
///
/// f64 accumulation matching `param_drift_l1`/`drift_stats`: a ~1.3M-float
/// W family summed in f32 visibly loses low-order digits (the campaign's
/// l1 numbers, e.g. WOUT 2194.9/3000-window runs, need the precision).
pub fn wout_l1_norm(wout: &[f32]) -> f64 {
    wout.iter().map(|&w| (w as f64).abs()).sum()
}

/// Textual shape of the per-window `drift L1` value.
///
/// The old single `{:.4}` collapsed every sub-1e-4 (sub-display-precision)
/// motion into `0.0000`, which campaign bookkeeping repeatedly misread as
/// "weights frozen" (task.md "Source fixes" bullet 2 and the standing
/// t8/t9 RESULT corrections). Mixed format (the task.md-suggested shape):
/// below 9.9995e-4 print 3-digit scientific notation (still the same 3
/// mantissa digits at the same rounding, but NO precision floor — an exact
/// `0.0` prints `0.000e0`, visibly distinct from a real sub-1e-4 motion);
/// at and above it keep the historical `{:.4}` fixed-point so
/// previously-readable magnitudes are unchanged in text.
///
/// GATE-COMPATIBILITY: the run_experiments.sh escape gate
/// (extract_loss_hits :716 / extract_acc_hits :722) parses $4/$6 only —
/// the drift value's text may change shape freely.
///
/// Unit-pinned by `p9_format_drift_l1_exact_strings` (src/tests.rs); the
/// row-shape parse pin on a real run lives in tests/cli_e2e.rs
/// (`p_train_eval_row_wout_column_shape`).
pub fn format_drift_l1(v: f32) -> String {
    if v < 9.9995e-4 {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

// ── P7 B4: readout dominance instrumentation (drift vs the PINNED INIT) ────
//
// ideas.md's diagnosis: a training score can live in the recurrent/adaptive
// STATE (v, b/a potentials) rather than in the weights, which makes the score
// collapse on state resets/cold boots. Its diagnostic checklist contains the
// "Weight Change (ΔW)" test row: measure
// `‖W_rec_final − W_rec_init‖ / ‖W_rec_init‖`; if the recurrent weights
// "barely moved (< 1–5% change) while W^out changed a lot, W^out solved the
// task as a reservoir" (readout dominance; ideas.md fix #5's instrumentation
// half). train.rs already prints a RECENT drift (see `param_drift_l1`): it is
// re-baselined after every in-training state reset (P7 B1), so it answers
// "how much did the weights move since the last reset/logged window". B4 adds
// the drift-vs-INIT metric: every end-of-run summary compares each learned
// parameter family against the model AS LOADED/BUILT at startup — answering
// "did the recurrent weights move at all across the whole run, relative to
// their own initial scale". Both metrics coexist deliberately; the init pin
// never moves (see `init_snapshot` in `run_train` and the helpers below
// `param_drift_l1`).

/// ideas.md reservoir-regime threshold for the W family: rel_L1
/// (`‖cur − init‖₁ / ‖init‖₁`) below this value counts as "barely moved"
/// (the strict 1% end of ideas.md's "<1–5%" rule of thumb). Diagnostic
/// only: the verdict never changes the exit code.
pub const RESERVOIR_REL_L1: f32 = 0.01;
/// Upper end of ideas.md's "<1–5%" reservoir band: a W rel_L1 in
/// `[RESERVOIR_REL_L1, RESERVOIR_REL_L1_UPPER)` is reported as the softer
/// "inside ideas.md's 1–5% reservoir band" note instead of the verdict.
pub const RESERVOIR_REL_L1_UPPER: f32 = 0.05;

/// Per-family drift of the CURRENT parameters away from the PINNED INIT
/// (P7 B4; pure CPU math on host-side `Vec<f32>`s, testable without a GPU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftStats {
    /// L1 norm `Σ|cur − init|` over the family's values (f64 accumulation,
    /// f32 result like every other train.rs metric).
    pub l1: f32,
    /// L2 norm `sqrt(Σ (cur − init)²)` (the ideas.md double-bar norm).
    pub l2: f32,
    /// The ideas.md-interpretable RELATIVE measure
    /// `rel_L1 = L1(cur − init) / L1(init)` — how much of the family's own
    /// initial L1 mass moved. `None` iff `L1(init) == 0.0`: the relative
    /// measure is undefined there (a fresh readout BIAS and a never-learned
    /// HBIAS start at all zeros — deterministic zeros, no init draws), so
    /// such a family reports the absolute norms with rel_l1 marked "n/a".
    pub rel_l1: Option<f32>,
}

/// Compute [`DriftStats`] between the `init` and `cur` family slices.
///
/// Lengths are truncated to the shorter slice defensively: both call sites
/// pass same-length buffers (readback of one topology), so a mismatch can
/// only be a programming error and is never silently widened.
pub fn drift_stats(init: &[f32], cur: &[f32]) -> DriftStats {
    let n = init.len().min(cur.len());
    let mut l1 = 0.0f64;
    let mut l2 = 0.0f64;
    let mut init_l1 = 0.0f64;
    for i in 0..n {
        let d = (cur[i] - init[i]) as f64;
        l1 += d.abs();
        l2 += d * d;
        init_l1 += (init[i] as f64).abs();
    }
    let l1 = l1 as f32;
    let l2 = l2.sqrt() as f32;
    let rel_l1 = if init_l1 > 0.0 {
        Some(l1 / init_l1 as f32)
    } else {
        None
    };
    DriftStats { l1, l2, rel_l1 }
}

/// The one-line end-of-run verdict for the W family (readout-dominance
/// diagnostic per ideas.md, see the module-level B4 comment above):
///
/// * `rel_L1 < RESERVOIR_REL_L1` (0.01): the ideas.md rule of thumb fires —
///   "reservoir regime (score likely carried by readout)".
/// * `[0.01, 0.05)` (ideas.md's softer "<1–5%" band): weak-to-moderate
///   recurrent drift, reported as such (no verdict claim).
/// * `≥ 0.05`: the recurrent weights moved substantially off init.
/// * `None` (all-zero W init): the relative check is undefined — n/a.
///
/// DIAGNOSTIC, NOT AN ERROR: in every branch the caller keeps exit 0.
pub fn reservoir_verdict(w_rel_l1: Option<f32>) -> String {
    match w_rel_l1 {
        None => "reservoir check n/a (all-zero W init)".to_string(),
        Some(r) if r < RESERVOIR_REL_L1 => format!(
            "reservoir regime (score likely carried by readout; W rel_l1 {r:.4} \
             < {RESERVOIR_REL_L1:.2})"
        ),
        Some(r) if r < RESERVOIR_REL_L1_UPPER => format!(
            "weak-to-moderate recurrent drift (W rel_l1 {r:.4}, inside ideas.md's \
             1-5% reservoir band)"
        ),
        Some(r) => format!(
            "recurrent W moved substantially off init (W rel_l1 {r:.4})"
        ),
    }
}

/// CLI-priority reset map for the trainer's persisted schedule floats —
/// `--reset-rates` (train only, requires `--load`; validated at the flag
/// layer). Field semantics: `Some(v)` = the user EXPLICITLY passed the
/// rate on THIS invocation (with `--reset-rates`) and `v` must REPLACE the
/// loaded meta value; `None` = the rate was not passed, so the loaded
/// value stays authoritative (the pre-flag stored-wins precedence, kept
/// field-wise so a partial reset never disturbs untouched rates).
///
/// Reset set (exactly five fields — every f32 schedule float the savefile
/// header carries; see the `Meta` field docs for the sentinel shapes):
/// * `eta` — the hidden-window learning rate;
/// * `eta_out` — the WOUT/readout-window rate (NO sentinel of its own; an
///   explicit CLI 0.0 here is an explicit rate-zero, the `--eta-out 0.0`
///   freeze twin of the t11 warm-start `--eta-out 0.002` re-admission —
///   NOT the unset sentinel, which exists as an ABSENT-header-key rule
///   for eta_bias/l2_wout only);
/// * `eta_bias` — the readout-bias rate (sentinel 0.0 = unset on load);
/// * `l2_wout` — the decoupled WOUT decay dose (sentinel 0.0 = unset;
///   a stored >0 dose and an explicit CLI 0.0 reset are both legitimate);
/// * `lambda_reg` — the hidden-path rate-regularizer weight.
///
/// Deliberate exclusions (this flag is a LEARNING-RATES lever only):
/// weights/WOUT/FB, the FULL network state (NEUR/Y/X1IN/EPSA), `--seed`,
/// the Adam moment buffers and the optimizer gates (`--adam*`/`--kp*` —
/// per-run schedule flags by design, never persisted), `--window`/
/// `--batch` shape, and every stored topology/neuron hyperparameter
/// (τ_a, β, alif fraction, refractory, r_target, fb_scale). No new meta
/// field: the savefile format is byte-unchanged by `--reset-rates`.
///
/// No `Default` impl: the no-reset call sites must spell out the all-`None`
/// map (or take the [`NO_RESET`] constant) so the bit-identical historical
/// behaviour is visible at every call site, never an accidental default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateReset {
    pub eta: Option<f32>,
    pub eta_out: Option<f32>,
    pub eta_bias: Option<f32>,
    pub l2_wout: Option<f32>,
    pub lambda_reg: Option<f32>,
}

impl RateReset {
    /// True iff at least one rate was explicitly passed (the help text's
    /// no-op arm: `--reset-rates` alone resets nothing, so the reset block
    /// below can skip entirely; a `reset_rates: true` invocation with no
    /// rates and a plain load produce the SAME model — the flag layer
    /// keeps the two distinguishable only for its banner line).
    pub fn any(&self) -> bool {
        self.eta.is_some()
            || self.eta_out.is_some()
            || self.eta_bias.is_some()
            || self.l2_wout.is_some()
            || self.lambda_reg.is_some()
    }
}

/// The load-arm's all-`None` constant (the bit-identical historical path):
/// taken verbatim by every non-train call site (run/chat/generate carry
/// no `--reset-rates` flag — governance rejects it outside train mode —
/// so their loader call must be honest about that in the signature).
#[allow(dead_code)]
pub const NO_RESET: RateReset = RateReset {
    eta: None,
    eta_out: None,
    eta_bias: None,
    l2_wout: None,
    lambda_reg: None,
};

/// CLI model wiring shared by train/run/generate: `--load PATH` →
/// `Model::load`, else fresh `Model::new_random(topology, seed, meta)` with
/// the schedule meta stamped from the flags. A loaded model whose meta has
/// NO learning rates (eta == eta_out == 0.0) gets the CLI rates so learn
/// windows pass the engine guard (frozen/save-only models stay frozen).
///
/// `--eta-bias` (train only): the readout-bias rate decoupled from the WOUT
/// dose. FRESH-build models resolve the effective rate immediately —
/// `cli --eta-bias` when given, else `eta_out` (so a flag-less build
/// stamps `meta.eta_bias == eta_out` and the pre-flag behaviour is
/// bit-identical; note a fresh-build `--eta-bias 0` legitimately DISABLES
/// readout-bias learning and is preserved on save). LOADED models follow
/// the sentinel rule: a stored `meta.eta_bias > 0` is AUTHORITATIVE for the
/// bias rate; `meta.eta_bias == 0.0` means UNSET (old savefiles) and gets
/// the CLI resolution (`--eta-bias` when given, else the CLI `eta_out`) —
/// same direction as the eta/eta_out injection above, so old files keep
/// training exactly as before.
///
/// `--l2-wout` (train only): the DECOUPLED WOUT decay rate, persisted with
/// the exact eta_bias persistence SHAPE (fresh-build stamp ⇒ save/load
/// resolution ⇒ banner). FRESH-build models resolve the effective rate
/// immediately — `cli --l2-wout` when given, else `0.0` (decay OFF — the
/// bit-identical pre-flag behaviour, unlike eta_bias whose fresh default
/// needs the eta_out stamp: l2_wout's default IS off, so the fresh stamp
/// and the sentinel coincide harmlessly). LOADED models follow the same
/// sentinel rule: a stored `meta.l2_wout > 0` is AUTHORITATIVE (the
/// decay dose is part of the trained schedule); `meta.l2_wout == 0.0`
/// means UNSET (old savefiles OR trained-off models) and gets the CLI
/// resolution (`--l2-wout` when given, else 0.0). The injection never
/// REWRITES a resolved 0 (a fresh `--l2-wout 0` stays 0 through
/// save/load, exactly like a fresh `--eta-bias 0`).
///
/// `--init-wout` (train only) rides the FRESH-BUILD branch only: `wout_init`
/// is `WoutInit::Gauss` (the callers' default = the exact pre-flag
/// behaviour, bit-identical for every seed) or `Zero`/`Small` from the CLI
/// flag; a LOADED model always keeps its file's WOUT in every mode.
///
/// `state` decides whether the loaded model's FULL NETWORK STATE survives
/// the load: `true` keeps it (the engine starts WARM — the recurrent and
/// adaptive buffers continue where the saved run left off), `false` strips
/// it (`m.state = None`, the engine starts COLD). This is the single
/// choke point for `--load` in all three modes, so the `--state off` flag
/// has exactly one implementation.
///
/// `reset` carries `--reset-rates` (train only, the warm-start rate lever;
/// see [`RateReset`]): WITHOUT it this loader is BIT-IDENTICAL to the
/// pre-flag behaviour for every input (the stored meta rates win; only the
/// sentinel fills below ever write). WITH it, each of the five persisted
/// schedule floats the user explicitly passed on THIS invocation overrides
/// the loaded value — the saved learning schedule is re-weighted without
/// touching weights, state, seeds, Adam moments or window shape; unset
/// rate flags keep today's stored-wins precedence. A bare `--reset-rates`
/// with zero explicitly-passed rates is an accepted NO-OP (documented in
/// the flag help). The pass runs BEFORE the sentinel fills, so it cannot
/// be re-substituted by them; each fill's fallback reads the SAME CLI
/// value, which keeps an explicit CLI 0.0 a real zero (the eta_out has no
/// sentinel of its own — see the merge-block comment).
#[allow(clippy::too_many_arguments)]
pub fn load_or_build_model(
    load: Option<&Path>,
    hidden: Option<&[usize]>,
    allow_big: bool,
    neuron: NeuronParams,
    seed: u64,
    eta: f32,
    eta_out: f32,
    eta_bias: Option<f32>,
    l2_wout: Option<f32>,
    reset: RateReset,
    lambda_reg: f32,
    batch: u32,
    window: u32,
    state: bool,
    wout_init: WoutInit,
) -> Result<Model, String> {
    match (load, hidden) {
        (Some(_), Some(_)) => Err("--hidden cannot be combined with --load".to_string()),
        (Some(path), _) => {
            let mut m = Model::load(path)?;
            // ── --reset-rates (the warm-start rate lever) ────────────────
            //
            // CLI-PRIORITY override pass: each explicitly-passed CLI rate
            // replaces the stored meta value BEFORE the sentinel fills run,
            // so an explicit CLI 0.0 stays a real zero (a sentinel fill
            // fallback that receives an explicit 0.0 substitutes the same
            // 0.0 — see the l2_wout fill comment below). The reset set is
            // exactly the five persisted schedule floats: eta, eta_out,
            // eta_bias, l2_wout, lambda_reg (see RateReset's field docs for
            // the deliberate exclusions: state, weights, seeds, Adam
            // moments, window/batch shape and the topology/neuron
            // hyperparameters are NOT touched).
            //
            // WITHOUT --reset-rates (reset is all-None) this block is an
            // exact no-op — the stored rates keep winning, the historical
            // precedence documented in README's `--load` section. Note
            // eta/eta_out/lambda_reg are plain f32 here, so they stay
            // CLI-untracked in the Option sense: the struct carries
            // Option-fied copies for them (RateReset.eta/eta_out/
            // lambda_reg), filled from the same cfg values as the plain
            // params above.
            if reset.any() {
                if let Some(v) = reset.eta {
                    m.meta.eta = v;
                }
                if let Some(v) = reset.eta_out {
                    m.meta.eta_out = v;
                }
                if let Some(v) = reset.eta_bias {
                    m.meta.eta_bias = v;
                }
                if let Some(v) = reset.l2_wout {
                    m.meta.l2_wout = v;
                }
                if let Some(v) = reset.lambda_reg {
                    m.meta.lambda_reg = v;
                }
            }
            // --reset-rates vs the PAIRWISE schedule-agnostic injection
            // (the historical mechanism that stamps CLI eta/eta_out/
            // lambda_reg ONLY when a file's meta carries BOTH rates as
            // 0.0 — the old frozen/all-zero-file bootstrap): when the
            // reset pass explicitly wrote eta OR eta_out, the injection
            // is SUPERSEDED (skipped). Why structural, not incidental:
            // an explicit `--reset-rates --eta 0.0` on a t8-class file
            // (stored eta 0.01, eta_out 0.0) leaves BOTH rates 0.0 in the
            // meta — the injection's trigger condition — and without this
            // guard it would re-fire and STOMP the user's schedule
            // (eta_out ← CLI --eta-out's default 0.001 over the stored/
            // unfrozen 0.0, lambda_reg ← the CLI default over a stored
            // 0.042). The reset pass is the user's explicit, complete
            // declaration for the rates they named; the injection's
            // bootstrap purpose (old all-zero schedule-agnostic files)
            // does not apply to a schedule this invocation just re-declared.
            // The un-reset fields keep their stored values (the flag's
            // field-wise precedence).
            if !(reset.eta.is_some() || reset.eta_out.is_some())
                && m.meta.eta == 0.0
                && m.meta.eta_out == 0.0
            {
                m.meta.eta = eta;
                m.meta.eta_out = eta_out;
                m.meta.lambda_reg = lambda_reg;
            }
            // SENTINEL RULE (see the fn doc): meta.eta_bias == 0.0 means
            // UNSET (old savefiles or an all-rates-zero meta) — fill it
            // from the CLI (`--eta-bias` when given, else the CLI eta_out).
            // A stored meta.eta_bias > 0 is authoritative (it is resolved
            // and stamped at the model's build/train time). A fresh-build
            // `--eta-bias 0` (disable readout-bias learning) is therefore
            // preserved on save/load: 0.0 stays 0.0 on every later load.
            //
            // --reset-rates interaction: the `reset.eta_bias.is_none()`
            // guard skips this fill when the CLI explicitly passed the
            // rate WITH --reset-rates — the reset pass already wrote the
            // EXPLICIT value, and an explicit CLI 0.0 stays a real zero
            // instead of being re-read by the sentinel machinery and
            // substituted with a fallback (whose value happens to be the
            // same CLI value, so outcomes coincide — the guard makes that
            // invariant structural, not an argument).
            if m.meta.eta_bias == 0.0 && reset.eta_bias.is_none() {
                m.meta.eta_bias = eta_bias.unwrap_or(eta_out);
            }
            // --l2-wout: the SAME sentinel shape (the eta_bias precedent,
            // byte-for-byte): meta.l2_wout == 0.0 means UNSET (old
            // savefiles; the OFF default makes the fresh stamp coincide)
            // — fill it from the CLI (`--l2-wout` when given, else 0.0).
            // A stored meta.l2_wout > 0 is authoritative for the decay
            // dose on every later load; a resolved 0 is never rewritten.
            //
            // --reset-rates interaction (the same structural guard as the
            // eta_bias fill): a reset-covered l2_wout skips this fill, so
            // the explicit CLI value (0.0 included = a legitimate
            // decay-off dose, NOT the unset sentinel) survives verbatim.
            if m.meta.l2_wout == 0.0 && reset.l2_wout.is_none() {
                m.meta.l2_wout = l2_wout.unwrap_or(0.0);
            }
            // `--state off`: drop the persisted recurrent/adaptive buffers so
            // the engine starts from a zeroed (cold) state.
            if !state {
                m.state = None;
            }
            // --init-wout is fresh-init only: a loaded model's WOUT is
            // whatever the file carries (never zeroed/rescaled on load).
            let _ = wout_init;
            Ok(m)
        }
        (None, Some(layers)) => {
            let topo = if allow_big {
                Topology::from_hidden_unchecked(layers, neuron)?
            } else {
                Topology::from_hidden(layers, neuron)?
            };
            // Fresh build: the effective eta_bias is resolved HERE — the CLI
            // flag when given, else eta_out (the pre-flag behaviour, so a
            // flag-less model's meta carries eta_bias == eta_out and the
            // engine's reduce_bias arithmetic is bit-identical). --l2-wout
            // resolves the same way with 0.0 as the fallback (decay OFF =
            // the bit-identical pre-flag default; the value is persisted
            // so save/load resumes the decay dose).
            let meta = Meta {
                steps_trained: 0,
                eta,
                eta_out,
                eta_bias: eta_bias.unwrap_or(eta_out),
                l2_wout: l2_wout.unwrap_or(0.0),
                lambda_reg,
                batch,
                window,
                ..Meta::now()
            };
            Ok(Model::new_random_wout_mode(topo, seed, meta, wout_init))
        }
        (None, None) => {
            Err("no model source: pass --hidden \"n1,n2\" or --load model.lsnn".to_string())
        }
    }
}

/// One-line banner extra reporting whether the engine started WARM (the
/// loaded model carried the full network state) or COLD (no state in the
/// file / `--state off` / a fresh model). Shared by all three modes so the
/// warm/cold status is reported identically everywhere.
pub fn state_line(restored_streams: u32) -> String {
    if restored_streams > 0 {
        format!("state: warm (restored {restored_streams} stream(s))")
    } else {
        "state: cold".to_string()
    }
}

/// Banner printed by every mode after engine construction (the adapter name
/// is only known once the GPU context exists):
/// `lsnn {mode}` / `adapter: …` / topology line / hyper line / extra lines.
pub fn print_banner(
    mode: &str,
    engine: &Engine,
    topo: &Topology,
    meta: &Meta,
    window: u32,
    batch: u32,
    seed: u64,
    extra: &[String],
) {
    println!("lsnn {mode}");
    println!("adapter: {}", engine.adapter_label());
    println!("{}", topo.summary_line());
    let n = &topo.neuron;
    // --eta-bias: the hyper line states the EFFECTIVE readout-bias rate
    // (meta.eta_bias — resolved at load_or_build_model: the CLI flag when
    // given, else eta_out; the flag-less line is thus unchanged value-wise
    // but now states the bias rate explicitly). --l2-wout: the hyper line
    // states the EFFECTIVE WOUT decay dose the same way (meta.l2_wout —
    // the CLI flag when given, else 0.0 = off), shown even when 0.0 so
    // every run states its decay schedule honestly (the eta_bias
    // convention).
    println!(
        "hyper: eta {} eta_out {} eta_bias {} l2_wout {} lambda {} tau_a {} beta {} alif {} refrac {} \
         r_target {} window {} batch {} seed {}",
        meta.eta,
        meta.eta_out,
        meta.eta_bias,
        meta.l2_wout,
        meta.lambda_reg,
        n.tau_a_ms,
        n.beta,
        n.alif_fraction,
        n.refrac_steps,
        n.r_target,
        window,
        batch,
        seed
    );
    for line in extra {
        println!("{line}");
    }
}
