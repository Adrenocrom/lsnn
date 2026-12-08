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

use crate::gpu::Engine;
use crate::savefile::{Meta, Model};
use crate::topology::{NeuronParams, Topology};
use std::path::{Path, PathBuf};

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
    pub lambda_reg: f32,
    pub seed: u64,
    /// Autosave interval in windows (0 = off).
    pub autosave_k: u32,
    /// Whether the FULL network state (recurrent + adaptive buffers) is
    /// written to the model file and restored from it. Off ⇒ the saved
    /// model carries no state and a reload is a cold boot.
    pub state: bool,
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
        cfg.lambda_reg,
        cfg.batch,
        cfg.window,
        cfg.state,
    )?;
    let topo = model.topology.clone();
    let meta0 = model.meta.clone();
    let base_steps = meta0.steps_trained;
    // The training cursor of the loaded model (how many corpus bytes had
    // been fed when the state was captured) — read BEFORE the model is
    // consumed by the engine, because the engine takes the state blob out
    // of the model. `None` = the loaded model carries no state (a fresh
    // model, a v2 file, or `--state off`).
    let loaded_cursor = model.state.as_ref().map(|st| (st.cursor, st.corpus_len));
    let mut engine =
        Engine::from_model(model, cfg.batch, cfg.window).map_err(|e| e.to_string())?;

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
        ],
    );

    let t = cfg.window as usize;
    let b = cfg.batch as usize;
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
    // Ring addressing makes every requested window trainable (any non-empty
    // corpus is a ring), so the loop always runs the full `--steps`.
    let steps = cfg.steps as u64;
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
    let mut drift_before: Option<Model> = None;

    for i in 0..steps {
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
        // `drift_before` carries the previous logged window's after-model.
        let logged = i == 0 || (i + 1) % 25 == 0;
        let before = if logged {
            Some(match drift_before.take() {
                Some(prev_after) => prev_after,
                None => engine.read_model().map_err(|e| e.to_string())?,
            })
        } else {
            None
        };
        let out = engine
            .run_window(&bytes, Some(&targets), true)
            .map_err(|e| e.to_string())?;
        if logged {
            let after = engine.read_model().map_err(|e| e.to_string())?;
            drift_before = Some(after);
        }

        let n_slots = out.losses.len();
        let mut loss_sum = 0.0f64;
        let mut hits: usize = 0;
        // Slots counted ONCE for this window's per-window loss/acc: all
        // T*B in the flat path, the unique corpus positions in dedup mode.
        let slots: usize;
        // ── Metrics accounting ──────────────────────────────────────────
        //
        // Normal corpora (`dedup == false`): the ring holds at least one
        // full window span, so every (tt, bb) slot maps to a DISTINCT
        // corpus position and the original flat-zip accounting below is
        // kept completely untouched (no per-slot index math, no
        // allocation, no behaviour change).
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
                    loss_sum += out.losses[slot] as f64;
                    if out.pred[slot] == targets[slot] {
                        hits += 1;
                    }
                    unique += 1;
                    tot_slots += 1;
                }
            }
            slots = unique;
        } else {
            for &l in &out.losses {
                loss_sum += l as f64;
            }
            hits = out
                .pred
                .iter()
                .zip(targets.iter())
                .filter(|(p, tg)| p == tg)
                .count();
            slots = n_slots;
            tot_slots += n_slots as u64;
        }
        let w_loss = (loss_sum / slots as f64) as f32;
        let w_acc = hits as f32 / slots as f32;
        // Drift meaning (see throttle comment): after − before across the
        // logged windows; 0.0 whenever this window was not logged.
        let drift = match (&before, &drift_before) {
            (Some(b), Some(a)) => param_drift_l1(b, a),
            _ => 0.0,
        };

        tot_loss += loss_sum;
        tot_hits += hits as u64;
        windows += 1;
        trained_added += cfg.window as u64; // temporal steps actually run

        if i == 0 || (i + 1) % 25 == 0 {
            // `logged` recomputed here stays in lockstep with the readback
            // gate above (same predicate, same window index).
            debug_assert!(logged);
            println!(
                "win {} loss {:.3} acc {:.3} drift L1 {:.4}",
                i + 1,
                w_loss,
                w_acc,
                drift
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

/// CLI model wiring shared by train/run/generate: `--load PATH` →
/// `Model::load`, else fresh `Model::new_random(topology, seed, meta)` with
/// the schedule meta stamped from the flags. A loaded model whose meta has
/// NO learning rates (eta == eta_out == 0.0) gets the CLI rates so learn
/// windows pass the engine guard (frozen/save-only models stay frozen).
///
/// `state` decides whether the loaded model's FULL NETWORK STATE survives
/// the load: `true` keeps it (the engine starts WARM — the recurrent and
/// adaptive buffers continue where the saved run left off), `false` strips
/// it (`m.state = None`, the engine starts COLD). This is the single
/// choke point for `--load` in all three modes, so the `--state off` flag
/// has exactly one implementation.
#[allow(clippy::too_many_arguments)]
pub fn load_or_build_model(
    load: Option<&Path>,
    hidden: Option<&[usize]>,
    allow_big: bool,
    neuron: NeuronParams,
    seed: u64,
    eta: f32,
    eta_out: f32,
    lambda_reg: f32,
    batch: u32,
    window: u32,
    state: bool,
) -> Result<Model, String> {
    match (load, hidden) {
        (Some(_), Some(_)) => Err("--hidden cannot be combined with --load".to_string()),
        (Some(path), _) => {
            let mut m = Model::load(path)?;
            if m.meta.eta == 0.0 && m.meta.eta_out == 0.0 {
                m.meta.eta = eta;
                m.meta.eta_out = eta_out;
                m.meta.lambda_reg = lambda_reg;
            }
            // `--state off`: drop the persisted recurrent/adaptive buffers so
            // the engine starts from a zeroed (cold) state.
            if !state {
                m.state = None;
            }
            Ok(m)
        }
        (None, Some(layers)) => {
            let topo = if allow_big {
                Topology::from_hidden_unchecked(layers, neuron)?
            } else {
                Topology::from_hidden(layers, neuron)?
            };
            let meta = Meta {
                steps_trained: 0,
                eta,
                eta_out,
                lambda_reg,
                batch,
                window,
                ..Meta::now()
            };
            Ok(Model::new_random(topo, seed, meta))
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
    println!(
        "hyper: eta {} eta_out {} lambda {} tau_a {} beta {} alif {} refrac {} \
         r_target {} window {} batch {} seed {}",
        meta.eta,
        meta.eta_out,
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
