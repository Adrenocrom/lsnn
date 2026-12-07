//! P3 train mode + shared mode plumbing (banner, model build/load, drift).
//!
//! Corpus training streams the UTF-8 corpus through strided windows: batch
//! element `b` of window step `t` reads `corpus[pos0 + b + t*B]` and
//! predicts `corpus[pos0 + b + (t+1)*B]`; `pos0` advances by `window*B` per
//! window. Every window is ONE learn=true GPU submission; the log line
//! (first + every 25th window) reports loss, byte-accuracy and weight drift.
//!
//! Streaming is wrap-around (review fix: a large `--batch` previously made
//! the corpus small enough for only 1-2 full windows and silently truncated
//! `--steps`). When the next full window would read past the corpus end,
//! `pos0` resets to 0 and training continues in the same iteration — the
//! corpus effectively repeats and the network state carries over (no
//! `engine.reset_state()`), i.e. the model sees the legitimate larger
//! corpus of the file concatenated with itself. The wrap notice prints at
//! most once per session. Degenerate case: a corpus smaller than ONE full
//! window ((window+1)*batch bytes — the last byte's target sits one batch
//! row beyond the window) cannot fit even at pos0 0, so nothing is trained
//! and `windows` stays 0 (honest no-save path below).
//!
//! The helpers `print_banner` / `load_or_build_model` / `param_drift_l1` are
//! shared with `run.rs` / `gen.rs` so all three modes emit identical header
//! lines and identical `--load`/`--hidden` wiring (plan.md main.rs contract:
//! `--load` → `Model::load`, else `Model::new_random(topology, seed, meta)`).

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
    )?;
    let topo = model.topology.clone();
    let meta0 = model.meta.clone();
    let base_steps = meta0.steps_trained;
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
        &[format!(
            "source: {} ({} bytes) save: {}",
            cfg.source.display(),
            corpus.len(),
            cfg.save.display()
        )],
    );

    let t = cfg.window as usize;
    let b = cfg.batch as usize;
    // Window footprint: the highest corpus index touched by a window is
    // pos0 + T*B + B - 1 (the last byte's target is one batch row beyond
    // the window), so a full window needs pos0 + (T+1)*B bytes.
    let win_span = (cfg.window as u64 + 1) * cfg.batch as u64;
    let corpus_len = corpus.len() as u64;
    // Degenerate corpus (review fix): smaller than ONE full window, so no
    // position — not even pos0 0 — fits and wrap-around could not help.
    // Skip the training loop entirely (bound `steps` to 0): `windows` stays
    // 0 and the existing honesty epilogue reports "nothing trained -- model
    // not saved" with exit 0.
    if win_span > corpus_len {
        println!(
            "train stopping early: corpus ({corpus_len} bytes) is smaller than one full window \
             (needs {win_span} = (window+1)*batch bytes) -- nothing trained"
        );
    }
    // Loop bound: the degenerate check collapses `steps` to 0 so the loop is
    // skipped wholesale; otherwise wrap-around makes every requested window
    // run (windows == cfg.steps).
    let steps = if win_span > corpus_len { 0 } else { cfg.steps as u64 };

    let mut pos0: u64 = 0;
    let mut tot_loss = 0.0f64;
    let mut tot_slots: u64 = 0;
    let mut tot_hits: u64 = 0;
    let mut windows: u64 = 0;
    let mut trained_added: u64 = 0;
    // Wrap-around corpus streaming (review fix): the next window's span may
    // reach past the corpus end while the corpus is still larger than one
    // full window. Instead of stopping early, `pos0` resets to 0 and the
    // SAME iteration continues from the corpus start: the corpus repeats
    // (equivalent to concatenating it with itself) and the network state
    // carries over — no `engine.reset_state()` here on purpose, matching
    // how `run` REPL lines keep continuous streaming context. The loop
    // bound above collapses `steps` to 0 in the degenerate one-window
    // case, so every wrap has a fitting pos0 0 to go to and cannot loop.
    let mut wrapped_notice = false;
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
        if pos0 + win_span > corpus_len {
            // Wrap (see the comment before the accumulators): the corpus is
            // larger than one full window, so pos0 0 always affords one.
            pos0 = 0;
            // ONE-TIME notice: later wraps reuse the same wrap position and
            // are silent, whatever the number of wraps in a session.
            if !wrapped_notice {
                wrapped_notice = true;
                println!(
                    "train: next window would read past the corpus end -- \
                     wrapping pos0 to 0 (the corpus repeats; network state carries over)"
                );
            }
        }
        let mut bytes = vec![0u8; t * b];
        let mut targets = vec![0u8; t * b];
        for tt in 0..t {
            for bb in 0..b {
                bytes[tt * b + bb] = corpus[pos0 as usize + bb + tt * b];
                targets[tt * b + bb] = corpus[pos0 as usize + bb + (tt + 1) * b];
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
        for &l in &out.losses {
            loss_sum += l as f64;
        }
        let hits = out
            .pred
            .iter()
            .zip(targets.iter())
            .filter(|(p, tg)| p == tg)
            .count();
        let w_loss = (loss_sum / n_slots as f64) as f32;
        let w_acc = hits as f32 / n_slots as f32;
        // Drift meaning (see throttle comment): after − before across the
        // logged windows; 0.0 whenever this window was not logged.
        let drift = match (&before, &drift_before) {
            (Some(b), Some(a)) => param_drift_l1(b, a),
            _ => 0.0,
        };

        tot_loss += loss_sum;
        tot_slots += n_slots as u64;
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
            let total = save_fresh(&engine, base_steps, trained_added, &cfg.save)?;
            println!("autosave: {} (win {}, steps_trained {})", cfg.save.display(), i + 1, total);
        }
        pos0 += (t * b) as u64;
    }

    // Review fix: saving a never-trained model behind the user's back made
    // `--steps 0`-class runs (or a corpus too small for one window) LOOK
    // like training happened. `windows == 0` ⇒ no learn window ran ⇒ skip
    // the final save and print the honest line instead of "model saved:".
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
    let total = save_fresh(&engine, base_steps, trained_added, &cfg.save)?;
    println!(
        "model saved: {} (steps_trained {total})",
        cfg.save.display()
    );
    Ok(())
}

/// Read the model fresh from the engine and save it with the cumulative
/// `steps_trained` (loaded base + temporal steps added in this session).
fn save_fresh(engine: &Engine, base: u64, added: u64, path: &Path) -> Result<u64, String> {
    let mut m = engine.read_model().map_err(|e| e.to_string())?;
    m.meta.steps_trained = base + added;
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
