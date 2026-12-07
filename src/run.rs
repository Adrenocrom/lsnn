//! P3 run mode: online-learning line REPL (batch B=1).
//!
//! stdin is read line by line; every line's UTF-8 bytes are fed as one
//! learned stream window (targets = next byte in the line, the last byte's
//! target being the `\n` terminator), split into ≤ window-sized chunks via
//! [`Engine::run_window_steps`] so the network state advances continuously.
//! Per line a compact tape (`.` hit / `x` miss), accuracy and mean window
//! loss are printed; `/save /stats /reset /learn on|off /quit` control the
//! session. Model state persists across lines (streaming context), and the
//! running counters serve the `/stats` drift/accuracy report.

use crate::gpu::Engine;
use crate::topology::Topology;
use crate::train::{load_or_build_model, param_drift_l1, print_banner};
use std::io::{BufRead, Write};
use std::path::PathBuf;

/// CLI wiring for `lsnn run` (see main.rs flag defaults). Note the REPL
/// always runs with stream batch B=1 (plan.md: run mode trains online).
pub struct RunCfg {
    pub load: Option<PathBuf>,
    pub save: PathBuf,
    pub hidden: Option<Vec<usize>>,
    pub allow_big: bool,
    pub neuron: TopoAlias,
    pub window: u32,
    pub eta: f32,
    pub eta_out: f32,
    pub lambda_reg: f32,
    pub seed: u64,
    /// Learn gate at startup (`--learn on|off` maps here; runtime
    /// togglable with /learn).
    pub learn: bool,
    /// Autosave interval in LEARNED lines (0 = off).
    pub autosave_k: u32,
}

/// Alias keeping the cfg struct readable (same hyper block in all modes).
pub type TopoAlias = crate::topology::NeuronParams;

/// Totals accumulated over the session (reset by /reset).
struct Totals {
    lines: u64,
    learned_lines: u64,
    bytes: u64,
    hits: u64,
    loss_sum: f64,
}

impl Totals {
    fn new() -> Totals {
        Totals {
            lines: 0,
            learned_lines: 0,
            bytes: 0,
            hits: 0,
            loss_sum: 0.0,
        }
    }

    fn acc(&self) -> f32 {
        if self.bytes == 0 {
            return 0.0;
        }
        self.hits as f32 / self.bytes as f32
    }
}

/// Run the online REPL until EOF or /quit.
pub fn run_repl(cfg: &RunCfg) -> Result<(), String> {
    let model = load_or_build_model(
        cfg.load.as_deref(),
        cfg.hidden.as_deref(),
        cfg.allow_big,
        cfg.neuron,
        cfg.seed,
        cfg.eta,
        cfg.eta_out,
        cfg.lambda_reg,
        1,
        cfg.window,
    )?;
    let topo: Topology = model.topology.clone();
    let meta = model.meta.clone();
    let mut engine = Engine::from_model(model, 1, cfg.window).map_err(|e| e.to_string())?;
    let start_model = engine.read_model().map_err(|e| e.to_string())?;

    if let Some(p) = &cfg.load {
        println!("loaded: {} (steps_trained {})", p.display(), meta.steps_trained);
    }
    print_banner(
        "run",
        &engine,
        &topo,
        &meta,
        cfg.window,
        1,
        cfg.seed,
        &[
            format!("save: {}", cfg.save.display()),
            format!("learn: {}", on_off(cfg.learn)),
            "commands: /save [path] /stats /reset /learn on|off /quit".to_string(),
        ],
    );

    let stdin = std::io::stdin();
    let locked = stdin.lock();
    let mut totals = Totals::new();
    let mut learn_on = cfg.learn;
    // The host maintains steps_trained (engine meta is a snapshot): loaded
    // base + every temporal step fed while learning.
    let base_trained = meta.steps_trained;
    let mut trained_steps: u64 = 0;

    for line in locked.lines() {
        let line = line.map_err(|e| format!("stdin read error: {e}"))?;
        // A trailing \r (CRLF sources) is stripped; the '\n' stays the
        // sentinel that terminates a line and is the last byte's target.
        let line = line.trim_end_matches('\r');
        if let Some(cmd) = line.strip_prefix('/') {
            let cmd = cmd.trim();
            let mut parts = cmd.split_whitespace();
            match parts.next() {
                Some("quit") | Some("q") => break,
                Some("save") => {
                    let path: PathBuf = match parts.next() {
                        Some(p) => p.into(),
                        None => cfg.save.clone(),
                    };
                    save_repl(&engine, base_trained + trained_steps, &path)?;
                    println!("saved: {}", path.display());
                }
                Some("stats") => {
                    println!(
                        "stats: lines {} learned {} bytes {} hits {} acc {:.3} \
                         steps_trained {} drift L1 {:.4}",
                        totals.lines,
                        totals.learned_lines,
                        totals.bytes,
                        totals.hits,
                        totals.acc(),
                        base_trained + trained_steps,
                        param_drift_l1(&start_model, &engine.read_model().map_err(|e| e.to_string())?),
                    );
                }
                Some("reset") => {
                    engine.reset_state();
                    totals = Totals::new();
                    println!("reset: network state + counters cleared");
                }
                Some("learn") => match parts.next() {
                    Some("on") => {
                        learn_on = true;
                        println!("learn: on");
                    }
                    Some("off") => {
                        learn_on = false;
                        println!("learn: off");
                    }
                    other => {
                        println!(
                            "usage: /learn on|off (currently {})",
                            match other {
                                Some(s) => s.to_string(),
                                None => on_off(learn_on).to_string(),
                            }
                        );
                    }
                },
                other => {
                    println!(
                        "unknown command: /{} — commands: /save [path] /stats /reset \
                         /learn on|off /quit",
                        other.unwrap_or("")
                    );
                }
            }
            continue;
        }
        if line.is_empty() && !learn_on {
            // Still count as a (frozen) empty feed? A bare empty line has no
            // bytes to predict — skip silently to keep the tape tidy.
            continue;
        }
        let hit_line = feed_line(
            &mut engine,
            line,
            learn_on,
            &mut totals,
            cfg.window,
        )?;
        if hit_line.is_none() {
            continue;
        }
        totals.lines += 1;
        if learn_on {
            totals.learned_lines += 1;
            trained_steps += hit_line.unwrap_or(0);
            if cfg.autosave_k > 0 && totals.learned_lines % cfg.autosave_k as u64 == 0 {
                save_repl(&engine, base_trained + trained_steps, &cfg.save)?;
                println!(
                    "autosave: {} (learned lines {})",
                    cfg.save.display(),
                    totals.learned_lines
                );
            }
        }
        let _ = std::io::stdout().flush();
    }

    println!(
        "run done: lines {} bytes {} hits {} acc {:.3}",
        totals.lines,
        totals.bytes,
        totals.hits,
        totals.acc()
    );
    Ok(())
}

/// Feed one text line to the engine as byte stream (B=1), learning on
/// `learn`; prints the tape line and updates the totals. `Ok(None)` marks a
/// line with zero predictable bytes (empty input); `Ok(Some(n))` returns
/// the number of temporal steps fed (= line byte count).
fn feed_line(
    engine: &mut Engine,
    line: &str,
    learn: bool,
    totals: &mut Totals,
    window: u32,
) -> Result<Option<u64>, String> {
    // bytes[i] fed at step i; target(i) = bytes[i+1], and the FINAL byte's
    // target is the line terminator b'\n' (append it to the target stream).
    let bytes = line.as_bytes();
    if bytes.is_empty() {
        return Ok(None);
    }
    let n = bytes.len();
    let mut targets = bytes[1..].to_vec();
    targets.push(b'\n');
    let w = window as usize;
    let mut hits = 0u64;
    let mut loss_sum = 0.0f64;
    let mut tape = String::new();
    let mut done = 0usize;
    while done < n {
        let steps = w.min(n - done);
        let out = engine
            .run_window_steps(
                &bytes[done..done + steps],
                Some(&targets[done..done + steps]),
                learn,
                steps as u32,
            )
            .map_err(|e| e.to_string())?;
        for (s, p) in out.pred.iter().enumerate() {
            let hit = *p == targets[done + s];
            if hit {
                hits += 1;
                tape.push('.');
            } else {
                tape.push('x');
            }
            loss_sum += out.losses[s] as f64;
        }
        done += steps;
    }
    totals.bytes += n as u64;
    totals.hits += hits;
    totals.loss_sum += loss_sum;
    let mean = if n > 0 { loss_sum / n as f64 } else { 0.0 };
    let pct = if n > 0 { hits as f32 / n as f32 * 100.0 } else { 0.0 };
    println!(
        "{tape} acc {hits}/{n} {pct:.0}% loss {mean:.3} (run acc {:.3})",
        totals.acc()
    );
    Ok(Some(n as u64))
}

/// Save the current engine model with the host-maintained cumulative
/// steps_trained (loaded base + session steps).
fn save_repl(engine: &Engine, trained: u64, path: &std::path::Path) -> Result<(), String> {
    let mut m = engine.read_model().map_err(|e| e.to_string())?;
    m.meta.steps_trained = trained;
    m.save(path)
}

fn on_off(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}
