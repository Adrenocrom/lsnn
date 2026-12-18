//! P3 run mode: online-learning line REPL (batch B=1).
//!
//! stdin is read line-by-line with [`BufRead::read_until`] (byte-level: a
//! non-UTF-8 line never kills the session). Every line's bytes are fed as
//! one stream window (targets = next byte in the line, the last byte's
//! target being the byte that actually follows it in the stream — the `\n`
//! terminator for newline-terminated lines), split into ≤ window-sized
//! chunks via [`Engine::run_window_steps`] so the network state advances
//! continuously. Per scored line a compact tape (`.` hit / `x` miss),
//! accuracy and mean window loss are printed.
//!
//! Line semantics (review contract):
//! * single empty-line policy: an empty line is a legitimate 1-byte feed of
//!   b'\n' — a FROZEN step (targets=None, nothing scored/printed) when
//!   learning is off, and a scored learn window with target b'\n' when
//!   learning is on;
//! * EOF without a trailing newline: the final byte has no successor in
//!   the stream — its body is fed as a normal scored window (targets =
//!   bytes[1..], so the final byte scores as the last target), and the
//!   final byte itself is then fed as a separate 1-byte FROZEN call
//!   (targets=None, learn off): predicted so the state advances past it,
//!   but neither a hit nor a miss and no tape symbol;
//! * commands are detected only on VALID-UTF-8 lines starting with '/';
//!   command I/O errors (`/save`, `/stats`, autosave) are caught at the
//!   command boundary: printed with a `save failed:` / `stats
//!   unavailable:` prefix and the session CONTINUES.
//!
//! `/reset` clears network state and counters AND re-snapshots the drift
//! baseline, so `/stats` drift is measured relative to the last reset
//! ("drift since reset"). Model state persists across lines (streaming
//! context); the running counters serve the `/stats` drift/accuracy report.

use crate::gpu::{Engine, OptimCfg, StepKind};
use crate::savefile::Model;
use crate::savefile::WoutInit;
use crate::topology::Topology;
use crate::train::{load_or_build_model, param_drift_l1, print_banner, state_line};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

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
    /// Whether the FULL network state (recurrent + adaptive buffers) is
    /// written to the model file and restored from it. Off ⇒ the saved
    /// model carries no state and a reload is a cold boot.
    pub state: bool,
    /// Part 2 (2.3) `--steps-per-byte K` (default 1 = OFF): a fed byte
    /// occupies K simulation steps — K−1 Frozen (held) + 1 Scored boundary
    /// step (learn on) or all-Frozen (learn off). Chat shares run's flag
    /// set ("--steps-per-byte" rides RUN_FLAGS/CHAT_FLAGS); gen passes it
    /// through its own GenCfg.
    pub steps_per_byte: u32,
    /// 3.2/3.3 optimizer-plane configuration (`--adam*`/`--kp*`, run mode
    /// also learns online). Train-schedule flag class: NOT persisted; the
    /// engine's Adam state warm-restarts (zeros) at construction.
    pub optim: OptimCfg,
}

/// Alias keeping the cfg struct readable (same hyper block in all modes).
pub type TopoAlias = crate::topology::NeuronParams;

/// Totals accumulated over the session (reset by /reset).
// FIX-C1/T27: `pub(crate)` here (struct, constructor, loss accumulator) is a
// test hook ONLY: the gpu-contract T27 pin drives the REAL `feed_line` from
// the test target (which textually includes this module), so the REPL
// bookkeeping has to be crate-visible. Behavior-neutral — run_repl keeps the
// only production call path and no field values change.
pub(crate) struct Totals {
    lines: u64,
    learned_lines: u64,
    bytes: u64,
    hits: u64,
    /// f64 sum of the f32 boundary-slot losses, accumulated in feed_line's
    /// slot order. T27 compares its RAW BITS against the legacy-semantics
    /// reference composition (the review's demanded loss-value pin).
    pub(crate) loss_sum: f64,
}

impl Totals {
    pub(crate) fn new() -> Totals {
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

/// REPL command surface (case as today: lowercase literal matching; the
/// historical `/q` alias for `/quit` stays).
enum Command {
    Save(Option<String>),
    Stats,
    Reset,
    Learn(bool),
    Quit,
}

/// Parse one input line as a command. `Ok(None)` = not command-shaped (no
/// leading `/`); `Ok(Some(cmd))` = a runnable command; `Err(msg)` =
/// command-shaped but unknown/malformed, where `msg` is the exact
/// historical output line ("unknown command …", "/learn on|off" usage) —
/// the caller prints it and the session CONTINUES (command errors are
/// never fatal). `learn_on` reproduces the bare-`/learn` usage line.
fn parse_command(line: &str, learn_on: bool) -> Result<Option<Command>, String> {
    let Some(cmd) = line.strip_prefix('/') else {
        return Ok(None);
    };
    let mut parts = cmd.trim().split_whitespace();
    match parts.next() {
        Some("quit") | Some("q") => Ok(Some(Command::Quit)),
        Some("save") => Ok(Some(Command::Save(parts.next().map(str::to_string)))),
        Some("stats") => Ok(Some(Command::Stats)),
        Some("reset") => Ok(Some(Command::Reset)),
        Some("learn") => match parts.next() {
            Some("on") => Ok(Some(Command::Learn(true))),
            Some("off") => Ok(Some(Command::Learn(false))),
            other => Err(format!(
                "usage: /learn on|off (currently {})",
                match other {
                    Some(s) => s.to_string(),
                    None => on_off(learn_on).to_string(),
                }
            )),
        },
        other => Err(format!(
            "unknown command: /{} — commands: /save [path] /stats /reset \
             /learn on|off /quit",
            other.unwrap_or("")
        )),
    }
}

/// Execute one parsed command. IO errors (`/save`, `/stats` model
/// readbacks) are caught at this boundary — printed, and the session
/// continues. Returns true only for `/quit` (the caller ends the loop and
/// prints the summary).
fn handle_command(
    cmd: Command,
    engine: &mut Engine,
    totals: &mut Totals,
    start_model: &mut Model,
    trained: u64,
    default_save: &Path,
    learn_on: &mut bool,
    state: bool,
) -> bool {
    match cmd {
        Command::Quit => true,
        Command::Save(path) => {
            let path: PathBuf = path
                .map(PathBuf::from)
                .unwrap_or_else(|| default_save.to_path_buf());
            match save_repl(engine, trained, &path, state) {
                Ok(()) => println!("saved: {}", path.display()),
                Err(e) => println!("save failed: {e}"),
            }
            false
        }
        Command::Stats => match engine.read_model() {
            Ok(m) => {
                println!(
                    "stats: lines {} learned {} bytes {} hits {} acc {:.3} \
                     steps_trained {} drift since reset L1 {:.4}",
                    totals.lines,
                    totals.learned_lines,
                    totals.bytes,
                    totals.hits,
                    totals.acc(),
                    trained,
                    param_drift_l1(start_model, &m),
                );
                false
            }
            Err(e) => {
                println!("stats unavailable: {e}");
                false
            }
        },
        Command::Reset => {
            engine.reset_state();
            *totals = Totals::new();
            println!("reset: network state + counters cleared");
            // Re-snapshot the drift baseline so /stats measures weight
            // drift SINCE THIS RESET (the old baseline predated the whole
            // session and /reset never refreshed it).
            match engine.read_model() {
                Ok(m) => *start_model = m,
                Err(e) => println!("drift baseline unavailable: {e}"),
            }
            false
        }
        Command::Learn(on) => {
            *learn_on = on;
            println!("learn: {}", on_off(on));
            false
        }
    }
}

/// Session bookkeeping for a counted line: the line counter, and while
/// learning the learned-line/steps counters plus the interval autosave.
/// Autosave I/O failures print `save failed:` but never abort the session.
fn record_line(
    totals: &mut Totals,
    learn_on: bool,
    trained: u64,
    base_trained: u64,
    trained_steps: &mut u64,
    autosave_k: u32,
    engine: &Engine,
    save_default: &Path,
    state: bool,
) {
    totals.lines += 1;
    if learn_on {
        totals.learned_lines += 1;
        *trained_steps += trained;
        maybe_autosave(
            engine,
            base_trained + *trained_steps,
            totals.learned_lines,
            autosave_k,
            save_default,
            state,
        );
    }
}

/// Autosave helper: every `autosave_k`-th LEARNED line saves the model to
/// the default `--save` path.
fn maybe_autosave(
    engine: &Engine,
    trained: u64,
    learned_lines: u64,
    autosave_k: u32,
    save_default: &Path,
    state: bool,
) {
    if autosave_k > 0 && learned_lines % autosave_k as u64 == 0 {
        match save_repl(engine, trained, save_default, state) {
            Ok(()) => println!(
                "autosave: {} (learned lines {})",
                save_default.display(),
                learned_lines
            ),
            Err(e) => println!("save failed: {e}"),
        }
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
        // --eta-bias is train-only: run rides the default resolution (the
        // bias rate = eta_out, the pre-flag behaviour).
        None,
        // --l2-wout is train-only: run rides the default resolution (the
        // decay dose 0.0 = off; a stored meta.l2_wout > 0 stays
        // authoritative through the sentinel injection, so a saved
        // decayed-training model resumes its decay in run too).
        None,
        // --reset-rates is train-only (governance rejects it here):
        // run keeps the stored-wins precedence on a loaded model.
        crate::train::NO_RESET,
        cfg.lambda_reg,
        1,
        cfg.window,
        cfg.state,
        // --init-wout is train-only: run rides the (bit-identical) default.
        WoutInit::Gauss,
    )?;
    let topo: Topology = model.topology.clone();
    let meta = model.meta.clone();
    let mut engine =
        Engine::from_model_cfg(model, 1, cfg.window, 0.0, cfg.seed, false, cfg.optim)
            .map_err(|e| e.to_string())?;
    // Drift baseline for /stats: re-snapshotted by /reset.
    let mut start_model = engine.read_model().map_err(|e| e.to_string())?;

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
            state_line(engine.restored_streams()),
            format!(
                "steps-per-byte: {} (each input byte held {} simulation steps; scored at the group boundary)",
                cfg.steps_per_byte,
                cfg.steps_per_byte
            ),
            // 3.2/3.3: the honest per-run optimizer statement (NOT persisted
            // with the model — "sgd" is the legacy clamped-SGD reduce path;
            // run mode's online learning rides the same optimizer config
            // as train's).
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
                format!("optimizer: {opt}{kp}")
            },
            "commands: /save [path] /stats /reset /learn on|off /quit".to_string(),
        ],
    );

    let stdin = std::io::stdin();
    let mut locked = stdin.lock();
    let mut totals = Totals::new();
    let mut learn_on = cfg.learn;
    // The host maintains steps_trained (engine meta is a snapshot): loaded
    // base + every temporal step fed while learning.
    let base_trained = meta.steps_trained;
    let mut trained_steps: u64 = 0;
    let mut buf: Vec<u8> = Vec::new();

    loop {
        buf.clear();
        let n = locked
            .read_until(b'\n', &mut buf)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            break; // EOF
        }
        // read_until INCLUDES the delimiter when present; only the EOF-final
        // line comes without the trailing b'\n'.
        let had_nl = buf.last() == Some(&b'\n');
        // A trailing \r (CRLF sources) is stripped — the '\n' terminates a
        // line and stays the last scored byte's target.
        let content: &[u8] = strip_trailing_cr(if had_nl { &buf[..n - 1] } else { &buf });
        // Commands are recognised ONLY on valid-UTF-8 lines starting with
        // '/'; anything else (non-UTF-8 bytes included) is fed as data —
        // a bad byte never kills the session.
        let cmd_line = std::str::from_utf8(content).ok().filter(|s| s.starts_with('/'));
        if let Some(s) = cmd_line {
            match parse_command(s, learn_on) {
                Ok(Some(cmd)) => {
                    let trained = base_trained + trained_steps;
                    let quit = handle_command(
                        cmd,
                        &mut engine,
                        &mut totals,
                        &mut start_model,
                        trained,
                        &cfg.save,
                        &mut learn_on,
                        cfg.state,
                    );
                    if quit {
                        break;
                    }
                }
                Ok(None) => unreachable!("cmd_line starts with '/'"),
                Err(msg) => println!("{msg}"),
            }
            let _ = std::io::stdout().flush();
            continue;
        }
        // Data line: split into the SCORED part (with its follow-up target)
        // and — only for an EOF-final line without newline — one trailing
        // byte that is fed FROZEN afterwards (no successor to score it).
        let (scored_line, frozen_tail) = if had_nl {
            // Normal line: every byte scored; the last byte's target is the
            // line's real b'\n' terminator.
            (content, None)
        } else {
            match content.split_last() {
                // EOF fragment empty after the CR strip: no byte exists to
                // feed (an empty LINE with a real '\n' is handled below via
                // the empty-line policy; this is "EOF right after a \r").
                None => {
                    let _ = std::io::stdout().flush();
                    continue;
                }
                Some((&last, body)) => (body, Some(last)),
            }
        };
        if scored_line.is_empty() && frozen_tail.is_none() {
            // Single empty-line policy: a real empty line is a legitimate
            // 1-byte feed of b'\n' (frozen step when learn is off — nothing
            // scored/printed/counted; scored learn window with target b'\n'
            // when learn is on). 2.3: the byte is ONE K-group (per §D.4).
            match feed_line(
                &mut engine,
                &[],
                b'\n',
                learn_on,
                &mut totals,
                cfg.window,
                cfg.steps_per_byte,
            )? {
                Some(trained) => record_line(
                    &mut totals,
                    learn_on,
                    trained,
                    base_trained,
                    &mut trained_steps,
                    cfg.autosave_k,
                    &engine,
                    &cfg.save,
                    cfg.state,
                ),
                None => {}
            }
        } else if frozen_tail.is_some() && scored_line.is_empty() {
            // 1-byte EOF-final line: nothing scoreable (the byte's target
            // would be its successor, which does not exist) — count the
            // line, then feed the byte frozen below.
            totals.lines += 1;
        } else {
            match feed_line(
                &mut engine,
                scored_line,
                frozen_tail.unwrap_or(b'\n'),
                learn_on,
                &mut totals,
                cfg.window,
                cfg.steps_per_byte,
            )? {
                Some(trained) => record_line(
                    &mut totals,
                    learn_on,
                    trained,
                    base_trained,
                    &mut trained_steps,
                    cfg.autosave_k,
                    &engine,
                    &cfg.save,
                    cfg.state,
                ),
                None => unreachable!("nonempty scored line is always counted"),
            }
        }
        if let Some(last) = frozen_tail {
            // FROZEN final byte of an EOF-terminated line: the engine's
            // state advances past it (it is predicted), but with no
            // successor it is neither a hit nor a miss and gets no tape
            // symbol. 2.3: the byte is one whole Frozen group (K steps in
            // ONE call — §D.4).
            let (exp, kinds) = Engine::expand_steps_per_byte(
                &[last],
                cfg.steps_per_byte.max(1),
                StepKind::Frozen,
            );
            engine
                .run_window_steps_kinds(
                    &exp,
                    None,
                    false,
                    &kinds,
                    cfg.steps_per_byte.max(1),
                )
                .map_err(|e| e.to_string())?;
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

/// Feed one line's bytes to the engine as a byte stream (B=1) and print the
/// tape line for scored bytes. `line` is the scored input; `tail_target` is
/// the byte that FOLLOWS the line's last byte in the stream: the line's own
/// `\n` terminator for newline-terminated lines (and for the empty-line
/// feed), or the final byte of an EOF-terminated line for its body — so no
/// target is ever invented (review fix: the EOF-final byte used to be
/// scored against an invented b'\n' that never existed in the stream).
///
/// Returns `Ok(None)` for the frozen learn-off empty feed (b'\n' fed,
/// predicted, nothing scored/printed/counted); `Ok(Some(n))` otherwise,
/// with `n` = number of temporal (learn) steps fed = scored byte count.
/// Scoring (tape/hits/losses) happens regardless of the learn gate — a
/// frozen line still reports predictions against its real targets.
///
/// `pub(crate)` (FIX-C1/T27): the gpu-contract pin drives this REAL
/// production feed path from its own textual include (it also drives the
/// chat.rs twin), so the REPL's per-line entry must be crate-visible.
/// Behavior-neutral: run_repl remains the only production call site.
pub(crate) fn feed_line(
    engine: &mut Engine,
    line: &[u8],
    tail_target: u8,
    learn: bool,
    totals: &mut Totals,
    window: u32,
    steps_per_byte: u32,
) -> Result<Option<u64>, String> {
    let k = steps_per_byte.max(1);
    if line.is_empty() {
        debug_assert_eq!(tail_target, b'\n', "empty feeds are newline-terminated");
        // 2.3: the empty-line feed is ONE byte group — K−1 Frozen held
        // steps + the boundary step (Scored on learn paths, Frozen when
        // frozen), in ONE call (§D.4: "empty-line feed becomes one
        // K-step group"). FIX-M1: the expansion input is the SINGLE b'\n'
        // byte — expand_steps_per_byte turns it into exactly the ONE
        // K-group (K expanded steps), so the declared `steps` (k) and the
        // expanded lengths agree. Feeding the k-byte repeat here expanded
        // to K·K steps against a declared k and died on the engine's
        // bytes-length guard, aborting every session that fed an empty
        // line with --steps-per-byte > 1.
        let (exp, kinds) = Engine::expand_steps_per_byte(
            &[b'\n'],
            k,
            if learn { StepKind::Scored } else { StepKind::Frozen },
        );
        // FIX-C1 target rule for the empty line: the group's scored
        // boundary step predicts the byte that FOLLOWS the group — the
        // documented feed_line contract gives the empty feed tail_target
        // = b'\n' ("the line's own \n terminator … (and for the
        // empty-line feed)"), which is exactly the boundary entry below.
        // The held-step entries are inert on learn paths (the engine
        // uploads NO_TARGET for a learn-path Frozen step) and carry the
        // fed byte for the length/range validation only.
        let targets = if learn { vec![b'\n'; k as usize] } else { Vec::new() };
        let out = engine
            .run_window_steps_kinds(
                &exp,
                if learn { Some(&targets[..]) } else { None },
                learn,
                &kinds,
                k,
            )
            .map_err(|e| e.to_string())?;
        if !learn {
            // Frozen empty feed: state advanced, nothing scored.
            return Ok(None);
        }
        // The scored byte's loss/pred live at the group's BOUNDARY slot:
        // the slot index of the boundary step of group 0 (= K−1 expanded
        // steps × batch of 1). `boundary_slots` maps the whole call's slots
        // to boundary indices — one group ⇒ the single slot [K−1].
        let slots = Engine::boundary_slots(k, k);
        debug_assert_eq!(slots, vec![k as usize - 1], "one K-group's boundary");
        let slot = (k as usize - 1) * 1; // batch = 1: slot = step index
        let hit = out.pred[slot] == b'\n';
        totals.bytes += 1;
        totals.hits += u64::from(hit);
        let loss = out.losses[slot] as f64;
        totals.loss_sum += loss;
        let tape = if hit { "." } else { "x" };
        println!(
            "{tape} acc {}/1 {:.0}% loss {loss:.3} (run acc {:.3})",
            u64::from(hit),
            u64::from(hit) as f32 * 100.0,
            totals.acc()
        );
        return Ok(Some(1));
    }
    // bytes[i] fed at step i; target(i) = bytes[i+1], and the line's last
    // byte targets `tail_target` (the stream's real follow-up byte).
    // 2.3: each byte is fed as ONE group of K simulation steps (§D.4) —
    // held (Frozen) steps + the boundary step; the tape/tape-indices key on
    // the BOUNDARY slots only (per-byte semantics unchanged at any K). The
    // per-call chunk `steps` below is BYTES_PER_CALL = window / K (floor),
    // so the expanded call never exceeds the window grid (§D.2(5); the CLI
    // validation guarantees K ≤ window).
    let n = line.len();
    let mut targets = Vec::with_capacity(n);
    targets.extend_from_slice(&line[1..]);
    targets.push(tail_target);
    let bytes_per_call = (window as usize / k as usize).max(1);
    let mut hits = 0u64;
    let mut loss_sum = 0.0f64;
    let mut tape = String::new();
    let mut done = 0usize;
    while done < n {
        let n_bytes = bytes_per_call.min(n - done);
        // Expand the chunk per byte: the expanded row interleave is
        // byte-major per stream (batch B = 1 in run mode): group m's K
        // steps live at [m·K, m·K + K).
        let chunk = &line[done..done + n_bytes];
        let kind = if learn { StepKind::Scored } else { StepKind::Frozen };
        let (exp, kinds) = Engine::expand_steps_per_byte(chunk, k, kind);
        // FIX-C1 (legacy semantics, train.rs:597-shaped): the scored
        // boundary step of byte group m learns to predict the byte that
        // FOLLOWS the group in the stream — for in-line groups that is
        // the NEXT fed byte, and for the line's very last byte it is
        // tail_target (the line's real '\n', or the stream's follow-up
        // byte). The fed byte itself is NEVER its own target
        // (self-prediction corrupted the learning signal at every K
        // including the default K = 1). Interior chunk ends take the
        // next chunk's FIRST byte (exactly what the legacy full-line
        // target vector sliced `targets[done..]` carried across chunk
        // boundaries — targets were built once from `line[1..] +
        // tail_target` and chunk-sliced). Held-step entries ride along
        // inert on learn paths (the engine uploads NO_TARGET for a
        // learn-path Frozen step — §D.2(4)) and satisfy the length and
        // readout-range validation only; the SAME slice is passed for
        // frozen calls (learn = false), where the legacy rule uploads
        // the caller's target bytes on every step (the frozen tail arm)
        // and the host recompute scores them — the legacy frozen tape.
        let next_after_chunk = if done + n_bytes < n {
            Some(line[done + n_bytes])
        } else {
            None
        };
        let exp_targets: Vec<u8> = {
            let mut t = Vec::with_capacity(exp.len());
            for (ts, &b) in exp.iter().enumerate() {
                let last_of_group = ts % k as usize == k as usize - 1;
                if last_of_group {
                    // The boundary step's target: the byte AFTER the
                    // group — at batch B = 1 the group's fed byte is
                    // chunk[ts / k], so its follower is the next chunk
                    // entry, or the stream's real follow-up byte.
                    t.push(if ts + 1 < exp.len() {
                        exp[ts + 1]
                    } else if let Some(nb) = next_after_chunk {
                        nb
                    } else {
                        // The final expanded slot of the final chunk:
                        // the line's real follow-up byte — never an
                        // invented byte.
                        tail_target
                    });
                } else {
                    // Held (Frozen) slot: inert on learn paths; the fed
                    // byte keeps the slice in-range for validation.
                    t.push(b);
                }
            }
            t
        };
        let out = engine
            .run_window_steps_kinds(
                &exp,
                Some(&exp_targets[..]),
                learn,
                &kinds,
                n_bytes as u32 * k,
            )
            .map_err(|e| e.to_string())?;
        // Tape/loss iterate the BOUNDARY slots only (per byte, as at K = 1;
        // the targets indices for the boundary of group m = done + m).
        for (m, &slot) in Engine::boundary_slots(n_bytes as u32 * k, k)
            .iter()
            .enumerate()
        {
            let hit = out.pred[slot] == targets[done + m];
            if hit {
                hits += 1;
                tape.push('.');
            } else {
                tape.push('x');
            }
            loss_sum += out.losses[slot] as f64;
        }
        done += n_bytes;
    }
    totals.bytes += n as u64;
    totals.hits += hits;
    totals.loss_sum += loss_sum;
    let mean = loss_sum / n as f64;
    let pct = hits as f32 / n as f32 * 100.0;
    println!(
        "{tape} acc {hits}/{n} {pct:.0}% loss {mean:.3} (run acc {:.3})",
        totals.acc()
    );
    Ok(Some(n as u64))
}

/// Save the current engine model with the host-maintained cumulative
/// steps_trained (loaded base + session steps).
///
/// When `state` is on, the engine's FULL NETWORK STATE is attached to the
/// model before saving, so the file carries the recurrent + adaptive
/// buffers and the next `run --load` starts WARM (the REPL's streaming
/// context survives the reload). The run-mode cursor stays 0 (there is no
/// corpus in run mode).
fn save_repl(
    engine: &Engine,
    trained: u64,
    path: &std::path::Path,
    state: bool,
) -> Result<(), String> {
    let mut m = engine.read_model().map_err(|e| e.to_string())?;
    m.meta.steps_trained = trained;
    if state {
        m.state = Some(engine.read_state().map_err(|e| e.to_string())?);
    } else {
        m.state = None;
    }
    m.save(path)
}

/// Strip ALL trailing b'\r' (mirrors the old `str::trim_end_matches('\r')`
/// on the UTF-8 view; now also applied to non-UTF-8 lines, which used to
/// abort the session instead).
fn strip_trailing_cr(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b'\r' {
        end -= 1;
    }
    &bytes[..end]
}

fn on_off(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}
