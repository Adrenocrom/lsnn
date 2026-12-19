//! lsnn — LSNN byte-level prediction on WGPU.
//!
//! P1 foundation: deterministic rng, topology/block packing, savefile + JSON.
//! P2 GPU engine + shaders. P3 CLI modes (hand-rolled no-clap parser):
//!   lsnn train    — corpus training (strided batch windows, e-prop online)
//!   lsnn run      — stdin REPL with online learning + /commands
//!   lsnn chat     — turn-based chat REPL: learn on user input, frozen
//!                   argmax replies
//!   lsnn generate — frozen (or temperature-sampled) text generation
//! Bytes, not tokens: all I/O is UTF-8 bytes (256 in/out channels).
//!
//! Exit codes: 2 = usage/validation error, 1 = runtime error, 0 = ok.
//! Every process exit is owned by `real_main` (`split_mode` reports a result
//! instead of exiting internally), and flags are governed per mode: a flag
//! outside the chosen mode's accepted set is a usage error, never a
//! silently-ignored no-op (e.g. `generate --save out.lsnn` did nothing and
//! would now exit 2).

mod chat;
mod gpu;
mod rng;
mod run;
mod savefile;
mod topology;
mod train;

// `gen` is a reserved keyword; the file keeps its contract name (src/gen.rs).
#[path = "gen.rs"]
mod textgen;

use chat::ChatCfg;
use run::RunCfg;
use savefile::WoutInit;
use std::path::PathBuf;
use textgen::GenCfg;
use train::TrainCfg;

const USAGE: &str = "\
lsnn — LSNN byte-level prediction on WGPU (e-prop online learning)

USAGE:
  lsnn <MODE> [FLAGS]

MODES:
  train      train on a UTF-8 corpus file, save the model
  run        stdin REPL: learn per line, byte-prediction tape, /commands
  chat       stdin chat REPL: learn on your input, frozen argmax replies
  generate   frozen / temperature-sampled text generation from a prompt

Global note: everything is byte-level UTF-8; generated output may split
multibyte characters at the --len boundary (printed lossy via U+FFFD).
Flags are enforced per mode: a flag outside the chosen mode's accepted
set is a usage error (exit 2).

FLAGS (--key value; enforced PER MODE — a flag outside the mode's
accepted set is a usage error, exit 2):
  --source PATH          corpus file (train); prompt head source (generate)
  --hidden LIST          hidden layers, comma-separated, min 2 layers,
                         each >= 1 neuron, e.g. \"1024,2048\" (default: none —
                         needed to TRAIN without --load) (train only)
  --allow-big            permit any hidden layer > 2048 neurons
                         (without it, layer > 2048 errors) (train only)
  --batch N              stream batch B, 1..=32 (default 1; train only)
  --window N             temporal window T, 1..=4096 (default 32)
  --steps N              training windows 1..=10000000 (train; default 200)
  --eta F                hidden learning rate (default 0.005; train, run)
  --eta-out F            readout learning rate (default 0.001; train, run)
  --eta-bias <rate>        readout-bias learning rate (default: eta-out)
  --l2-wout <rate>         decoupled WOUT weight decay, once per learn
                           step: w = w * (1 - min(eta-out * rate / window,
                           0.5)) on the readout matrix only (the per-window
                           compound over window T equals ≈ eta-out * rate),
                           NOT through the gradient,
                           NOT the hidden-side lambda-reg; a loaded model's
                           stored l2_wout > 0 wins over the flag; 0 = off)
                           (default 0.0 = off) (train only)
  --lambda-reg F         rate-regularizer strength (default 0.001; train, run)
  --reset-rates          train+--load only: with this flag, every rate the
                         user explicitly passes on THIS invocation
                         (--eta, --eta-out, --eta-bias, --l2-wout,
                         --lambda-reg) overrides the model's stored meta
                         value (warm-start schedule re-weighting). Without
                         it, stored meta rates win over CLI on --load
                         (today's precedence, unchanged). Rates NOT passed
                         keep the stored values (a partial reset is fine).
                         An explicit CLI 0.0 IS honored as a real zero
                         rate (not the 0.0-unset convention of
                         --eta-bias/--l2-wout on load). Without --load the
                         flag is a usage error; with --load but zero
                         explicitly-passed rates it is an accepted no-op.
                         Nothing else is reset (weights, state, seed,
                         optimizer gates/moments, window/batch, topology
                         are the stored model's values).
                         (train only)
  --tau-a F              ALIF adaptation tau in ms, > 0 (default 2000; train)
  --beta F               adaptation strength (default 0.07; train)
  --alif-fraction F      fraction of ALIF neurons per layer, 0..=1
                         (default 0.25; train)
  --refrac N             refractory steps (default 2; train)
  --r-target F           target firing rate Hz (default 10.0; train)
  --fb-scale F           feedback-matrix init scale (default 1.0; train)
  --seed N               init/sampling seed u64 (default 42)
  --load PATH            load a previously saved .lsnn model
  --save PATH            save target (default \"model.lsnn\"; train, run,
                         chat)
  --state on|off         save/restore the full network state (recurrent +
                         adaptive buffers) with the model file (default on;
                         train, run, chat, generate)
  --learn on|off         start the REPL learning on/off (default on;
                         run, chat)
  --autosave-k N         autosave every N windows (train) / N learned lines
                         (run) / N learned turns (chat)
                         (default 0 = off; train, run, chat)
  --burn-in B            NO_TARGET-mask the first min(B, T) BYTE GROUPS of
                         reset windows (the reset window itself; loss/gradient
                         stay 0; bytes still feed the engine) (default 0 = off;
                         B without --reset-every is an accepted no-op)
                         (train only)
  --reset-every K        randomized in-training state RESET every K windows
                         (K >= 1; each reset clears the network state and
                         re-baselines the drift) (train only)
  --reset-jitter J       deterministic +/-J-window jitter on the reset
                         interval, J < K, from the training rng stream
                         (default 0; requires --reset-every) (train only)
  --noise-std S          per-step Gaussian current noise on the hidden
                         neurons (perturbation training; hit states during
                         train AND burn-in windows regardless of target
                         masking; deterministic per --seed + window index)
                         (default 0.0 = off; --noise-std 0 is an accepted
                         no-op) (train only)
  --init-wout <mode>     fresh-readout init: gauss|zero|small (train only, default gauss)
  --learn-bias on|off    LEARN the per-hidden-neuron bias current I_bias
                         (ideas.md: move the baseline excitability OUT of
                         the volatile adaptive-threshold state into model
                         parameters; the bias is ALWAYS applied — its
                         saved values — even when learning is off)
                         (default off; train only)
  --steps-per-byte K     each input byte occupies K simulation steps: K-1
                         held (frozen) steps + 1 scored group-boundary step
                         (each mode's banner states the schedule; NOT
                         persisted with the model — a K != 1 run against a
                         K = 1-trained model changes the temporal input
                         pattern, which is the user's explicit choice)
                         (default 1 = off; train, run, chat, generate)
  --adam on|off          adaptive optimizer (Adam) on the per-step gradient
                         reduction of EVERY learned parameter (hidden W,
                         readout WOUT, readout bias, hidden bias): replaces
                         the plain clamped SGD with bias-corrected Adam
                         moments (memory = 2 f32/parameter, NOT batch
                         streams). The moments are ENGINE RUNTIME STATE —
                         NOT saved in the model file — so an engine
                         construction or model load warm-restarts m = v = 0
                         (t resets to 0); saving does NOT restart the
                         running engine
                         (default off = the legacy clamped-SGD path;
                         train, run, chat)
  --adam-beta1 F         Adam first-moment decay, finite in [0,1) (default
                         0.9; train, run, chat)
  --adam-beta2 F         Adam second-moment decay, finite in [0,1) (default
                         0.999; train, run, chat)
  --adam-eps F           Adam denominator epsilon, finite > 0 (default
                         1e-8; train, run, chat)
  --kp on|off            Kolen-Pollack feedback alignment (weight mirror):
                         every readout reduce step applies a = 1 -
                         --kp-decay and a*W - dw to BOTH WOUT and the
                         feedback matrix FB (same dw, same decay) — FB
                         becomes learnable and the fixed-random-FB gradient
                         gap closes toward BPTT-quality signals. FB is
                         persisted in the model file as usual (section 3)
                         (default off; train, run, chat)
  --kp-decay F           KP decay d, finite in [0,1) (default 0.001 — the
                         mirror step shrinks both matrices by 0.1% per
                         learn step and recenters them at their common
                         fixed point; train, run, chat)
  --len N                bytes to generate 1..=1000000 (generate; default 64)
  --temperature F        0 = argmax, > 0 = softmax sampling (default 0.0;
                         generate only)
  --prompt STRING        generation prompt (else --source head, else a
                         deterministic 1-byte default context) (generate only)
  --help                 this text (honoured at any argument position)

RUN REPL COMMANDS (stdin, one per line):
  /save [path]           save the model (default: --save path)
  /stats                 lines/bytes/hits/accuracy/steps_trained +
                         weight drift since the last /reset (or start)
  /reset                 clear network state + running counters
                         (also re-baselines the /stats drift)
  /learn on|off          toggle online learning for subsequent lines
  /quit                  leave the REPL (EOF also ends it)

CHAT REPL COMMANDS (stdin, one per line):
  /save [path]           save the model (default: --save path)
  /stats                 turns/bytes/hits/accuracy + steps_trained +
                         drift since reset
  /reset                 clear network state + counters
  /learn on|off          toggle online learning (applies to user input only)
  /quit                  leave the chat (EOF also ends it)

  Learning applies to USER input only (targets are the real next bytes).
  Replies are frozen argmax continuations of the network (never learning
  targets). Chat never builds a fresh model: --load is required.

EXAMPLES:
  lsnn train --source corpus.txt --hidden 1024,2048 --steps 2000
  lsnn run --load model.lsnn --learn on
  lsnn chat --load model.lsnn
  lsnn generate --load model.lsnn --prompt \"Once \" --len 400 --temperature 0.8
";

/// Short usage line printed by usage errors (the full table is one
/// `lsnn --help` away — kept out of error noise).
const USAGE_SHORT: &str = "\
usage: lsnn <MODE> [FLAGS]        modes: train, run, chat, generate
try `lsnn --help` for the full flag table";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Train,
    Run,
    Chat,
    Generate,
    Help,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Train => "train",
            Mode::Run => "run",
            Mode::Chat => "chat",
            Mode::Generate => "generate",
            Mode::Help => "help",
        }
    }
}

/// Per-mode flag governance (review fix): flags outside the mode's accepted
/// set are rejected (exit 2) instead of being silently ignored per mode cfg.
const TRAIN_FLAGS: &[&str] = &[
    "--source", "--hidden", "--batch", "--window", "--steps", "--eta",
    "--eta-out", "--eta-bias", "--l2-wout", "--reset-rates", "--lambda-reg",
    "--tau-a",
    "--beta", "--alif-fraction",
    "--refrac", "--r-target", "--fb-scale", "--seed", "--load", "--save",
    "--autosave-k", "--allow-big", "--state", "--burn-in", "--reset-every",
    "--reset-jitter", "--noise-std", "--init-wout", "--learn-bias",
    "--steps-per-byte",
    "--adam", "--adam-beta1", "--adam-beta2", "--adam-eps", "--kp",
    "--kp-decay",
];
const RUN_FLAGS: &[&str] = &[
    "--load", "--save", "--learn", "--autosave-k", "--window", "--state",
    "--steps-per-byte", "--adam", "--adam-beta1", "--adam-beta2",
    "--adam-eps", "--kp", "--kp-decay",
];
/// Chat shares run's surface exactly (same flags, same REPL commands plus
/// /help) — an alias, not a copy, so the two sets cannot drift apart.
const CHAT_FLAGS: &[&str] = RUN_FLAGS;
const GEN_FLAGS: &[&str] = &[
    "--load", "--prompt", "--source", "--len", "--temperature", "--seed",
    "--state", "--steps-per-byte",
];
/// Every flag this parser knows (anything else is "unknown flag").
const KNOWN_FLAGS: &[&str] = &[
    "--allow-big", "--source", "--hidden", "--batch", "--window", "--steps",
    "--eta", "--eta-out", "--eta-bias", "--l2-wout", "--reset-rates",
    "--lambda-reg",
    "--tau-a", "--beta",
    "--alif-fraction", "--refrac", "--r-target", "--fb-scale", "--seed",
    "--load", "--save", "--autosave-k", "--len", "--temperature", "--prompt",
    "--learn", "--state", "--burn-in", "--reset-every", "--reset-jitter",
    "--noise-std", "--init-wout", "--learn-bias", "--steps-per-byte",
    "--adam",
    "--adam-beta1", "--adam-beta2", "--adam-eps", "--kp", "--kp-decay",
];

/// Upper bounds enforced by the single validation pass (clear ranges in the
/// error messages; the engine would fail later and less clearly).
const MAX_WINDOW: u32 = 4096;
const MAX_STEPS: u32 = 10_000_000;
const MAX_LEN: u32 = 1_000_000;
/// Part 2 (2.3): `--steps-per-byte` cap (1..=16, §D.3).
const MAX_STEPS_PER_BYTE: u32 = 16;

fn mode_flagset(mode: Mode) -> &'static [&'static str] {
    match mode {
        Mode::Train => TRAIN_FLAGS,
        Mode::Run => RUN_FLAGS,
        Mode::Chat => CHAT_FLAGS,
        Mode::Generate => GEN_FLAGS,
        // Help never reaches parse_flags (real_main handles it before).
        Mode::Help => &[],
    }
}

fn flag_allowed(mode: Mode, key: &str) -> bool {
    mode_flagset(mode).contains(&key)
}

/// Comma-joined accepted-flag list for the governance error message.
fn accepted_list(mode: Mode) -> String {
    mode_flagset(mode)
        .iter()
        .copied()
        .collect::<Vec<_>>()
        .join(", ")
}

const DEFAULT_SAVE: &str = "model.lsnn";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = real_main(&argv);
    std::process::exit(code);
}

fn real_main(argv: &[String]) -> i32 {
    match split_mode(argv) {
        Err(e @ SplitError::MissingSubcommand) => {
            eprintln!("error: {e}\n\n{USAGE}");
            2
        }
        Err(e @ SplitError::Unknown(_)) => {
            // Unknown SUBCOMMAND prints the short usage line too (the old
            // parser printed only the error line and exited 2 internally).
            eprintln!("error: {e}\n\n{USAGE_SHORT}");
            2
        }
        Ok((Mode::Help, _)) => {
            print!("{USAGE}");
            0
        }
        Ok((mode, rest)) => match parse_flags(rest, mode) {
            Err(FlagError::Help) => {
                // --help / -h is honoured at ANY position.
                print!("{USAGE}");
                0
            }
            Err(FlagError::Bad(msg)) => {
                eprintln!("error: {msg}\n\n{USAGE_SHORT}");
                2
            }
            Ok(f) => {
                // Mode-cfg usage errors (checked BEFORE dispatch, exit 2): a
                // mode that cannot possibly run with the parsed flag bag is
                // a usage error, not a runtime one — a chat session can
                // never start without a model to load (chat has no fresh
                // --hidden build and no seed sampling to fall back on).
                if let Some(msg) = cfg_usage_error(mode, &f) {
                    eprintln!("error: {msg}\n\n{USAGE_SHORT}");
                    2
                } else {
                    let cfg = match mode {
                        Mode::Train => Cfg::Train(f),
                        Mode::Run => Cfg::Run(f),
                        Mode::Chat => Cfg::Chat(f),
                        Mode::Generate => Cfg::Generate(f),
                        Mode::Help => unreachable!("help handled above"),
                    };
                    match dispatch(cfg) {
                        Ok(()) => 0,
                        Err(e) => {
                            eprintln!("error: {e}");
                            1
                        }
                    }
                }
            }
        },
    }
}

/// parse_flags outcome: `--help` seen at any position (exit 0) vs a usage
/// error (exit 2). Real errors are handed around as `String` and converted
/// via `From`.
enum FlagError {
    Help,
    Bad(String),
}

impl From<String> for FlagError {
    fn from(msg: String) -> FlagError {
        FlagError::Bad(msg)
    }
}

/// Failure of the first-argument mode split; `real_main` owns the exit.
enum SplitError {
    MissingSubcommand,
    Unknown(String),
}

impl std::fmt::Display for SplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SplitError::MissingSubcommand => {
                write!(f, "missing subcommand (expected train, run, chat or generate)")
            }
            SplitError::Unknown(s) => write!(
                f,
                "unknown subcommand '{s}' (expected train, run, chat or \
                 generate — try `lsnn --help`)"
            ),
        }
    }
}

fn split_mode(argv: &[String]) -> Result<(Mode, &[String]), SplitError> {
    let first = argv.first().ok_or(SplitError::MissingSubcommand)?;
    let mode = match first.as_str() {
        "train" => Mode::Train,
        "run" => Mode::Run,
        "chat" => Mode::Chat,
        "generate" => Mode::Generate,
        "--help" | "-h" | "help" => Mode::Help,
        other => return Err(SplitError::Unknown(other.to_string())),
    };
    Ok((mode, &argv[1..]))
}

/// Mode-level flag-bag usage error (checked in real_main BEFORE dispatch, so
/// it exits 2 with the short usage): `chat` cannot possibly run without
/// `--load` — chat mode builds no fresh model (its cfg carries no hidden
/// list and consumes no seed). The `train`/`run`/`generate` equivalents
/// keep their wording and exit-1 classification (legacy contract pinned by
/// the existing tests; the messages live in `dispatch`).
fn cfg_usage_error(mode: Mode, f: &Flags) -> Option<String> {
    if mode == Mode::Chat && f.load.is_none() {
        return Some(
            "chat requires --load model.lsnn (chat mode builds no fresh \
             model; --hidden is train-only)"
                .to_string(),
        );
    }
    None
}

enum Cfg {
    Train(Flags),
    Run(Flags),
    Chat(Flags),
    Generate(Flags),
}

fn dispatch(cfg: Cfg) -> Result<(), String> {
    match cfg {
        Cfg::Train(f) => {
            let source = f.source.clone().ok_or("train requires --source PATH")?;
            if f.hidden.is_none() && f.load.is_none() {
                return Err("train requires --hidden \"n1,n2\" (or --load model.lsnn)".to_string());
            }
            let neuron = f.neuron()?;
            // --reset-rates: build the CLI-priority reset map from the
            // per-arm explicit markers (see Flags::reset_rates). Only the
            // five rates are reset — nothing else in the model. With zero
            // rates passed (a bare --reset-rates) the map is all-None and
            // the loader is an exact no-op (accepted, see the flag table).
            // marker.map(|_| value) is the (was-explicitly-passed, value)
            // → Option<value> join: an explicitly passed 0.0 lands as
            // Some(0.0) — a REAL zero, not an unset.
            let rate_reset = train::RateReset {
                eta: f.eta_given.map(|_| f.eta),
                eta_out: f.eta_out_given.map(|_| f.eta_out),
                eta_bias: f.eta_bias_explicit.map(|_| f.eta_bias.unwrap_or(0.0)),
                l2_wout: f.l2_wout_explicit.map(|_| f.l2_wout.unwrap_or(0.0)),
                lambda_reg: f.lambda_reg_given.map(|_| f.lambda_reg),
            };
            let cfg = TrainCfg {
                source,
                load: f.load.clone(),
                save: f.save.clone().unwrap_or_else(|| DEFAULT_SAVE.into()),
                hidden: f.hidden,
                allow_big: f.allow_big,
                neuron,
                batch: f.batch,
                window: f.window,
                steps: f.steps,
                eta: f.eta,
                eta_out: f.eta_out,
                eta_bias: f.eta_bias,
                l2_wout: f.l2_wout,
                rate_reset,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                autosave_k: f.autosave_k,
                state: f.state_runtime,
                burn_in: f.burn_in,
                reset_every: f.reset_every,
                reset_jitter: f.reset_jitter,
                noise_std: f.noise_std,
                init_wout: f.init_wout,
                learn_bias: f.learn_bias,
                steps_per_byte: f.steps_per_byte,
                optim: gpu::OptimCfg {
                    adam: f.adam,
                    adam_beta1: f.adam_beta1,
                    adam_beta2: f.adam_beta2,
                    adam_eps: f.adam_eps,
                    kp: f.kp,
                    kp_decay: f.kp_decay,
                },
            };
            train::run_train(&cfg)
        }
        Cfg::Run(f) => {
            // Flag governance makes --hidden unreachable in run mode (it is
            // train-only), so a model can only come from --load.
            if f.hidden.is_none() && f.load.is_none() {
                return Err("run requires --load model.lsnn (run mode builds no \
                            fresh model; --hidden is train-only)"
                    .to_string());
            }
            let neuron = f.neuron()?;
            let cfg = RunCfg {
                load: f.load.clone(),
                save: f.save.clone().unwrap_or_else(|| DEFAULT_SAVE.into()),
                hidden: f.hidden,
                allow_big: f.allow_big,
                neuron,
                window: f.window,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                learn: f.learn_runtime,
                autosave_k: f.autosave_k,
                state: f.state_runtime,
                steps_per_byte: f.steps_per_byte,
                optim: gpu::OptimCfg {
                    adam: f.adam,
                    adam_beta1: f.adam_beta1,
                    adam_beta2: f.adam_beta2,
                    adam_eps: f.adam_eps,
                    kp: f.kp,
                    kp_decay: f.kp_decay,
                },
            };
            run::run_repl(&cfg)
        }
        Cfg::Chat(f) => {
            // Flag governance makes --hidden unreachable in chat mode (it is
            // train-only), so a model can only come from --load. The exit-2
            // usage error for a missing --load lives in `cfg_usage_error`
            // (real_main, pre-dispatch); this branch is the defensive net
            // if the dispatch wiring ever changes.
            if f.hidden.is_none() && f.load.is_none() {
                return Err("chat requires --load model.lsnn (chat mode builds \
                            no fresh model; --hidden is train-only)"
                    .to_string());
            }
            let neuron = f.neuron()?;
            let cfg = ChatCfg {
                load: f.load.clone(),
                save: f.save.clone().unwrap_or_else(|| DEFAULT_SAVE.into()),
                window: f.window,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                neuron,
                learn: f.learn_runtime,
                autosave_k: f.autosave_k,
                state: f.state_runtime,
                steps_per_byte: f.steps_per_byte,
                optim: gpu::OptimCfg {
                    adam: f.adam,
                    adam_beta1: f.adam_beta1,
                    adam_beta2: f.adam_beta2,
                    adam_eps: f.adam_eps,
                    kp: f.kp,
                    kp_decay: f.kp_decay,
                },
            };
            chat::run_chat(&cfg)
        }
        Cfg::Generate(f) => {
            // Flag governance makes --hidden unreachable in generate mode
            // (train-only), so a model can only come from --load.
            if f.hidden.is_none() && f.load.is_none() {
                return Err(
                    "generate requires --load model.lsnn (generate mode builds \
                     no fresh model; --hidden is train-only)"
                        .to_string(),
                );
            }
            // Prompt: --prompt > --source head > default context (gen.rs).
            let neuron = f.neuron()?;
            let cfg = GenCfg {
                load: f.load.clone(),
                source: f.source.clone(),
                prompt: f.prompt.clone(),
                prompt_explicitly_empty: f.prompt_explicitly_empty(),
                hidden: f.hidden,
                allow_big: f.allow_big,
                neuron,
                window: f.window,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                len: f.len,
                temperature: f.temperature,
                state: f.state_runtime,
                steps_per_byte: f.steps_per_byte,
            };
            textgen::run_generate(&cfg)
        }
    }
}

/// Raw flag bag (defaults per task contract). `hidden` carries the parsed
/// layer sizes (the single validation pass fills it from `hidden_raw`).
struct Flags {
    source: Option<PathBuf>,
    hidden_raw: Option<String>,
    hidden: Option<Vec<usize>>,
    allow_big: bool,
    batch: u32,
    window: u32,
    steps: u32,
    eta: f32,
    eta_out: f32,
    /// `--eta-bias <rate>` (train): the readout-bias learning rate,
    /// decoupling it from the WOUT dose (`--eta-out`). `None` = NOT GIVEN —
    /// the effective rate is `eta_out` (the exact pre-flag behaviour);
    /// `Some(v)` overrides ONLY the bias rate. Validation mirrors
    /// `--eta-out` (finite >= 0; 0 = a legitimate off switch for the
    /// readout-bias learning).
    eta_bias: Option<f32>,
    /// `--l2-wout <rate>` (train): the DECOUPLED weight-decay rate on the
    /// readout WOUT only (AdamW-style direct multiply AFTER the WOUT
    /// update, applied once per learn step of the window, with
    /// k = clamp((eta_out/T)·rate, 0, 0.5) per step — so the per-window
    /// compound of the T per-step shrinks ≈ 1 − eta_out·rate is the
    /// window-count-invariant dose — NOT through the gradient, where
    /// Adam's per-coordinate normalization would rescale the term away).
    /// `None` = NOT GIVEN — the effective
    /// rate is 0.0 (decay OFF, the bit-identical pre-flag default).
    /// Validation (the single pass, `--eta-out` shape): finite >= 0
    /// (0 = an accepted explicit off).
    l2_wout: Option<f32>,
    /// `--reset-rates` (train only, boolean no-value flag): on a
    /// `--load`ed model, every rate the user EXPLICITLY passed on this
    /// invocation overrides the stored meta value (warm-start rate
    /// lever). Without the flag the stored values win for ALL rates
    /// (the bit-identical pre-flag behaviour, eta/eta_out/lambda_reg/
    /// eta_bias/l2_wout alike). Track presence with Option-fied flags:
    /// the eta/eta_out/lambda_reg parse arms stamp `*_given = Some(())`
    /// and every rate arm stamps its own `*_explicit = Some(())` (the
    /// value stays in the plain f32 field) — a plain field cannot
    /// distinguish "user passed --eta 0.002" from "flag default", and a
    /// value==default heuristic would misfire exactly on the
    /// reset-the-default case the flag exists for (e.g. stored
    /// lambda_reg 0.042, user re-passes the default 0.001 and WANTS the
    /// 0.001). Validation: requires --load; `Some(true)` with zero
    /// explicitly-passed rates is an accepted NO-OP (help text).
    reset_rates: bool,
    /// Explicitly-passed markers for the five reset rates (see
    /// `reset_rates`). `Some(())` = the flag was given with a
    /// well-formed value on THIS invocation.
    eta_given: Option<()>,
    eta_out_given: Option<()>,
    eta_bias_explicit: Option<()>,
    l2_wout_explicit: Option<()>,
    lambda_reg_given: Option<()>,
    lambda_reg: f32,
    tau_a: f32,
    beta: f32,
    alif_fraction: f32,
    refrac: u32,
    r_target: f32,
    fb_scale: f32,
    seed: u64,
    load: Option<PathBuf>,
    save: Option<PathBuf>,
    autosave_k: u32,
    len: u32,
    temperature: f32,
    prompt: Option<String>,
    learn_runtime: bool,
    /// Whether the FULL network state (recurrent + adaptive buffers) is
    /// written to / read from the model file. Default ON: a reload that
    /// drops the state is a cold boot, which regresses training.
    state_runtime: bool,
    /// P7 `--burn-in B` (train): NO_TARGET-mask the first `min(B, T)` BYTE
    /// GROUPS of reset windows (the reset window itself — burn-in never
    /// spans windows; each byte group is one scored step at
    /// `--steps-per-byte 1`). Default 0 = no masking.
    burn_in: u32,
    /// P7 `--reset-every K` (train): reset the engine state every K
    /// windows. Default None = never reset.
    reset_every: Option<u32>,
    /// P7 `--reset-jitter J` (train): ±J window jitter on the reset
    /// interval (J < K). Default None = 0 (no jitter).
    reset_jitter: Option<u32>,
    /// P7 B2 `--noise-std S` (train): per-step Gaussian current noise std on
    /// the hidden neurons (train AND burn-in windows). Default 0.0 = off —
    /// the exact zero path, bit-identical to the pre-B2 engine. Validation:
    /// finite >= 0 (0 explicitly accepted as a no-op).
    noise_std: f32,
    /// P7 B3 `--learn-bias on|off` (train): LEARN the per-hidden-neuron
    /// bias current I_bias (ideas.md: baseline excitability lives in
    /// parameters, not in the volatile adaptive-threshold state — the
    /// score then survives state resets/cold boots). The IBIAS buffer
    /// ALWAYS exists and is ALWAYS applied (zeros ⇒ the bit-exact pre-B3
    /// run); only LEARNING it is gated. Default off (bit-identical legacy).
    learn_bias: bool,
    /// `--init-wout <mode>` (train, default Gauss): fresh-model READOUT
    /// WOUT init — `gauss` keeps the seeded random init (BIT-IDENTICAL to
    /// the pre-flag default), `zero` starts the readout at all zeros (the
    /// saturated-softmax on-ramp: the dead zone is never reached by
    /// construction), `small` rescales the SAME gauss draws by 0.01.
    /// Fresh-init only (a loaded model keeps its file's WOUT) and NEVER
    /// persisted (schedule-flag class, like `--noise-std`). BIASES are
    /// never affected. Unknown values are a parse error listing the
    /// choices (`--noise-std`-class flag, train-only).
    init_wout: WoutInit,
    /// Part 2 (2.3) `--steps-per-byte K` (default 1 = OFF, the pre-2.3
    /// engine): a fed byte occupies K simulation steps — K−1 Frozen (held)
    /// steps + 1 scored group-boundary step. Train-schedule flag class
    /// (like `--noise-std`): NOT persisted in the savefile. Validation
    /// (the single pass): `K ∈ 1..=16` AND `K ≤ --window` (the `≤ window`
    /// bound makes `bytes_per_call = window/K ≥ 1` hold in the mode loops,
    /// §D.3). The mode banner states the temporal-pattern change for a
    /// K ≠ 1 run against a K = 1-trained model.
    steps_per_byte: u32,
    /// 3.2 `--adam` (default off): the Adam adaptive-optimizer gate for the
    /// reduce kernels (replace plain clamped SGD with bias-corrected Adam
    /// moments; weights-proportional memory only). Optimizer schedule flag
    /// class (like `--noise-std`): NOT persisted with the model.
    adam: bool,
    /// 3.2 `--adam-beta1` (default 0.9): Adam first-moment decay, 0 ≤ β1 < 1.
    adam_beta1: f32,
    /// 3.2 `--adam-beta2` (default 0.999): Adam second-moment decay,
    /// 0 ≤ β2 < 1.
    adam_beta2: f32,
    /// 3.2 `--adam-eps` (default 1e-8): Adam denominator epsilon, finite > 0.
    adam_eps: f32,
    /// 3.3 `--kp` (default off): Kolen–Pollack weight-mirror gate — every
    /// reduce_out step applies `a·W − dw` to BOTH WOUT and FB with the SAME
    /// a and dw (FB becomes learnable; the random-init gap closes).
    kp: bool,
    /// 3.3 `--kp-decay` (default 0.001): the KP decay d (a = 1 − d), finite
    /// in [0, 1).
    kp_decay: f32,
}

impl Default for Flags {
    fn default() -> Flags {
        Flags {
            source: None,
            hidden_raw: None,
            hidden: None,
            allow_big: false,
            batch: 1,
            window: 32,
            steps: 200,
            eta: 0.005,
            eta_out: 0.001,
            // --eta-bias: None = NOT GIVEN — the effective rate falls back
            // to eta_out (the bit-identical pre-flag default).
            eta_bias: None,
            // --l2-wout: None = NOT GIVEN — the effective decay rate is
            // 0.0 (decay OFF, the bit-identical pre-flag default).
            l2_wout: None,
            // --reset-rates: false = NOT GIVEN — the loaded model's stored
            // rates stay authoritative (the bit-identical pre-flag);
            // true activates the CLI-priority pass for THIS invocation's
            // explicitly-passed rates only.
            reset_rates: false,
            eta_given: None,
            eta_out_given: None,
            eta_bias_explicit: None,
            l2_wout_explicit: None,
            lambda_reg_given: None,
            lambda_reg: 0.001,
            tau_a: 2000.0,
            beta: 0.07,
            alif_fraction: 0.25,
            refrac: 2,
            r_target: 10.0,
            fb_scale: 1.0,
            seed: 42,
            load: None,
            save: None,
            autosave_k: 0,
            len: 64,
            temperature: 0.0,
            prompt: None,
            // run mode default: learning ON (plan.md run.rs contract).
            learn_runtime: true,
            // The full network state travels with the model file by
            // default (a state-less reload is a cold boot).
            state_runtime: true,
            // P7: no burn-in masking, no in-training resets by default —
            // the default flag set keeps the training trajectory
            // bit-identical to the pre-P7 engine.
            burn_in: 0,
            reset_every: None,
            reset_jitter: None,
            // P7 B2: state noise off by default (the exact zero path).
            noise_std: 0.0,
            // P7 B3: hidden-bias LEARNING off by default (the buffer still
            // exists + applies; zeros keep the trajectory bit-identical to
            // the pre-B3 engine).
            learn_bias: false,
            // --init-wout default gauss = the exact pre-flag gauss draw
            // (bit-identical fresh init for every seed).
            init_wout: WoutInit::Gauss,
            // Part 2 (2.3): K steps per byte OFF by default (1 = the exact
            // pre-2.3 engine — one scored step per byte, one engine call
            // per window, bit-identical command streams on every path).
            steps_per_byte: 1,
            // 3.2/3.3: adaptive optimizer + Kolen–Pollack OFF by default —
            // the exact legacy reduce path (the moment buffers exist but
            // are never touched; every existing trajectory byte-identical).
            adam: false,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-8,
            kp: false,
            kp_decay: 0.001,
        }
    }
}

impl Flags {
    /// Build the topology NeuronParams. The values are already validated by
    /// the single validation pass in `parse_flags` (tau-a > 0,
    /// alif-fraction in [0,1], …).
    fn neuron(&self) -> Result<topology::NeuronParams, String> {
        Ok(topology::NeuronParams {
            tau_m_ms: 20.0,
            tau_a_ms: self.tau_a,
            beta: self.beta,
            gamma_pd: 0.3,
            alif_fraction: self.alif_fraction,
            refrac_steps: self.refrac,
            r_target: self.r_target,
            lambda_reg: self.lambda_reg,
            fb_scale: self.fb_scale,
        })
    }

    /// True iff `--prompt` was passed with an empty value (generate usage
    /// error; the value is kept so gen.rs can double-guard).
    fn prompt_explicitly_empty(&self) -> bool {
        self.prompt.as_deref() == Some("")
    }
}

/// Hand-rolled `--key value` parser; boolean flags (`--allow-big`) take no
/// value. `mode` governs the accepted flag set; unknown flags, foreign
/// flags and non-numeric values exit 2 via the caller.
fn parse_flags(argv: &[String], mode: Mode) -> Result<Flags, FlagError> {
    let mut f = Flags::default();
    // Flag VALUES must not swallow the following flag: `--eta --beta 1` is
    // a usage error, not eta="--beta". Free text (--prompt) may legitimately
    // start with '--', so the guard is waived for exactly that flag.
    let take_val = |i: &mut usize, key: &str| -> Result<String, FlagError> {
        *i += 1;
        match argv.get(*i) {
            None => Err(FlagError::Bad(format!("flag {key} needs a value"))),
            Some(v) if key != "--prompt" && v.starts_with("--") && v.len() > 2 => Err(
                FlagError::Bad(format!("flag {key} needs a value (got another flag, '{v}')")),
            ),
            Some(v) => Ok(v.clone()),
        }
    };
    let mut i = 0;
    while i < argv.len() {
        let key = argv[i].as_str();
        if key == "--help" || key == "-h" {
            return Err(FlagError::Help);
        }
        if !KNOWN_FLAGS.contains(&key) {
            return Err(FlagError::Bad(format!("unknown flag '{key}'")));
        }
        if !flag_allowed(mode, key) {
            return Err(FlagError::Bad(format!(
                "{key} is not valid in {} mode (accepted: {})",
                mode.name(),
                accepted_list(mode)
            )));
        }
        match key {
            "--allow-big" => f.allow_big = true,
            "--source" => f.source = Some(PathBuf::from(take_val(&mut i, key)?)),
            "--hidden" => f.hidden_raw = Some(take_val(&mut i, key)?),
            "--batch" => f.batch = num_u32(key, &take_val(&mut i, key)?)?,
            "--window" => f.window = num_u32(key, &take_val(&mut i, key)?)?,
            "--steps" => f.steps = num_u32(key, &take_val(&mut i, key)?)?,
            "--eta" => {
                f.eta = num_f32(key, &take_val(&mut i, key)?)?;
                f.eta_given = Some(());
            }
            "--eta-out" => {
                f.eta_out = num_f32(key, &take_val(&mut i, key)?)?;
                f.eta_out_given = Some(());
            }
            // --eta-bias <rate>: the readout-bias learning rate (train-only,
            // --eta-out shape). None = not given (the effective rate is
            // eta_out); Some(v) rides the same validation pass as --eta-out.
            "--eta-bias" => {
                f.eta_bias = Some(num_f32(key, &take_val(&mut i, key)?)?);
                f.eta_bias_explicit = Some(());
            }
            // --l2-wout <rate>: the DECOUPLED WOUT weight-decay rate
            // (train-only, --eta-bias shape). None = not given (the
            // effective decay is 0.0 = OFF); Some(v) rides the same
            // validation pass (finite >= 0, below).
            "--l2-wout" => {
                f.l2_wout = Some(num_f32(key, &take_val(&mut i, key)?)?);
                f.l2_wout_explicit = Some(());
            }
            "--lambda-reg" => {
                f.lambda_reg = num_f32(key, &take_val(&mut i, key)?)?;
                f.lambda_reg_given = Some(());
            }
            "--tau-a" => f.tau_a = num_f32(key, &take_val(&mut i, key)?)?,
            "--beta" => f.beta = num_f32(key, &take_val(&mut i, key)?)?,
            "--alif-fraction" => f.alif_fraction = num_f32(key, &take_val(&mut i, key)?)?,
            "--refrac" => f.refrac = num_u32(key, &take_val(&mut i, key)?)?,
            "--r-target" => f.r_target = num_f32(key, &take_val(&mut i, key)?)?,
            "--fb-scale" => f.fb_scale = num_f32(key, &take_val(&mut i, key)?)?,
            "--seed" => f.seed = num_u64(key, &take_val(&mut i, key)?)?,
            "--load" => f.load = Some(PathBuf::from(take_val(&mut i, key)?)),
            // --reset-rates: a bare boolean (the --allow-big shape): no
            // value, presence-only. The per-rate explicit markers above do
            // the bookkeeping; the validation pass (below) rejects the
            // flag without --load.
            "--reset-rates" => f.reset_rates = true,
            "--save" => f.save = Some(PathBuf::from(take_val(&mut i, key)?)),
            "--autosave-k" => f.autosave_k = num_u32(key, &take_val(&mut i, key)?)?,
            "--burn-in" => f.burn_in = num_u32(key, &take_val(&mut i, key)?)?,
            "--reset-every" => {
                f.reset_every = Some(num_u32(key, &take_val(&mut i, key)?)?)
            }
            "--reset-jitter" => {
                f.reset_jitter = Some(num_u32(key, &take_val(&mut i, key)?)?)
            }
            "--noise-std" => f.noise_std = num_f32(key, &take_val(&mut i, key)?)?,
            // --init-wout <mode>: fresh-readout init (train-only). Unknown
            // values are a parse error listing the choices (the exact
            // house message shape of the --adam/--kp on|off arms).
            "--init-wout" => {
                let v = take_val(&mut i, key)?;
                f.init_wout = match v.as_str() {
                    "gauss" => WoutInit::Gauss,
                    "zero" => WoutInit::Zero,
                    "small" => WoutInit::Small,
                    other => {
                        return Err(format!(
                            "--init-wout expects gauss|zero|small, got '{other}'"
                        )
                        .into())
                    }
                }
            }
            "--steps-per-byte" => {
                f.steps_per_byte = num_u32(key, &take_val(&mut i, key)?)?
            }
            // 3.2 --adam: a boolean-VALUE flag (on|off), the --learn-bias
            // shape — the default is off; `--adam on` enables the Adam
            // reduce path.
            "--adam" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.adam = true,
                    "off" => f.adam = false,
                    other => {
                        return Err(format!("--adam expects on|off, got '{other}'").into())
                    }
                }
            }
            "--adam-beta1" => f.adam_beta1 = num_f32(key, &take_val(&mut i, key)?)?,
            "--adam-beta2" => f.adam_beta2 = num_f32(key, &take_val(&mut i, key)?)?,
            "--adam-eps" => f.adam_eps = num_f32(key, &take_val(&mut i, key)?)?,
            // 3.3 --kp: boolean-VALUE flag (on|off) like --adam.
            "--kp" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.kp = true,
                    "off" => f.kp = false,
                    other => {
                        return Err(format!("--kp expects on|off, got '{other}'").into())
                    }
                }
            }
            "--kp-decay" => f.kp_decay = num_f32(key, &take_val(&mut i, key)?)?,
            "--learn-bias" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.learn_bias = true,
                    "off" => f.learn_bias = false,
                    other => {
                        return Err(
                            format!("--learn-bias expects on|off, got '{other}'").into()
                        )
                    }
                }
            }
            "--len" => f.len = num_u32(key, &take_val(&mut i, key)?)?,
            "--temperature" => f.temperature = num_f32(key, &take_val(&mut i, key)?)?,
            "--prompt" => f.prompt = Some(take_val(&mut i, key)?),
            "--learn" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.learn_runtime = true,
                    "off" => f.learn_runtime = false,
                    other => return Err(format!("--learn expects on|off, got '{other}'").into()),
                }
            }
            "--state" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.state_runtime = true,
                    "off" => f.state_runtime = false,
                    other => return Err(format!("--state expects on|off, got '{other}'").into()),
                }
            }
            // Governance + KNOWN_FLAGS make every other key unreachable.
            other => return Err(format!("unknown flag '{other}'").into()),
        }
        i += 1;
    }
    validate_flags(&mut f)?;
    Ok(f)
}

/// THE single validation pass (review fix): one hidden-list parse (the old
/// duplicate loop in `Flags::hidden()` is gone), all range checks here, and
/// the caps/message wording reuse the shared constants so a constant change
/// cannot desync the message.
fn validate_flags(f: &mut Flags) -> Result<(), String> {
    // --batch reuses the engine cap in check AND message.
    if f.batch == 0 || f.batch > gpu::MAX_BATCH {
        return Err(format!(
            "--batch must be in 1..={}, got {}",
            gpu::MAX_BATCH, f.batch
        ));
    }
    // --hidden syntax checks: over-cap layers first (the more specific
    // error), then >= 2 layers, each >= 1 neuron. Parsed exactly once.
    if let Some(raw) = &f.hidden_raw {
        let mut over: Vec<String> = Vec::new();
        let mut sizes: Vec<usize> = Vec::with_capacity(8);
        for (i, part) in raw.split(',').enumerate() {
            let p = part.trim();
            let n: usize = p
                .parse()
                .map_err(|_| format!("--hidden: layer {i} '{p}' is not a positive integer"))?;
            if n == 0 {
                return Err(format!("--hidden: layer {i} must be >= 1 neuron"));
            }
            if n > topology::DEFAULT_MAX_LAYER as usize {
                over.push(n.to_string());
            }
            sizes.push(n);
        }
        if !over.is_empty() && !f.allow_big {
            return Err(format!(
                "--hidden layer(s) {} exceed the {}-neuron-per-layer cap; \
                 pass --allow-big to permit them",
                over.join(","), topology::DEFAULT_MAX_LAYER
            ));
        }
        // Precedence kept from the old parser: the over-cap error (the more
        // specific one) fires BEFORE this "at least 2 layers" check.
        if sizes.len() < 2 {
            return Err(format!(
                "--hidden needs at least 2 comma-separated layers, got '{raw}'"
            ));
        }
        f.hidden = Some(sizes);
    }
    if f.window == 0 || f.window > MAX_WINDOW {
        return Err(format!("--window must be in 1..={MAX_WINDOW}, got {}", f.window));
    }
    if f.steps == 0 || f.steps > MAX_STEPS {
        return Err(format!("--steps must be in 1..={MAX_STEPS}, got {}", f.steps));
    }
    if f.len == 0 || f.len > MAX_LEN {
        return Err(format!("--len must be in 1..={MAX_LEN}, got {}", f.len));
    }
    // tau-a is strictly positive (the old >= 0 check here conflicted with
    // the > 0 check in Flags::neuron(); this is the one canonical check).
    if !f.tau_a.is_finite() || f.tau_a <= 0.0 {
        return Err(format!("--tau-a must be finite > 0, got {}", f.tau_a));
    }
    if !(f.eta.is_finite() && f.eta >= 0.0) {
        return Err(format!("--eta must be finite >= 0, got {}", f.eta));
    }
    if !(f.eta_out.is_finite() && f.eta_out >= 0.0) {
        return Err(format!("--eta-out must be finite >= 0, got {}", f.eta_out));
    }
    // --eta-bias mirrors --eta-out exactly (finite >= 0; 0 = a legitimate
    // off switch for the readout-bias learning; NaN/±inf are usage errors).
    if let Some(eb) = f.eta_bias {
        if !(eb.is_finite() && eb >= 0.0) {
            return Err(format!("--eta-bias must be finite >= 0, got {}", eb));
        }
    }
    // --l2-wout mirrors --eta-bias/--eta-out exactly (finite >= 0;
    // negative/NaN/±inf are usage errors; 0 is the accepted explicit OFF).
    if let Some(l2) = f.l2_wout {
        if !(l2.is_finite() && l2 >= 0.0) {
            return Err(format!("--l2-wout must be finite >= 0, got {}", l2));
        }
    }
    if !(f.lambda_reg.is_finite() && f.lambda_reg >= 0.0) {
        return Err(format!("--lambda-reg must be finite >= 0, got {}", f.lambda_reg));
    }
    if !(f.alif_fraction.is_finite() && (0.0..=1.0).contains(&f.alif_fraction)) {
        return Err(format!("--alif-fraction must be in [0,1], got {}", f.alif_fraction));
    }
    if !(f.temperature.is_finite() && f.temperature >= 0.0) {
        return Err(format!("--temperature must be finite >= 0, got {}", f.temperature));
    }
    for (name, v) in [
        ("--beta", f.beta),
        ("--r-target", f.r_target),
        ("--fb-scale", f.fb_scale),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{name} must be finite >= 0, got {v}"));
        }
    }
    // P7 B2: --noise-std must be finite >= 0 (0 explicitly ACCEPTED as the
    // no-op default; NaN/inf/ negatives are usage errors — they would be
    // rejected by the engine guard too, but the flag layer fails cheaper
    // and with the conventional message shape).
    if !f.noise_std.is_finite() || f.noise_std < 0.0 {
        return Err(format!("--noise-std must be finite >= 0, got {}", f.noise_std));
    }
    // 3.2/3.3 optimizer validation (the engine re-validates as defense in
    // depth): β ∈ [0, 1) (β = 1 would make the moments non-contractive /
    // c = 0 and divide by zero), eps finite > 0 (0 would divide by zero on
    // a v == 0 step), KP decay finite ∈ [0, 1) (a = 1 − d must stay in
    // (0, 1] — decay 1 would invert the matrices).
    if !f.adam_beta1.is_finite() || !(0.0..1.0).contains(&f.adam_beta1) {
        return Err(format!(
            "--adam-beta1 must be finite in [0,1), got {}",
            f.adam_beta1
        ));
    }
    if !f.adam_beta2.is_finite() || !(0.0..1.0).contains(&f.adam_beta2) {
        return Err(format!(
            "--adam-beta2 must be finite in [0,1), got {}",
            f.adam_beta2
        ));
    }
    if !f.adam_eps.is_finite() || f.adam_eps <= 0.0 {
        return Err(format!(
            "--adam-eps must be finite > 0, got {}",
            f.adam_eps
        ));
    }
    if !f.kp_decay.is_finite() || !(0.0..1.0).contains(&f.kp_decay) {
        return Err(format!(
            "--kp-decay must be finite in [0,1), got {}",
            f.kp_decay
        ));
    }
    // Part 2 (2.3): --steps-per-byte must sit in 1..=16 AND not exceed the
    // window (the `≤ window` bound is what makes the mode loops'
    // `bytes_per_call = window / K` (floor) ≥ 1, i.e. every engine call
    // stays ≤ window steps, §D.2(5)/§D.3). House error shape (the same
    // "must be in …, got …" convention as the other range checks).
    if f.steps_per_byte == 0 || f.steps_per_byte > MAX_STEPS_PER_BYTE {
        return Err(format!(
            "--steps-per-byte must be in 1..={MAX_STEPS_PER_BYTE}, got {}",
            f.steps_per_byte
        ));
    }
    if f.steps_per_byte > f.window {
        return Err(format!(
            "--steps-per-byte must not exceed --window (bytes_per_call = \
             window/K must stay >= 1), got K {} > window {}",
            f.steps_per_byte, f.window
        ));
    }
    // An explicitly empty --prompt is a usage error in generate mode (its
    // only valid mode): fail here (exit 2) instead of reaching the
    // frozen-argmax dead end inside generation. --prompt "" never reaches
    // validation in train/run — governance rejects the flag first.
    if f.prompt_explicitly_empty() {
        return Err("--prompt must be non-empty (or omit it)".to_string());
    }
    // P7 (train-only flags; governance rejects them elsewhere before this
    // pass): --reset-every needs K >= 1 (a "reset every 0 windows" would
    // fire every window/never — ill-defined), and --reset-jitter needs
    // J < K (an interval that never stays >= 1) so the drawn interval
    // K ± J in train.rs's schedule is always >= 1 window. --burn-in has no
    // range constraint beyond its type (0 = no-op; B > T is clamped to T
    // by the engine, mirroring min(B, window)).
    if let Some(k) = f.reset_every {
        if k == 0 {
            return Err("--reset-every must be >= 1, got 0".to_string());
        }
        if let Some(j) = f.reset_jitter {
            if j >= k {
                return Err(format!(
                    "--reset-jitter must be < --reset-every (got J {j} >= K {k})"
                ));
            }
        }
    } else if f.reset_jitter.is_some() {
        return Err(
            "--reset-jitter requires --reset-every (it jitters the reset \
             interval, which must exist)"
                .to_string(),
        );
    }
    // --reset-rates (train-only; governance rejects it everywhere else
    // before this pass): the CLI-priority rate pass has nothing to act ON
    // without a loaded model — a fresh `--hidden` build already stamps the
    // CLI rates, so the flag would be a lying no-op there. Reject it the
    // --reset-jitter-requires--reset-every way. `--reset-rates` WITH
    // --load but zero explicitly-passed rates is an accepted NO-OP (see
    // the flag table): no rate means nothing to override, the stored
    // schedule keeps winning — the banner states the effective rates, so
    // the outcome is directly visible.
    if f.reset_rates && f.load.is_none() {
        return Err(
            "--reset-rates requires --load (it re-weights the LOADED \
             model's learning rates; a fresh --hidden build already uses \
             the CLI rates)"
                .to_string(),
        );
    }
    Ok(())
}

/// Generic numeric parse with a per-flag error message that distinguishes a
/// malformed value from the type's range ("'4294967296' is not a valid u32
/// (range 0..=4294967295)"-style rather than a blanket "not a valid number").
fn num<T: std::str::FromStr>(
    key: &str,
    raw: &str,
    ty: &str,
    range: Option<String>,
) -> Result<T, String> {
    raw.trim().parse().map_err(|_| match range {
        Some(r) => format!("flag {key}: '{raw}' is not a valid {ty} (range {r})"),
        None => format!("flag {key}: '{raw}' is not a valid {ty}"),
    })
}

fn num_u32(key: &str, raw: &str) -> Result<u32, String> {
    num(key, raw, "u32", Some(format!("{}..={}", u32::MIN, u32::MAX)))
}

fn num_u64(key: &str, raw: &str) -> Result<u64, String> {
    num(key, raw, "u64", Some(format!("{}..={}", u64::MIN, u64::MAX)))
}

fn num_f32(key: &str, raw: &str) -> Result<f32, String> {
    num(key, raw, "f32", None)
}

#[cfg(test)]
mod tests;
