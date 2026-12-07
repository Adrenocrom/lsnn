//! lsnn — LSNN byte-level prediction on WGPU.
//!
//! P1 foundation: deterministic rng, topology/block packing, savefile + JSON.
//! P2 GPU engine + shaders. P3 CLI modes (hand-rolled no-clap parser):
//!   lsnn train    — corpus training (strided batch windows, e-prop online)
//!   lsnn run      — stdin REPL with online learning + /commands
//!   lsnn generate — frozen (or temperature-sampled) text generation
//! Bytes, not tokens: all I/O is UTF-8 bytes (256 in/out channels).
//!
//! Exit codes: 2 = usage/validation error, 1 = runtime error, 0 = ok.

mod gpu;
mod rng;
mod run;
mod savefile;
mod topology;
mod train;

// `gen` is a reserved keyword; the file keeps its contract name (src/gen.rs).
#[path = "gen.rs"]
mod textgen;

use run::RunCfg;
use textgen::GenCfg;
use std::path::PathBuf;
use train::TrainCfg;

const USAGE: &str = "\
lsnn — LSNN byte-level prediction on WGPU (e-prop online learning)

USAGE:
  lsnn <MODE> [FLAGS]

MODES:
  train      train on a UTF-8 corpus file, save the model
  run        stdin REPL: learn per line, byte-prediction tape, /commands
  generate   frozen / temperature-sampled text generation from a prompt

Global note: everything is byte-level UTF-8; generated output may split
multibyte characters at the --len boundary (printed lossy via U+FFFD).

FLAGS (--key value):
  --source PATH          corpus file (train); prompt head source (generate)
  --hidden LIST          hidden layers, comma-separated, min 2 layers,
                         each >= 1 neuron, e.g. \"1024,2048\" (default: none —
                         required when building without --load)
  --allow-big            permit any hidden layer > 2048 neurons
                         (without it, layer > 2048 errors)
  --batch N              stream batch B, 1..=32 (default 1; train only)
  --window N             temporal window T >= 1 (default 32)
  --steps N              training windows (train; default 200)
  --eta F                hidden learning rate (default 0.005)
  --eta-out F            readout learning rate (default 0.001)
  --lambda-reg F         rate-regularizer strength (default 0.001)
  --tau-a F              ALIF adaptation tau in ms (default 2000)
  --beta F               adaptation strength (default 0.07)
  --alif-fraction F      fraction of ALIF neurons per layer, 0..=1 (default 0.25)
  --refrac N             refractory steps (default 2)
  --r-target F           target firing rate Hz (default 10.0)
  --fb-scale F           feedback-matrix init scale (default 1.0)
  --seed N               init/sampling seed u64 (default 42)
  --load PATH            load a previously saved .lsnn model
  --save PATH            save target (default \"model.lsnn\")
  --autosave-k N         autosave every N windows/learned lines (default 0 = off)
  --len N                bytes to generate (generate; default 64)
  --temperature F        0 = argmax, > 0 = softmax sampling (default 0.0)
  --prompt STRING        generation prompt (else --source head, else a
                         deterministic 1-byte default context)
  --help                 this text

RUN REPL COMMANDS (stdin, one per line):
  /save [path]           save the model (default: --save path)
  /stats                 lines/bytes/hits/accuracy/steps_trained/drift
  /reset                 clear network state + running counters
  /learn on|off          toggle online learning for subsequent lines
  /quit                  leave the REPL (EOF also ends it)

EXAMPLES:
  lsnn train --source corpus.txt --hidden 1024,2048 --steps 2000
  lsnn run --load model.lsnn --learn on
  lsnn generate --load model.lsnn --prompt \"Once \" --len 400 --temperature 0.8
";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Train,
    Run,
    Generate,
    Help,
}

const DEFAULT_SAVE: &str = "model.lsnn";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = real_main(&argv);
    std::process::exit(code);
}

fn real_main(argv: &[String]) -> i32 {
    let Some((mode, rest)) = split_mode(argv) else {
        eprintln!("error: missing subcommand (expected train, run or generate)\n\n{USAGE}");
        return 2;
    };
    if mode == Mode::Help {
        print!("{USAGE}");
        return 0;
    }
    match parse_flags(rest) {
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            2
        }
        Ok(f) => {
            let cfg = match mode {
                Mode::Train => Cfg::Train(f),
                Mode::Run => Cfg::Run(f),
                Mode::Generate => Cfg::Generate(f),
                Mode::Help => unreachable!(),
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
}

fn split_mode(argv: &[String]) -> Option<(Mode, &[String])> {
    let first = argv.first()?;
    let mode = match first.as_str() {
        "train" => Mode::Train,
        "run" => Mode::Run,
        "generate" => Mode::Generate,
        "--help" | "-h" | "help" => Mode::Help,
        other => {
            eprintln!("error: unknown subcommand '{other}' (expected train, run or generate)");
            std::process::exit(2);
        }
    };
    Some((mode, &argv[1..]))
}

enum Cfg {
    Train(Flags),
    Run(Flags),
    Generate(Flags),
}

fn dispatch(cfg: Cfg) -> Result<(), String> {
    match cfg {
        Cfg::Train(f) => {
            let source = f.source.clone().ok_or("train requires --source PATH")?;
            let hidden = f.hidden()?;
            if hidden.is_none() && f.load.is_none() {
                return Err("train requires --hidden \"n1,n2\" (or --load model.lsnn)".to_string());
            }
            let neuron = f.neuron()?;
            let cfg = TrainCfg {
                source,
                load: f.load.clone(),
                save: f.save.clone().unwrap_or_else(|| DEFAULT_SAVE.into()),
                hidden,
                allow_big: f.allow_big,
                neuron,
                batch: f.batch,
                window: f.window,
                steps: f.steps,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                autosave_k: f.autosave_k,
            };
            train::run_train(&cfg)
        }
        Cfg::Run(f) => {
            let hidden = f.hidden()?;
            if hidden.is_none() && f.load.is_none() {
                return Err("run requires --hidden \"n1,n2\" (or --load model.lsnn)".to_string());
            }
            let neuron = f.neuron()?;
            let cfg = RunCfg {
                load: f.load.clone(),
                save: f.save.clone().unwrap_or_else(|| DEFAULT_SAVE.into()),
                hidden,
                allow_big: f.allow_big,
                neuron,
                window: f.window,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                learn: f.learn_runtime,
                autosave_k: f.autosave_k,
            };
            run::run_repl(&cfg)
        }
        Cfg::Generate(f) => {
            let hidden = f.hidden()?;
            if hidden.is_none() && f.load.is_none() {
                return Err(
                    "generate requires --hidden \"n1,n2\" (or --load model.lsnn)".to_string(),
                );
            }
            // Prompt: --prompt > --source head > default context (gen.rs).
            let neuron = f.neuron()?;
            let cfg = GenCfg {
                load: f.load.clone(),
                source: f.source.clone(),
                prompt: f.prompt.clone(),
                hidden,
                allow_big: f.allow_big,
                neuron,
                window: f.window,
                eta: f.eta,
                eta_out: f.eta_out,
                lambda_reg: f.lambda_reg,
                seed: f.seed,
                len: f.len,
                temperature: f.temperature,
            };
            textgen::run_generate(&cfg)
        }
    }
}

/// Raw flag bag (defaults per task contract).
struct Flags {
    source: Option<PathBuf>,
    hidden_raw: Option<String>,
    allow_big: bool,
    batch: u32,
    window: u32,
    steps: u32,
    eta: f32,
    eta_out: f32,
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
}

impl Default for Flags {
    fn default() -> Flags {
        Flags {
            source: None,
            hidden_raw: None,
            allow_big: false,
            batch: 1,
            window: 32,
            steps: 200,
            eta: 0.005,
            eta_out: 0.001,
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
        }
    }
}

impl Flags {
    /// Parse the hidden-layer list: >= 2 layers, each >= 1 element.
    fn hidden(&self) -> Result<Option<Vec<usize>>, String> {
        match &self.hidden_raw {
            None => Ok(None),
            Some(raw) => {
                let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
                if parts.len() < 2 {
                    return Err(format!(
                        "--hidden needs at least 2 comma-separated layers, got '{raw}'"
                    ));
                }
                let mut sizes = Vec::with_capacity(parts.len());
                for (i, p) in parts.iter().enumerate() {
                    let n: usize = p.parse().map_err(|_| {
                        format!("--hidden: layer {i} '{p}' is not a positive integer")
                    })?;
                    if n == 0 {
                        return Err(format!("--hidden: layer {i} must be >= 1 neuron"));
                    }
                    sizes.push(n);
                }
                Ok(Some(sizes))
            }
        }
    }

    fn neuron(&self) -> Result<topology::NeuronParams, String> {
        if !self.tau_a.is_finite() || self.tau_a <= 0.0 {
            return Err(format!("--tau-a must be finite > 0, got {}", self.tau_a));
        }
        if !(0.0..=1.0).contains(&self.alif_fraction) {
            return Err(format!("--alif-fraction must be in [0,1], got {}", self.alif_fraction));
        }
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
}

/// Hand-rolled `--key value` parser; boolean flags (`--allow-big`) take no
/// value. Unknown flags and non-numeric values exit 2 via the caller.
fn parse_flags(argv: &[String]) -> Result<Flags, String> {
    let mut f = Flags::default();
    let mut i = 0;
    while i < argv.len() {
        let key = argv[i].as_str();
        let take_val = |i: &mut usize, key: &str| -> Result<String, String> {
            *i += 1;
            argv.get(*i)
                .cloned()
                .ok_or_else(|| format!("flag {key} needs a value"))
        };
        match key {
            "--allow-big" => f.allow_big = true,
            "--source" => f.source = Some(PathBuf::from(take_val(&mut i, key)?)),
            "--hidden" => f.hidden_raw = Some(take_val(&mut i, key)?),
            "--batch" => f.batch = num(key, take_val(&mut i, key)?)?,
            "--window" => f.window = num(key, take_val(&mut i, key)?)?,
            "--steps" => f.steps = num(key, take_val(&mut i, key)?)?,
            "--eta" => f.eta = num(key, take_val(&mut i, key)?)?,
            "--eta-out" => f.eta_out = num(key, take_val(&mut i, key)?)?,
            "--lambda-reg" => f.lambda_reg = num(key, take_val(&mut i, key)?)?,
            "--tau-a" => f.tau_a = num(key, take_val(&mut i, key)?)?,
            "--beta" => f.beta = num(key, take_val(&mut i, key)?)?,
            "--alif-fraction" => f.alif_fraction = num(key, take_val(&mut i, key)?)?,
            "--refrac" => f.refrac = num(key, take_val(&mut i, key)?)?,
            "--r-target" => f.r_target = num(key, take_val(&mut i, key)?)?,
            "--fb-scale" => f.fb_scale = num(key, take_val(&mut i, key)?)?,
            "--seed" => f.seed = num(key, take_val(&mut i, key)?)?,
            "--load" => f.load = Some(PathBuf::from(take_val(&mut i, key)?)),
            "--save" => f.save = Some(PathBuf::from(take_val(&mut i, key)?)),
            "--autosave-k" => f.autosave_k = num(key, take_val(&mut i, key)?)?,
            "--len" => f.len = num(key, take_val(&mut i, key)?)?,
            "--temperature" => f.temperature = num(key, take_val(&mut i, key)?)?,
            "--prompt" => f.prompt = Some(take_val(&mut i, key)?),
            "--learn" => {
                let v = take_val(&mut i, key)?;
                match v.as_str() {
                    "on" => f.learn_runtime = true,
                    "off" => f.learn_runtime = false,
                    other => return Err(format!("--learn expects on|off, got '{other}'")),
                }
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    // Range validation (usage-level, exit 2).
    if f.batch == 0 || f.batch > 32 {
        return Err(format!("--batch must be in 1..=32, got {}", f.batch));
    }
    // --hidden syntax checks: over-cap layers first (the more specific
    // error), then >= 2 layers, each >= 1 neuron.
    if let Some(raw) = &f.hidden_raw {
        let mut over: Vec<String> = Vec::new();
        let mut sizes: Vec<usize> = Vec::new();
        for part in raw.split(',') {
            let p = part.trim();
            match p.parse::<usize>() {
                Ok(n) => {
                    if n > topology::DEFAULT_MAX_LAYER as usize {
                        over.push(n.to_string());
                    }
                    sizes.push(n);
                }
                Err(_) => return Err(format!("--hidden: layer '{p}' is not a positive integer")),
            }
        }
        if !over.is_empty() && !f.allow_big {
            return Err(format!(
                "--hidden layer(s) {} exceed the 2048-neuron-per-layer cap; \
                 pass --allow-big to permit them",
                over.join(",")
            ));
        }
        if sizes.len() < 2 {
            return Err(format!(
                "--hidden needs at least 2 comma-separated layers, got '{raw}'"
            ));
        }
        if let Some(i) = sizes.iter().position(|&n| n == 0) {
            return Err(format!("--hidden: layer {i} must be >= 1 neuron"));
        }
    }
    if f.window == 0 {
        return Err(format!("--window must be >= 1, got {}", f.window));
    }
    if !(f.eta.is_finite() && f.eta >= 0.0) {
        return Err(format!("--eta must be finite >= 0, got {}", f.eta));
    }
    if !(f.eta_out.is_finite() && f.eta_out >= 0.0) {
        return Err(format!("--eta-out must be finite >= 0, got {}", f.eta_out));
    }
    if !(f.lambda_reg.is_finite() && f.lambda_reg >= 0.0) {
        return Err(format!("--lambda-reg must be finite >= 0, got {}", f.lambda_reg));
    }
    if !(f.temperature.is_finite() && f.temperature >= 0.0) {
        return Err(format!("--temperature must be finite >= 0, got {}", f.temperature));
    }
    if !(f.alif_fraction.is_finite() && (0.0..=1.0).contains(&f.alif_fraction)) {
        return Err(format!("--alif-fraction must be in [0,1], got {}", f.alif_fraction));
    }
    for (name, v) in [("--tau-a", f.tau_a), ("--beta", f.beta), ("--r-target", f.r_target), ("--fb-scale", f.fb_scale)] {
        if !v.is_finite() || v < 0.0 {
            return Err(format!("{name} must be finite >= 0, got {v}"));
        }
    }
    Ok(f)
}

/// Generic numeric parse with a per-flag error message (covers u32/f32/u64
/// `FromStr` in one helper).
fn num<T: std::str::FromStr>(key: &str, raw: String) -> Result<T, String> {
    raw.trim()
        .parse()
        .map_err(|_| format!("flag {key}: '{raw}' is not a valid number"))
}

#[cfg(test)]
mod tests;
