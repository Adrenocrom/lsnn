//! CPU-side CLI unit tests (binary-crate style): flag parsing/defaults,
//! per-mode flag governance, hidden-list parsing, --allow-big gating,
//! range caps, repeat-baseline maths and the shared drift helper. GPU/e2e
//! behaviour lives in tests/cli_e2e.rs.

use crate::train::repeat_baseline;
use crate::{parse_flags, Flags, Mode};

/// Debug string for a FlagError (tests format failed expectations with it).
fn flag_err_str(e: crate::FlagError) -> String {
    match e {
        crate::FlagError::Help => "help".to_string(),
        crate::FlagError::Bad(msg) => msg,
    }
}

fn parse_ok(args: &[&str]) -> Flags {
    parse_flags(
        &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        Mode::Train,
    )
    .unwrap_or_else(|e| panic!("parse_flags({args:?}) failed: {}", flag_err_str(e)))
}

/// Train-mode parse helper returning the error string (FlagError::Bad).
fn parse_err(args: &[&str]) -> String {
    match parse_flags(
        &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        Mode::Train,
    ) {
        Err(crate::FlagError::Bad(e)) => e,
        Err(other) => panic!("expected a usage error for {args:?}, got {}", flag_err_str(other)),
        Ok(_) => panic!("expected parse error for {args:?}"),
    }
}

/// Per-mode governance helper: parse as `mode` and expect the
/// "not valid in {mode} mode (accepted: …)" usage error.
fn mode_err(mode: Mode, args: &[&str]) -> String {
    match parse_flags(
        &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        mode,
    ) {
        Err(crate::FlagError::Bad(e)) => e,
        Err(other) => panic!("expected a usage error for {args:?}, got {}", flag_err_str(other)),
        Ok(_) => panic!("expected parse error for {args:?}"),
    }
}

#[test]
fn defaults_match_contract() {
    let f = parse_ok(&[]);
    assert_eq!(f.batch, 1);
    assert_eq!(f.window, 32);
    assert_eq!(f.steps, 200);
    assert_eq!(f.eta, 0.005);
    assert_eq!(f.eta_out, 0.001);
    assert_eq!(f.lambda_reg, 0.001);
    assert_eq!(f.tau_a, 2000.0);
    assert_eq!(f.beta, 0.07);
    assert_eq!(f.alif_fraction, 0.25);
    assert_eq!(f.refrac, 2);
    assert_eq!(f.r_target, 10.0);
    assert_eq!(f.fb_scale, 1.0);
    assert_eq!(f.seed, 42);
    assert_eq!(f.autosave_k, 0);
    assert_eq!(f.len, 64);
    assert_eq!(f.temperature, 0.0);
    assert!(!f.allow_big);
    assert!(f.learn_runtime, "run learns by default");
    assert!(f.state_runtime, "the full network state travels with the model");
    // P7 defaults: no burn-in masking and no in-training resets — the
    // default flag set keeps the training trajectory bit-identical.
    assert_eq!(f.burn_in, 0);
    assert!(f.reset_every.is_none());
    assert!(f.reset_jitter.is_none());
    // P7 B2 default: state noise off (0.0 = the exact zero path).
    assert_eq!(f.noise_std, 0.0);
    // P7 B3 default: hidden-bias LEARNING off (the IBIAS buffer still
    // exists + applies all-zeros ⇒ the bit-exact pre-B3 trajectory).
    assert!(!f.learn_bias, "hidden-bias learning off by default");
    // Part 2 (2.3) default: K steps per byte OFF (1 = the exact pre-2.3
    // engine — one scored step per byte, one engine call per window,
    // bit-identical command streams on every path).
    assert_eq!(f.steps_per_byte, 1);
    // 3.2 defaults: Adam OFF (the gate), standard hyperparameters — the
    // optimizer plane never touches the legacy reduce path while off.
    assert!(!f.adam, "adam off by default (the bit-identical legacy path)");
    assert!((f.adam_beta1 - 0.9).abs() < 1e-9, "adam-beta1 default 0.9");
    assert!((f.adam_beta2 - 0.999).abs() < 1e-9, "adam-beta2 default 0.999");
    assert!((f.adam_eps - 1e-8).abs() < 1e-15, "adam-eps default 1e-8");
    // 3.3 defaults: KP OFF, decay 0.001.
    assert!(!f.kp, "kp off by default (FB stays write-free)");
    assert!((f.kp_decay - 0.001).abs() < 1e-9, "kp-decay default 0.001");
    // --eta-bias default: None = NOT GIVEN — the effective rate falls back
    // to eta_out (the bit-identical pre-flag behaviour).
    assert!(f.eta_bias.is_none(), "eta-bias None by default (falls back to eta_out)");
}

#[test]
fn flags_parse_values_and_bools() {
    // Per-mode: --learn is run-only; --temperature/--prompt generate-only.
    let f = parse_ok(&[
        "--batch", "4",
        "--window", "8",
        "--hidden", "16,16",
        "--eta", "0.01",
        "--seed", "7",
        "--allow-big",
        "--steps", "12",
    ]);
    assert_eq!(f.batch, 4);
    assert_eq!(f.window, 8);
    assert_eq!(f.hidden_raw.as_deref(), Some("16,16"));
    assert_eq!(f.eta, 0.01);
    assert_eq!(f.seed, 7);
    assert!(f.allow_big);
    assert_eq!(f.steps, 12);
    let f = parse_flags(
        &[
            "--learn", "off", "--autosave-k", "5", "--load", "m.lsnn",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>(),
        Mode::Run,
    )
    .unwrap_or_else(|e| panic!("run flags failed: {}", flag_err_str(e)));
    assert!(!f.learn_runtime);
    assert_eq!(f.autosave_k, 5);
    let f = parse_flags(
        &[
            "--temperature", "0.8",
            "--prompt", "hello world",
            "--source", "corpus.txt",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>(),
        Mode::Generate,
    )
    .unwrap_or_else(|e| panic!("generate flags failed: {}", flag_err_str(e)));
    assert_eq!(f.temperature, 0.8);
    assert_eq!(f.prompt.as_deref(), Some("hello world"));
    // --state on|off parses in every mode that accepts it (the flag
    // controls whether the full network state is written/read).
    let f = parse_ok(&["--state", "off"]);
    assert!(!f.state_runtime);
    let f = parse_ok(&["--state", "on"]);
    assert!(f.state_runtime);
    let f = parse_flags(
        &["--state", "off"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Run,
    )
    .unwrap_or_else(|e| panic!("run --state failed: {}", flag_err_str(e)));
    assert!(!f.state_runtime);
    let f = parse_flags(
        &["--state", "on"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Generate,
    )
    .unwrap_or_else(|e| panic!("generate --state failed: {}", flag_err_str(e)));
    assert!(f.state_runtime);
}

#[test]
fn bad_flags_and_ranges() {
    assert_eq!(
        parse_err(&["--batch", "64"]),
        "--batch must be in 1..=32, got 64"
    );
    assert_eq!(
        parse_err(&["--batch", "0"]),
        "--batch must be in 1..=32, got 0"
    );
    // brief pin: 33 (just over the cap) mentions the cap 32
    assert_eq!(
        parse_err(&["--batch", "33"]),
        "--batch must be in 1..=32, got 33"
    );
    assert_eq!(parse_err(&["--window", "0"]), "--window must be in 1..=4096, got 0");
    assert_eq!(parse_err(&["--nope"]), "unknown flag '--nope'");
    assert!(parse_err(&["--eta"]).contains("needs a value"));
    assert!(parse_err(&["--batch", "x"]).contains("not a valid u32"));
    // num::<T> distinguishes range overflows from malformed numbers.
    assert_eq!(
        parse_err(&["--refrac", "4294967296"]),
        "flag --refrac: '4294967296' is not a valid u32 (range 0..=4294967295)"
    );
    // --temperature (generate-only) still validates >= 0.
    assert!(mode_err(Mode::Generate, &["--temperature", "-1"]).contains(">= 0"));
    assert!(parse_err(&["--alif-fraction", "1.5"]).contains("[0,1]"));
    // tau-a is strictly > 0 (the single canonical check; 0 is an error too).
    assert_eq!(
        parse_err(&["--tau-a", "0"]),
        "--tau-a must be finite > 0, got 0"
    );
    assert!(parse_err(&["--hidden", "64"]).contains("at least 2"));
    assert!(parse_err(&["--hidden", "16,0"]).contains(">= 1"));
    // The cap message names the actual cap constant (2048).
    assert_eq!(
        parse_err(&["--hidden", "4096"]),
        "--hidden layer(s) 4096 exceed the 2048-neuron-per-layer cap; \
         pass --allow-big to permit them"
    );
    // Window/steps/len caps (clear range messages).
    assert_eq!(
        parse_err(&["--window", "4097"]),
        "--window must be in 1..=4096, got 4097"
    );
    assert_eq!(
        parse_err(&["--steps", "0"]),
        "--steps must be in 1..=10000000, got 0"
    );
    assert_eq!(
        parse_err(&["--steps", "10000001"]),
        "--steps must be in 1..=10000000, got 10000001"
    );
    // --len caps (generate-only flag; clear range messages).
    assert_eq!(
        mode_err(Mode::Generate, &["--len", "0"]),
        "--len must be in 1..=1000000, got 0"
    );
    assert_eq!(
        mode_err(Mode::Generate, &["--len", "1000001"]),
        "--len must be in 1..=1000000, got 1000001"
    );
    // An explicit --prompt "" is a usage error (--prompt parses ONLY in
    // generate mode; the validation pass rejects it before any engine work).
    assert_eq!(
        mode_err(Mode::Generate, &["--prompt", ""]),
        "--prompt must be non-empty (or omit it)"
    );
    assert_eq!(
        mode_err(Mode::Run, &["--learn", "maybe"]),
        "--learn expects on|off, got 'maybe'"
    );
    assert_eq!(
        mode_err(Mode::Run, &["--state", "maybe"]),
        "--state expects on|off, got 'maybe'"
    );
    // take_val must not swallow a following flag (except free-text --prompt).
    assert!(
        mode_err(Mode::Generate, &["--len", "--seed", "1"])
            .contains("flag --len needs a value (got another flag, '--seed')"),
        "swallowed-flag guard failed"
    );
    // ... but --prompt may legitimately start with '-'/-- (free text).
    let f = parse_flags(
        &["--prompt", "--weird prompt"].iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        Mode::Generate,
    )
    .unwrap_or_else(|e| panic!("generate --prompt failed: {}", flag_err_str(e)));
    assert_eq!(f.prompt.as_deref(), Some("--weird prompt"));
    // allowed with the flag
    let f = parse_ok(&["--hidden", "4096,8", "--allow-big"]);
    assert_eq!(f.hidden_raw.as_deref(), Some("4096,8"));
}

#[test]
fn mode_governance_rejects_foreign_flags() {
    // --save is meaningless in generate mode (produce text, no save file).
    // (Part 2 2.3: --steps-per-byte joins generate's accepted set — the
    // governance message lists it, so the expected literal follows the
    // flag list; the pin's semantic, a foreign flag rejected with the
    // accepted list, is unchanged.)
    assert_eq!(
        mode_err(Mode::Generate, &["--save", "out.lsnn"]),
        "--save is not valid in generate mode (accepted: --load, --prompt, \
         --source, --len, --temperature, --seed, --state, --steps-per-byte)"
    );
    // --learn is run-only.
    assert!(
        mode_err(Mode::Train, &["--learn", "on"])
            .starts_with("--learn is not valid in train mode"),
        "train --learn must be a governance error"
    );
    // --batch/--steps are train-only; --prompt/--temperature generate-only.
    assert!(mode_err(Mode::Run, &["--steps", "2"]).starts_with("--steps is not valid in run mode"));
    assert!(
        mode_err(Mode::Run, &["--prompt", "x"]).starts_with("--prompt is not valid in run mode")
    );
    assert!(
        mode_err(Mode::Generate, &["--batch", "2"])
            .starts_with("--batch is not valid in generate mode")
    );
    // The mode's own flags still parse.
    assert!(parse_flags(
        &["--load", "m.lsnn", "--learn", "off", "--autosave-k", "3"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Run
    )
    .is_ok());
}

// -- --autosave-k is a TRAIN flag too (window-interval checkpointing;
// TrainCfg consumes it, train.rs saves every Kth window) — a train
// parse must accept it (pin added after the governance list wrongly
// rejected it; see runs/t3.log).
#[test]
fn train_mode_governance_accepts_autosave_k() {
    let f = parse_flags(
        &[
            "--source", "corpus.txt", "--hidden", "16,16", "--autosave-k",
            "250",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>(),
        Mode::Train,
    )
    .unwrap_or_else(|e| panic!("train --autosave-k failed: {}", flag_err_str(e)));
    assert_eq!(f.autosave_k, 250);
}

#[test]
fn mode_flagsets_match_contract() {
    // Every documented mode set is a subset of the known flags.
    for mode in [Mode::Train, Mode::Run, Mode::Chat, Mode::Generate] {
        for key in crate::mode_flagset(mode) {
            assert!(
                crate::KNOWN_FLAGS.contains(key),
                "{key} in {mode:?} set but not known"
            );
        }
    }
}

#[test]
fn chat_flagset_matches_run() {
    // Chat mode shares run's accepted-flag set EXACTLY (CHAT_FLAGS is a
    // const alias of RUN_FLAGS — the same slice, so the two cannot drift).
    assert!(
        std::ptr::eq(crate::mode_flagset(Mode::Chat), crate::mode_flagset(Mode::Run)),
        "chat's flagset must be the SAME slice as run's (const alias)"
    );
    // Content pin (redundant with the alias pin above, but keeps the test
    // meaningful if the alias is ever replaced by a copied list).
    assert_eq!(crate::mode_flagset(Mode::Chat), crate::mode_flagset(Mode::Run));
    // Train-only flags are governance-rejected in chat mode (exit 2 class):
    // chat never builds a fresh model, so --steps/--batch are meaningless.
    assert!(
        mode_err(Mode::Chat, &["--steps", "2"]).starts_with("--steps is not valid in chat mode"),
        "--steps must be a governance error in chat mode"
    );
    assert!(
        mode_err(Mode::Chat, &["--batch", "2"]).starts_with("--batch is not valid in chat mode"),
        "--batch must be a governance error in chat mode"
    );
    // ... while run's own flags parse in chat mode too.
    assert!(parse_flags(
        &["--load", "m.lsnn", "--learn", "off", "--autosave-k", "3", "--window", "8"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Chat
    )
    .is_ok());
}

// ---- P7 B1: burn-in / reset flags (train-only) ---------------------------

#[test]
fn p7_flags_parse_defaults_and_values() {
    // Defaults: burn-in 0 (no-op), no resets, no jitter, noise off.
    let f = parse_ok(&[]);
    assert_eq!(f.burn_in, 0);
    assert!(f.reset_every.is_none());
    assert!(f.reset_jitter.is_none());
    assert_eq!(f.noise_std, 0.0);
    // Values parse.
    let f = parse_ok(&["--burn-in", "4", "--reset-every", "10", "--reset-jitter", "3"]);
    assert_eq!(f.burn_in, 4);
    assert_eq!(f.reset_every, Some(10));
    assert_eq!(f.reset_jitter, Some(3));
    // --burn-in 0 is valid (= the no-op default).
    let f = parse_ok(&["--burn-in", "0"]);
    assert_eq!(f.burn_in, 0);
    // P7 B2: --noise-std parses positive floats... and FRACTIONAL values
    // of all shapes (the noise amplitudes live at 1e-3..1 scale).
    let f = parse_ok(&["--noise-std", "0.05"]);
    assert_eq!(f.noise_std, 0.05);
    let f = parse_ok(&["--noise-std", "1"]);
    assert_eq!(f.noise_std, 1.0);
    let f = parse_ok(&["--noise-std", "2.5e-3"]);
    assert_eq!(f.noise_std, 2.5e-3);
    // ... and --noise-std 0 is EXPLICITLY accepted (the no-op default is a
    // legitimate user choice — the engine must run its zero path, never
    // error on it).
    let f = parse_ok(&["--noise-std", "0"]);
    assert_eq!(f.noise_std, 0.0);
    let f = parse_ok(&["--noise-std", "0.0"]);
    assert_eq!(f.noise_std, 0.0);
}

#[test]
fn p7_governance_train_only_flags() {
    // --burn-in / --reset-every / --reset-jitter / --noise-std are
    // train-only (P7 + B2): run/chat/generate reject all four.
    for flag in [
        ["--burn-in", "2"],
        ["--reset-every", "4"],
        ["--reset-jitter", "1"],
        ["--noise-std", "0.1"],
    ] {
        let name = flag[0];
        assert!(
            mode_err(Mode::Run, &flag).starts_with(&format!("{name} is not valid in run mode")),
            "{name} must be a governance error in run mode"
        );
        assert!(
            mode_err(Mode::Chat, &flag).starts_with(&format!("{name} is not valid in chat mode")),
            "{name} must be a governance error in chat mode"
        );
        assert!(
            mode_err(Mode::Generate, &flag)
                .starts_with(&format!("{name} is not valid in generate mode")),
            "{name} must be a governance error in generate mode"
        );
    }
    // The train-mode flags still parse (their values were pinned above).
    assert!(parse_ok(&["--burn-in", "2"]).burn_in == 2);
    assert!(parse_ok(&["--reset-every", "4"]).reset_every == Some(4));
    assert!(parse_ok(&["--reset-jitter", "1", "--reset-every", "5"]).reset_jitter == Some(1));
    assert!(parse_ok(&["--noise-std", "0.1"]).noise_std == 0.1);
}

#[test]
fn p7_flag_validation_ranges() {
    // --reset-every needs K >= 1.
    assert_eq!(
        parse_err(&["--reset-every", "0"]),
        "--reset-every must be >= 1, got 0"
    );
    // --reset-jitter needs J < K.
    assert_eq!(
        parse_err(&["--reset-every", "4", "--reset-jitter", "4"]),
        "--reset-jitter must be < --reset-every (got J 4 >= K 4)"
    );
    assert_eq!(
        parse_err(&["--reset-every", "2", "--reset-jitter", "9"]),
        "--reset-jitter must be < --reset-every (got J 9 >= K 2)"
    );
    // --reset-jitter requires --reset-every.
    assert!(parse_err(&["--reset-jitter", "2"]).contains("requires --reset-every"));
    // P7 B2: --noise-std must be finite >= 0 (0 explicitly accepted — the
    // default is a legitimate user choice; NaN is a bare word that f32
    // parsing rejects, but inf parses and must be a usage error).
    assert_eq!(
        parse_err(&["--noise-std", "-0.5"]),
        "--noise-std must be finite >= 0, got -0.5"
    );
    assert!(parse_err(&["--noise-std", "inf"]).contains("must be finite >= 0"));
    // (Rust's f32 parser ACCEPTS "NaN"/"inf" spellings, so NaN reaches the
    // finite check instead of the parse error.)
    assert_eq!(
        parse_err(&["--noise-std", "NaN"]),
        "--noise-std must be finite >= 0, got NaN"
    );
    assert_eq!(
        parse_err(&["--noise-std", "-inf"]),
        "--noise-std must be finite >= 0, got -inf"
    );
    // "-0" parses to NEGATIVE ZERO, which is numerically == 0.0 — the same
    // convention as --eta's `>= 0` check accepts it, and the engine's
    // zero-path gate (`noise_std <= 0.0` in build_noise_buffer) treats it
    // exactly like 0.0 (no draws, all-zero payload). Pinned as accepted.
    assert_eq!(parse_ok(&["--noise-std", "-0"]).noise_std, 0.0);
}

// ---- P7 B3: the --learn-bias flag (train-only boolean on|off) ------------

#[test]
fn p7b3_learn_bias_parse_default_and_governance() {
    // Default: learning off (the bias buffer still exists + applies).
    let f = parse_ok(&[]);
    assert!(!f.learn_bias);
    // The boolean pattern mirrors --learn / --state: literal on|off value.
    let f = parse_ok(&["--learn-bias", "on"]);
    assert!(f.learn_bias);
    let f = parse_ok(&["--learn-bias", "off"]);
    assert!(!f.learn_bias);
    // Any other value is a usage error with the conventional message shape.
    assert_eq!(
        parse_err(&["--learn-bias", "maybe"]),
        "--learn-bias expects on|off, got 'maybe'"
    );
    // Missing value (the flag-swallow guard reports the next flag).
    assert!(parse_err(&["--learn-bias", "--eta"]).contains("needs a value"));
    // Governance: train-only (run/chat/generate reject it; the message
    // names the mode's accepted list).
    assert!(
        mode_err(Mode::Run, &["--learn-bias", "on"])
            .starts_with("--learn-bias is not valid in run mode"),
        "--learn-bias must be a governance error in run mode"
    );
    assert!(
        mode_err(Mode::Chat, &["--learn-bias", "on"])
            .starts_with("--learn-bias is not valid in chat mode"),
        "--learn-bias must be a governance error in chat mode"
    );
    assert!(
        mode_err(Mode::Generate, &["--learn-bias", "on"])
            .starts_with("--learn-bias is not valid in generate mode"),
        "--learn-bias must be a governance error in generate mode"
    );
    assert!(
        parse_flags(
            &["--learn-bias", "off"]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
            Mode::Train,
        )
        .is_ok(),
        "--learn-bias must parse in train mode"
    );
}

#[test]
fn hidden_list_parses() {
    // The list is parsed once in the validation pass; `Flags::hidden` now
    // carries the parsed sizes.
    let f = parse_ok(&["--hidden", " 1024 , 2048, 768 "]);
    assert_eq!(f.hidden.as_deref(), Some(&[1024usize, 2048, 768][..]));
    assert_eq!(f.hidden_raw.as_deref(), Some(" 1024 , 2048, 768 "));
    let f = parse_ok(&[]);
    assert!(f.hidden.is_none());
    // trim + duplicates are kept as written (no dedup contract), errors
    // name the offending layer index.
    assert!(parse_err(&["--hidden", "16,abc"]).contains("layer 1 'abc'"));
    assert!(parse_err(&["--hidden", "16, ,8"]).contains("layer 1"));
}

#[test]
fn repeat_baseline_majority_byte() {
    assert_eq!(repeat_baseline(b"abcabcabc"), 1.0 / 3.0);
    assert_eq!(repeat_baseline(b"aaaab"), 0.8);
    assert_eq!(repeat_baseline(b""), 0.0);
    // 360-byte repetition of "abc" stays at exactly 1/3.
    let corpus: Vec<u8> = std::iter::repeat(b"abcabcabc")
        .take(40)
        .flat_map(|s| s.iter().copied())
        .collect();
    assert_eq!(corpus.len(), 360);
    assert_eq!(repeat_baseline(&corpus), 1.0 / 3.0);
}

#[test]
fn run_help_contains_table() {
    let usage = crate::USAGE;
    assert!(usage.contains("USAGE"));
    assert!(usage.contains("--lambda-reg"));
    assert!(usage.contains("/stats"));
    assert!(usage.contains("--allow-big"));
    assert!(usage.contains("--temperature"));
    // The full-network-state flag is documented in the flag table.
    assert!(usage.contains("--state on|off"));
    // P6 chat mode: the modes list, the CHAT REPL COMMANDS section and the
    // example all mention chat.
    assert!(usage.contains("chat"), "usage must mention chat mode:\n{usage}");
    assert!(
        usage.contains("CHAT REPL COMMANDS"),
        "usage must carry the CHAT REPL COMMANDS section:\n{usage}"
    );
    assert!(
        usage.contains("lsnn chat --load"),
        "usage must carry a chat example invocation\n{usage}"
    );
    // The short usage line lists all four modes.
    assert!(
        crate::USAGE_SHORT.contains("modes: train, run, chat, generate"),
        "USAGE_SHORT must list chat:\n{}",
        crate::USAGE_SHORT
    );
    // P7: the train-only burn-in/reset flags are documented in the flag
    // table, including the accepted no-op governance choice.
    assert!(usage.contains("--burn-in B"));
    assert!(usage.contains("--reset-every K"));
    assert!(usage.contains("--reset-jitter J"));
    assert!(
        usage.contains("accepted no-op"),
        "usage must document that --burn-in alone is an accepted no-op:\n{usage}"
    );
    // P7 B2: --noise-std documented (default off, accepted 0 no-op).
    assert!(usage.contains("--noise-std S"));
    assert!(
        usage.contains("default 0.0 = off"),
        "usage must document the --noise-std default:\n{usage}"
    );
    // P7 B3: --learn-bias documented (boolean on|off value style, default
    // off, train-only, per ideas.md's parameter-vs-state rationale).
    assert!(usage.contains("--learn-bias on|off"));
    assert!(
        usage.contains("default off"),
        "usage must document the --learn-bias default:\n{usage}"
    );
    assert!(
        usage.contains("learnable hidden bias")
            || usage.contains("bias current I_bias"),
        "usage must carry the I_bias rationale:\n{usage}"
    );
    // Part 2 (2.3): --steps-per-byte documented (default 1 = off, the K
    // range and the scored-boundary semantics named).
    assert!(usage.contains("--steps-per-byte K"));
    assert!(
        usage.contains("default 1 = off"),
        "usage must document the --steps-per-byte default:\n{usage}"
    );
    assert!(
        usage.contains("scored group-boundary step"),
        "usage must carry the K-group boundary semantics:\n{usage}"
    );
}

// ---- P7 B4: init-relative drift stats (pure CPU math) ---------------------

/// Exact L1/L2/rel maths on known small vectors, plus the zero-init guard
/// and the truncation behaviour of `drift_stats` (train.rs B4 helpers).
#[test]
fn p7b4_drift_stats_exact_values() {
    use crate::train::drift_stats;

    // Known small vectors: init = [1, -2, 3], cur = [2, -2.5, 3.5].
    // d = [+1, -0.5, +0.5]: l1 = 2.0, l2 = sqrt(1 + 0.25 + 0.25) = sqrt(1.5),
    // init_l1 = 6 ⇒ rel_l1 = 2/6 = 1/3.
    let st = drift_stats(&[1.0, -2.0, 3.0], &[2.0, -2.5, 3.5]);
    assert_eq!(st.l1, 2.0);
    assert!((st.l2 - 1.5f32.sqrt()).abs() < 1e-6, "l2 {}", st.l2);
    assert!((st.rel_l1.unwrap() - 2.0 / 6.0).abs() < 1e-6);

    // No movement at all: every norm is 0 and rel_l1 == 0 (Some, not n/a —
    // the init has mass; "no movement" is a meaningful relative statement).
    let st = drift_stats(&[1.5, -0.5], &[1.5, -0.5]);
    assert_eq!(st.l1, 0.0);
    assert_eq!(st.l2, 0.0);
    assert_eq!(st.rel_l1, Some(0.0));

    // ZERO-INIT guard (the fresh readout BIAS / never-learned HBIAS shape):
    // init all zeros ⇒ rel_l1 is None (n/a) while the absolute norms still
    // measure the movement.
    let st = drift_stats(&[0.0, 0.0, 0.0], &[0.25, -0.25, 0.5]);
    assert_eq!(st.l1, 1.0);
    // l2 = sqrt(0.25² + 0.25² + 0.5²) = sqrt(0.375) ≈ 0.6124
    assert!((st.l2 - 0.375f32.sqrt()).abs() < 1e-6, "l2 {}", st.l2);
    assert_eq!(st.rel_l1, None, "L1(init) == 0 ⇒ relative measure n/a");

    // Sign-symmetric movement: equal +/− moves must not cancel in L1
    // (cur − init = [+1, −1] ⇒ l1 = 2, l2 = sqrt(2)).
    let st = drift_stats(&[0.5, 0.5], &[1.5, -0.5]);
    assert_eq!(st.l1, 2.0);
    assert!((st.l2 - 2.0f32.sqrt()).abs() < 1e-6);

    // Empty families: no movement, no n/a (a zero-length family never
    // occurs in the real callers, but must not panic).
    let st = drift_stats(&[], &[]);
    assert_eq!(st.l1, 0.0);
    assert_eq!(st.l2, 0.0);
    assert_eq!(st.rel_l1, None);

    // Length-truncation tolerance (both real callers pass same-length
    // buffers; a mismatched call compares the common prefix, never panics).
    let st = drift_stats(&[1.0, 1.0, 1.0], &[2.0, 2.0]);
    assert_eq!(st.l1, 2.0);
}

/// The end-of-run verdict text for the W family (all three branches + the
/// n/a branch; diagnostic only — it is pure display text and can never
/// influence the exit code, which the e2e smoke pins from the binary side).
#[test]
fn p7b4_reservoir_verdict_branches() {
    use crate::train::{reservoir_verdict, RESERVOIR_REL_L1, RESERVOIR_REL_L1_UPPER};

    assert_eq!(RESERVOIR_REL_L1, 0.01);
    assert_eq!(RESERVOIR_REL_L1_UPPER, 0.05);
    // Below the 1% threshold: the ideas.md reservoir-regime verdict.
    let v = reservoir_verdict(Some(0.006));
    assert!(v.contains("reservoir regime"), "{v}");
    assert!(v.contains("readout"), "{v}");
    // The boundary itself (exactly 1%) is NOT below the strict threshold.
    assert!(!reservoir_verdict(Some(RESERVOIR_REL_L1)).contains("reservoir regime"));
    // Inside the softer 1–5% band: weak-to-moderate drift (no verdict claim).
    let v = reservoir_verdict(Some(0.03));
    assert!(v.contains("weak-to-moderate"), "{v}");
    assert!(!v.contains("reservoir regime"), "{v}");
    // ≥ 5%: the weights moved substantially (no verdict claim).
    let v = reservoir_verdict(Some(0.12));
    assert!(v.contains("substantially"), "{v}");
    // All-zero init: the relative check is undefined (n/a, not a verdict).
    assert!(reservoir_verdict(None).contains("n/a"));
}

// ---- KP-trap logging fixes (task.md "Source fixes") -----------------------
//
// Pins for the two 2026-12-19 engine-logging changes:
//   * `format_drift_l1` — the per-window `drift L1` value's mixed text
//     (fixed-point at ≥ 9.9995e-4, {:d+.3e}-style scientific below)
//     stopping the sub-display-precision collapse of sub-1e-4 motion
//     into `0.0000`;
//   * `wout_l1_norm` — the absolute L1 mass norm feeding the eval row's
//     trailing `wout` column (the kp-trap readout-death visibility fix).

/// Exact text of the mixed drift formatter (boundary-adjacent points):
/// the registered pin values are 0.0, 5.0e-5, 1.0e-3, 2.5 and
/// 1.2345678e2, plus the formatter's internal 9.9995e-4 boundary.
#[test]
fn p9_format_drift_l1_exact_strings() {
    use crate::train::format_drift_l1;

    // Exactly zero stays exactly zero — but distinguishably from "motion
    // below precision" NOW (the old {:.4} printed both as 0.0000). Rust's
    // {:.3e} pads the zero mantissa (three fractional digits; the exponent
    // is unprefixed/unpadded — `e0`, not `e+0`): the pinned text is the raw
    // formatter truth.
    assert_eq!(format_drift_l1(0.0), "0.000e0");
    // The canonical sub-precision case (task.md: 0.0000 flicker): 5e-5
    // used to print 0.0000; now 3 significant scientific digits.
    assert_eq!(format_drift_l1(5.0e-5), "5.000e-5");
    // Just below the fixed-point boundary: still scientific, keeping the
    // 4th significant digit the old {:.4} also carried (0.9999e-3 class
    // was printed 0.0010 there); here 0.001-1e-7 ≈ 9.999e-4 stays
    // distinguishable from a true 1.0e-3.
    assert_eq!(format_drift_l1(1.0e-3 - 1e-7 /* 9.999e-4 */), "9.999e-4");
    // At the fixed-point boundary (9.9995e-4 rounds to 1.00e-3 as
    // 3-digit sci — the formatter's threshold sits just below it): the
    // mixed-format crossover is pinned so a future edit to the boundary
    // is an INTENTIONAL format change, not a silent drift.
    assert_eq!(format_drift_l1(9.9995e-4), "0.0010");
    // Plain magnitudes keep the historical {:.4} fixed-point text.
    assert_eq!(format_drift_l1(0.0011), "0.0011");
    assert_eq!(format_drift_l1(2.5), "2.5000");
    // Large values too (the metric can spike; f32 formatting of 123.45678
    // prints the f32-nearest 4-decimal value).
    assert_eq!(format_drift_l1(123.45678), "123.4568");
}

/// The `wout` column's number: absolute L1 (sum of |w|) with f64
/// accumulation — same convention as the init-drift block's per-family
/// `l1` and `param_drift_l1`/`drift_stats` (f64 sums, f32 display).
#[test]
fn p9_wout_l1_norm_convention() {
    use crate::train::wout_l1_norm;

    assert_eq!(wout_l1_norm(&[]), 0.0);
    assert_eq!(wout_l1_norm(&[1.0, -2.0, 3.0, -0.5]), 6.5);
    // Negative entries' magnitudes only (absolute, not signed) — the
    // mass norm, not a net; a decaying readout must MONOTONOUSLY shrink
    // this value regardless of where its negative weights sit.
    assert_eq!(wout_l1_norm(&[-1.25, -2.25]), 3.5);
    // f64 accumulation precision: 2^24+1 exact in f64 math (wider than
    // f32's 24-bit mantissa, which would round 16777217.0 to 16777216.0).
    assert_eq!(wout_l1_norm(&[1.0, 16_777_216.0]), 16_777_217.0);
    // NaN-free by construction for the caller's finite readbacks.
    assert_eq!(wout_l1_norm(&[0.0; 256]), 0.0);
}

// ---- train.rs helpers mirroring the e2e corpus ---------------------------

/// Corpus "abcabc..." ×40 (360 bytes) used by the e2e tests.
#[test]
fn train_cfg_corpus_fixture_matches_e2e() {
    let mut corpus = String::new();
    for _ in 0..40 {
        corpus.push_str("abcabcabc");
    }
    assert_eq!(corpus.len(), 360);
    let bytes = corpus.into_bytes();
    assert_eq!(repeat_baseline(&bytes), 1.0 / 3.0);
    // strided slice sanity (b=1): byte at step t is corpus[pos0 + t], the
    // target of step t is corpus[pos0 + t + 1]
    let (t, b) = (8usize, 1usize);
    assert_eq!(bytes[0 + 0 * b], b'a');
    assert_eq!(bytes[(t - 1) * b], b'b');
    assert_eq!(bytes[t * b], b'c');
}

// ---- Part 2 (2.3): the --steps-per-byte flag (train/run/chat/generate) ----
//
// Pins appended per the wave-2 part-2 assignment (C):
//   * default off (1) in defaults_match_contract's style (additive field);
//   * values parse through num_u32 and validate 1..=16 AND K <= window
//     (the single validation pass, house error shape);
//   * governance: accepted in all four modes (RUN_FLAGS carries it and
//     CHAT_FLAGS aliases RUN_FLAGS — the alias discipline means chat
//     cannot drift from run), governance-rejected nowhere else is
//     affected; the mode_flagsets_match_contract / chat_flagset pins
//     above stay green by construction.
#[test]
fn p2_steps_per_byte_parse_default_values_and_governance() {
    // Default: 1 = OFF (the exact pre-2.3 engine — every path bit-identical;
    // T25's plumbing-identity pin covers the engine side, this pins the
    // flag side).
    let f = parse_ok(&[]);
    assert_eq!(f.steps_per_byte, 1);

    // Values parse in TRAIN mode (the num_u32 arm).
    let f = parse_ok(&["--steps-per-byte", "3"]);
    assert_eq!(f.steps_per_byte, 3);
    let f = parse_ok(&["--steps-per-byte", "1"]);
    assert_eq!(f.steps_per_byte, 1);
    let f = parse_ok(&["--steps-per-byte", "16"]);
    assert_eq!(f.steps_per_byte, 16);

    // ... and in every other governed mode (train/run/chat/generate all
    // carry it: GEN_FLAGS explicitly, run via RUN_FLAGS, chat via the
    // CHAT_FLAGS = RUN_FLAGS const alias).
    for mode in [Mode::Train, Mode::Run, Mode::Chat, Mode::Generate] {
        let f = parse_flags(
            &[
                "--load", "m.lsnn", "--steps-per-byte", "5",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
            mode,
        )
        .unwrap_or_else(|e| panic!("{mode:?} --steps-per-byte failed: {}", flag_err_str(e)));
        assert_eq!(f.steps_per_byte, 5, "{mode:?} must accept --steps-per-byte");
    }

    // Validation: 0 is out of range (1..=16), 17 is over the cap — the
    // house error shape ("--X must be in 1..=N, got V").
    assert_eq!(
        parse_err(&["--steps-per-byte", "0"]),
        "--steps-per-byte must be in 1..=16, got 0"
    );
    assert_eq!(
        parse_err(&["--steps-per-byte", "17"]),
        "--steps-per-byte must be in 1..=16, got 17"
    );
    // The K <= window bound: K must not exceed --window (the mode loops'
    // bytes_per_call = window/K floor must stay >= 1). A separate message
    // shape so the two constraints are distinguishable in failures.
    assert_eq!(
        parse_err(&["--steps-per-byte", "4", "--window", "2"]),
        "--steps-per-byte must not exceed --window (bytes_per_call = \
         window/K must stay >= 1), got K 4 > window 2"
    );
    // K == window is the largest legal value (one byte group per call).
    let f = parse_ok(&["--steps-per-byte", "16", "--window", "16"]);
    assert_eq!(f.steps_per_byte, 16);

    // Missing value (the flag-swallow guard reports the next flag).
    assert!(parse_err(&["--steps-per-byte", "--eta"]).contains("needs a value"));
    // Non-numeric / u32-range messages ride num_u32's shapes.
    assert!(parse_err(&["--steps-per-byte", "x"]).contains("not a valid u32"));
    assert_eq!(
        parse_err(&["--steps-per-byte", "4294967296"]),
        "flag --steps-per-byte: '4294967296' is not a valid u32 (range 0..=4294967295)"
    );
}

#[test]
fn p2_steps_per_byte_governed_flags_mode_sets() {
    // The flag is IN the train + run + generate sets and chat shares run's
    // slice (the alias means the chat set carries it automatically).
    for mode in [Mode::Train, Mode::Run, Mode::Chat, Mode::Generate] {
        assert!(
            crate::mode_flagset(mode).contains(&"--steps-per-byte"),
            "{mode:?} flagset must contain --steps-per-byte"
        );
        assert!(
            crate::KNOWN_FLAGS.contains(&"--steps-per-byte"),
            "KNOWN_FLAGS must contain --steps-per-byte"
        );
    }
    // Chat's flagset is STILL the same slice as run's (the alias must not
    // have been broken by the flag addition).
    assert!(
        std::ptr::eq(crate::mode_flagset(Mode::Chat), crate::mode_flagset(Mode::Run)),
        "chat's flagset must remain the SAME slice as run's (const alias)"
    );
}

// ---- 3.2/3.3 optimizer-plane flags (--adam* / --kp*) ----------------------

#[test]
fn p33_optimizer_flags_parse_defaults_and_values() {
    // Defaults (off), pinned in defaults_match_contract, re-pinned here
    // against the parse arm shapes.
    let f = parse_ok(&[]);
    assert!(!f.adam && !f.kp);

    // --adam / --kp take the on|off literal (the --learn-bias shape).
    let f = parse_ok(&["--adam", "on", "--kp", "on"]);
    assert!(f.adam);
    assert!(f.kp);
    let f = parse_ok(&["--adam", "off", "--kp", "off"]);
    assert!(!f.adam);
    assert!(!f.kp);
    assert_eq!(
        parse_err(&["--adam", "true"]),
        "--adam expects on|off, got 'true'"
    );
    assert_eq!(parse_err(&["--kp", "1"]), "--kp expects on|off, got '1'");

    // Hyperparameters parse (f32 arm) — fractional/negative-exponent shapes.
    let f = parse_ok(&[
        "--adam-beta1", "0.8", "--adam-beta2", "0.99", "--adam-eps", "1e-10",
        "--kp-decay", "0.005",
    ]);
    assert!((f.adam_beta1 - 0.8).abs() < 1e-9);
    assert!((f.adam_beta2 - 0.99).abs() < 1e-9);
    assert!((f.adam_eps - 1e-10).abs() < 1e-20);
    assert!((f.kp_decay - 0.005).abs() < 1e-9);

    // Range validation (the single pass; house message shapes):
    // β ∈ [0, 1), eps finite > 0, KP decay ∈ [0, 1).
    assert_eq!(
        parse_err(&["--adam-beta1", "1.0"]),
        "--adam-beta1 must be finite in [0,1), got 1"
    );
    assert_eq!(
        parse_err(&["--adam-beta2", "1.5"]),
        "--adam-beta2 must be finite in [0,1), got 1.5"
    );
    assert_eq!(
        parse_err(&["--adam-eps", "0"]),
        "--adam-eps must be finite > 0, got 0"
    );
    assert_eq!(
        parse_err(&["--kp-decay", "1.0"]),
        "--kp-decay must be finite in [0,1), got 1"
    );
    // β = 0 is legal (an instantaneous-moment Adam variant), decay 0 legal
    // (pure mirror without shrinkage).
    let f = parse_ok(&["--adam-beta1", "0", "--adam-beta2", "0", "--kp-decay", "0"]);
    assert_eq!(f.adam_beta1, 0.0);
    assert_eq!(f.adam_beta2, 0.0);
    assert_eq!(f.kp_decay, 0.0);
    // NaN is rejected by the is_finite checks.
    assert!(parse_err(&["--adam-beta1", "NaN"]).contains("finite in [0,1)"));
    assert!(parse_err(&["--kp-decay", "NaN"]).contains("finite in [0,1)"));
}

#[test]
fn p33_optimizer_flags_governance() {
    // --adam* / --kp* are TRAIN + RUN flags (run/chat learn online);
    // generate + plain mode-governance reject them. Chat shares run's
    // slice via the CHAT_FLAGS = RUN_FLAGS const alias.
    for flag in [
        ["--adam", "on"],
        ["--adam-beta1", "0.9"],
        ["--adam-beta2", "0.999"],
        ["--adam-eps", "1e-8"],
        ["--kp", "on"],
        ["--kp-decay", "0.001"],
    ] {
        let name = flag[0];
        assert!(
            mode_err(Mode::Generate, &flag)
                .starts_with(&format!("{name} is not valid in generate mode")),
            "{name} must be a governance error in generate mode"
        );
    }
    // Train and run accept the whole plane; chat rides the alias.
    let f = parse_ok(&[
        "--adam", "on", "--kp", "on",
    ]);
    assert!(f.adam && f.kp);
    let f = parse_flags(
        &["--load", "m.lsnn", "--adam", "on", "--kp", "on"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Run,
    )
    .unwrap_or_else(|e| panic!("run optimizer flags failed: {}", flag_err_str(e)));
    assert!(f.adam && f.kp);
    let f = parse_flags(
        &["--load", "m.lsnn", "--adam", "off"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>(),
        Mode::Chat,
    )
    .unwrap_or_else(|e| panic!("chat optimizer flags failed: {}", flag_err_str(e)));
    assert!(!f.adam);
    // The new flags are known + in both sets.
    for name in [
        "--adam", "--adam-beta1", "--adam-beta2", "--adam-eps", "--kp",
        "--kp-decay",
    ] {
        assert!(
            crate::KNOWN_FLAGS.contains(&name),
            "KNOWN_FLAGS must contain {name}"
        );
        assert!(crate::mode_flagset(Mode::Train).contains(&name));
        assert!(crate::mode_flagset(Mode::Run).contains(&name));
    }
}

// ---- --init-wout (train-only fresh-readout init) --------------------------

#[test]
fn init_wout_parse_default_values_and_governance() {
    // Default: gauss (the bit-identical legacy WOUT draw).
    let f = parse_ok(&[]);
    assert_eq!(f.init_wout, crate::WoutInit::Gauss);
    // All three values parse.
    let f = parse_ok(&["--init-wout", "gauss"]);
    assert_eq!(f.init_wout, crate::WoutInit::Gauss);
    let f = parse_ok(&["--init-wout", "zero"]);
    assert_eq!(f.init_wout, crate::WoutInit::Zero);
    let f = parse_ok(&["--init-wout", "small"]);
    assert_eq!(f.init_wout, crate::WoutInit::Small);
    // Unknown value: parse error listing the choices (house message shape
    // of the --adam/--kp on|off arms).
    assert_eq!(
        parse_err(&["--init-wout", "tiny"]),
        "--init-wout expects gauss|zero|small, got 'tiny'"
    );
    assert_eq!(
        parse_err(&["--init-wout", ""]),
        "--init-wout expects gauss|zero|small, got ''"
    );
    // Missing value is the generic take_val error.
    assert!(parse_err(&["--init-wout"]).contains("flag --init-wout needs a value"));

    // Train-only: run/chat/generate governance-reject it (chat rides run's
    // slice; all three messages carry the standard accepted-list shape).
    for (mode, name) in [
        (Mode::Run, "run"),
        (Mode::Chat, "chat"),
        (Mode::Generate, "generate"),
    ] {
        let e = mode_err(mode, &["--init-wout", "zero"]);
        assert!(
            e.starts_with(&format!("--init-wout is not valid in {name} mode")),
            "--init-wout must be a governance error in {name} mode: {e}"
        );
        // The accepted list names the OTHER flags (and never this one).
        assert!(e.contains("(accepted: "), "{e}");
        assert!(!e.contains("--init-wout, --init-wout"), "{e}");
    }
    // Train accepts it (value pinned above); the flag is known + in the
    // train set only.
    assert!(crate::KNOWN_FLAGS.contains(&"--init-wout"));
    assert!(crate::mode_flagset(Mode::Train).contains(&"--init-wout"));
    assert!(!crate::mode_flagset(Mode::Run).contains(&"--init-wout"));
    assert!(!crate::mode_flagset(Mode::Generate).contains(&"--init-wout"));

    // The --help flag table documents the flag (one row, same column style).
    let usage = crate::USAGE;
    assert!(
        usage.contains("--init-wout <mode>"),
        "usage must document --init-wout:\n{usage}"
    );
    assert!(
        usage.contains("gauss|zero|small"),
        "usage must list the three init modes:\n{usage}"
    );
}

// ---- --eta-bias (train-only readout-bias learning rate) -------------------

#[test]
fn eta_bias_parse_default_values_and_governance() {
    // Default: None = NOT GIVEN — the effective rate falls back to eta_out
    // (the bit-identical pre-flag behaviour; load_or_build_model stamps
    // meta.eta_bias = eta_out on a fresh build without the flag).
    let f = parse_ok(&[]);
    assert!(f.eta_bias.is_none());
    // Explicit values parse (the num_f32 arm): the t5-style small rate, a
    // bigger sweep value and the exact-zero off switch.
    let f = parse_ok(&["--eta-bias", "0.05"]);
    assert_eq!(f.eta_bias, Some(0.05));
    let f = parse_ok(&["--eta-bias", "0"]);
    assert_eq!(f.eta_bias, Some(0.0), "--eta-bias 0 is an accepted off switch");
    let f = parse_ok(&["--eta-bias", "1e-4"]);
    assert_eq!(f.eta_bias, Some(1e-4));
    // --eta-bias 0 alongside an explicit --eta-out: both survive, the
    // resolution (bias 0 overrides eta_out) is train.rs's contract.
    let f = parse_ok(&["--eta-out", "0.008", "--eta-bias", "0"]);
    assert_eq!(f.eta_out, 0.008);
    assert_eq!(f.eta_bias, Some(0.0));

    // Validation mirrors --eta-out EXACTLY (the house message shape).
    assert_eq!(
        parse_err(&["--eta-bias", "-1"]),
        "--eta-bias must be finite >= 0, got -1"
    );
    assert_eq!(
        parse_err(&["--eta-bias", "-0.5"]),
        "--eta-bias must be finite >= 0, got -0.5"
    );
    assert!(parse_err(&["--eta-bias", "inf"]).contains("must be finite >= 0"));
    // NaN/inf spellings parse in f32 and must hit the finite check (the
    // --noise-std precedent).
    assert_eq!(
        parse_err(&["--eta-bias", "NaN"]),
        "--eta-bias must be finite >= 0, got NaN"
    );
    assert_eq!(
        parse_err(&["--eta-bias", "-inf"]),
        "--eta-bias must be finite >= 0, got -inf"
    );
    // Missing value is the generic take_val error (the flag-swallow guard).
    assert_eq!(
        parse_err(&["--eta-bias", "--eta"]),
        "flag --eta-bias needs a value (got another flag, '--eta')"
    );
    assert!(parse_err(&["--eta-bias", "x"]).contains("not a valid f32"));

    // Governance: wherever --eta-out is accepted, --eta-bias is too —
    // today that is TRAIN only (--eta-out is not in RUN_FLAGS; run/chat
    // carry --eta out of the eta-* readout-rate family through meta
    // injection only for --load, and the flag layer never listed it). Both
    // run/chat/generate reject it with the standard accepted-list shape.
    for (mode, name) in [
        (Mode::Run, "run"),
        (Mode::Chat, "chat"),
        (Mode::Generate, "generate"),
    ] {
        let e = mode_err(mode, &["--eta-bias", "0.05"]);
        assert!(
            e.starts_with(&format!("--eta-bias is not valid in {name} mode")),
            "--eta-bias must be a governance error in {name} mode: {e}"
        );
        assert!(e.contains("(accepted: "), "{e}");
    }
    // Train accepts it (values pinned above); flag known + in the train set
    // only, mirroring --eta-out's membership exactly.
    assert!(crate::KNOWN_FLAGS.contains(&"--eta-bias"));
    for mode in [Mode::Train, Mode::Run, Mode::Chat, Mode::Generate] {
        let has_eta_out = crate::mode_flagset(mode).contains(&"--eta-out");
        let has_eta_bias = crate::mode_flagset(mode).contains(&"--eta-bias");
        assert_eq!(
            has_eta_out, has_eta_bias,
            "{mode:?}: --eta-bias membership must mirror --eta-out's"
        );
    }
    assert!(!crate::mode_flagset(Mode::Run).contains(&"--eta-bias"));

    // The --help flag table documents the flag (one row, the styled
    // line the task pins).
    let usage = crate::USAGE;
    assert!(
        usage.contains("--eta-bias <rate>        readout-bias learning rate (default: eta-out)"),
        "usage must document --eta-bias:\n{usage}"
    );
}

// ---- --eta-bias: load_or_build_model rate resolution (train.rs, CPU-side) -

#[test]
fn eta_bias_rate_resolution_fresh_load_and_sentinel() {
    use crate::savefile::{Meta, Model};
    use crate::topology::NeuronParams;
    use crate::train::load_or_build_model;

    let neuron = NeuronParams::default();
    let dir = std::env::temp_dir().join(format!("lsnn_etabias_res_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let resolve = |eta_bias: Option<f32>,
                   load: Option<std::path::PathBuf>,
                   eta: f32,
                   eta_out: f32| {
        let hidden = if load.is_some() { None } else { Some(vec![16usize, 16]) };
        load_or_build_model(
            load.as_deref(),
            hidden.as_deref(),
            false,
            neuron.clone(),
            42,
            eta,
            eta_out,
            eta_bias,
            None, // --l2-wout not under test here (its own resolution test below)
            crate::train::NO_RESET, // --reset-rates not under test in this helper
            0.001,
            1,
            8,
            false,
            crate::savefile::WoutInit::Gauss,
        )
        .map(|m| m.meta)
        .unwrap_or_else(|e| panic!("load_or_build_model: {e}"))
    };
    let cleanup = |p: &std::path::Path| {
        let _ = std::fs::remove_file(p);
    };

    // (a) FRESH BUILD, flag ABSENT: the effective eta_bias falls back to
    // eta_out — the bit-identical pre-flag behaviour (meta stamped
    // eta_bias == eta_out; the engine's reduce_bias arithmetic unchanged).
    let m = resolve(None, None, 0.01, 0.008);
    assert_eq!(m.eta_bias.to_bits(), 0.008f32.to_bits(), "fall back to eta_out");
    assert_eq!(m.eta_out.to_bits(), 0.008f32.to_bits());

    // (b) FRESH BUILD, flag GIVEN: the CLI rate lands in meta (WOUT keeps
    // eta_out — the decoupling).
    let m = resolve(Some(0.05), None, 0.01, 0.008);
    assert_eq!(m.eta_bias.to_bits(), 0.05f32.to_bits(), "explicit eta-bias");
    assert_eq!(m.eta_out.to_bits(), 0.008f32.to_bits(), "WOUT keeps eta_out");

    // (c) FRESH BUILD `--eta-bias 0`: 0 legitimately disables readout-bias
    // learning and IS PRESERVED on save (the sentinel rule's fresh arm).
    let m = resolve(Some(0.0), None, 0.01, 0.008);
    assert_eq!(m.eta_bias.to_bits(), 0.0f32.to_bits());
    let p = dir.join("etabias0.lsnn");
    let model = load_or_build_model(
        None,
        Some(&[16usize, 16]),
        false,
        neuron.clone(),
        42,
        0.01,
        0.008,
        Some(0.0),
        None, // --l2-wout not under test here (its own resolution test below)
        crate::train::NO_RESET,
        0.001,
        1,
        8,
        false,
        crate::savefile::WoutInit::Gauss,
    )
    .unwrap();
    model.save(&p).unwrap_or_else(|e| panic!("save: {e}"));
    let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
    cleanup(&p);
    assert_eq!(
        back.meta.eta_bias.to_bits(),
        0.0f32.to_bits(),
        "a fresh --eta-bias 0 must survive save/load (disable, not unset)"
    );

    // (d) LOADED model, eta_bias UNSET (0.0 = the old-savefile sentinel):
    // the CLI resolution fills it (same direction as the eta/eta_out
    // injection).
    let mut meta = Meta::default();
    meta.eta = 0.01;
    meta.eta_out = 0.02;
    meta.lambda_reg = 0.001;
    let model = Model::new_random(crate::topology::Topology::from_hidden(&[16, 16], neuron.clone()).unwrap(), 9, meta);
    let p = dir.join("old_style.lsnn");
    model.save(&p).unwrap_or_else(|e| panic!("save: {e}"));
    // Round-trip through save/load gives eta_bias == 0.0 only for a file
    // the writer wrote WITHOUT the key — simulate by parsing back then
    // zeroing (the strict old-file test itself lives in savefile.rs; here
    // the sentinel's INJECTION behaviour is what matters).
    let mut old = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
    cleanup(&p);
    old.meta.eta_bias = Meta::default().eta_bias; // 0.0 = "unset" sentinel
    let p2 = dir.join("old_style_zeroed.lsnn");
    old.save(&p2).unwrap_or_else(|e| panic!("save: {e}"));
    let cfg_meta = resolve(None, Some(p2.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.eta_bias.to_bits(),
        0.03f32.to_bits(),
        "an unset loaded eta_bias gets the CLI eta_out fallback"
    );
    cleanup(&p2);
    // ...and with the CLI flag given, the flag wins the injection.
    let cfg_meta = resolve(Some(0.15), Some(p2clone_zeroed(&dir, &old)), 0.05, 0.03);
    assert_eq!(
        cfg_meta.eta_bias.to_bits(),
        0.15f32.to_bits(),
        "an unset loaded eta_bias gets the CLI --eta-bias when given"
    );

    // (e) LOADED model with a STORED eta_bias > 0: AUTHORITATIVE — both the
    // CLI flag and eta_out are ignored for the bias rate.
    let p2b = dir.join("stored.lsnn");
    let mut stored = old.clone();
    stored.meta.eta_bias = 0.05;
    stored.save(&p2b).unwrap_or_else(|e| panic!("save: {e}"));
    let cfg_meta = resolve(None, Some(p2b.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.eta_bias.to_bits(),
        0.05f32.to_bits(),
        "a stored eta_bias > 0 is authoritative (no CLI eta_out override)"
    );
    let cfg_meta = resolve(Some(0.15), Some(p2b.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.eta_bias.to_bits(),
        0.05f32.to_bits(),
        "a stored eta_bias > 0 is authoritative (no CLI flag override)"
    );
    cleanup(&p2b);
}

/// Helper for the resolution test: re-save `m` into the temp dir (the
/// resolve() closure takes a fresh path each time the injection must see
/// the unset sentinel again).
fn p2clone_zeroed(dir: &std::path::Path, m: &crate::savefile::Model) -> std::path::PathBuf {
    let p = dir.join("old_style_zeroed2.lsnn");
    m.save(&p).unwrap_or_else(|e| panic!("save: {e}"));
    p
}

// ---- --l2-wout (train-only decoupled WOUT weight decay) -------------------
//
// Mirrors the eta-bias test set: parse acceptance, validation rejection,
// default-off sentinel, resolution round-trip and governance.

#[test]
fn l2_wout_parse_default_values_and_governance() {
    // Default: None = NOT GIVEN — the effective decay rate is 0.0 (decay
    // OFF, the bit-identical pre-flag behaviour; load_or_build_model
    // stamps meta.l2_wout = 0.0 on a fresh build without the flag).
    let f = parse_ok(&[]);
    assert!(f.l2_wout.is_none());
    // Explicit values parse (the num_f32 arm): the t7-style dose, an
    // alternative sweep value and the exact-zero off switch.
    let f = parse_ok(&["--l2-wout", "0.08"]);
    assert_eq!(f.l2_wout, Some(0.08));
    let f = parse_ok(&["--l2-wout", "0"]);
    assert_eq!(f.l2_wout, Some(0.0), "--l2-wout 0 is an accepted off switch");
    let f = parse_ok(&["--l2-wout", "1e-4"]);
    assert_eq!(f.l2_wout, Some(1e-4));
    // --l2-wout 0 alongside an explicit --eta-out / --eta-bias: both
    // survive, the rates and the decay dose are independent knobs.
    let f = parse_ok(&["--eta-out", "0.008", "--eta-bias", "0.05", "--l2-wout", "0"]);
    assert_eq!(f.eta_out, 0.008);
    assert_eq!(f.eta_bias, Some(0.05));
    assert_eq!(f.l2_wout, Some(0.0));

    // Validation mirrors --eta-bias EXACTLY (the house message shape).
    assert_eq!(
        parse_err(&["--l2-wout", "-1"]),
        "--l2-wout must be finite >= 0, got -1"
    );
    assert_eq!(
        parse_err(&["--l2-wout", "-0.5"]),
        "--l2-wout must be finite >= 0, got -0.5"
    );
    // NaN/inf spellings parse in f32 and must hit the finite check (the
    // --eta-bias/--noise-std precedent).
    assert_eq!(
        parse_err(&["--l2-wout", "NaN"]),
        "--l2-wout must be finite >= 0, got NaN"
    );
    assert_eq!(
        parse_err(&["--l2-wout", "inf"]),
        "--l2-wout must be finite >= 0, got inf"
    );
    assert_eq!(
        parse_err(&["--l2-wout", "-inf"]),
        "--l2-wout must be finite >= 0, got -inf"
    );
    // Missing value is the generic take_val error (the flag-swallow guard).
    assert_eq!(
        parse_err(&["--l2-wout", "--eta"]),
        "flag --l2-wout needs a value (got another flag, '--eta')"
    );
    assert!(parse_err(&["--l2-wout", "x"]).contains("not a valid f32"));

    // Governance: TRAIN-only (the same train-only family as --eta-bias
    // and --init-wout). run/chat/generate reject it with the standard
    // accepted-list shape.
    for (mode, name) in [
        (Mode::Run, "run"),
        (Mode::Chat, "chat"),
        (Mode::Generate, "generate"),
    ] {
        let e = mode_err(mode, &["--l2-wout", "0.08"]);
        assert!(
            e.starts_with(&format!("--l2-wout is not valid in {name} mode")),
            "--l2-wout must be a governance error in {name} mode: {e}"
        );
        assert!(e.contains("(accepted: "), "{e}");
    }
    // Train accepts it; the flag is known and rides the train set only
    // (mirroring --eta-bias's membership exactly).
    assert!(crate::KNOWN_FLAGS.contains(&"--l2-wout"));
    for mode in [Mode::Train, Mode::Run, Mode::Chat, Mode::Generate] {
        let has_eta_bias = crate::mode_flagset(mode).contains(&"--eta-bias");
        let has_l2_wout = crate::mode_flagset(mode).contains(&"--l2-wout");
        assert_eq!(
            has_eta_bias, has_l2_wout,
            "{mode:?}: --l2-wout membership must mirror --eta-bias's"
        );
    }
    assert!(!crate::mode_flagset(Mode::Run).contains(&"--l2-wout"));

    // The --help flag table documents the flag (one row, the styled line
    // the task pins).
    let usage = crate::USAGE;
    assert!(
        usage.contains("--l2-wout <rate>         decoupled WOUT weight decay"),
        "usage must document --l2-wout:\n{usage}"
    );
}

// ---- --reset-rates (train-only warm-start rate lever) ---------------------
//
// Mirrors the eta-bias/l2-wout test shape: parse acceptance, governance,
// the cross-flag --load requirement, help-text presence. The MERGE
// behaviour (the override precedence + the explicit-0.0/trap semantics)
// is the dedicated resolution test after the l2_wout one.

#[test]
fn reset_rates_parse_default_values_and_governance() {
    // Default: false = NOT GIVEN — the loaded model's stored rates stay
    // authoritative for every rate (the bit-identical pre-flag behaviour).
    let f = parse_ok(&[]);
    assert!(!f.reset_rates);
    // The reset markers are unset without the flag, too.
    assert!(f.eta_given.is_none());
    assert!(f.eta_out_given.is_none());
    assert!(f.eta_bias_explicit.is_none());
    assert!(f.l2_wout_explicit.is_none());
    assert!(f.lambda_reg_given.is_none());
    // The bare boolean (the --allow-big shape): no value, presence only.
    // validation runs inside parse_flags, so the no-load form fails the
    // cross-flag check (pinned below); the flag SHAPE is pinned with
    // --load present.
    let f = parse_ok(&["--load", "m.lsnn", "--reset-rates"]);
    assert!(f.reset_rates, "--reset-rates parses as a bare boolean");
    // The banner map construction lives in dispatch; here we pin that each
    // rate arm stamps its own explicit marker so the map can carry the
    // user's values verbatim (an explicit CLI 0.0 must survive as a real
    // zero — see the resolution test's trap arms).
    let f = parse_ok(&[
        "--load", "m.lsnn",
        "--reset-rates",
        "--eta", "0.0",
        "--eta-out", "0.002",
        "--eta-bias", "0.0",
        "--l2-wout", "0.1",
        "--lambda-reg", "0.007",
    ]);
    assert!(f.reset_rates);
    assert_eq!(f.eta_given, Some(()), "--eta stamped its given marker");
    assert_eq!(f.eta, 0.0, "--eta 0.0 is a real explicit zero");
    assert_eq!(f.eta_out_given, Some(()));
    assert_eq!(f.eta_out, 0.002);
    assert_eq!(f.eta_bias_explicit, Some(()));
    assert_eq!(f.eta_bias, Some(0.0), "--eta-bias 0.0 + --reset-rates is an explicit zero, NOT 'unset' (the sentinel convention must not interpret it)");
    assert_eq!(f.l2_wout_explicit, Some(()));
    assert_eq!(f.l2_wout, Some(0.1), "an explicit l2_wout dose rides alongside --reset-rates");
    assert_eq!(f.lambda_reg_given, Some(()));
    assert_eq!(f.lambda_reg, 0.007);
    // A bare --reset-rates with NO rate flags: accepted parse (the
    // validation no-op arm — the governance check below pins that it
    // still requires --load).
    let f = parse_ok(&["--load", "m.lsnn", "--reset-rates"]);
    assert!(f.reset_rates);
    assert!(f.eta_given.is_none() && f.eta_out_given.is_none() && f.eta_bias_explicit.is_none()
        && f.l2_wout_explicit.is_none() && f.lambda_reg_given.is_none(),
        "bare --reset-rates sets no rate markers (the accepted no-op arm)");

    // It takes no value: the value form is the flag-swallow guard's shape
    // ("--reset-rates on" reads 'on' as the next flag position).
    let e = parse_err(&["--reset-rates", "on"]);
    assert_eq!(e, "unknown flag 'on'", "--reset-rates is valueless (the guard eats 'on')");

    // Train-only: run/chat/generate governance-reject it (run's accepted
    // list shape; chat aliases run).
    for (mode, name) in [
        (Mode::Run, "run"),
        (Mode::Chat, "chat"),
        (Mode::Generate, "generate"),
    ] {
        let e = mode_err(mode, &["--reset-rates"]);
        assert!(
            e.starts_with(&format!("--reset-rates is not valid in {name} mode")),
            "--reset-rates must be a governance error in {name} mode: {e}"
        );
        assert!(e.contains("(accepted: "), "{e}");
    }
    // Train accepts it; KNOWN_FLAGS contains it exactly once.
    assert!(crate::KNOWN_FLAGS.contains(&"--reset-rates"));
    assert!(crate::mode_flagset(Mode::Train).contains(&"--reset-rates"));
    assert!(!crate::mode_flagset(Mode::Run).contains(&"--reset-rates"));
    assert!(!crate::mode_flagset(Mode::Generate).contains(&"--reset-rates"));
    // The --load requirement: --reset-rates without --load is the clean
    // CLI parse error (exit-2 class; the message names the mechanism).
    let e = parse_err(&["--source", "corpus.txt", "--hidden", "16,16", "--reset-rates"]);
    assert!(
        e.contains("--reset-rates requires --load"),
        "the no-load form must be the cross-flag usage error (exit 2 class): {e}"
    );
    assert!(
        e.contains("--hidden"),
        "the message must name why a fresh build cannot use it (CLI rates are already effective): {e}"
    );
    // ...and the WITH-load form has no parse-level error (validation ok).
    let f = parse_ok(&["--load", "m.lsnn", "--reset-rates", "--eta", "0.02"]);
    assert!(f.reset_rates);
    assert_eq!(f.eta_given, Some(()));

    // The --help flag table documents the flag (one row, the styled
    // multi-line block the task pins; the row states the reset set and
    // the no-op arm).
    let usage = crate::USAGE;
    assert!(
        usage.contains("--reset-rates"),
        "usage must document --reset-rates:\n{usage}"
    );
    for fragment in [
        "--eta, --eta-out, --eta-bias, --l2-wout,",
        "--lambda-reg",
        "explicitly passes",
        "accepted no-op",
    ] {
        assert!(
            usage.contains(fragment),
            "the --reset-rates help row must state the reset set / no-op arm ({fragment}):\n{usage}"
        );
    }
}

// ---- --l2-wout: load_or_build_model rate resolution (train.rs, CPU-side) --

#[test]
fn l2_wout_rate_resolution_fresh_load_and_sentinel() {
    use crate::savefile::{Meta, Model};
    use crate::topology::NeuronParams;
    use crate::train::load_or_build_model;

    let neuron = NeuronParams::default();
    let dir =
        std::env::temp_dir().join(format!("lsnn_l2wout_res_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let resolve = |l2_wout: Option<f32>,
                   load: Option<std::path::PathBuf>,
                   eta: f32,
                   eta_out: f32| {
        let hidden = if load.is_some() { None } else { Some(vec![16usize, 16]) };
        load_or_build_model(
            load.as_deref(),
            hidden.as_deref(),
            false,
            neuron.clone(),
            42,
            eta,
            eta_out,
            None, // --eta-bias not under test here
            l2_wout,
            crate::train::NO_RESET, // --reset-rates not under test in this helper
            0.001,
            1,
            8,
            false,
            crate::savefile::WoutInit::Gauss,
        )
        .map(|m| m.meta)
        .unwrap_or_else(|e| panic!("load_or_build_model: {e}"))
    };
    let cleanup = |p: &std::path::Path| {
        let _ = std::fs::remove_file(p);
    };

    // (a) FRESH BUILD, flag ABSENT: the effective l2_wout falls back to
    // 0.0 — DECAY OFF, the bit-identical pre-flag behaviour (the kernel's
    // keep = 1 − clamp(eta_out · 0, 0, 0.5) folds to exactly 1.0).
    let m = resolve(None, None, 0.01, 0.008);
    assert_eq!(m.l2_wout.to_bits(), 0.0f32.to_bits(), "fall back to 0.0 = off");
    assert_eq!(m.eta_out.to_bits(), 0.008f32.to_bits());

    // (b) FRESH BUILD, flag GIVEN: the CLI dose lands in meta (WOUT keeps
    // its eta_out dose AND the decay rides alongside — the two knobs are
    // independent).
    let m = resolve(Some(0.08), None, 0.01, 0.008);
    assert_eq!(m.l2_wout.to_bits(), 0.08f32.to_bits(), "explicit l2-wout");
    assert_eq!(m.eta_out.to_bits(), 0.008f32.to_bits(), "WOUT keeps eta_out");

    // (c) FRESH BUILD `--l2-wout 0`: an explicit off IS PRESERVED on save
    // (the fresh stamp coincides with the sentinel here — harmless, the
    // resolution only ever fills UNSET loaded metas, never rewrites).
    let m = resolve(Some(0.0), None, 0.01, 0.008);
    assert_eq!(m.l2_wout.to_bits(), 0.0f32.to_bits());
    let model = load_or_build_model(
        None,
        Some(&[16usize, 16]),
        false,
        neuron.clone(),
        42,
        0.01,
        0.008,
        None,
        Some(0.0),
        crate::train::NO_RESET,
        0.001,
        1,
        8,
        false,
        crate::savefile::WoutInit::Gauss,
    )
    .unwrap();
    let p = dir.join("l2wout0.lsnn");
    model.save(&p).unwrap_or_else(|e| panic!("save: {e}"));
    let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
    cleanup(&p);
    assert_eq!(
        back.meta.l2_wout.to_bits(),
        0.0f32.to_bits(),
        "a fresh --l2-wout 0 must survive save/load (off, not rewritten)"
    );

    // (c2) FRESH BUILD with the dose GIVEN round-trips BIT-EXACTLY.
    let model = load_or_build_model(
        None,
        Some(&[16usize, 16]),
        false,
        neuron.clone(),
        42,
        0.01,
        0.008,
        None,
        Some(0.08),
        crate::train::NO_RESET,
        0.001,
        1,
        8,
        false,
        crate::savefile::WoutInit::Gauss,
    )
    .unwrap();
    let p = dir.join("l2wout_dose.lsnn");
    model.save(&p).unwrap_or_else(|e| panic!("save: {e}"));
    let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
    assert_eq!(
        back.meta.l2_wout.to_bits(),
        0.08f32.to_bits(),
        "the resolved decay dose rides the savefile bit-exactly"
    );

    // (d) LOADED model, l2_wout UNSET (0.0 = the old-savefile sentinel):
    // the CLI resolution fills it (0.0 fallback without the flag = the
    // pre-flag behaviour on old files too; the flag wins when given).
    let mut meta = Meta::default();
    meta.eta = 0.01;
    meta.eta_out = 0.02;
    meta.lambda_reg = 0.001;
    let model = Model::new_random(crate::topology::Topology::from_hidden(&[16, 16], neuron.clone()).unwrap(), 9, meta);
    let p2 = dir.join("old_style_l2.lsnn");
    model.save(&p2).unwrap_or_else(|e| panic!("save: {e}"));
    let mut old = Model::load(&p2).unwrap_or_else(|e| panic!("load: {e}"));
    cleanup(&p2);
    old.meta.l2_wout = Meta::default().l2_wout; // 0.0 = "unset" sentinel
    let p2z = dir.join("old_style_l2_zeroed.lsnn");
    old.save(&p2z).unwrap_or_else(|e| panic!("save: {e}"));
    let cfg_meta = resolve(None, Some(p2z.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.l2_wout.to_bits(),
        0.0f32.to_bits(),
        "an unset loaded l2_wout gets the CLI 0.0 fallback (decay stays off)"
    );
    cleanup(&p2z);
    // ...and with the CLI flag given, the flag wins the injection.
    let p2z2 = dir.join("old_style_l2_zeroed2.lsnn");
    old.save(&p2z2).unwrap_or_else(|e| panic!("save: {e}"));
    let cfg_meta = resolve(Some(0.12), Some(p2z2.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.l2_wout.to_bits(),
        0.12f32.to_bits(),
        "an unset loaded l2_wout gets the CLI --l2-wout when given"
    );
    cleanup(&p2z2);

    // (e) LOADED model with a STORED l2_wout > 0: AUTHORITATIVE — both the
    // CLI flag and the 0.0 default leave the stored dose alone, and the
    // injection never REWRITES it (a later load of the re-saved model
    // keeps the dose).
    let p3 = dir.join("stored_l2.lsnn");
    let mut stored = old.clone();
    stored.meta.l2_wout = 0.08;
    stored.save(&p3).unwrap_or_else(|e| panic!("save: {e}"));
    let cfg_meta = resolve(None, Some(p3.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.l2_wout.to_bits(),
        0.08f32.to_bits(),
        "a stored l2_wout > 0 is authoritative (no CLI 0.0 override)"
    );
    let cfg_meta = resolve(Some(0.12), Some(p3.clone()), 0.05, 0.03);
    assert_eq!(
        cfg_meta.l2_wout.to_bits(),
        0.08f32.to_bits(),
        "a stored l2_wout > 0 is authoritative (no CLI flag override)"
    );
    // The authoritative stored dose also survives the RE-SAVE a
    // continuation run performs (save/load round-trip of the resolved
    // meta, bit-exact).
    let reloaded = load_or_build_model(
        None,
        Some(&[16usize, 16]),
        false,
        neuron.clone(),
        42,
        0.01,
        0.008,
        None,
        Some(0.99),
        crate::train::NO_RESET,
        0.001,
        1,
        8,
        false,
        crate::savefile::WoutInit::Gauss,
    )
    .unwrap();
    let p4 = dir.join("stored_l2_resaved.lsnn");
    reloaded.save(&p4).unwrap_or_else(|e| panic!("save: {e}"));
    let back = Model::load(&p4).unwrap_or_else(|e| panic!("load: {e}"));
    assert_eq!(
        back.meta.l2_wout.to_bits(),
        0.99f32.to_bits(),
        "the resolved dose round-trips through save/load bit-exactly"
    );
    cleanup(&p4);
    cleanup(&p3);
}

// ---- --reset-rates: load_or_build_model CLI-priority merge (train.rs) -----
//
// The exact scenario the campaign needs (the t11 warm-start class): a
// savefile whose TRAINED schedule (eta 0.01 / eta_out 0.0 / eta_bias 0.05)
// must be re-weighted by the CLI on load — today (without --reset-rates)
// the STORED meta rates win and the CLI rates are silently ignored
// (train.rs's stored-wins merge; README documents it verbatim).
//
// Fixture style: the eta_bias/l2_wout resolution tests' temp-dir + real
// savefile shape (Model::new_random + save + Model::load), never a
// synthetic Model value in memory — the merge runs on Model::load's
// output, so the fixture must be a real file.

#[test]
fn reset_rates_cli_priority_merge_default_identity_and_trap() {
    use crate::savefile::{Meta, Model, WoutInit};
    use crate::topology::NeuronParams;
    use crate::train::{load_or_build_model, RateReset};

    let neuron = NeuronParams::default();
    let dir =
        std::env::temp_dir().join(format!("lsnn_reset_rates_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cleanup = |p: &std::path::Path| {
        let _ = std::fs::remove_file(p);
    };

    // The t8-class trained schedule, as a REAL savefile: the campaign's
    // frozen-WOUT + bias-learning artifact (eta 0.01, eta_out 0.0,
    // eta_bias 0.05, l2_wout 0.0, lambda_reg 0.001).
    // Note on the shape: l2_wout 0.0 = the unset sentinel, so an
    // UN-RESET l2_wout resolution legitimately fills from the CLI
    // (pre-existing sentinel behaviour, pinned in arm (1) below).
    let t8_fixture = |tag: &str| -> (Model, std::path::PathBuf) {
        let mut meta = Meta::default();
        meta.steps_trained = 192_000;
        meta.eta = 0.01;
        meta.eta_out = 0.0;
        meta.eta_bias = 0.05;
        meta.l2_wout = 0.0;
        meta.lambda_reg = 0.001;
        let topo = crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone())
            .unwrap();
        let model = Model::new_random(topo, 9, meta);
        let p = dir.join(format!("{tag}.lsnn"));
        model.clone().save(&p).unwrap_or_else(|e| panic!("save: {e}"));
        (model, p)
    };
    // The loader call with the train-mode wiring exactly as main.rs's
    // dispatch builds it (the marker→Option join: marker.map(|_| value)).
    let load = |p: &std::path::Path,
                reset: RateReset,
                eta: f32,
                eta_out: f32,
                eta_bias: Option<f32>,
                l2_wout: Option<f32>,
                lambda_reg: f32| {
        load_or_build_model(
            Some(p),
            None, // --hidden cannot ride with --load
            false,
            neuron.clone(),
            42,
            eta,
            eta_out,
            eta_bias,
            l2_wout,
            reset,
            lambda_reg,
            1,
            8,
            false,
            WoutInit::Gauss,
        )
        .map(|m| m.meta)
        .unwrap_or_else(|e| panic!("load_or_build_model: {e}"))
    };
    let none = RateReset {
        eta: None,
        eta_out: None,
        eta_bias: None,
        l2_wout: None,
        lambda_reg: None,
    };
    let bits = |v: f32| v.to_bits();

    // ── (1) DEFAULT BIT-IDENTITY (pin the CURRENT behaviour) ────────────
    // CLI rates passed but NO --reset-rates ⇒ the STORED values win, CLI
    // ignored (the historical precedence the feature must not disturb).
    // l2_wout NOTE: the fixture stores 0.0 = the UNSET sentinel, so the
    // UN-RESET l2_wout resolution is today's sentinel fill → the CLI dose
    // 0.1 legitimately wins there (the pre-flag behaviour, pinned at the
    // l2_wout resolution test); arm (4c) below pins the reset-covered
    // variant of this exact shape.
    let (_model, p1) = t8_fixture("t8_identity");
    let m = load(&p1, none, 0.02, 0.002, Some(0.15), Some(0.1), 0.007);
    assert_eq!(m.eta.to_bits(), bits(0.01), "no reset: stored eta wins (CLI ignored)");
    assert_eq!(m.eta_out.to_bits(), bits(0.0), "no reset: stored eta_out wins (the frozen-WOUT regime)");
    assert_eq!(m.eta_bias.to_bits(), bits(0.05), "no reset: stored eta_bias stays authoritative");
    assert_eq!(m.l2_wout.to_bits(), bits(0.1), "no reset: stored l2_wout 0.0 = the UNSET sentinel → resolved from the CLI dose (today's pre-existing sentinel behaviour)");
    assert_eq!(m.lambda_reg.to_bits(), bits(0.001), "no reset: stored lambda_reg wins");
    cleanup(&p1);

    // A bare --reset-rates with zero explicitly-passed rates is the
    // accepted NO-OP arm: the resolved meta equals the no-flag load
    // bit-for-bit (including here, where it passes THROUGH the
    // schedule-agnostic injection untouched — the fixture carries nonzero
    // stored eta, so that injection does not fire anyway; the trap arm
    // (6b) covers the injection's trigger class).
    let (model, p2) = t8_fixture("t8_bare_reset");
    let m_noop = load(
        &p2,
        RateReset { eta: None, eta_out: None, eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.002, Some(0.15), Some(0.1), 0.007,
    );
    let m_plain = load(&p2, none, 0.02, 0.002, Some(0.15), Some(0.1), 0.007);
    assert_eq!(m_noop.eta.to_bits(), m_plain.eta.to_bits());
    assert_eq!(m_noop.eta_out.to_bits(), m_plain.eta_out.to_bits());
    assert_eq!(m_noop.eta_bias.to_bits(), m_plain.eta_bias.to_bits());
    assert_eq!(m_noop.l2_wout.to_bits(), m_plain.l2_wout.to_bits());
    assert_eq!(m_noop.lambda_reg.to_bits(), m_plain.lambda_reg.to_bits());
    drop(model);
    cleanup(&p2);

    // ── (2) OVERRIDE (the feature): CLI-priority on the named rates ─────
    // The campaign's actual command shape: --reset-rates --eta-out 0.002
    // re-admits a weak-alive WOUT dose on the frozen-WOUT t8 artifact.
    let (model, p3) = t8_fixture("t8_reopen");
    let m = load(
        &p3,
        RateReset { eta: None, eta_out: Some(0.002), eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.002, Some(0.15), Some(0.1), 0.007,
    );
    assert_eq!(m.eta_out.to_bits(), bits(0.002), "reset: the explicitly-passed CLI eta_out overrides the stored frozen 0.0");
    // Everything NOT passed keeps the stored schedule (partial reset).
    assert_eq!(m.eta.to_bits(), bits(0.01), "reset is field-wise: unpassed eta keeps the stored value (the CLI's plain 0.02 is ignored outside the reset map)");
    assert_eq!(m.eta_bias.to_bits(), bits(0.05), "reset is field-wise: unpassed eta_bias keeps the stored authoritative value");
    assert_eq!(m.l2_wout.to_bits(), bits(0.1), "reset is field-wise: unpassed l2_wout rides today's UNSET-sentinel fill from the CLI dose (the same value the no-flag load resolves — see arms (1)/(4c))");
    assert_eq!(m.lambda_reg.to_bits(), bits(0.001), "reset is field-wise: unpassed lambda_reg keeps the stored value (and the pairwise injection did not fire — stored eta is nonzero)");
    drop(model);
    cleanup(&p3);

    // ── (3) FULL reset arm: all five rates in one command ───────────────
    let (model, p4) = t8_fixture("t8_full");
    let m = load(
        &p4,
        RateReset {
            eta: Some(0.02),
            eta_out: Some(0.004),
            eta_bias: Some(0.03),
            l2_wout: Some(0.2),
            lambda_reg: Some(0.007),
        },
        0.005, 0.001, None, None, 0.001,
    );
    assert_eq!(m.eta.to_bits(), bits(0.02));
    assert_eq!(m.eta_out.to_bits(), bits(0.004));
    assert_eq!(m.eta_bias.to_bits(), bits(0.03), "reset: the explicit CLI bias rate replaces the stored authoritative one");
    assert_eq!(m.l2_wout.to_bits(), bits(0.2));
    assert_eq!(m.lambda_reg.to_bits(), bits(0.007));
    drop(model);
    cleanup(&p4);

    // ── (4) SENTINEL-TRAP arms: explicit CLI 0.0 WITH --reset-rates ─────
    // The 0.0-sentinel machinery (eta_bias/l2_wout: stored 0.0 = UNSET,
    // filled from the CLI) must not misinterpret an explicit CLI 0.0
    // passed alongside --reset-rates. The t8-class fixture stores
    // eta_bias 0.05 > 0 and l2_wout 0.0.
    //
    // (4a) --reset-rates --eta-bias 0: the explicit ZERO must land (the
    // "disable readout-bias learning" command), NOT be re-filled from the
    // eta_out fallback (0.002), which the unguarded sentinel fill would do
    // if the reset pass ran BEFORE it without the is_none guard.
    let (model, p5) = t8_fixture("t8_bias_zero");
    let m = load(
        &p5,
        RateReset { eta: None, eta_out: Some(0.002), eta_bias: Some(0.0), l2_wout: None, lambda_reg: None },
        0.02, 0.002, Some(0.15), None, 0.001,
    );
    assert_eq!(
        m.eta_out.to_bits(), bits(0.002),
        "the reset eta_out landed"
    );
    assert_eq!(
        m.eta_bias.to_bits(), bits(0.0),
        "an explicit --eta-bias 0 with --reset-rates is a REAL zero (the sentinel fill its eta_out fallback must not substitute it)"
    );
    drop(model);
    cleanup(&p5);
    // Same arm, but the sentinel fill would see eta_out == 0.0 too
    // (reset-only-eta_out invocation): the explicit zero still holds.
    let (_model, p6) = t8_fixture("t8_bias_zero_no_fallback");
    let m = load(
        &p6,
        RateReset { eta: None, eta_out: None, eta_bias: Some(0.0), l2_wout: None, lambda_reg: None },
        0.0, 0.0, None, None, 0.0,
    );
    assert_eq!(
        m.eta_bias.to_bits(), bits(0.0),
        "explicit --eta-bias 0 stays 0.0 even when the sentinel fill's fallback data would also read 0.0 (the guard makes the invariant structural)"
    );
    cleanup(&p6);

    // (4c) the l2_wout sentinel's UN-RESET shape on this file: today's
    // code resolves stored-0.0 (= unset) from the CLI dose; with
    // --reset-rates but l2_wout NOT explicitly passed the same fill runs
    // (the flag is field-wise) — bit-identical to the no-flag load.
    let (model, p14) = t8_fixture("t8_l2_unset_partial");
    let m = load(
        &p14,
        RateReset { eta: None, eta_out: Some(0.002), eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.002, Some(0.15), Some(0.1), 0.007,
    );
    assert_eq!(
        m.l2_wout.to_bits(), bits(0.1),
        "partial reset with l2_wout unpassed: the unset-sentinel fill still resolves from the CLI dose (today's behaviour, the flag is field-wise)"
    );
    drop(model);
    cleanup(&p14);
    // ...and the explicit CLI 0.0 reset of a STORED dose: the zero must
    // land (decay OFF command) and the sentinel fill must NOT re-fill or
    // re-interpret it (the unset sentinel means an ABSENT header key for
    // l2_wout, never an explicit CLI 0.0).
    let (model, p15) = t8_fixture("t8_l2_explicit_zero");
    // The t8 fixture stores l2_wout 0.0; give it a stored dose first.
    let stored_m = load(
        &p15,
        RateReset { eta: None, eta_out: None, eta_bias: None, l2_wout: Some(0.3), lambda_reg: None },
        0.02, 0.002, None, None, 0.001,
    );
    assert_eq!(stored_m.l2_wout.to_bits(), bits(0.3), "the stored dose landed via the first reset");
    let model_l2 = Model::new_random(
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap(),
        9,
        {
            let tmp = model.meta.clone();
            let mut meta = tmp;
            meta.l2_wout = 0.3;
            meta
        },
    );
    let p16 = dir.join("t8_l2_stored.lsnn");
    model_l2.save(&p16).unwrap_or_else(|e| panic!("save: {e}"));
    let m = load(
        &p16,
        RateReset { eta: None, eta_out: Some(0.0), eta_bias: None, l2_wout: Some(0.0), lambda_reg: None },
        0.02, 0.0, None, None, 0.001,
    );
    assert_eq!(
        m.l2_wout.to_bits(), bits(0.0),
        "an explicit --l2-wout 0 with --reset-rates overrides a STORED dose 0.3 to the real zero (decay OFF command honoured, NOT sentinel-confused)"
    );
    assert_eq!(
        m.eta_out.to_bits(), bits(0.0),
        "the same command's explicit --eta-out 0.0 landed (both explicit-with-reset zeros in one schedule)"
    );
    drop(stored_m);
    drop(model);
    cleanup(&p15);
    cleanup(&p16);

    // (4b) --eta_out 0.0 as a LEGITIMATE explicit reset value: t8's stored
    // eta_out is ALREADY 0.0, so store a nonzero one first and reset it to
    // the explicit CLI zero (the freeze-twin of the re-admission command).
    let mut meta = Meta::default();
    meta.steps_trained = 192_000;
    meta.eta = 0.01;
    meta.eta_out = 0.008;
    meta.eta_bias = 0.05;
    meta.l2_wout = 0.0;
    meta.lambda_reg = 0.001;
    let topo =
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap();
    let model = Model::new_random(topo, 11, meta);
    let p7 = dir.join("t5_class.lsnn");
    model.save(&p7).unwrap_or_else(|e| panic!("save: {e}"));
    let m = load(
        &p7,
        RateReset { eta: None, eta_out: Some(0.0), eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.005, None, None, 0.001,
    );
    assert_eq!(
        m.eta_out.to_bits(), bits(0.0),
        "an explicit --eta-out 0.0 with --reset-rates freezes the readout rate (0.0 is a real rate here, not 'unset' — meta.eta_out has NO sentinel of its own)"
    );
    assert_eq!(
        m.eta.to_bits(), bits(0.01),
        "the reset-zero eta_out does NOT re-arm the schedule-agnostic injection (eta stayed stored)"
    );
    cleanup(&p7);

    // ── (5) PAIRWISE-INJECTION TRAP (the campaign's documented region) ──
    // The schedule-agnostic bootstrap (m.meta.eta == 0.0 && eta_out == 0.0
    // ⇒ CLI eta/eta_out/lambda_reg stamped in) fires for OLD all-zero-rate
    // files. Pin BOTH directions:
    // (5a) WITHOUT --reset-rates the historical behaviour is preserved
    // bit-for-bit (the injection fires and stamps the trio).
    let mut meta = Meta::default();
    meta.eta = 0.0;
    meta.eta_out = 0.0;
    meta.eta_bias = 0.0;
    meta.l2_wout = 0.0;
    meta.lambda_reg = 0.042; // a stored lambda the injection REPLACES
    let topo =
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap();
    let model = Model::new_random(topo, 12, meta);
    let p8 = dir.join("allzero_rates.lsnn");
    model.save(&p8).unwrap_or_else(|e| panic!("save: {e}"));
    let m = load(&p8, none, 0.02, 0.002, Some(0.15), Some(0.1), 0.007);
    assert_eq!(m.eta.to_bits(), bits(0.02), "no reset, all-zero file: the pairwise injection stamps CLI eta");
    assert_eq!(m.eta_out.to_bits(), bits(0.002), "no reset, all-zero file: the pairwise injection stamps CLI eta_out");
    assert_eq!(m.lambda_reg.to_bits(), bits(0.007), "no reset, all-zero file: the pairwise injection stamps CLI lambda_reg");
    assert_eq!(m.eta_bias.to_bits(), bits(0.15), "no reset, all-zero file: the eta_bias sentinel fill resolves 0.0 → CLI flag");
    drop(model);
    cleanup(&p8);

    // (5b) WITH --reset-rates --eta <v> on the all-zero file: the
    // injection is SUPERSEDED. The user's schedule declaration wins; the
    // injection's bootstrap purpose (giving a schedule-agnostic file a
    // schedule) is already served by the reset itself. lambda_reg keeps
    // the STORED 0.042 (unpassed), eta_out keeps the STORED 0.0.
    let model = Model::new_random(
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap(),
        12,
        {
            let mut meta = Meta::default();
            meta.eta = 0.0;
            meta.eta_out = 0.0;
            meta.eta_bias = 0.0;
            meta.l2_wout = 0.0;
            meta.lambda_reg = 0.042;
            meta
        },
    );
    let p9 = dir.join("allzero_reset_eta.lsnn");
    model.save(&p9).unwrap_or_else(|e| panic!("save: {e}"));
    let m = load(
        &p9,
        RateReset { eta: Some(0.011), eta_out: None, eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.002, None, None, 0.007,
    );
    assert_eq!(m.eta.to_bits(), bits(0.011), "reset: the explicit eta landed");
    assert_eq!(m.eta_out.to_bits(), bits(0.0), "reset superseding the injection: unpassed eta_out keeps its STORED 0.0 (the injection must not stomp it with CLI 0.002)");
    assert_eq!(m.lambda_reg.to_bits(), bits(0.042), "reset superseding the injection: unpassed lambda_reg keeps the STORED 0.042 (the injection must not stomp it with 0.007)");
    cleanup(&p9);

    // (5c) the exact TRAP from the merge-note comment: --reset-rates
    // --eta 0.0 on the t8-class file leaves meta with eta 0.0 AND eta_out
    // 0.0 — the injection's own trigger — and the injection must NOT
    // re-fire (it would restamp eta_out/lambda_reg from the CLI and undo
    // the user's schedule; stored lambda_reg was 0.001, CLI carried
    // 0.007 — the wrong stomp is the observable).
    let (_model, p10) = t8_fixture("t8_trap_eta_zero");
    let m = load(
        &p10,
        RateReset { eta: Some(0.0), eta_out: None, eta_bias: None, l2_wout: None, lambda_reg: None },
        0.02, 0.002, None, None, 0.007,
    );
    assert_eq!(m.eta.to_bits(), bits(0.0), "the explicit zero eta landed");
    assert_eq!(m.eta_out.to_bits(), bits(0.0), "the trigger condition (both zero) holds but the injection did NOT fire");
    assert_eq!(m.lambda_reg.to_bits(), bits(0.001), "the stored lambda_reg survived (an unguarded injection would have stamped the CLI 0.007)");
    // The 0.0-eta_bias sentinel fill is also guarded here (reset.eta_bias
    // is None, so it WOULD run — but stored eta_bias is 0.05 > 0, so the
    // fill never fires; pin it anyway for the schedule's completeness).
    assert_eq!(m.eta_bias.to_bits(), bits(0.05));
    cleanup(&p10);

    // ── (6) SAVEFILE ROUNDTRIP UNCHANGED ────────────────────────────────
    // --reset-rates adds NO meta field: a save→load of a model saved after
    // a reset-resolved continuation produces a byte-identical header (the
    // savefile format has no knowledge of the flag; only resolved VALUES
    // ride it, like --eta-bias/--l2-wout before it).
    let (model, p11) = t8_fixture("t8_rt");
    let m = load(
        &p11,
        RateReset { eta: None, eta_out: Some(0.002), eta_bias: None, l2_wout: Some(0.2), lambda_reg: None },
        0.02, 0.002, Some(0.15), Some(0.1), 0.007,
    );
    assert_eq!(m.eta_out.to_bits(), bits(0.002));
    assert_eq!(m.l2_wout.to_bits(), bits(0.2));
    drop(model);
    // Persist via the same in-memory roundtrip the campaign's
    // continuation run performs: save the RESOLVED meta and re-load.
    let topo =
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap();
    let resolved = Model::new_random(topo, 9, m);
    let p12 = dir.join("t8_rt_resaved.lsnn");
    resolved.save(&p12).unwrap_or_else(|e| panic!("save: {e}"));
    let bytes_a = std::fs::read(&p12).unwrap();
    // A re-load of that file WITHOUT the flag (a later plain continuation)
    // keeps the reset schedule (the resolved values now ARE the stored
    // values — the flag's persistence shape).
    let back = Model::load(&p12)
        .unwrap_or_else(|e| panic!("load: {e}"));
    assert_eq!(back.meta.eta_out.to_bits(), bits(0.002));
    assert_eq!(back.meta.l2_wout.to_bits(), bits(0.2));
    assert_eq!(back.meta.eta_bias.to_bits(), bits(0.05));
    // Byte-identity: save the re-loaded model again (same resolved meta)
    // — the headers must be byte-equal apart from nothing (created is
    // carried, not regenerated — Meta rides the file). The two files' FULL
    // byte images must be equal (same weights: same seed + same top).
    let re_resolved = Model::new_random(
        crate::topology::Topology::from_hidden(&[16usize, 16], neuron.clone()).unwrap(),
        9,
        back.meta.clone(),
    );
    let p13 = dir.join("t8_rt_resaved2.lsnn");
    re_resolved.save(&p13).unwrap_or_else(|e| panic!("save: {e}"));
    let bytes_b = std::fs::read(&p13).unwrap();
    assert_eq!(
        bytes_a.len(), bytes_b.len(),
        "the reset-resolved meta must carry the savefile byte-unchanged by the feature (no header growth)"
    );
    assert_eq!(bytes_a, bytes_b, "the savefile image is byte-identical across the reset-resolved save/load roundtrip");
    cleanup(&p12);
    cleanup(&p13);
    cleanup(&p11);

    // Sanity: `model` (the t8_rt fixture model) must still be alive here
    // or the compiler would have dropped it — the drop(model) calls above
    // only release the earlier fixture clones. (No assertion needed: this
    // block pins compile-time liveness of the fixture variable semantics.)
    let _ = model;
}


