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
    assert_eq!(
        mode_err(Mode::Generate, &["--save", "out.lsnn"]),
        "--save is not valid in generate mode (accepted: --load, --prompt, \
         --source, --len, --temperature, --seed, --state)"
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
