//! CPU-side CLI unit tests (binary-crate style): flag parsing/defaults,
//! hidden-list parsing, --allow-big gating, repeat-baseline maths and the
//! shared drift helper. GPU/e2e behaviour lives in tests/cli_e2e.rs.

use crate::train::repeat_baseline;

fn parse_ok(args: &[&str]) -> crate::Flags {
    crate::parse_flags(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        .unwrap_or_else(|e| panic!("parse_flags({args:?}) failed: {e}"))
}

fn parse_err(args: &[&str]) -> String {
    match crate::parse_flags(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()) {
        Err(e) => e,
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
}

#[test]
fn flags_parse_values_and_bools() {
    let f = parse_ok(&[
        "--batch", "4",
        "--window", "8",
        "--hidden", "16,16",
        "--eta", "0.01",
        "--seed", "7",
        "--allow-big",
        "--learn", "off",
        "--temperature", "0.8",
        "--prompt", "hello world",
        "--steps", "12",
        "--autosave-k", "5",
    ]);
    assert_eq!(f.batch, 4);
    assert_eq!(f.window, 8);
    assert_eq!(f.hidden_raw.as_deref(), Some("16,16"));
    assert_eq!(f.eta, 0.01);
    assert_eq!(f.seed, 7);
    assert!(f.allow_big);
    assert!(!f.learn_runtime);
    assert_eq!(f.temperature, 0.8);
    assert_eq!(f.prompt.as_deref(), Some("hello world"));
    assert_eq!(f.steps, 12);
    assert_eq!(f.autosave_k, 5);
}

#[test]
fn bad_flags_and_ranges() {
    assert_eq!(parse_err(&["--batch", "64"]), "--batch must be in 1..=32, got 64");
    assert_eq!(parse_err(&["--batch", "0"]), "--batch must be in 1..=32, got 0");
    assert_eq!(parse_err(&["--window", "0"]), "--window must be >= 1, got 0");
    assert_eq!(parse_err(&["--nope"]), "unknown flag '--nope'");
    assert!(parse_err(&["--eta"]).contains("needs a value"));
    assert!(parse_err(&["--batch", "x"]).contains("not a valid number"));
    assert!(parse_err(&["--temperature", "-1"]).contains(">= 0"));
    assert!(parse_err(&["--alif-fraction", "1.5"]).contains("[0,1]"));
    assert!(parse_err(&["--hidden", "64"]).contains("at least 2"));
    assert!(parse_err(&["--hidden", "16,0"]).contains(">= 1"));
    assert!(parse_err(&["--hidden", "4096"]).contains("--allow-big"));
    assert_eq!(
        parse_err(&["--learn", "maybe"]),
        "--learn expects on|off, got 'maybe'"
    );
    // allowed with the flag
    let f = parse_ok(&["--hidden", "4096,8", "--allow-big"]);
    assert_eq!(f.hidden_raw.as_deref(), Some("4096,8"));
}

#[test]
fn hidden_list_parses() {
    let f = parse_ok(&["--hidden", " 1024 , 2048, 768 "]);
    assert_eq!(f.hidden().unwrap(), Some(vec![1024, 2048, 768]));
    let f = parse_ok(&[]);
    assert_eq!(f.hidden().unwrap(), None);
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
