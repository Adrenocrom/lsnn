//! P3 e2e: drives the real binary (`env!("CARGO_BIN_EXE_lsnn")`) on the GPU.
//!
//! GPU soft-skip: this is a binary-only crate, so the e2e tests cannot
//! import the engine to probe for an adapter. Instead each test inspects the
//! child's combined output for the adapter error message (`GpuError::
//! NoAdapter` renders as "no suitable GPU adapter") and treats that as a
//! skip. Everything runs on absolute paths (cargo runs tests with cwd =
//! package root) in a per-test temp dir under std::env::temp_dir().

#![allow(dead_code)]

use std::path::PathBuf;
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_lsnn");

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "lsnn-e2e-{}-{}-{}",
        std::process::id(),
        nanos,
        tag
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str], stdin: Option<&str>) -> (i32, String) {
    let mut cmd = Command::new(BIN);
    cmd.args(args).current_dir("/");
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn lsnn binary");
    if let Some(si) = stdin {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(si.as_bytes())
            .expect("write stdin");
    }
    let out = child.wait_with_output().expect("child output");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

/// Skip gate: no adapter ⇒ child prints "no suitable GPU adapter" and exits 1.
fn skipped(output: &str) -> bool {
    output.contains("no suitable GPU adapter")
        || output.contains("NoAdapter")
        || output.contains("no suitable")
}

#[test]
fn a_train_save_then_generate() {
    let dir = temp_dir("train");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(40)).unwrap();
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "16,16",
            "--window",
            "8",
            "--steps",
            "12",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(&out) {
        eprintln!("SKIP e2e train: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "train failed:\n{out}");
    assert!(out.contains("drift"), "missing drift log:\n{out}");
    assert!(out.contains("repeat-baseline"), "missing baseline:\n{out}");
    assert!(model.exists(), "model file not created");
    assert!(out.contains("adapter:"), "missing banner:\n{out}");

    let (code, out) = run(
        &[
            "generate",
            "--load",
            model.to_str().unwrap(),
            "--len",
            "16",
            "--seed",
            "3",
            "--prompt",
            "abc",
        ],
        None,
    );
    if skipped(&out) {
        eprintln!("SKIP e2e generate: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "generate failed:\n{out}");
    let last: Vec<&str> = out.trim_end().lines().collect();
    assert!(!last.is_empty(), "generate printed nothing:\n{out}");
    // one non-empty line after the mode banners
    assert!(
        last.iter().any(|l| !l.trim().is_empty()),
        "generate output empty:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn b_run_repl_learn_stats_quit() {
    let dir = temp_dir("run");
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "run",
            "--hidden",
            "16,16",
            "--window",
            "8",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        // 11 bytes > window 8 ⇒ run_window_steps runs in an 8+3 chunk pair
        Some("hello world\n/stats\n/quit\n"),
    );
    if skipped(&out) {
        eprintln!("SKIP e2e run: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "run failed:\n{out}");
    assert!(out.contains("acc"), "missing tape acc:\n{out}");
    assert!(out.contains("."), "missing tape hit char:\n{out}");
    assert!(
        out.contains("steps_trained"),
        "missing /stats steps_trained:\n{out}"
    );
    assert!(out.contains("run done:"), "missing summary:\n{out}");
    // learning ON by default: steps_trained must have moved
    let trained: u64 = out
        .lines()
        .rev()
        .find_map(|l| {
            let idx = l.find("steps_trained ")?;
            let tail = &l[idx + "steps_trained ".len()..];
            tail.split_whitespace().next()?.parse().ok()
        })
        .unwrap_or(0);
    assert!(trained >= 11, "expected >= 11 trained steps after 'hello world', got {trained}");
    // run mode does NOT save without autosave-k//save (covered by test c)
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn c_run_learn_off_on_save() {
    let dir = temp_dir("runsave");
    let out_model = dir.join("out.lsnn");
    let (code, out) = run(
        &[
            "run",
            "--hidden",
            "8,8",
            "--window",
            "8",
            "--seed",
            "5",
            "--save",
            out_model.to_str().unwrap(),
        ],
        Some("/learn off\nabc\n/learn on\nabcd\n/save\n/quit\n"),
    );
    if skipped(&out) {
        eprintln!("SKIP e2e run save: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "run failed:\n{out}");
    assert!(
        out.contains("learn: off") && out.contains("learn: on"),
        "learn toggles not reported:\n{out}"
    );
    assert!(out.contains("saved:"), "save confirmation missing:\n{out}");
    assert!(out_model.exists(), "saved model missing");
    // frozen line must still print a tape
    assert!(out.contains("acc 0/3") || out.contains("acc 1/3") || out.contains("acc 2/3")
        || out.contains("acc 3/3"), "frozen tape missing:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d_bad_flag_exit_code_2() {
    let dir = temp_dir("bad");
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "abcd").unwrap();
    let (code, out) = run(&["train", "--source", corpus.to_str().unwrap(), "--batch", "64"], None);
    assert_eq!(code, 2, "bad flag must exit 2:\n{out}");
    assert!(out.contains("batch"), "error should mention batch:\n{out}");
    // missing subcommand as well
    let (code, out) = run(&[], None);
    assert_eq!(code, 2, "missing subcommand must exit 2:\n{out}");
    assert!(out.contains("missing subcommand"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e_help_exit_0() {
    let (code, out) = run(&["--help"], None);
    assert_eq!(code, 0, "--help must exit 0:\n{out}");
    assert!(out.contains("USAGE"));
    assert!(out.contains("--window"));
    // no GPU needed for help
}
