//! P3 e2e: drives the real binary (`env!("CARGO_BIN_EXE_lsnn")`) on the GPU.
//!
//! GPU soft-skip: this is a binary-only crate, so the e2e tests cannot
//! import the engine to probe for an adapter. Instead each test inspects the
//! child's combined output for the adapter error message (`GpuError::
//! NoAdapter` renders as "no suitable GPU adapter") AND a failure exit code
//! (conjunction — output merely containing the phrase on a passing run is
//! not a skip) and treats that as a skip. Everything runs on absolute paths
//! (cargo runs tests with cwd = package root) in a per-test temp dir under
//! std::env::temp_dir().
//!
//! Run-mode flag governance (review fix): run accepts only --load / --save /
//! --learn / --autosave-k / --window / --state, so the REPL tests first
//! TRAIN a tiny fixture model (train mode) and then `run --load` it.

use std::path::{Path, PathBuf};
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
    run_in(Path::new("/"), args, stdin)
}

/// Like [`run`] but with the child's cwd set to `dir` (default-save files
/// like ./model.lsnn land there instead of /).
fn run_in(dir: &Path, args: &[&str], stdin: Option<&str>) -> (i32, String) {
    let mut cmd = Command::new(BIN);
    cmd.args(args).current_dir(dir);
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn lsnn binary");
    // The child's stdin is written from a spawned thread while
    // `wait_with_output()` drains stdout/stderr concurrently — writing
    // stdin inline before waiting deadlocked once the child filled the
    // 64-KiB stdout pipe (parent stuck in write_all, child stuck writing
    // stdout).
    let writer = stdin.map(|si| {
        let mut pipe = child.stdin.take().expect("child stdin piped");
        // 'static for the thread: copy the (test-sized) stdin bytes.
        let data = si.as_bytes().to_vec();
        std::thread::spawn(move || {
            use std::io::Write;
            let _ = pipe.write_all(&data);
            // dropping `pipe` closes stdin so the child sees EOF
        })
    });
    let out = child.wait_with_output().expect("child output");
    if let Some(w) = writer {
        w.join().expect("stdin writer thread panicked");
    }
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

/// Skip gate (stricter, review fix): the specific no-adapter message AND a
/// failure exit code, as a conjunction.
fn skipped(code: i32, output: &str) -> bool {
    code != 0 && output.contains("no suitable GPU adapter")
}

/// The per-line tape format is `{tape} acc h/n …` with the tape a run of
/// `.` (hit) / `x` (miss) symbols — assert a line's head matches
/// `^[.x]{2,} ` instead of the old loose `output.contains(".")` (which any
/// prose dot satisfied).
fn has_tape_line(out: &str) -> bool {
    out.lines().any(|l| {
        let Some(space) = l.find(' ') else {
            return false;
        };
        space >= 2 && l[..space].bytes().all(|b| b == b'.' || b == b'x')
    })
}

/// Train a tiny fixture model in `dir` (abcabc… ×40 corpus, [8,8] hidden,
/// 6 windows) and return its path. `None` = soft skip (no GPU adapter); the
/// caller must clean up the temp dir on that path.
fn train_fixture(dir: &Path, tag: &str) -> Option<PathBuf> {
    let corpus = dir.join(format!("corpus-{tag}.txt"));
    std::fs::write(&corpus, "abcabcabc".repeat(40)).unwrap();
    let model = dir.join(format!("m-{tag}.lsnn"));
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "8,8",
            "--window",
            "8",
            "--steps",
            "6",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e {tag}: no GPU adapter");
        return None;
    }
    assert_eq!(code, 0, "fixture train failed:\n{out}");
    assert!(model.exists(), "fixture model missing:\n{out}");
    Some(model)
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
    if skipped(code, &out) {
        // clean up the temp dir on the skip path too (review fix)
        let _ = std::fs::remove_dir_all(&dir);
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
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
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
    // run mode takes only --load/--save/--learn/--autosave-k/--window: the
    // REPL gets a pre-trained fixture model (previously a silently-built
    // fresh model from the now-rejected --hidden).
    let Some(model) = train_fixture(&dir, "run") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            dir.join("unused.lsnn").to_str().unwrap(),
        ],
        // 11 bytes > window 8 ⇒ run_window_steps runs in an 8+3 chunk pair
        Some("hello world\n/stats\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e run: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "run failed:\n{out}");
    assert!(out.contains("acc"), "missing tape acc:\n{out}");
    assert!(has_tape_line(&out), "missing shaped tape line:\n{out}");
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
    // run mode does NOT save without autosave-k//save (pinned by test f)
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn c_run_learn_off_on_save() {
    let dir = temp_dir("runsave");
    let out_model = dir.join("out.lsnn");
    let Some(model) = train_fixture(&dir, "runsave") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            out_model.to_str().unwrap(),
        ],
        Some("/learn off\nabc\n/learn on\nabcd\n/save\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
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
    // frozen line must still print a TAPE-SHAPED line (3 scored bytes)
    assert!(has_tape_line(&out), "frozen tape missing:\n{out}");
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
    // mode-irrelevant flag: governance error, exit 2 (was a silent no-op)
    let (code, out) = run(&["generate", "--load", "nope.lsnn", "--save", "x"], None);
    assert_eq!(code, 2, "generate --save must be a governance error:\n{out}");
    assert!(
        out.contains("--save is not valid in generate mode"),
        "governance message missing:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn e_help_exit_0() {
    let (code, out) = run(&["--help"], None);
    assert_eq!(code, 0, "--help must exit 0:\n{out}");
    assert!(out.contains("USAGE"));
    assert!(out.contains("--window"));
    // no GPU needed for help
    // --help is honoured at ANY position too
    let (code, out) = run(&["train", "--seed", "5", "--help"], None);
    assert_eq!(code, 0, "train --help must exit 0:\n{out}");
    assert!(out.contains("USAGE"));
}

#[test]
fn f_run_without_save_writes_no_model() {
    // review-fix pin: `run` without --save and without /save must NOT
    // create ./model.lsnn (the default save target stays unused).
    let dir = temp_dir("nosave");
    let Some(model) = train_fixture(&dir, "nosave") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let (code, out) = run_in(
        &dir,
        &["run", "--load", model.to_str().unwrap(), "--learn", "on"],
        Some("abc\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e run nosave: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "run failed:\n{out}");
    assert!(
        !dir.join("model.lsnn").exists(),
        "run without /save must not create the default model file:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn g_train_ring_streams_past_end() {
    // ring-streaming pin: a short corpus used to be refused once no whole
    // next window fit (the old abort line, "nothing trained"); with ring
    // addressing pos0 keeps advancing and indices wrap mod corpus length.
    // Math: win_span = (4+1)*2 = 10 ≤ corpus 24 ⇒ NOT dedup mode. pos0 0
    // covers target indices 0..9, pos0 8 covers 8..17, pos0 16 covers
    // 16..25 mod 24 (ring: indices 24,25 wrap to 0,1) — all three
    // requested windows run and the corpus repeats seamlessly.
    let dir = temp_dir("wrap");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabc".repeat(4)).unwrap(); // 24 bytes
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "16,16",
            "--window",
            "4",
            "--batch",
            "2",
            "--steps",
            "3",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e train wrap: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "train failed:\n{out}");
    assert!(out.contains("train done: windows 3"), "steps truncated (no ring?):\n{out}");
    assert!(!out.contains("windows 2"), "windows must be 3, not 2:\n{out}");
    assert!(
        !out.contains("nothing trained"),
        "a corpus that affords a full window span must train all steps:\n{out}"
    );
    assert!(out.contains("model saved:"), "model must be saved after 3 windows:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn h_train_small_corpus_trains_repeat() {
    // ring pin for the smaller-than-a-window-span corpus (ring smaller than
    // one window, win_span = (2+1)*2 = 6 > 3 bytes ⇒ dedup mode + the
    // one-time wrap-around notice): training runs ALL requested windows on
    // the repeating corpus and the model IS saved (the old behaviour
    // refused to train and saved nothing).
    let dir = temp_dir("tiny");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abc").unwrap(); // 3 bytes
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "16,16",
            "--window",
            "2",
            "--batch",
            "2",
            "--steps",
            "5",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e train tiny corpus: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "small corpus must still exit 0:\n{out}");
    assert!(
        out.contains("wrap-around"),
        "one-time wrap-around notice missing:\n{out}"
    );
    assert!(
        out.contains("train done: windows 5"),
        "all requested windows must run on the ring:\n{out}"
    );
    assert!(
        !out.contains("nothing trained"),
        "small corpus must train now, not refuse:\n{out}"
    );
    assert!(out.contains("model saved:"), "model must be saved:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn i_train_one_byte_corpus() {
    // extreme ring pin: a 1-byte corpus is a trivially valid ring — every
    // index is 0 and every target equals the input byte ("a" predicts
    // "a"). Accuracy is deliberately NOT asserted (numeric flakiness);
    // the pin is that full training runs and saves on a 1-byte corpus.
    let dir = temp_dir("onebyte");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "a").unwrap(); // 1 byte
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "16,16",
            "--window",
            "2",
            "--batch",
            "1",
            "--steps",
            "2",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e train one-byte corpus: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "one-byte corpus must train (exit 0):\n{out}");
    assert!(
        out.contains("train done: windows 2"),
        "all requested windows must run on the 1-byte ring:\n{out}"
    );
    assert!(out.contains("model saved:"), "model must be saved:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// P7 B1 e2e smoke: train with `--reset-every 2 --burn-in 4` (window 8):
/// resets land after 1-based windows 2, 4 and 6, so windows 3 and 5 are the
/// MASKED (burn-in) windows — their 4 masked steps score nowhere (the
/// `train done` bytes counter drops 2·4 of 48 slots). The pinned signals:
/// one `reset:` line per reset point, only the scheduled number of them,
/// exit 0 and a saved model. Also pins `--burn-in` alone accepted (no-op)
/// and `--reset-jitter` without `--reset-every` a usage error (exit 2,
/// message names the requirement).
#[test]
fn n_train_reset_burnin_smoke() {
    // Governance class (CPU-only, no GPU needed): jitter without every.
    let dir = temp_dir("jitteronly");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "16,16",
            "--reset-jitter",
            "1",
            "--steps",
            "2",
        ],
        None,
    );
    assert_eq!(code, 2, "jitter without every must be a usage error:\n{out}");
    assert!(
        out.contains("--reset-jitter requires --reset-every"),
        "the usage error must name the missing --reset-every:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // --burn-in alone: accepted no-op (exit 0 or a GPU-dependent runtime
    // path — parse/validation must accept it either way, so the absence
    // of the usage error is the pin; the run itself soft-skips without an
    // adapter).
    let dir = temp_dir("burninonly");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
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
            "2",
            "--burn-in",
            "4",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    assert!(
        !out.contains("--burn-in is not valid"),
        "--burn-in must be accepted in train mode:\n{out}"
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e n: no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "burn-in alone must run as an accepted no-op:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);

    // The full reset + burn-in schedule on the real binary.
    let dir = temp_dir("resetburn");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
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
            "6",
            "--reset-every",
            "2",
            "--burn-in",
            "4",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e n (schedule): no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "reset + burn-in training failed:\n{out}");
    assert!(
        out.contains("train done: windows 6"),
        "all 6 windows must run:\n{out}"
    );
    // One `reset:` line per reset point: K = 2 over 6 windows resets after
    // 1-based windows 2, 4 and 6 (= 3 resets; the masked windows are the
    // ones AFTER a reset: windows 3 and 5 burn in with B = 4, window 1
    // runs plain). The per-window acc/loss lines for masked windows show
    // the 0-loss masked slots dropped from the metrics (bytes 40 =
    // 48 − 2·4 masked slots in "train done").
    assert_eq!(
        out.matches("reset: network state cleared").count(),
        3,
        "exactly the scheduled resets must print (K=2, 6 windows):\n{out}"
    );
    assert!(
        out.contains("model saved:"), "model must be saved:\n{out}"
    );
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// P7 B3 e2e smoke: `train --learn-bias on` → save → `run --load` consumes a
/// line. Pins exit 0 everywhere, the banner's bias line, the model file
/// round-trips (run exits 0 with learning on) and the run-mode banner of the
/// loaded v4 model. Soft-skips without a GPU adapter like the other e2e
/// tests (the bias learn itself is contract-tested on the engine by T19).
#[test]
fn o_train_learn_bias_smoke() {
    let dir = temp_dir("learnbias");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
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
            "6",
            "--learn-bias",
            "on",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    // The flag must parse/validate in train mode BEFORE any engine work.
    assert!(
        !out.contains("--learn-bias is not valid"),
        "--learn-bias must be accepted in train mode:\n{out}"
    );
    assert!(
        !out.contains("--learn-bias expects"),
        "--learn-bias on must parse as the boolean value:\n{out}"
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e o: no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "learn-bias training failed:\n{out}");
    assert!(
        out.contains("bias: I_bias always applied (learning on; learn gate \
                      --learn-bias)"),
        "the train banner must carry the bias line:\n{out}"
    );
    assert!(out.contains("train done: windows 6"), "all 6 windows must run:\n{out}");
    assert!(out.contains("model saved:"), "model must be saved:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");

    // The saved v4 model round-trips through run mode with learning ON:
    // run --load consumes one line, exits 0 (the IBIAS section loads into
    // the engine; learning of the bias stays off in run mode by contract).
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            dir.join("unused-bias.lsnn").to_str().unwrap(),
        ],
        Some("abc\n/quit\n"),
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e o (run): no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "run --load of the learn-bias model failed:\n{out}");
    assert!(
        out.contains("loaded:"),
        "run must load the v4 model:\n{out}"
    );
    assert!(
        has_tape_line(&out),
        "run must consume the line and print a tape:\n{out}"
    );
    assert!(out.contains("run done:"), "missing summary:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 3.2/3.3 optimizer-plane e2e (CLI-level; the engine math is pinned by
// ---- GPU contract tests T30..T35, the flag parser by src/tests.rs) --------

/// R e2e smoke: the optimizer flags are accepted end-to-end (the real
/// binary) by train AND run, banner honesty (the `optimizer:` line names
/// the active plane), a train run with `--adam on --kp on` exits 0, saves a
/// round-trippable model, a run-mode REPL consumes it with the same flags
/// (run/chat accept the optimizer plane too — online learning rides it),
/// and `--adam` in generate mode remains a governance error (exit 2, the
/// accepted-list message shape).
#[test]
fn r_optimizer_flags_e2e_smoke() {
    let dir = temp_dir("optim");
    // (i) governance through the real parser: --adam in generate mode
    //     exits 2 with the accepted-list message (NO GPU is consumed).
    let (code, out) = run(&["generate", "--load", "nope.lsnn", "--adam", "on"], None);
    assert_eq!(code, 2, "generate --adam must be a governance error:\n{out}");
    assert!(
        out.contains("--adam is not valid in generate mode"),
        "governance message missing:\n{out}"
    );
    assert!(
        out.contains("accepted:"),
        "the accepted-list must be printed:\n{out}"
    );
    // Bad values exit 2 through the single validation pass (no GPU).
    let (code, out) = run(
        &["train", "--source", "c.txt", "--hidden", "8,8", "--adam-beta1", "1.0"],
        None,
    );
    assert_eq!(code, 2, "--adam-beta1 1.0 must be a usage error:\n{out}");
    assert!(
        out.contains("--adam-beta1 must be finite in [0,1), got 1"),
        "the β range message is missing:\n{out}"
    );
    let (code, out) = run(
        &["train", "--source", "c.txt", "--hidden", "8,8", "--kp-decay", "1"],
        None,
    );
    assert_eq!(code, 2, "--kp-decay 1 must be a usage error:\n{out}");
    // (ii) train with the full plane on: exit 0, banner line, model saved.
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(20)).unwrap();
    let model = dir.join("m-optim.lsnn");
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
            "6",
            "--adam",
            "on",
            "--kp",
            "on",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e r (optimizer train): no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "optimizer train failed:\n{out}");
    assert!(
        out.contains("optimizer: adam(") && out.contains("kp("),
        "the train banner must name the active optimizer plane:\n{out}"
    );
    assert!(model.exists(), "optimizer model missing:\n{out}");
    // (iii) run REPL with the same flags: accepted, banner mirrors it, and
    //       the session completes with learning (+ an explicit /save — the
    //       run REPL never writes the model file without one, the f-test
    //       pin).
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--adam",
            "on",
            "--kp",
            "on",
            "--window",
            "8",
            "--save",
            dir.join("m-run.lsnn").to_str().unwrap(),
        ],
        Some("abc\n/save\n/quit\n"),
    );
    assert_eq!(code, 0, "run with optimizer flags failed:\n{out}");
    assert!(
        out.contains("optimizer: adam(") && out.contains("kp("),
        "the run banner must mirror the optimizer plane:\n{out}"
    );
    assert!(
        out.contains("run done:"),
        "the run summary is missing:\n{out}"
    );
    assert!(dir.join("m-run.lsnn").exists(),
        "the run save is missing (the /save command must write it):\n{out}");
    // (iv) --help lists the new flags (text presence; exit 0).
    let (code, out) = run(&["--help"], None);
    assert_eq!(code, 0);
    for flag in [
        "--adam on|off",
        "--adam-beta1",
        "--adam-beta2",
        "--adam-eps",
        "--kp on|off",
        "--kp-decay",
    ] {
        assert!(
            out.contains(flag),
            "--help must document {flag}:\n{out}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// S fix-wave e2e pin (part3_review.md FIX-m6): the `--help` mode
/// annotations of the six optimizer-plane flags (--adam, --adam-beta1,
/// --adam-beta2, --adam-eps, --kp, --kp-decay) must name CHAT — the flags
/// are chat-legal (CHAT_FLAGS is the RUN_FLAGS alias and the chat banner /
/// engine carry the optimizer plane), so "(train, run)" rows are factually
/// wrong and inconsistent with the --steps-per-byte house row
/// ("train, run, chat, generate"). Asserted per row: the row's annotation
/// block contains the exact triple "train, run, chat" — a stricter shape
/// than contains("chat"), so a regression to "(train, run)" or a copy of
/// the row elsewhere cannot satisfy it by accident. Generate continues to
/// REJECT the plane (r_optimizer_flags_e2e_smoke (i) pins that governance;
/// this test only pins the help TEXT). Mirrors the p2_steps_per_byte help
/// convention; a NEW appended test (existing pin bodies untouched).
#[test]
fn s_optimizer_help_rows_say_chat() {
    let (code, out) = run(&["--help"], None);
    assert_eq!(code, 0, "--help must exit 0:\n{out}");
    let mut checked = 6;
    for arg in [
        "--adam on|off",
        "--adam-beta1",
        "--adam-beta2",
        "--adam-eps",
        "--kp on|off",
        "--kp-decay",
    ] {
        // The row start (first occurrence — each flag opens exactly one
        // row; the hyperparameter keys are distinct prefixes).
        let Some(start) = out.find(arg) else {
            panic!("--help must document {arg}:\n{out}");
        };
        // The annotation tail of THIS row: scan to the next row start
        // ("\n  --", the two-space-indented next row) or a hard cap; the
        // annotation is the last "(...)" leaf inside the row text.
        let rest = &out[start..];
        let span_end = rest[1..]
            .find("\n  --")
            .map(|i| i + 1)
            .unwrap_or(rest.len().min(1200));
        let row = &rest[..span_end];
        let Some(open) = row.rfind('(') else {
            panic!("{arg}: the help row carries no annotation block:\n{row}");
        };
        let ann = &row[open..];
        assert!(
            ann.contains("train, run, chat"),
            "{arg}: the help mode annotation must name chat (the flag is \
             chat-legal — CHAT_FLAGS aliases RUN_FLAGS):\n{row}"
        );
        checked -= 1;
    }
    assert_eq!(checked, 0, "all six optimizer rows must be checked");
    eprintln!("S ok: all 6 optimizer help rows name chat");
}

/// P7 B4 e2e smoke: the end-of-run init-relative drift summary. A tiny
/// train run must print the `init drift (vs pinned init, ...)` block with
/// the four family labels (W / WOUT / OUTBIAS / IBIAS — the 2026-12-17
/// hygiene rename of the readout bias and the I_bias tensor; the old
/// "BIAS"/"HBIAS" spellings were misread as the other families), each line
/// carrying a finite `l1` and a `rel_l1` value-or-"n/a", plus the one-line
/// verdict, and must still exit 0 with a saved model (the verdict is
/// diagnostic, never an error). No numeric values are pinned — only
/// presence, format and finiteness (the numbers move with the seed/driver).
/// The GPU-drift math itself is CPU-side; the engine/shaders are untouched
/// by B4.
#[test]
fn p_train_drift_summary_smoke() {
    let dir = temp_dir("drift");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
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
            "3",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e p: no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "drift-summary training failed:\n{out}");
    // The block header + every family line, in the exact train.rs format.
    assert!(
        out.contains("init drift (vs pinned init, ideas.md readout-dominance check):"),
        "missing the init-drift block header:\n{out}"
    );
    let find_family = |label: &str| -> Option<Option<f32>> {
        out.lines().find_map(|l| {
            if !l.starts_with(&format!("init drift {label}:")) {
                return None;
            }
            // rel_l1 is the LAST token: "init drift {label}: l1 X rel_l1 Y|n/a".
            let tail = l.split_whitespace().last()?;
            // "n/a" (an all-zero init family) is a legitimate shape: report
            // it as Some(None); a numeric token parses to Some(Some(v)).
            if tail == "n/a" {
                Some(None)
            } else {
                tail.parse::<f32>().ok().map(Some)
            }
        })
    };
    for label in ["W", "WOUT", "OUTBIAS", "IBIAS"] {
        match find_family(label)
            .unwrap_or_else(|| panic!("missing 'init drift {label}:' line:\n{out}"))
        {
            None => {} // n/a: an all-zero init family (fresh OUTBIAS/IBIAS)
            Some(rel) => assert!(
                rel.is_finite() && rel >= 0.0,
                "init drift {label}: rel_l1 must be finite >= 0, got {rel}:\n{out}"
            ),
        }
    }
    // The verdict line exists (its branch depends on the measured W drift —
    // NOT pinned numerically; the text is unit-tested in src/tests.rs).
    assert!(
        out.contains("verdict: "),
        "missing the drift verdict line:\n{out}"
    );
    // The verdict must name the exact ideas.md branch it took (one of the
    // three wording families of reservoir_verdict).
    let verdict = out
        .lines()
        .find(|l| l.starts_with("verdict: "))
        .expect("verdict line present");
    assert!(
        verdict.contains("reservoir")
            || verdict.contains("weak-to-moderate")
            || verdict.contains("substantially")
            || verdict.contains("n/a"),
        "verdict must name an ideas.md branch: {verdict}"
    );
    // Normal completion still holds (diagnostic instrumentation must not
    // disturb the run): the model is saved, exit code stays 0.
    assert!(out.contains("train done: windows 3"), "all windows must run:\n{out}");
    assert!(out.contains("model saved:"), "model must be saved:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// KP-trap logging fixes (task.md "Source fixes"): the per-window eval row
/// now carries a TRAILING `wout` column — the readout WOUT matrix's
/// absolute L1 mass — and a drift value formatted by `format_drift_l1`
/// (mixed e-notation/fixed point) so sub-display-precision motion no
/// longer collapses into `0.0000`. Shape pin: a real `lsnn train` run's
/// first row must parse as
///   win N loss X acc Y drift L1 D wout W
/// with EXACTLY eleven whitespace tokens (win/loss/acc label+value pairs +
/// the TWO-TOKEN `drift L1` label + the wout pair), the labels at awk
/// fields 1/3/5/7 (run_experiments.sh's field map, :664-669) and the
/// parsed values at $4/$6/$9/$11. This is the gate-compatibility proof
/// AND the row-shape pin: appending `wout` AFTER every existing column
/// keeps `loss` at $4 and `acc` at $6 byte-compatible with the escape-gate
/// awk parsers (extract_loss_hits :716 reads $4, extract_acc_hits :722
/// reads $6 — neither consumes the drift column's text, so the mixed
/// drift format is free to change; run_experiments.sh itself is NOT
/// edited here or anywhere in this change).
///
/// The WOUT-visibility arm: a fresh gaussian readout carries mass, so the
/// win-1 row's `wout` value must be finite and > 0 — i.e. the mass IS
/// being traced per window (the collapse itself — WOUT → 0.0000 — would
/// now read directly off this column; its numeric monotonicity is a GPU
/// scheduler property outside a 3-window smoke's scope, and the l1-sum
/// arithmetic is unit-pinned by `p9_wout_l1_norm_convention`).
#[test]
fn p_train_eval_row_wout_column_shape() {
    let dir = temp_dir("rowshape");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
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
            "3",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e p_rowshape: no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "row-shape training failed:\n{out}");
    let row = out
        .lines()
        .find(|l| l.starts_with("win "))
        .expect("at least one eval row (window 1 always logs):\n{out}");
    let toks: Vec<&str> = row.split_whitespace().collect();
    assert!(
        toks.len() == 11,
        "eval row must have exactly 11 tokens (win/loss/acc pairs + the \
         two-token `drift L1` label + the wout pair), got {} in {row:?}\n{out}",
        toks.len()
    );
    assert_eq!(toks[0], "win", "field 1 label: {row:?}");
    assert!(toks[1].parse::<u32>().is_ok(), "win number parses: {row:?}");
    assert_eq!(toks[2], "loss", "field 3 label: {row:?}");
    assert!(toks[3].parse::<f32>().is_ok(), "field 4 value (loss, the gate's $4): {row:?}");
    assert_eq!(toks[4], "acc", "field 5 label: {row:?}");
    assert!(toks[5].parse::<f32>().is_ok(), "field 6 value (acc, the gate's $6): {row:?}");
    assert_eq!(toks[6], "drift", "field 7 label: {row:?}");
    assert_eq!(toks[7], "L1", "field 8 label: {row:?}");
    // The drift VALUE — mixed format of format_drift_l1: scientific
    // ("5.000e-5", incl. the zero mantissa "0.000e0") or historical fixed
    // point ("0.0011"). Both parse as f64 and must be finite (>= 0: it is
    // a mean of absolute deltas).
    let drift = toks[8]
        .parse::<f64>()
        .expect("field 9 value parses as f64 (mixed format_drift_l1 shape):\n{out}");
    assert!(
        drift.is_finite() && drift >= 0.0,
        "drift value finite >= 0, got {drift} in {row:?}"
    );
    assert_eq!(toks[9], "wout", "field 10 label (the NEW trailing column): {row:?}");
    let wout = toks[10]
        .parse::<f64>()
        .expect("field 11 value (wout l1) parses as f64:\n{out}");
    assert!(
        wout.is_finite() && wout >= 0.0,
        "wout mass finite >= 0, got {wout} in {row:?}"
    );
    // Fresh gauss readout ⇒ the initial WOUT mass is nonzero: the column
    // visibly carries a real (non-degenerate) mass value.
    assert!(
        wout > 0.0,
        "fresh-model win-1 row must carry a positive wout mass (the kp-trap \
         column is live), got {wout} in {row:?}"
    );
    // Nothing may follow the wout VALUE (the columns end exactly here —
    // future extensions append AFTER with a new label+pair by the same
    // trailing-column contract this pin freezes).
    assert_eq!(toks.len(), 11, "the row must end at the wout value: {row:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Extract the "steps_trained N" counter of the LAST `/stats` line (the
/// banner's "loaded: … (steps_trained N)" line is older, so the reverse
/// scan finds the `/stats` line first).
fn stats_steps_trained(out: &str) -> Option<u64> {
    out.lines()
        .rev()
        .find_map(|l| {
            let idx = l.find("steps_trained ")?;
            l[idx + "steps_trained ".len()..]
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
}

/// Extract the "acc X" of the LAST `/stats` line (the session accuracy the
/// warm/cold comparison is made on). Only the `stats:` line is scanned — the
/// per-line tape lines carry their own "acc h/n" text.
fn stats_acc(out: &str) -> Option<f32> {
    let line = out.lines().rev().find(|l| l.starts_with("stats: "))?;
    let idx = line.find("acc ")?;
    line[idx + "acc ".len()..]
        .split_whitespace()
        .next()?
        .parse::<f32>()
        .ok()
}

/// The training cursor stored in a saved `.lsnn` file's header (the corpus
/// position the state was captured at). `None` when the file carries no
/// state header. The e2e test uses it to pin that the training position
/// travels with the model file.
fn state_cursor(path: &Path) -> Option<u64> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 16 || &bytes[0..8] != b"LSNNMODL" {
        return None;
    }
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    if bytes.len() < 16 + json_len {
        return None;
    }
    let header = std::str::from_utf8(&bytes[16..16 + json_len]).ok()?;
    let key = "\"cursor\":";
    let idx = header.find(key)?;
    let tail = &header[idx + key.len()..];
    let num: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

/// `n` corpus bytes starting at the ring position `cursor` — the byte the
/// restored network expects NEXT is the corpus byte at the cursor, so a
/// probe taken from there continues the stream the warm state was trained
/// on. An unaligned probe would penalise the warm run for a reason that
/// has nothing to do with the state.
fn corpus_slice_at(corpus: &[u8], cursor: u64, n: usize) -> String {
    if corpus.is_empty() {
        return String::new();
    }
    let start = (cursor as usize) % corpus.len();
    let bytes: Vec<u8> = (0..n)
        .map(|i| corpus[(start + i) % corpus.len()])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn j_state_survives_save_load() {
    // The full network state (NEUR / Y / X1IN / EPSA) must travel with the
    // model file: a reload is a WARM start, not a cold boot. The pin is
    // that a warm-started run is NOT WORSE than a cold-started run on the
    // SAME input — a cold boot drops the recurrent context and regresses.
    let dir = temp_dir("state");
    let Some(model) = train_fixture(&dir, "state") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    // The fixture's OWN corpus file (the same bytes the fixture trained
    // on): the resumed run must see the SAME corpus length for the saved
    // training cursor to be trusted.
    let corpus = dir.join("corpus-state.txt");
    assert!(corpus.exists(), "the fixture corpus is missing:\n{dir:?}");
    let corpus_bytes = std::fs::read(&corpus).expect("the fixture corpus must be readable");

    // (1) Resume the training from the fixture model: the loaded state
    // carries the corpus cursor, so the run continues where the fixture
    // stopped and the saved model keeps the full state.
    let warm_model = dir.join("m-state-warm.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--load",
            model.to_str().unwrap(),
            "--source",
            corpus.to_str().unwrap(),
            "--window",
            "8",
            "--steps",
            "600",
            "--save",
            warm_model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e state: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "resumed train failed:\n{out}");
    assert!(
        out.contains("state: warm"),
        "the resumed train must report a warm start:\n{out}"
    );
    assert!(
        out.contains("train: resuming at corpus offset"),
        "the resumed train must continue at the saved cursor:\n{out}"
    );
    assert!(warm_model.exists(), "the resumed model file is missing:\n{out}");
    // The training position travels with the model file (the cursor is the
    // corpus offset of the NEXT window).
    let cursor = state_cursor(&warm_model).expect("the saved model must carry a state cursor");
    assert!(cursor > 0, "the saved cursor must be a real position, got {cursor}");

    // (2) Score the SAME input against the COLD model (the fixture output,
    // loaded with `--state off` ⇒ a genuine cold boot) and against the
    // WARM model (the resumed training output, which carries the full
    // state and the additional training). The warm run must not be WORSE.
    let probe = corpus_slice_at(&corpus_bytes, cursor, 24);
    let stdin = format!("{probe}\n/stats\n/quit\n");
    let (code, cold_out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--state",
            "off",
            "--window",
            "8",
            "--learn",
            "off",
        ],
        Some(&stdin),
    );
    if skipped(code, &cold_out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e state: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "cold run failed:\n{cold_out}");
    assert!(
        cold_out.contains("state: cold"),
        "--state off must start the engine cold:\n{cold_out}"
    );
    let (code, warm_out) = run(
        &[
            "run",
            "--load",
            warm_model.to_str().unwrap(),
            "--window",
            "8",
            "--learn",
            "off",
        ],
        Some(&stdin),
    );
    assert_eq!(code, 0, "warm run failed:\n{warm_out}");
    assert!(
        warm_out.contains("state: warm"),
        "the warm run must report the restored state:\n{warm_out}"
    );
    let cold_acc = stats_acc(&cold_out).expect("cold run must report an accuracy");
    let warm_acc = stats_acc(&warm_out).expect("warm run must report an accuracy");
    assert!(
        warm_acc >= cold_acc,
        "the warm-started run must not regress: warm {warm_acc} < cold {cold_acc}\n\
         cold:\n{cold_out}\nwarm:\n{warm_out}"
    );

    // (3) run → /save → run: the state must survive the SAVE too (the
    // second run starts warm from the first run's state), the accuracy
    // must not regress and the steps_trained counter must CONTINUE.
    // The stdin here MUST carry the `/save` command (the bare `/save`
    // writes to the `--save` path, i.e. `out2`) — without it the run
    // never writes the file and the round-trip cannot be observed.
    let out2 = dir.join("m-state-out2.lsnn");
    let save_stdin = format!("{probe}\n/save\n/stats\n/quit\n");
    let (code, first_out) = run(
        &[
            "run",
            "--load",
            warm_model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            out2.to_str().unwrap(),
        ],
        Some(&save_stdin),
    );
    assert_eq!(code, 0, "first run failed:\n{first_out}");
    assert!(
        first_out.contains("state: warm"),
        "the first run must report the restored state:\n{first_out}"
    );
    assert!(out2.exists(), "the saved model is missing:\n{first_out}");
    let first_acc = stats_acc(&first_out).expect("first run must report an accuracy");
    let first_steps =
        stats_steps_trained(&first_out).expect("first run must report steps_trained");
    let (code, second_out) = run(
        &[
            "run",
            "--load",
            out2.to_str().unwrap(),
            "--window",
            "8",
        ],
        Some(&stdin),
    );
    assert_eq!(code, 0, "second run failed:\n{second_out}");
    assert!(
        second_out.contains("state: warm"),
        "the second run must restore the state saved by the first:\n{second_out}"
    );
    let second_acc = stats_acc(&second_out).expect("second run must report an accuracy");
    let second_steps =
        stats_steps_trained(&second_out).expect("second run must report steps_trained");
    assert!(
        second_acc >= first_acc,
        "the second (warm) run must not regress: second {second_acc} < first {first_acc}\n\
         first:\n{first_out}\nsecond:\n{second_out}"
    );
    assert!(
        second_steps >= first_steps,
        "the second run must continue the trained-step counter: \
         second {second_steps} < first {first_steps}"
    );

    // (4) `--state off` must strip the state again: the reload is a cold
    // boot and the saved file carries no state.
    let cold_again = dir.join("m-state-cold.lsnn");
    let (code, out) = run(
        &[
            "run",
            "--load",
            warm_model.to_str().unwrap(),
            "--state",
            "off",
            "--window",
            "8",
            "--learn",
            "off",
            "--save",
            cold_again.to_str().unwrap(),
        ],
        Some("abcabcabc\n/save\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e state: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "--state off run failed:\n{out}");
    assert!(
        out.contains("state: cold"),
        "--state off must start the engine cold:\n{out}"
    );
    assert!(cold_again.exists(), "the --state off model is missing:\n{out}");
    assert!(
        state_cursor(&cold_again).is_none(),
        "a --state off save must carry NO state:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// FIX-M1 e2e pin (part2_review.md M1): an empty line followed by a normal
/// line at `--steps-per-byte 3` must NOT error. The pre-fix feed built a
/// k-byte group vector (`vec![b'\n'; k]`), expanded it to k·K steps against
/// the declared K, and the engine's bytes-length guard aborted the whole
/// REPL session on every empty line (`bytes length must be steps*batch`).
/// Pinned exit 0, full output, tape lines for both feeds, the banner's
/// steps-per-byte line and steps_trained movement (learn on).
#[test]
fn q_run_k3_empty_line_does_not_error() {
    let dir = temp_dir("k3empty");
    let Some(model) = train_fixture(&dir, "k3empty") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    // Empty line FIRST (the M1 trigger), then a normal line (K=3 chunking
    // on 4 bytes), then /stats + /quit. The fixture's window is 8 ≥ 3.
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--steps-per-byte",
            "3",
            "--save",
            dir.join("k3.lsnn").to_str().unwrap(),
        ],
        Some("\nabcd\n/stats\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e q (K=3 empty line): no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "K=3 run with an empty line failed:\n{out}");
    assert!(
        !out.contains("bytes length must be steps*batch"),
        "the M1 engine error leaked into the session:\n{out}"
    );
    assert!(
        out.contains("steps-per-byte: 3"),
        "the banner must state the K schedule:\n{out}"
    );
    // The empty line's scored tape (1 byte → "acc 1/1" or "acc 0/1") and
    // the normal line's 4-byte tape both printed.
    let tape_lines: Vec<&str> = out
        .lines()
        .filter(|l| {
            l.contains("acc ")
                && (l.contains("/1 ") || l.contains("/4 "))
        })
        .collect();
    assert!(
        tape_lines.iter().any(|l| l.contains("/1 ")),
        "the empty line's 1-byte tape is missing:\n{out}"
    );
    assert!(
        tape_lines.iter().any(|l| l.contains("/4 ")),
        "the 4-byte line's tape is missing:\n{out}"
    );
    // Learning ran (learn on): steps_trained counts scored bytes (1 + 4).
    let trained = stats_steps_trained(&out).expect("stats line missing");
    assert!(
        trained >= 5,
        "expected >= 5 trained steps (1 empty + 4 line bytes), got {trained}:\n{out}"
    );
    assert!(out.contains("run done:"), "missing summary:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- --init-wout e2e (train-only fresh-readout init) ----------------------

/// --init-wout e2e smoke (train-only fresh-readout init; the init MATH is
/// unit-pinned on Model::new_random_wout_mode in savefile.rs, this test
/// drives the REAL binary): a tiny train with `--init-wout zero` (1 window,
/// toy corpus like the o/n/p smokes) must not panic, must print the
/// banner's init-wout line, must pin the zero-init signature in the drift
/// summary (init drift WOUT: rel_l1 n/a — an all-zero init family — while
/// W carries a numeric rel_l1), must show the readout LEARNING from zero
/// (init drift WOUT l1 > 0: the zero init moved; BIAS moves too — its
/// gradient is the softmax delta δ, nonzero even at a zero WOUT), exit 0,
/// `train done` line and a saved round-trippable model. The negative
/// governance arm pins exit-2 rejections of --init-wout in run/chat/
/// generate with the standard accepted-list message (CPU-only, pre-GPU).
#[test]
fn t_init_wout_zero_train_smoke_and_governance() {
    // (i) Governance (CPU-only, exits before any engine work): run/chat/
    // generate reject the train-only flag with the standard message.
    for mode in ["run", "chat", "generate"] {
        let (code, out) = run(
            &[
                mode,
                "--load",
                "nope-init-wout.lsnn",
                "--init-wout",
                "zero",
            ],
            None,
        );
        assert_eq!(code, 2, "{mode} --init-wout must exit 2:\n{out}");
        assert!(
            out.contains(&format!("--init-wout is not valid in {mode} mode")),
            "{mode} must governance-reject --init-wout (accepted-list form):\n{out}"
        );
    }
    // Unknown value: the parse error listing the choices (train mode,
    // pre-GPU).
    let dir = temp_dir("initwoutval");
    let corpus = dir.join("corpus.txt");
    std::fs::write(&corpus, "abcabcabc".repeat(8)).unwrap();
    let (code, out) = run(
        &[
            "train",
            "--source",
            corpus.to_str().unwrap(),
            "--hidden",
            "8,8",
            "--init-wout",
            "tiny",
        ],
        None,
    );
    assert_eq!(code, 2, "unknown --init-wout value must exit 2:\n{out}");
    assert!(
        out.contains("--init-wout expects gauss|zero|small, got 'tiny'"),
        "the parse error must list the three choices:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // (ii) The zero-init training smoke on the real binary (GPU, soft skip).
    let dir = temp_dir("initwout");
    std::fs::write(&dir.join("corpus.txt"), "abcabcabc".repeat(8)).unwrap();
    let model = dir.join("m.lsnn");
    let (code, out) = run(
        &[
            "train",
            "--source",
            dir.join("corpus.txt").to_str().unwrap(),
            "--hidden",
            "16,16",
            "--window",
            "8",
            "--steps",
            "1",
            "--init-wout",
            "zero",
            "--save",
            model.to_str().unwrap(),
            "--seed",
            "7",
        ],
        None,
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e t (init-wout zero train): no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "init-wout zero training failed:\n{out}");
    // Banner honesty: the fresh-readout init line names the mode.
    assert!(
        out.contains("init-wout: zero (fresh-model readout init; gauss|zero|small)"),
        "the train banner must carry the init-wout line:\n{out}"
    );
    // No panic: the run completed and parsed.
    assert!(out.contains("train done: windows 1"), "1 window must run:\n{out}");
    assert!(out.contains("model saved:"), "model must be saved:\n{out}");
    assert!(model.exists(), "model file not created:\n{out}");
    // The zero init reached the engine: the pinned-init WOUT family is
    // all-zero, so its drift rel_l1 prints "n/a" (train.rs's zero-init
    // guard) while the W family keeps a numeric rel.
    let wout_line = out
        .lines()
        .find(|l| l.starts_with("init drift WOUT:"))
        .expect("init drift WOUT line missing")
        .to_string();
    assert!(
        wout_line.ends_with("rel_l1 n/a"),
        "a zero-init WOUT family must print rel_l1 n/a: {wout_line}"
    );
    // Learning actually happened OFF the zero init: the WOUT family MOVED
    // (l1 > 0 — the readout learned from its all-zero start; DELWOUT is the
    // softmax δ path which is nonzero even at WOUT = 0.
    let l1: f64 = wout_line
        .split_whitespace()
        .nth(4)
        .and_then(|v| v.parse().ok())
        .expect("init drift WOUT: l1 value missing");
    assert!(
        l1 > 0.0,
        "WOUT must have moved off its zero init (learning from zero): {wout_line}"
    );
    // The readout BIAS learned too (its gradient is the softmax δ — nonzero
    // even at a zero WOUT), so its absolute L1 > 0 (rel is its own n/a).
    // Label: "OUTBIAS" (the 2026-12-17 hygiene rename of the drift row —
    // it is the READOUT bias, not the hidden I_bias tensor).
    let bias_line = out
        .lines()
        .find(|l| l.starts_with("init drift OUTBIAS:"))
        .expect("init drift OUTBIAS line missing")
        .to_string();
    let bias_l1: f64 = bias_line
        .split_whitespace()
        .nth(4)
        .and_then(|v| v.parse().ok())
        .expect("init drift OUTBIAS: l1 value missing");
    assert!(
        bias_l1 > 0.0,
        "the readout bias must move in one window even from zero WOUT: {bias_line}"
    );

    // (iii) The saved model round-trips through run mode (a loaded model
    // keeps its learned WOUT — the fresh-init mode never touches a load).
    let (code, out) = run(
        &[
            "run",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            dir.join("unused-initwout.lsnn").to_str().unwrap(),
        ],
        Some("abc\n/quit\n"),
    );
    if skipped(code, &out) {
        eprintln!("SKIP e2e t (run round-trip): no GPU adapter");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(code, 0, "run --load of the init-wout model failed:\n{out}");
    assert!(out.contains("loaded:"), "run must load the model:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

