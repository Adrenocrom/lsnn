//! P6 chat-mode e2e: drives the real binary (`env!("CARGO_BIN_EXE_lsnn")`)
//! on the GPU, with the conventions copied PRIVATELY from tests/cli_e2e.rs
//! (BIN, temp_dir/run/run_in/skipped helpers, train_fixture for a 360-byte
//! abcabc… model trained at --hidden 16,16 --window 8, stats_steps_trained).
//!
//! GPU soft-skip: as in cli_e2e.rs, each GPU-touching test inspects the
//! child's combined output for the adapter error message ("no suitable GPU
//! adapter") AND a failure exit code (conjunction) and treats that as a
//! skip. Everything runs on absolute paths (cargo runs tests with cwd =
//! package root) in a per-test temp dir under std::env::temp_dir().
//!
//! Chat-mode governance: `chat` takes exactly run's flags (CHAT_FLAGS =
//! RUN_FLAGS) and REQUIRES --load (chat builds no fresh model), so the
//! REPL tests first train a tiny fixture model (train mode) and then
//! `chat --load` it.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_lsnn");

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "lsnn-chat-e2e-{}-{}-{}",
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
    // 64-KiB stdout pipe (same pattern as cli_e2e.rs's run_in).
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

/// Skip gate (same conjunction as cli_e2e.rs): the specific no-adapter
/// message AND a failure exit code.
fn skipped(code: i32, output: &str) -> bool {
    code != 0 && output.contains("no suitable GPU adapter")
}

/// Train a tiny fixture model in `dir` (abcabc… ×40 corpus, [16,16] hidden,
/// --window 8) and return its path. `None` = soft skip (no GPU adapter);
/// the caller must clean up the temp dir on that path.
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
            "16,16",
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
        eprintln!("SKIP e2e chat fixture {tag}: no GPU adapter");
        return None;
    }
    assert_eq!(code, 0, "fixture train failed:\n{out}");
    assert!(model.exists(), "fixture model missing:\n{out}");
    Some(model)
}

/// Extract the "steps_trained N" counter of the LAST line carrying it (the
/// banner's "loaded: … (steps_trained N)" line is older, so the reverse
/// scan finds the `/stats` line first — same helper as cli_e2e.rs).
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

#[test]
fn k_chat_turns_and_stats() {
    let dir = temp_dir("chat");
    let Some(model) = train_fixture(&dir, "chat") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let (code, out) = run(
        &[
            "chat",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
            "--save",
            dir.join("chat.lsnn").to_str().unwrap(),
        ],
        Some("hello\nhi\n/stats\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e chat turns: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "chat failed:\n{out}");
    assert!(out.contains("lsnn chat"), "missing chat banner:\n{out}");
    // Two user turns, each printing a turn-prefixed in-line with a tape.
    let in_lines: Vec<&str> = out
        .lines()
        .filter(|l| l.contains(" in: "))
        .collect();
    assert_eq!(in_lines.len(), 2, "expected two turn in-lines:\n{out}");
    for l in &in_lines {
        assert!(l.contains("turn 1 in:") || l.contains("turn 2 in:"), "line: {l}");
    }
    // Two bot replies (frozen argmax continuation, one per turn) with the
    // byte count including the terminator.
    let bot_lines: Vec<&str> = out.lines().filter(|l| l.starts_with("bot: ")).collect();
    assert_eq!(bot_lines.len(), 2, "expected two bot lines:\n{out}");
    let out_lines: Vec<&str> = out
        .lines()
        .filter(|l| l.starts_with("turn ") && l.contains(" out: "))
        .collect();
    assert_eq!(out_lines.len(), 2, "expected two turn out-lines:\n{out}");
    for l in &out_lines {
        assert!(
            l.contains(" bytes (frozen argmax continuation)"),
            "out-line format: {l}"
        );
    }
    // /stats: learning stays on in this session, so the learned user bytes
    // (5 + 2 = 7) plus the host-stamped loaded base must appear.
    let trained = stats_steps_trained(&out).expect("stats line missing");
    assert!(trained >= 7, "expected >= 7 trained steps after 'hello'+'hi', got {trained}");
    assert!(out.contains("stats: turns 2"), "turn counter missing:\n{out}");
    assert!(out.contains("chat done:"), "missing summary:\n{out}");
    // The chat banner carries the honest reply line.
    assert!(
        out.contains("reply: frozen argmax"),
        "missing reply banner line:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Chat usage governance, no GPU needed: bare `chat` (no --load) and a
/// train-only flag both exit 2 with the expected messages.
#[test]
fn l_chat_requires_load_and_governance() {
    let dir = temp_dir("chatgov");
    // (1) bare chat: chat never builds a fresh model.
    let (code, out) = run(&["chat"], None);
    assert_eq!(code, 2, "bare chat must exit 2:\n{out}");
    assert!(
        out.contains("chat requires --load"),
        "missing chat --load message:\n{out}"
    );
    // (2) --hidden is train-only: governance error before the dispatch
    // guard (parse_flags rejects it with the accepted-flag list).
    let (code, out) = run(&["chat", "--hidden", "16,16"], None);
    assert_eq!(code, 2, "chat --hidden must exit 2:\n{out}");
    assert!(
        out.contains("not valid in chat mode"),
        "governance message missing:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m_chat_learn_off_frozen_turn() {
    let dir = temp_dir("chatfrozen");
    let Some(model) = train_fixture(&dir, "chatfrozen") else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    // /stats BEFORE the abc turn and after it: with learning off the frozen
    // turn adds NO steps (steps_trained unchanged), yet the turn still
    // produces a frozen argmax reply.
    let (code, out) = run(
        &[
            "chat",
            "--load",
            model.to_str().unwrap(),
            "--window",
            "8",
        ],
        Some("/learn off\n/stats\nabc\n/stats\n/quit\n"),
    );
    if skipped(code, &out) {
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("SKIP e2e chat frozen: no GPU adapter");
        return;
    }
    assert_eq!(code, 0, "chat failed:\n{out}");
    assert!(
        out.contains("learn: off"),
        "learn toggle not reported:\n{out}"
    );
    // Frozen turn still prints the chat in-line (with the frozen marker)
    // and a bot reply.
    assert!(
        out.contains(" in (frozen): ") || out.contains("in (frozen)"),
        "frozen in-line marker missing:\n{out}"
    );
    assert!(
        out.lines().any(|l| l.starts_with("bot: ")),
        "frozen reply missing:\n{out}"
    );
    let trained: Vec<u64> = out
        .lines()
        .filter(|l| l.starts_with("stats: "))
        .map(|l| {
            let idx = l.find("steps_trained ").expect("stats line format");
            l[idx + "steps_trained ".len()..]
                .split_whitespace()
                .next()
                .expect("steps_trained value")
                .parse()
                .expect("steps_trained number")
        })
        .collect();
    assert_eq!(
        trained.len(),
        2,
        "expected exactly two /stats lines:\n{out}"
    );
    assert_eq!(
        trained[0], trained[1],
        "a frozen (learn-off) turn must add NO steps_trained:\n{out}"
    );
    // The session summary counts the frozen turn (turns ≥ 1) but no bytes.
    assert!(
        out.contains("chat done: turns 1"),
        "frozen turn must be counted in the summary:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
