//! 3.2/3.3 empirical validation harness (NOT product code — the
//! `tests/batch_control_e2e.rs` precedent: experiment-only, never committed
//! data). Spawns the real CLI binary and compares accuracy TRAJECTORIES of
//! three controls that differ ONLY in the optimizer flags:
//!
//!   sgd        = (defaults)            — the legacy clamped-SGD reduce path
//!   adam       = --adam on             — 3.2 adaptive optimizer
//!   adam-kp    = --adam on --kp on     — 3.2 + 3.3 feedback alignment
//!
//! on the repo's canonical LEARNABLE fixture (abcabc-rotation, t11 /
//! batch_control phase-2 protocol): `--hidden 64,64 --window 32 --eta 0.01
//! --eta-out 0.004 --seed 11`, few enough steps that the whole test stays
//! under ~3 minutes on this GPU. The asserted contract is the LOOSE one the
//! task mandates (be honest — trajectories are noisy on 100-window scales):
//!
//!   * plumbing: every run exits 0, prints checkpoints, saves a model;
//!   * baseline-crossing: the adam run's FINAL accuracy reaches
//!     ≥ (sgd final − 0.02) AND its mean tail accuracy ≥ (sgd tail mean
//!     − 0.02) — "adam matches or beats sgd" on this easy fixture;
//!   * the same two-sided comparison for the adam-kp run;
//!   * every checkpoint of every run is dumped to a machine-readable data
//!     file + a mirror under ./target (this sandbox's file tools cannot
//!     read /tmp) so the numbers are auditable whether or not the loose
//!     assert passes.
//!
//! Hard GPU-soft-skip: a child that reports `no suitable GPU adapter`
//! aborts the harness (batch_control's convention — no fallback can help).

use std::fs;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

// ---- experiment constants (the README/t11 fixture protocol; the ONLY
// ---- varied variable is the optimizer flag set) ---------------------------
const CORPUS_NAME: &str = "lsnn_adam_kp_corpus.txt";
const STEPS: u32 = 400; // training windows per run (the README mandated sweep;
                        // ~4 s/run on this GPU — well under the 3-min budget)
const WINDOW: u32 = 32;
const HIDDEN: &str = "64,64";
const ETA: &str = "0.01"; // README-stable window-mean rates (t11's meta)
const ETA_OUT: &str = "0.004";
const SEED: &str = "11";
const CHILD_DEADLINE: Duration = Duration::from_secs(600);
/// The tail-mean region: windows ≥ 300 (the logged checkpoints are win 1 +
/// every 25th, so the tail holds 325..400's ~5 points per arm — a coarse
/// but honest late-training sample).
const TAIL_FROM: u32 = 300;
/// The loose honest tolerance pinned by the task ("final accuracy b ≥ a −
/// 0.02"): trajectories at 120 windows are noisy, so the contract is
/// "matches-or-beats within 0.02", never a hard "strictly faster".
const BASELINE_TOL: f32 = 0.02;

/// The abcabc-rotation fixture (batch_control phase 2 / t11 protocol).
const ABC_SENT: &str = "abcabcabc";
const ABC_REPEATS: usize = 300; // 2,700 bytes ≥ full window sweep

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(name)
}

// ---- log parsing (batch_control_e2e's parser, trimmed to what's used) -----

#[derive(Clone, Copy, Debug)]
struct WinPoint {
    win: u32,
    loss: f32,
    acc: f32,
}

struct ChildLog {
    points: Vec<WinPoint>,
    baseline: Option<f32>,
    train_done: Option<String>,
    saved_line: Option<String>,
    banner: Vec<String>,
}

/// Parse the printed lines of one `lsnn train` invocation.
/// Log format (2026-12-19, task.md "Source fixes"): the drift VALUE is
/// mixed-format (`format_drift_l1` — scientific below 9.9995e-4, incl. the
/// zero mantissa "0.000e0", historical {:.4} above) and a TRAILING `wout`
/// mass pair was appended: "win {i+1} loss {l:.3} acc {a:.3} drift L1 {d}
/// wout {w:.4}".
/// This trimmed parser keys `loss`/`acc` by LABEL, so the row change does
/// not affect it; `loss` stays awk-$4 and `acc` stays awk-$6
/// (run_experiments.sh gate compatibility).
fn parse_child_log(stdout: &str) -> ChildLog {
    let mut points = Vec::new();
    let mut baseline = None;
    let mut train_done = None;
    let mut saved_line = None;
    let mut banner = Vec::new();
    for line in stdout.lines() {
        if banner.len() < 12 && !line.starts_with("win ") && !line.starts_with("train") {
            banner.push(line.to_string());
        }
        if line.starts_with("win ") {
            let toks: Vec<&str> = line.split_whitespace().collect();
            let labeled = |label: &str| -> Option<f32> {
                toks.iter()
                    .position(|t| *t == label)
                    .and_then(|p| toks.get(p + 1))
                    .and_then(|v| v.parse().ok())
            };
            if let (Some(n), Some(l), Some(a)) = (
                toks.get(1).and_then(|v| v.parse().ok()),
                labeled("loss"),
                labeled("acc"),
            ) {
                points.push(WinPoint {
                    win: n,
                    loss: l,
                    acc: a,
                });
            }
        } else if let Some(rest) = line.strip_prefix("repeat-baseline acc ") {
            baseline = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if line.starts_with("train done:") {
            train_done = Some(line.to_string());
        } else if line.starts_with("model saved:") {
            saved_line = Some(line.to_string());
        }
    }
    ChildLog {
        points,
        baseline,
        train_done,
        saved_line,
        banner,
    }
}

// ---- child management ------------------------------------------------------

struct RunOutcome {
    tag: String,
    cmd: String,
    exit: Option<i32>,
    timed_out: bool,
    wall_secs: f64,
    log: ChildLog,
    log_path: PathBuf,
    stderr_tail: String,
}

fn run_train(tag: &str, exe: &Path, corpus: &Path, model: &Path, log_path: &Path, extra: &[&str]) -> RunOutcome {
    let stderr_path = log_path.with_extension("stderr");
    let mut args: Vec<String> = vec![
        "train".into(),
        "--source".into(),
        corpus.display().to_string(),
        "--hidden".into(),
        HIDDEN.into(),
        "--window".into(),
        WINDOW.to_string(),
        "--steps".into(),
        STEPS.to_string(),
        "--eta".into(),
        ETA.into(),
        "--eta-out".into(),
        ETA_OUT.into(),
        "--seed".into(),
        SEED.into(),
        "--save".into(),
        model.display().to_string(),
    ];
    args.extend(extra.iter().map(|s| s.to_string()));
    let cmd_line = format!("{} {}", exe.display(), args.join(" "));
    let mut child = Command::new(exe)
        .args(&args)
        .stdout(Stdio::from(File::create(log_path).expect("create stdout log")))
        .stderr(Stdio::from(File::create(&stderr_path).expect("create stderr log")))
        .spawn()
        .expect("spawn lsnn child");
    let t0 = Instant::now();
    let mut exit: Option<i32> = None;
    let mut timed_out = false;
    loop {
        if let Some(s) = child.try_wait().expect("try_wait failed") {
            exit = Some(s.code().unwrap_or(-1));
            break;
        }
        if t0.elapsed() > CHILD_DEADLINE {
            let _ = child.kill();
            timed_out = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let wall = t0.elapsed().as_secs_f64();
    let stdout = fs::read_to_string(log_path).unwrap_or_default();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
    let stderr_tail = stderr
        .lines()
        .rev()
        .take(8)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    RunOutcome {
        tag: tag.to_string(),
        cmd: cmd_line,
        exit,
        timed_out,
        wall_secs: wall,
        log: parse_child_log(&stdout),
        log_path: log_path.to_path_buf(),
        stderr_tail,
    }
}

/// The first logged window whose accuracy reaches `thr` (None = never).
fn first_cross(points: &[WinPoint], thr: f32) -> Option<u32> {
    points.iter().find(|p| p.acc >= thr).map(|p| p.win)
}

/// Mean accuracy over the tail region (windows ≥ TAIL_FROM).
fn tail_mean(points: &[WinPoint]) -> Option<f32> {
    let sel: Vec<&WinPoint> = points.iter().filter(|p| p.win >= TAIL_FROM).collect();
    if sel.is_empty() {
        return None;
    }
    Some(sel.iter().map(|p| p.acc).sum::<f32>() / sel.len() as f32)
}

// ---- the experiment --------------------------------------------------------

#[test]
fn adam_kp_sgd_adam_adam_kp() {
    // 1) corpus: deterministic, regenerated every invocation.
    let corpus_path = temp(CORPUS_NAME);
    let text = ABC_SENT.repeat(ABC_REPEATS) + "abc";
    fs::write(&corpus_path, &text).expect("write corpus");
    println!(
        "[adam_kp] corpus {} ({} bytes, abcabc rotation)",
        corpus_path.display(),
        text.len()
    );
    let model_dir = temp("lsnn_adam_kp_models");
    fs::create_dir_all(&model_dir).expect("create model dir");
    let exe: &Path = Path::new(env!("CARGO_BIN_EXE_lsnn"));

    // 2) the three runs, strictly sequential (one GPU at a time), otherwise
    //    IDENTICAL command lines (the optimizer flags are the only variant).
    let arms: [(&str, &[&str]); 3] = [
        ("sgd", &[]),
        ("adam", &["--adam", "on"]),
        ("adam-kp", &["--adam", "on", "--kp", "on"]),
    ];
    let mut runs: Vec<RunOutcome> = Vec::new();
    for (tag, extra) in arms {
        let log = temp(&format!("lsnn_adam_kp_{tag}.log"));
        let model = model_dir.join(format!("m-{tag}.lsnn"));
        let r = run_train(tag, exe, &corpus_path, &model, &log, extra);
        if r.stderr_tail.contains("no suitable GPU adapter") {
            panic!("no suitable GPU adapter for run {tag}: {}", r.stderr_tail);
        }
        println!(
            "[adam_kp] {} exit {:?} wall {:.1}s checkpoints {} final acc {:?} baseline {:?}",
            r.tag,
            r.exit,
            r.wall_secs,
            r.log.points.len(),
            r.log.points.last().map(|p| p.acc),
            r.log.baseline
        );
        // Full trajectory mirror for the honest report (every logged point).
        let traj: Vec<String> = r
            .log
            .points
            .iter()
            .map(|p| format!("w{}={:.3}", p.win, p.acc))
            .collect();
        println!("[adam_kp] {} trajectory: {}", r.tag, traj.join(" "));
        runs.push(r);
    }

    // 3) hard plumbing gates only (accuracy verdicts are the LOOSE assert
    //    below; everything else is REPORTED).
    for r in &runs {
        assert!(
            r.exit == Some(0) && !r.timed_out,
            "run {} failed: exit {:?} timed_out {} stderr: {}",
            r.tag,
            r.exit,
            r.timed_out,
            r.stderr_tail
        );
        assert!(
            !r.log.points.is_empty() && r.log.train_done.is_some(),
            "run {} produced no training checkpoints",
            r.tag
        );
    }

    // 4) banner honesty: the optimizer line names the active plane per arm.
    assert!(
        runs[0].log.banner.iter().any(|l| l.contains("optimizer: sgd")),
        "the sgd arm's banner must state optimizer: sgd:\n{:?}",
        runs[0].log.banner
    );
    assert!(
        runs[1].log.banner.iter().any(|l| l.contains("optimizer: adam(")),
        "the adam arm's banner must state the adam plane:\n{:?}",
        runs[1].log.banner
    );
    assert!(
        runs[2]
            .log
            .banner
            .iter()
            .any(|l| l.contains("optimizer: adam(") && l.contains("kp(")),
        "the adam-kp arm's banner must name BOTH planes:\n{:?}",
        runs[2].log.banner
    );

    // 5) the machine-readable data file (EVERY checkpoint of every run).
    let data_path = temp("lsnn_adam_kp_data.txt");
    let mut w = String::new();
    w.push_str("# lsnn 3.2/3.3 optimizer A/B/C experiment (tests/adam_kp_e2e.rs)\n");
    w.push_str(&format!(
        "config: hidden {HIDDEN} window {WINDOW} steps {STEPS} eta {ETA} eta_out {ETA_OUT} seed {SEED} corpus abcabc-rotation\n"
    ));
    w.push_str(&format!(
        "contract: final_acc(candidate) >= final_acc(sgd) - {BASELINE_TOL} AND tail_mean(candidate) >= tail_mean(sgd) - {BASELINE_TOL}\n"
    ));
    let get = |tag: &str| runs.iter().find(|r| r.tag == tag).unwrap();
    for r in &runs {
        w.push_str(&format!(
            "\n== run {} ==\ncmd: {}\nexit {:?} timed_out {} wall_secs {:.1}\n",
            r.tag, r.cmd, r.exit, r.timed_out, r.wall_secs
        ));
        for b in &r.log.banner {
            w.push_str(&format!("banner: {b}\n"));
        }
        if let Some(td) = &r.log.train_done {
            w.push_str(&format!("{td}\n"));
        }
        if let Some(sl) = &r.log.saved_line {
            w.push_str(&format!("{sl}\n"));
        }
        w.push_str(&format!("repeat_baseline_acc {:?}\n", r.log.baseline));
        w.push_str(&format!(
            "final_acc {:?} tail_mean_{TAIL_FROM}_plus {:?} first_cross_0.9 {:?} first_cross_0.5 {:?}\n",
            r.log.points.last().map(|p| p.acc),
            tail_mean(&r.log.points),
            first_cross(&r.log.points, 0.9),
            first_cross(&r.log.points, 0.5),
        ));
        w.push_str("checkpoints(win,loss,acc):\n");
        for p in &r.log.points {
            w.push_str(&format!("{},{:.3},{:.3}\n", p.win, p.loss, p.acc));
        }
    }
    // The cross-run comparison block (the auditable verdict numbers).
    let sgd = get("sgd");
    for cand in ["adam", "adam-kp"] {
        let c = get(cand);
        w.push_str(&format!(
            "\n== verdict {cand} vs sgd ==\nfinal_acc_diff {:+.4} (>= -{BASELINE_TOL})\ntail_mean_diff {:+.4} (>= -{BASELINE_TOL})\n",
            c.log.points.last().map(|p| p.acc).unwrap_or(f32::NAN)
                - sgd.log.points.last().map(|p| p.acc).unwrap_or(f32::NAN),
            tail_mean(&c.log.points).unwrap_or(f32::NAN) - tail_mean(&sgd.log.points).unwrap_or(f32::NAN),
        ));
    }
    fs::write(&data_path, w).expect("write data file");

    // 6) the LOOSE honest contract: both optimizer arms must MATCH OR BEAT
    //    the sgd baseline within the 0.02 tolerance, on final accuracy AND
    //    tail mean. (batch_control's precedent: state the threshold up
    //    front, report all trajectories, never claim more than measured.)
    for cand in ["adam", "adam-kp"] {
        let c = get(cand);
        let final_sgd = sgd.log.points.last().map(|p| p.acc).unwrap_or(f32::NAN);
        let final_c = c.log.points.last().map(|p| p.acc).unwrap_or(f32::NAN);
        assert!(
            final_sgd.is_finite() && final_c.is_finite(),
            "{cand} vs sgd: non-finite accuracies (sgd {final_sgd}, {cand} {final_c})"
        );
        assert!(
            final_c >= final_sgd - BASELINE_TOL,
            "{cand} final acc {final_c:.3} is below the sgd baseline {final_sgd:.3} \
             minus the {BASELINE_TOL} tolerance — the {cand} arm REGRESSED on the \
             easy abcabc fixture (see {}/{} and the data file)",
            data_path.display(),
            cand
        );
        let tm_sgd = tail_mean(&sgd.log.points).unwrap_or(f32::NAN);
        let tm_c = tail_mean(&c.log.points).unwrap_or(f32::NAN);
        assert!(
            tm_c >= tm_sgd - BASELINE_TOL,
            "{cand} tail (≥{TAIL_FROM}) mean acc {tm_c:.3} is below the sgd tail \
             mean {tm_sgd:.3} minus the {BASELINE_TOL} tolerance — see the data file"
        );
    }

    // 7) mirrors under ./target (readable by this sandbox's tools; NOT part
    //    of the deliverable — the canonical artifacts are the /tmp paths).
    let mirror_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/adam_kp_mirrors");
    let _ = fs::create_dir_all(&mirror_dir);
    let mut mirror_note = String::from("mirrors written:");
    for (name, src) in [
        ("data.txt", data_path.clone()),
        ("corpus_head.txt", corpus_path.clone()),
    ] {
        let dst = mirror_dir.join(name);
        if name == "corpus_head.txt" {
            let head: Vec<u8> = text.as_bytes().iter().take(256).copied().collect();
            let _ = fs::write(&dst, &head);
        } else {
            let _ = fs::copy(&src, &dst);
        }
        mirror_note.push_str(&format!(" {}<= {}", name, src.display()));
    }
    for r in &runs {
        let dst = mirror_dir.join(format!("{}.log", r.tag));
        let _ = fs::copy(&r.log_path, &dst);
        let dst_err = mirror_dir.join(format!("{}.log.stderr", r.tag));
        let _ = fs::copy(&r.log_path.with_extension("stderr"), &dst_err);
        mirror_note.push_str(&format!(" {}.log", r.tag));
    }
    println!("[adam_kp] data file: {}", data_path.display());
    println!("[adam_kp] {}", mirror_note);
    for r in &runs {
        println!(
            "[adam_kp] log: {} (stderr: {})",
            r.log_path.display(),
            r.log_path.with_extension("stderr").display()
        );
    }
}
