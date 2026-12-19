#!/usr/bin/env bash
#
# run_experiments.sh — automates the lsnn GPU byte-trainer experiment ladder
# documented in task.md: t1 (plateau attribution) -> t2 (learn-bias confound
# gate) -> t3/t3b/t3c/t3d/t3e (living-readout escape attempts) -> t4 (the
# structural on-ramp: zero-init readout, saturation never reached) -> t4b
# (t4's pre-registered flat contingency: same command, --eta-out 0.025) ->
# t5 (the readout-bias decoupling: t4 with --eta-out 0.008 and the readout
# bias free to move at --eta-bias 0.05) -> t5b (t5's pre-registered flat
# contingency: same command, --eta-bias 0.15) -> t6 (the epsilon floor: t4 with
# --adam-eps 1e-4 vs the engine default 1e-8, floors Adam's scale-free
# null-space walk — the last zero-code lever) -> t7 (the FIRST engine
# on-ramp: t4b with --l2-wout 0.1, the decoupled WOUT weight decay — an
# AdamW-style shrink after the update, k = 0.0025/step at this dose, bounding
# the runaway readout mass) -> t8 (the t1-channel replication WITHOUT kp:
# eta-out 0.0 freezes WOUT at exactly zero by rate — no decay flag added
# — and eta-bias 0.05 grows the readout bias on the unsaturated bias-only
# logits; EXPECT the t1 loss signature 3.0-3.2; stalled-flat => the first
# genuine kp-off runtime-bug candidate) -> t9 (the dose question: t8's
# bias-only substrate re-admitting a minimal WOUT dose, --eta-out 0.0 -> 0.002
# — t8 ESCAPED_EFF proved the bias channel sound, t9 tests whether a
# weak-alive-but-bounded WOUT lets learning descend BELOW the 3.005 unigram
# attractor) -> t9alt (the mass pocket: the t5-flat substrate (eta-out
# 0.008, the t8-proven eta-bias 0.05) + SIZED --l2-wout 0.2 — per-window
# decay k_win = 0.008 x 0.2 = 1.6e-3/window bounds the Adam walk to an
# equilibrium ~600 l1 (band 300-1200), the never-tried bounded-but-present
# pocket between t8's exact zero and the t9/t5 ~2200-2860 class; the t8/t9
# lesson: drowning is mass-graded, not dose-graded) -> t9altc (the
# (B-prime)-mandated LOWER sizing point, the corrected mass-balance math —
# per-window decay k_win = 0.008 x 0.75 = 6.0e-3/window balances the measured
# ~0.91 l1/window gross Adam walk at equilibrium ~151 l1 (band [75, 300]): the
# LAST unmeasured mass region between t8 exact-zero and the drowned ~566
# pocket) -> t10 (the k-response DISCRIMINATOR probe, registered 2026-12-18
# per task.md t10 PRE-REGISTRATION: the t9altc command byte-mirrored with
# EXACTLY ONE delta --l2-wout 0.75 -> 2.0 — k_win = 0.008 x 2.0 = 1.6e-2
# per window (2.67x t9altc, 10x t9alt); per-step k 2.5e-4 far below the 0.5
# ceiling; clamp hazard eta_out/k_win = 0.5 far below CLAMP_W 8.0 so no
# t7-style pile-up expected; motivation: t9altc landed WOUT l1 553.72
# OUT-OF-BAND-HIGH (3.67x its point), killing the linear mass-balance law
# and pointing to threshold-locking near ~560 l1 — t10 tests the third k
# decade; letters (A)/(B)/(C)/(D) in task.md t10 PRE-REGISTRATION; the
# letters, not the verdict word, govern) -> t11w (the WARM-START
# discriminator, registered 2026-12-18 per task.md t11w PRE-REGISTRATION, the
# campaign ONE pre-design discriminator BEFORE any design work: the harness
# FIRST --load task — runs/t8.lsnn (the t8 end-state: the fitted unigram bias
# table OUTBIAS l1 283.05, WOUT l1 exactly 0.0, t8 final 3.032/0.158) LOADED —
# --hidden CANNOT ride along (--hidden XOR --load is enforced by the loader,
# train.rs:1288; the topology comes from the file) — with WOUT learning
# re-admitted at the t9 dose --eta-out 0.002 through --reset-rates, the
# CLI-priority rate override (stored meta rates win on --load without the
# flag — the t8-trap class: t8 stored eta 0.01 / eta_out 0.0 — and with the
# flag the explicitly passed rates REPLACE the stored values, unpassed
# eta_bias keeping its stored 0.05; the banner hyper line states the POST-merge
# effective values, so the banner reading eta_out 0.002 is the merge-success
# proof and a banner eta_out 0.000 is letter-(D) wiring/flag failure; the Adam
# moments are NOT persisted — m=v=0 at every load — so the first windows carry
# the Adam-boost transient and win-1 may sit below t8 final 3.032; the state
# resumes WARM (the saved corpus cursor resumes the ring at offset 192000) and
# warm-load metric semantics shift (the OUTBIAS drift row reads the GROWTH
# PAST the loaded table; steps_trained adds to 384000); letters
# (A)/(B)/(C)/(D) plus the honest null (A2) in task.md t11w PRE-REGISTRATION;
# REBUILD MANDATORY before the run (--reset-rates is a NEW engine flag: the
# t7 stale-binary lesson) — the letters, not the verdict word, govern) ->
# f1..f5 fallbacks (one knob changed
# per run). Raw output -> runs/<task>.log; judgement -> runs/<task>.verdict.

set -u -o pipefail

# Deliberately NO `set -e`: the trainer returning rc != 0 is experimental DATA
# (crash/kill = INCOMPLETE run) and must be recorded, not abort the ladder.
# `set -u` catches unbound/typoed variables; `pipefail` makes the tee pipeline
# below report the trainer's exit status instead of tee's.

# Deterministic number handling (printf %.3f and awk decimal comparisons must
# not depend on the user's locale, e.g. LC_NUMERIC=de_DE printing commas).
export LC_ALL=C

cd "$(dirname "$0")" || exit 1
# ^ run from the script's directory so runs/, ./test.txt, cargo fallback and
#   git rev-parse behave identically no matter where the user invokes from.

# SIGINT/SIGTERM: keep the partial log. A killed run has eval lines but no
# `train done:` line, so the verdict logic counts it INCOMPLETE — exactly the
# right signal, since an unfinished run must never fake a gate decision.
trap 'echo "interrupted — partial log kept (no train done line => run counted incomplete)"; exit 130' INT TERM

# --------------------------------------------------------------- binary selection
# Three modes, first match wins, stored as an ARRAY so both invocation forms are
# uniform:  "${cmd[@]}" train --source ...
#   1. LSNN_BIN env var        -> cmd=("$LSNN_BIN")
#   2. `lsnn` on PATH          -> cmd=(lsnn)
#   3. cargo fallback          -> cmd=(cargo run --release --quiet --)
if [ -n "${LSNN_BIN:-}" ]; then
    cmd=("$LSNN_BIN")
    bin_desc="LSNN_BIN=$LSNN_BIN"
elif command -v lsnn >/dev/null 2>&1; then
    cmd=(lsnn)
    bin_desc="lsnn (on PATH)"
else
    cmd=(cargo run --release --quiet --)
    bin_desc="cargo run --release --"
fi

# --------------------------------------------------------------- training source
# The ladder trains on test.txt (task.md rules); test.txt is NOT in the repo.
# LSNN_SOURCE overrides the path without editing the script; preflight below
# explains the two ways to fix it if the file is missing.
SRC="${LSNN_SOURCE:-corpus.txt}"

RUNS_DIR=runs
TASKS="t1 t2 t3 t3b t3c t3d t3e t4 t4b t5 t5b t6 t7 t8 t9 t9alt t9altc t10 t11w f1 f2 f3 f4 f5"   # unquoted $TASKS in `for` is intended: fixed words
mkdir -p "$RUNS_DIR" || exit 1

# t1 baseline snapshot used by the t2 gate. Initialized empty at top level so
# standalone `t2` (no t1 ever run) never touches an unbound variable under -u;
# filled by run_and_verdict t1 or loaded from runs/t1.log.
t1_final_loss=""
t1_final_acc=""

now_iso() { date -Is; }   # sortable ISO-8601 stamp for verdict provenance lines

write_usage() {
    cat <<'USAGE'
Usage: bash run_experiments.sh <task>
  <task> ∈ { t1, t2, t3, t3b, t3c, t3d, t3e, t4, t4b, t5, t5b, t6, t7, t8, t9, t9alt, t9altc, t10, t11w, f1, f2, f3, f4, f5, all, status, plan, help }
Env: LSNN_BIN (binary), LSNN_SOURCE (training file, default test.txt)
USAGE
    return 0
}

# --------------------------------------------------------------- command builders
# Each build_*() writes the fully resolved argument vector into the global array
# `task_args` (invoked later as "${cmd[@]}" "${task_args[@]}"). Flag spelling and
# validation windows come from src/main.rs: kp-decay in [0,1), adam-eps > 0,
# adam-beta2 in [0,1), noise-std >= 0, steps-per-byte in 1..=16 AND <= window.
# (Multi-line array literals are legal bash: inside ( ... ) newlines separate
# elements — every element is still individually quoted.)

build_t1() {
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 1000
        --adam on --kp on --eta 0.01 --eta-out 0.008 --seed 42 --save "$RUNS_DIR/t1.lsnn")
    return 0
}

build_t2() {
    # t2 = t1 + --learn-bias on ONLY: isolates the learn-bias confound at the
    # attractor (task.md: expect no meaningful change).
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 1000
        --adam on --kp on --learn-bias on --eta 0.01 --eta-out 0.008 --seed 42
        --save "$RUNS_DIR/t2.lsnn")
    return 0
}

build_t3() {
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.05 --autosave-k 250
        --seed 42 --save "$RUNS_DIR/t3.lsnn")
    return 0
}

build_t3b() {
    # t3b = t3 with ONLY eta-out bumped 0.05 -> 0.1 (Adam's net motion on WOUT is
    # proportional to eta_out, which was ~1e-4 of nominal before).
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.1 --autosave-k 250
        --seed 42 --save "$RUNS_DIR/t3b.lsnn")
    return 0
}

build_t3c() {
    # t3c eta-magnitude discriminator: t3 runaway at eta-out 0.05; 0.008 should
    # keep WOUT alive without runaway (only flag changed vs t3: --eta-out).
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --autosave-k 250
        --seed 42 --save "$RUNS_DIR/t3c.lsnn")
    return 0
}

build_t3d() {
    # t3d bias-learn discriminator: does learning BIAS damp the readout runaway
    # vs t3 (only flag changed vs t3: --learn-bias)?
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias on --eta 0.01 --eta-out 0.05 --autosave-k 250
        --seed 42 --save "$RUNS_DIR/t3d.lsnn")
    return 0
}

build_t3e() {
    # t3e = t3 + eta-out 0.025 (midpoint of the unmeasured 0.008..0.05 eta-out gap)
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.025 --autosave-k 250
        --seed 42 --save "$RUNS_DIR/t3e.lsnn")
    return 0
}

build_t4() {
    # t4: on-ramp, zero-init readout (saturation never reached). Same shape
    # as t3 with eta-out at the low end (0.008, t3c's alive-readout rate) —
    # the fresh WOUT starts at zero, so the saturated-softmax dead zone is
    # never reached by construction.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero
        --seed 42 --save "$RUNS_DIR/t4.lsnn")
    return 0
}

build_t4b() {
    # t4b: t4's PRE-REGISTERED flat contingency — the same t4 command (zero-init
    # readout on-ramp; t4 recorded STALLED flat: 4.664/0.075, escape 0/6, stall
    # floor ~4.5) with ONLY --eta-out raised 0.008 -> 0.025 (task.md: "t4b = same
    # command with --eta-out 0.025 if t4 comes out flat": higher growth rate from
    # the same zero start; same seed, same steps, same data, same output
    # conventions). Expect: start identical to t4 — win-1 loss ~5.4-5.6 (near
    # ln 256 = 5.545), unsaturated by construction. Question: does eta-out 0.025
    # produce SUSTAINED escape (loss clearly below the ~4.5 stall floor, e.g.
    # toward 3.9 and lower, with acc rising) or another flat stall? Flat again
    # (0/6 sustained hits) => move to the remaining on-ramp candidates per
    # task.md: L2/decay on WOUT, temperature/clamp.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.025 --init-wout zero
        --seed 42 --save "$RUNS_DIR/t4b.lsnn")
    return 0
}

build_t5() {
    # t5: the readout-bias DECOUPLING — the t4 command (weak-but-alive WOUT:
    # eta-out 0.008, zero init) with the readout bias free to move at its OWN
    # healthy rate --eta-bias 0.05 (~6x t4's 0.008; t2's BIAS l1 ~175 under
    # kp annihilation came from the same bias-only pathway). The bias is NOT
    # part of the 1024x256 WOUT saturation problem, and the WOUT dose seesaw
    # (0.008 idle-weak vs 0.025 runaway) has no learning window — so the one
    # lever that can fit the 3.005 unigram plateau WHILE the readout stays
    # alive is bias-only learning (the flag is train-only per main.rs; the
    # drift block's readout-bias row prints under its renamed OUTBIAS label).
    # Gate: the same sustained 4-of-last-6 escape rule as t4/t4b (verdict
    # auto-classifies ESCAPED/STALLED). Contingencies in task.md: flat ~4.6-5
    # => eta-bias insufficient (t5b at 0.15, registered only after t5's
    # verdict); runaway 11-21 => bias dose too high — WOUT-axis on-ramps next.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05
        --init-wout zero
        --seed 42 --save "$RUNS_DIR/t5.lsnn")
    return 0
}

build_t5b() {
    # t5b: t5's PRE-REGISTERED flat contingency — the same t5 command (readout-bias
    # decoupling; t5 recorded STALLED flat: 4.498/0.075, escape 0/6, stall floor
    # ~4.5) with ONLY --eta-bias raised 0.05 -> 0.15 (task.md 2026-12-17: "t5b =
    # same command with --eta-bias 0.15": readout-bias dose 0.15, 3x t5's 0.05,
    # at the weak-but-alive WOUT rate eta-out 0.008; same seed, same steps, same
    # data, same output conventions). The bias is NOT part of the 1024x256 WOUT
    # saturation problem and the WOUT dose seesaw has no learning window — so the
    # one lever that can fit the 3.005 unigram plateau WHILE the readout stays
    # alive remains bias-only learning (the flag is train-only per main.rs; the
    # drift block's readout-bias row prints under its renamed OUTBIAS label).
    # Gate: the same sustained 4-of-last-6 escape rule as t4/t4b/t5 (verdict
    # auto-classifies ESCAPED/STALLED). Contingencies per task.md: flat ~4.6-5
    # => the eta-bias axis is closed at the tested doses (0.05, 0.15) — fall
    # back to the kp-decay-0 / adam-eps 1e-4 / adam-beta2 0.99 / steps-per-byte
    # 3 / noise-std 0.01 fallbacks; runaway 11-21 => bias dose too high —
    # search between 0.05 and 0.15.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.15
        --init-wout zero
        --seed 42 --save "$RUNS_DIR/t5b.lsnn")
    return 0
}

build_t6() {
    # t6: t4's paired CONTROL — the identical t4 command (zero-init readout
    # on-ramp; 12 runs t1..t5b all STALLED) with ONLY --adam-eps raised
    # (engine default epsilon 1e-8, src/main.rs:721; t6 uses 1e-4 — the
    # task.md fallback dose, the last zero-code lever). Mechanism: the kp-off
    # family shows Adam's scale-free per-coordinate updates walking the WOUT
    # null-space on tiny gradients (t4b replicates t3e's saturation mass from
    # a different init); flooring the denominator shrinks tiny-coordinate
    # steps — suppressing the walk while real-gradient learning stays
    # intact. Same seed, same steps, same data, same output conventions.
    # Gate: the same sustained 4-of-last-6 escape rule as t4/t4b/t5/t5b
    # (verdict auto-classifies ESCAPED/STALLED). Contingencies per task.md:
    # flat + WOUT |w| << t4 => walk-suppression confirmed, eps axis closed;
    # flat + |w| ~= t4 => eps inert at this scale, axis closed; sustained
    # escape => FIRST zero-code escape — eps dose-response next (t6b 1e-5,
    # t6c 1e-3) with --eta-bias recombined on top; loss 11-21 => anomaly —
    # full log analysis before any next move.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --init-wout zero
        --adam-eps 1e-4
        --seed 42 --save "$RUNS_DIR/t6.lsnn")
    return 0
}

build_t7() {
    # t7: the first engine ON-RAMP with a verified feature — the t4b command
    # (zero-init readout on-ramp at eta-out 0.025; t4b recorded STALLED in the
    # t3-family 11-21 runaway band: 15.313/0.068, escape 0/6, WOUT l1 6086 ≈
    # t3e's 6034 — the dose's saturated mass walk) with ONLY --l2-wout 0.1
    # added (the decoupled WOUT weight decay — src/gpu.rs:454-467 and
    # shaders.wgsl reduce_out:1102; the former adam_pad1 uniform word, the
    # uniform stays 96 B via the compile-time assert; verified by 287
    # passing tests (re-measured 2026-12-19 audit run) incl. T40
    # t40_l2_wout_decoupled_decay_rig_and_engine). Mechanism:
    # reduce_out multiplies WOUT by (1 - k) AFTER the Adam update (OUTSIDE
    # the moment math), WOUT ONLY, where k = clamp(eta_out * l2_wout, 0,
    # 0.5) = 0.0025/step ⇒ half-life ≈ 277 steps; per-step WOUT growth from
    # the t3e family ≈ 2 l1 ⇒ crude equilibrium projection WOUT l1 ≈ 800-1000
    # (vs saturated ~6034, vs t4's null-walk 2605). Same seed, same steps,
    # same data, same output conventions. Gate: the same sustained
    # 4-of-last-6 escape rule as t4/t4b/t5/t5b/t6 (verdict auto-classifies
    # ESCAPED/STALLED). Contingencies per task.md: ESCAPED => the FIRST
    # engine-on-ramp escape — l2-wout dose-response ladder next (t7b 0.5,
    # t7c 0.02) with --eta-bias recombined; flat + WOUT l1 near the
    # projection => readout bounded but not escaping: recombine --eta-bias
    # or raise eta-out under decay; flat + WOUT l1 >> 1500 => decay inert
    # under Adam growth — audit reduce_out before any next dose; loss 11-21
    # WITH mass bounded => anomaly — full log analysis first.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.025 --init-wout zero
        --l2-wout 0.1
        --seed 42 --save "$RUNS_DIR/t7.lsnn")
    return 0
}

build_t8() {
    # t8: the (D)-mandated review's prediction test (2026-12-18) — replicate
    # t1's channel WITHOUT kp. The review decoded t1 (the only loss ~3.2 run
    # in the whole ledger, 3.240/0.144): with kp ON, kp actively ANNIHILATED
    # WOUT every window (init drift WOUT rel_l1 1.0123 = full sweep plus ~1%
    # overshoot, runs/t1.log:60) leaving SOFTMAX LOGITS UNSATURATED, so the
    # always-on readout bias could fit the unigram table (BIAS l1 174.4896 =
    # the empirical frequency table at the per-window rate 0.008,
    # runs/t1.log:61); final 3.240/0.144 (runs/t1.log:56). The kp-off flat
    # family instead stalls because ~one-effective-step of WOUT mass (the
    # Adam scale-free null-space walk; t5: WOUT l1 2855.8 at eta-out 0.008)
    # drowns the bias-gradient SNR and freezes the bias growth at ~win 225
    # (per-window drift 0.0000; t5 OUTBIAS 7.3479 at eta-bias 0.05 runs/t5.log:142,
    # t5b 23.1433 at 0.15 runs/t5b.log:142 — dose-linear mass, same freeze).
    # t8 is t5's command with EXACTLY ONE delta: --eta-out 0.008 -> 0.0
    # (a LEGITIMATE off switch, validated finite >= 0, src/main.rs:1000-1002
    # "0 = a legitimate off switch for the readout-bias learning") — WOUT is
    # then frozen at EXACTLY zero BY RATE (no --l2-wout decay flag added:
    # rate 0 means the Adam step is exactly zero, not a decayed walk). With
    # WOUT at 0 the logits stay bias-only and unsaturated, so the bias
    # gradient keeps its clean signal and should grow WITHOUT the ~win-225
    # freeze toward the t1 scale (~100-200 l1) and fit the unigram table.
    # Predicted signature (t1 without kp): win-1 ~5.5 (unsaturated zero-init
    # start), WOUT l1 ~0 every window, OUTBIAS growing continuously, loss
    # descending to 3.0-3.2, acc ~0.14-0.19, NO 11-21 band. Verdict gate:
    # rides the standard gate_escape family (4-of-last-6 with loss < 2.7 or
    # acc > 0.20) like every t3+ descendant — ADVISORY NOTE: this
    # pre-registration's success criterion (loss in [3.0,3.3] with OUTBIAS
    # >= 50 and growing, the t1 signature without kp) is WRITTEN ON TOP of
    # the verdict word in task.md, because a final ~3.1/acc ~0.15 run may
    # legitimately print STALLED under the literal 4-of-6 thresholds.
    # Same seed, same steps, same data, same output conventions. Full
    # contingencies per task.md t8 PRE-REGISTRATION.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.0 --eta-bias 0.05
        --init-wout zero
        --seed 42 --save "$RUNS_DIR/t8.lsnn")
    return 0
}

build_t9() {
    # t9: dose 0.002 = weak-alive WOUT on the t8 bias-only substrate — tests
    # whether an unsaturated-but-present WOUT lets learning descend below the
    # 3.005 unigram attractor; t8 proved the bias channel sound, t9 re-admits
    # a minimal WOUT dose. The campaign lesson chain: t5/t5b showed a healthy
    # readout bias CANNOT pull the loss below the 3.587-3.907 flat floor while
    # WOUT holds ~one effective step of null-space mass (the one-step-event
    # finding; t5 OUTBIAS froze-by-mass at 7.3479); t8 ESCAPED_EFF showed the
    # SAME bias channel at the SAME eta-bias 0.05 reaching the 3.005-3.2
    # unigram attractor with OUTBIAS 283.05 grown continuously when WOUT is
    # exactly zero BY RATE. t9 is t8's command with EXACTLY ONE delta:
    # --eta-out 0.0 -> 0.002 (a validated rate: finite >= 0 accepted,
    # src/main.rs:1000-1002; dose 0.002 = 2.5x t4/t5's 0.0008-per-window Adam
    # step — the flat-family dose that never saturated AND never learned, now
    # laid under the anchored bias-only substrate instead of the naked one).
    # THE QUESTION (task.md t9 PRE-REGISTRATION): is WOUT at 0.002-dose
    # unsaturated-but-USEFUL (learning descends BELOW the 3.005 unigram
    # attractor: WOUT supplies real sequence gradient while the bias anchor
    # holds the frequency table) or does ANY WOUT activity re-drown the bias
    # gradient SNR (t5/t4 freeze)? Verdict gate: rides the standard
    # gate_escape family (4-of-last-6 with loss < 2.7 or acc > 0.20) like
    # every t3+ descendant — ADVISORY NOTE: a final ~2.8-2.9 may still print
    # STALLED under the literal 4-of-6 thresholds; the pre-registered
    # ESCAPED_LEARNING criterion (final loss < 2.9, task.md) is WRITTEN ON
    # TOP of the verdict word in task.md, verdict file recorded as-is.
    # Same seed, same steps, same data, same output conventions. Full
    # contingencies per task.md t9 PRE-REGISTRATION.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.002 --eta-bias 0.05
        --init-wout zero
        --seed 42 --save "$RUNS_DIR/t9.lsnn")
    return 0
}

build_t9alt() {
    # t9alt: the MASS POCKET — the t5 command (weak-but-alive WOUT: eta-out
    # 0.008, zero init, the readout bias free to move at its OWN healthy rate
    # --eta-bias 0.05, the t8-proven eta-bias; the drift block's readout-bias
    # row prints under its renamed OUTBIAS label) with EXACTLY ONE mechanism
    # delta: --l2-wout 0.2, the decoupled WOUT weight decay (the t7 lesson
    # inverted onto the flat substrate: decay BOUNDS the mass that dose alone
    # left free). The t9 RESULT (task.md t9 RESULT) settled the campaign
    # lesson in MASS terms: dose 0.002 is 4x BELOW t5's 0.008 yet the WOUT
    # mass landed in the same ~2200-2860 l1 class (2194.9 vs t5's 2855.8) and
    # OUTBIAS capped in the same intermediate band (15.10 vs 7.35) — drowning
    # is graded by PRESENT WOUT mass, not dose; dose-linear mass projections
    # are dead; only the exact-zero WOUT substrate (t8) leaves the bias
    # channel clean. Sizing: per-window decay k_win = clamp(eta_out x
    # l2_wout) = 0.008 x 0.2 = 1.6e-3/window balances the Adam-walk growth
    # (measured 0.7-2.0 l1/window: t9 2194.9/3000, t5 2855.8/3000) at an
    # equilibrium mass ~= 600 l1, declared factor-2 band 300-1200 (growth
    # uncertainty dominates) — the never-tried bounded-but-present pocket
    # between t8's exact zero and the t9/t5 ~2200-2860 class. Gate: the same
    # sustained 4-of-last-6 escape rule as t4/t4b/t5 (verdict
    # auto-classifies ESCAPED/STALLED). Clamp-hazard check (the t7 lesson):
    # eta_out/k_win = 5.0 < CLAMP_W 8.0 — only a 1.6x margin, a DECLARED
    # WATCH ITEM: any coordinate pile-up at the W-magnitude clamp ceiling =>
    # decay-geometry audit BEFORE interpreting loss (t7: decay bounds mass,
    # not per-coordinate damage). Contingencies in task.md t9alt
    # PRE-REGISTRATION (letters A/B/B-prime/C/D). Same seed, same steps, same
    # data, same output conventions.
    # PRE-REGISTRATIONS in task.md: t9alt (the mass pocket, 2026-12-18); t9altc
    # PRE-REGISTRATION (2026-12-18) — the (B-prime)-mandated lower sizing point,
    # the LAST unmeasured mass region on the ladder {0 (t8), ~151 (t9altc), ~566
    # (t9alt), 2200-2900 (t9/t5)}. t9altc carries the CORRECTED mass-balance
    # math: per-window decay k_win = eta_out x l2_wout = 0.008 x 0.75 =
    # 6.0e-3/window; per-window gross Adam-walk growth g ~= 0.91 l1/window
    # (t9alt-implied: WOUT l1 566.37 x k_win 1.6e-3 = 0.906; direct same-dose
    # observations at eta-out 0.008: t5 = 0.952, t9 = 0.732 — dose-dependence
    # weak, the walk is NOT dose-linear); equilibrium mass* = g / k_win ~= 151
    # l1, declared factor-2 band [75, 300].
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05
        --init-wout zero
        --l2-wout 0.2
        --seed 42 --save "$RUNS_DIR/t9alt.lsnn")
    return 0
}

build_t9altc() {
    # t9altc: the (B-prime)-mandated LOWER SIZING — a byte-mirror of
    # build_t9alt with EXACTLY TWO deltas: (1) --l2-wout 0.2 -> 0.75
    # (the CORRECTED sizing math, see below), (2) output names t9alt ->
    # t9altc (log, savefile, verdict). Registered 2026-12-18 per the
    # t9altc PRE-REGISTRATION cite directly above: the (B-prime)-mandated lower
    # sizing, the LAST unmeasured mass region {0 < m < 566} after t9alt
    # landed 566.3669 (94 pct of point, in-band) and read OUTBIAS l1
    # 10.1995 <= the 15.1 pocket threshold — the approx-600 pocket also
    # drowns the readout-bias channel.
    # CORRECTED MASS-BALANCE SIZING LAW (mass terms; validated by t9alt at
    # 94 pct of point): per-window gross Adam-walk growth g ~= 0.91
    # l1/window (t9alt-implied: 566.37 x 1.6e-3 = 0.906; direct same-dose
    # observations: t5 0.952, t9 0.732 — dose-dependence weak, Adam-walk is
    # not dose-linear). Per-window decay k_win = eta_out x l2_wout = 0.008
    # x 0.75 = 6.0e-3. Equilibrium mass* = g / k_win ~= 151 l1. Registered
    # band [75, 300] (factor-2, declared growth-uncertainty). NOTE: the
    # interim sketch "--l2-wout 0.05 -> equilibrium ~150 l1" (the post-t9alt
    # notes) was ARITHMETICALLY WRONG — k_win 4e-4 would target mass*
    # ~1750-5000 (the drowning class); superseded by the corrected math,
    # mirroring the t9alt-wave 0.5->0.2 reconciliation.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05
        --init-wout zero
        --l2-wout 0.75
        --seed 42 --save "$RUNS_DIR/t9altc.lsnn")
    return 0
}

build_t10() {
    # t10: the k-response DISCRIMINATOR probe — a byte-mirror of build_t9altc
    # with EXACTLY ONE delta: --l2-wout 0.75 -> 2.0 (and the artifact names
    # t9altc -> t10: the log, the lsnn savefile, and the verdict). Registered
    # 2026-12-18 per the task.md t10 PRE-REGISTRATION: the third k decade
    # question — does the WOUT equilibrium respond to k at all (the linear
    # mass-balance sizing law is DEAD per the t9altc RESULT: mass* = g/k_win
    # k-insensitive over [1.6e-3, 6e-3], threshold-locking operative), or is
    # the equilibrium locked near the channel-drowning threshold ~560 l1.
    # k values: k_win = eta_out x l2_wout = 0.008 x 2.0 = 1.6e-2/window —
    # 2.67x t9altc, 10x t9alt; per-step k 2.5e-4 far below the 0.5 ceiling;
    # clamp hazard eta_out/k_win = 0.5 far below CLAMP_W 8.0 (16x inside the
    # bound — the t7 lesson, no pile-up expected).
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008 --eta-bias 0.05
        --init-wout zero
        --l2-wout 2.0
        --seed 42 --save "$RUNS_DIR/t10.lsnn")
    return 0
}

build_t11w() {
    # t11w: the WARM-START discriminator (2026-12-18 register, riding the
    # t10 RESULT NEXT) — the campaign ONE pre-design discriminator BEFORE
    # any design work, and the harness FIRST --load task. base = the saved
    # runs/t8.lsnn artifact (MUST already exist: it is the savefile the t8
    # ESCAPED_EFF run wrote, runs/t8.log:145), NOT a fresh --hidden build:
    # the file carries the fitted unigram bias table (OUTBIAS l1 283.05,
    # runs/t8.log:142), WOUT l1 exactly 0.0 (runs/t8.log:141), t8 final
    # 3.032/0.158 (runs/t8.log:136-137) and meta steps_trained 192000
    # (runs/t8.log:145). The
    # loader enforces --hidden XOR --load (train.rs:1288), so --hidden is
    # DROPPED — the topology (1024,1024) comes from the file; --init-wout
    # is a no-op on load (train.rs:1395: let _ = wout_init) and is
    # dropped too (a loaded model keeps its file WOUT — exactly zero):
    # the ONLY mechanism delta vs the cold t9 dose test is the substrate.
    # The t8 file stores eta 0.01 / eta_out 0.0 (runs/t8.log:8) — stored
    # meta rates WIN on --load (the t8-trap class: without the override
    # the CLI eta-out 0.002 is silently ignored and the run would quietly
    # continue the bias-only regime) — so the rate override --reset-rates
    # is REQUIRED for eta-out 0.002: it replaces the stored eta_out AND
    # eta with the CLI values, while unpassed rates keep stored values
    # (eta_bias keeps its stored 0.05 — re-passing it is harmless but
    # redundant). The banner hyper line states the POST-merge effective
    # values (load_or_build_model, the train.rs merge, runs BEFORE the
    # meta0 snapshot and print_banner), so the banner reading
    # `eta_out 0.002` + `eta 0.01` IS the merge-success proof; a banner
    # reading eta_out 0.000 (or 0.008) is the wiring/flag failure letter
    # (D) in task.md — abort interpretation. The Adam moments are NOT
    # persisted (m = v = 0 at every load) => the first post-load windows
    # carry the Adam-boost transient (bias-corrected full-size steps
    # while v rebuilds) and win-1 MAY sit BELOW t8 final 3.032 — the t9
    # win-1 4.637-against-5.5 precedent calibrates that a first-window
    # miss can sit ~0.9 below its family anchor; judge the trajectory.
    # The state resumes WARM (passed no --state: the default is keep, the
    # loader strips state only under --state off) and the saved corpus
    # cursor (192000; corpus length 1357 matches) resumes the ring at
    # offset 192000 (print `train: resuming at corpus offset 192000 (warm
    # start)`); warm-load metric semantics: init-drift reference = the
    # model AS LOADED (the OUTBIAS row reads the GROWTH PAST the fitted
    # table — compare the row to t9/t10 caps, NOT to 283.05) and
    # steps_trained accumulates (base 192000 + 192000 added = 384000),
    # while the train-done line counts THIS session (windows 3000, bytes
    # 192000) and the final-loss line aggregates the same session.
    # Letters (A)/(B)/(C)/(D) + the honest null (A2) in task.md t11w
    # PRE-REGISTRATION. Verdict gate: rides the standard gate_escape
    # family like every t3+ descendant (4-of-last-6 with loss < 2.7 or
    # acc > 0.20); the letters, not the verdict word, govern.
    # REBUILD MANDATORY (--reset-rates is a new engine flag: the t7
    # lesson): cargo build --release, then
    # LSNN_BIN="$(pwd)/target/release/lsnn" bash run_experiments.sh t11w.
    task_args=(train --load "$RUNS_DIR/t8.lsnn" --source "$SRC" --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.002 --eta-bias 0.05
        --reset-rates
        --seed 42 --save "$RUNS_DIR/t11w.lsnn")
    return 0
}

# Fallbacks f1..f5 = t3 base with EXACTLY ONE change each (task.md rule 2: one
# knob at a time — with two knobs moved, a difference between logs is not
# attributable to anything).

build_f1() {
    # f1: kp ON with decay 0 — feedback alignment WITHOUT the annihilating
    # multiplicative decay. kp-decay 0 is legal (rule: in [0,1)).
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp on --kp-decay 0 --learn-bias off --eta 0.01 --eta-out 0.05
        --autosave-k 250 --seed 42 --save "$RUNS_DIR/f1.lsnn")
    return 0
}

build_f2() {
    # f2: larger Adam epsilon — eps 1e-8 can underflow near-zero WOUT gradients;
    # a bigger eps floor keeps tiny-gradient steps alive.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.05 --adam-eps 1e-4
        --autosave-k 250 --seed 42 --save "$RUNS_DIR/f2.lsnn")
    return 0
}

build_f3() {
    # f3: lower Adam beta2 — shorter second-moment memory lets eta_out move WOUT
    # sooner after the readout spent epochs nearly motionless.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.05 --adam-beta2 0.99
        --autosave-k 250 --seed 42 --save "$RUNS_DIR/f3.lsnn")
    return 0
}

build_f4() {
    # f4: hold each byte 3 steps (legal: steps-per-byte in 1..=16 and 3 <= window
    # 64) — changes effective simulation steps per token per gradient update.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.05 --steps-per-byte 3
        --autosave-k 250 --seed 42 --save "$RUNS_DIR/f4.lsnn")
    return 0
}

build_f5() {
    # f5: small current noise (batch-1 only per task.md — the noise field is
    # shared across stream rows). noise-std >= 0 is the validation window.
    task_args=(train --source "$SRC" --hidden 1024,1024 --window 64 --batch 1 --steps 3000
        --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.05 --noise-std 0.01
        --autosave-k 250 --seed 42 --save "$RUNS_DIR/f5.lsnn")
    return 0
}

build_all() {
    # `all` is a chain, not a single run; shown by `plan` as a description only.
    task_args=()
    return 0
}

# --------------------------------------------------------------- running one task

append_provenance() {
    # $1 = log path. Header goes in FIRST, the streamed run is appended after
    # (tee -a), so even a killed run keeps its full provenance at the top.
    # git is optional: outside a repo rev-parse fails -> "unknown" (guarded).
    local logp="$1" a rev
    rev="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    {
        printf '# command:'
        for a in "${cmd[@]}" "${task_args[@]}"; do printf ' %s' "$a"; done
        printf '\n'
        printf '# started: %s\n' "$(now_iso)"
        printf '# git: %s\n' "$rev"
    } >> "$logp"
    return 0
}

run_task() {
    # Sets/uses globals: task, task_args (via build_*), run_status, launch_fail.
    task="$1"
    local logpath="$RUNS_DIR/$task.log"

    build_"$task"

    # Preflight: no point launching into a missing training file. test.txt is not
    # in the repo, so say so and name BOTH remedies (local copy / LSNN_SOURCE).
    if [ ! -f "$SRC" ]; then
        echo "error: training source '$SRC' does not exist." >&2
        echo "  test.txt is not in this repository; either place a test.txt next to the script," >&2
        echo "  or point the ladder at your copy:  LSNN_SOURCE=/path/to/test.txt bash run_experiments.sh $task" >&2
        exit 1
    fi

    # Rotate the previous attempt so re-running a task never destroys evidence.
    if [ -f "$logpath" ]; then
        mv -f "$logpath" "$logpath.prev"
    fi

    append_provenance "$logpath"

    echo "[run_experiments] $task: launching with ${bin_desc}"
    "${cmd[@]}" "${task_args[@]}" 2>&1 | tee -a "$logpath"
    run_status=$?   # captured IMMEDIATELY: with pipefail, $? is the trainer's rc
    # 126/127 -> could not launch the binary at all (not a training outcome);
    # every other nonzero rc is DATA: the run started and crashed/was killed.
    if [ "$run_status" -eq 126 ] || [ "$run_status" -eq 127 ]; then
        launch_fail=1
    else
        launch_fail=0
    fi
    return 0
}

# --------------------------------------------------------------- metrics extraction
#
# Fixed field positions (whitespace-split, awk fields are 1-based) — anchors from
# the real logs output.txt / output2.txt / output3.txt:
#
#   eval line (every 25 windows):
#     win 3000 loss 4.913 acc 0.062 drift L1 0.0000
#     $1=win $2=<win#> $3=loss $4=<loss> $5=acc $6=<acc> $7=drift $8=L1 $9=<drift>
#
#   terminal summary (unconditional on a completed run; its ABSENCE means the
#   run was killed/truncated):
#     train done: windows 3000 bytes 192000 final loss 4.573 final acc 0.074
#     $1=train $2=done: $3=windows $4=<N> $5=bytes $6=<N> $7=final $8=loss
#     $9=<loss> $10=final $11=acc $12=<acc>
#
#   drift attribution (end of every completed run):
#     init drift WOUT: l1 2542.1721 rel_l1 0.2748
#     $1=init $2=drift $3=WOUT: $4=l1 $5=<l1> $6=rel_l1 $7=<rel_l1>
#     W:/WOUT: carry a numeric $7 (rel_l1 value); OUTBIAS/IBIAS carry "n/a"
#     there (the train.rs drift labels; historical logs print the old
#     "BIAS"/"HBIAS" spellings — those log lines were never rewritten).
#     NOTE: rel_l1's VALUE is field 7 — $5 is the raw l1 (e.g. thousands), which
#     would be meaningless against the rel_l1 gate thresholds (corrected
#     2026-12-16: PASS band rel_l1 in [0.8, 1.5], refutation rel_l1 <= 0.3).
#
completed_run() {
    # Completed iff a terminal `train done:` summary exists. grep rc 2 (unreadable
    # file) also means "not completed", which is what every caller wants.
    grep -q '^train done:' "$1" 2>/dev/null
}

extract_final_loss() {
    # $9 = loss on the LAST `train done:` line; empty output when none present.
    awk '/^train done:/ { x=$9; f=1 } END { if (f) print x }' "$1" 2>/dev/null
    return 0
}

extract_final_acc() {
    # $12 = acc on the LAST `train done:` line.
    awk '/^train done:/ { x=$12; f=1 } END { if (f) print x }' "$1" 2>/dev/null
    return 0
}

extract_last_eval() {
    # Regex demands "win <digits> " so header/summary lines can never match.
    grep '^win [0-9][0-9]* ' "$1" 2>/dev/null | tail -n 1
    return 0
}

extract_loss_hits() {
    # SUSTAINED-escape detector, loss side: how many of the LAST 6 eval lines
    # have loss < 2.7 ($4). Why sustained: a known-dead run printed ONE lone
    # `acc 0.203` spike at win 425 while parked on the plateau — single-line
    # threshold hits lie. 6 evals = 600 windows (evals are every 25 windows);
    # >= 4 of 6 guards against single-window flukes and still fires promptly on
    # a genuine escape. val[] is densely indexed 0..N-1, so the END loop never
    # reads an unset key.
    awk '/^win [0-9][0-9]* / { val[N++] = $4 } END { k = N - 6; if (k < 0) k = 0; c = 0; for (i = k; i < N; i++) if (val[i] + 0 < 2.7) c++; print c }' "$1" 2>/dev/null
    return 0
}

extract_acc_hits() {
    # SUSTAINED-escape detector, acc side: last 6 eval lines with $6 (acc) > 0.20.
    awk '/^win [0-9][0-9]* / { val[N++] = $6 } END { k = N - 6; if (k < 0) k = 0; c = 0; for (i = k; i < N; i++) if (val[i] + 0 > 0.20) c++; print c }' "$1" 2>/dev/null
    return 0
}

escaped_run() {
    # ESCAPED iff EITHER criterion is individually sustained over the last 6 evals.
    # The two counts are deliberately never mixed: 3 loss hits + 3 acc hits is NOT
    # an escape — each axis must independently clear its own threshold.
    local lh ah
    [ -f "$1" ] || return 1
    lh="$(extract_loss_hits "$1")"
    ah="$(extract_acc_hits "$1")"
    [ -n "$lh" ] || lh=0   # robust against a failed awk (should not happen)
    [ -n "$ah" ] || ah=0
    [ "$lh" -ge 4 ] || [ "$ah" -ge 4 ]
}

extract_wout_rel() {
    # $7 = rel_l1 value on the LAST `init drift WOUT:` line (field map above).
    awk '/^init drift WOUT:/ { x=$7; f=1 } END { if (f) print x }' "$1" 2>/dev/null
    return 0
}

extract_w_rel() {
    # $7 = rel_l1 value on the LAST `init drift W:` line. Anchored on "^init drift W:"
    # which cannot match "init drift WOUT:" (third field differs: "W:" vs "WOUT:").
    awk '/^init drift W:/ { x=$7; f=1 } END { if (f) print x }' "$1" 2>/dev/null
    return 0
}

# --------------------------------------------------------------- verdict files

verdict_status_word() {
    case "$1" in
        PASS_PROVEN|PASS|CONFOUND|ESCAPED|STALLED|ATTRIBUTION_FAIL|AMBIGUOUS|INCOMPLETE|LAUNCH_FAIL)
            return 0 ;;
    esac
    return 1
}

write_verdict() {
    # $1 = status word, $2 = task, rest = metric lines. The FIRST line of every
    # .verdict file is the bare status word (`status` parsing depends on it), and
    # the file is written even when the launch itself failed (LAUNCH_FAIL).
    local v="$1" t="$2"
    shift 2
    if verdict_status_word "$v"; then
        {
            printf '%s\n' "$v"
            printf '# finished: %s\n' "$(now_iso)"
            printf '%s\n' "$@"
        } > "$RUNS_DIR/$t.verdict"
    else
        # Defensive: never write a non-contract word — fall back to INCOMPLETE.
        printf 'internal error: refusing to write invalid verdict word "%s" for %s\n' "$v" "$t" >&2
        {
            printf 'INCOMPLETE\n'
            printf '# finished: %s\n' "$(now_iso)"
        } > "$RUNS_DIR/$t.verdict"
    fi
    return 0
}

# --------------------------------------------------------------- gates

load_t1_baseline() {
    # The t2 gate compares t2 against t1's final numbers. In `all` mode the
    # snapshot is seconds old (set by run_and_verdict t1); a standalone `t2`
    # instead falls back to runs/t1.log. The in-memory snapshot wins.
    [ -n "${t1_final_loss:-}" ] && [ -n "${t1_final_acc:-}" ] && return 0
    if [ -f "$RUNS_DIR/t1.log" ] && completed_run "$RUNS_DIR/t1.log"; then
        t1_final_loss="$(extract_final_loss "$RUNS_DIR/t1.log")"
        t1_final_acc="$(extract_final_acc "$RUNS_DIR/t1.log")"
    fi
    return 0
}

gate_t1() {
    # t1 thresholds (task.md T1): the kp run must reproduce the ORDER-0 attractor —
    #   final loss in [2.75, 3.35]  ~= entropy H1 = 3.005 +/- 0.35. BOTH bounds
    #     matter: too LOW means it learned real structure and "convergence" was
    #     not mere readout deletion; too HIGH means kp broke the model outright.
    #   final acc in [0.10, 0.22]   = around the unigram argmax (baseline 0.158).
    # WOUT rel_l1 semantics (CALIBRATION CORRECTED 2026-12-16 after run t1):
    #   rel_l1 = ||final - init||_1 / ||init||_1 is measured against the PINNED
    #   init, so kp ANNIHILATING the readout (its ~x0.938-per-window multiplicative
    #   decay sweeps WOUT to zero) drives rel_l1 -> 1.0: the whole init norm is
    #   swept away (t1: 1.0123 = full sweep plus a ~1% overshoot past zero). A
    #   readout PINNED near its init would instead give rel_l1 ~ 0. The old gate
    #   had this backwards (it demanded rel_l1 <= 0.05 for PASS and called
    #   rel_l1 >= 0.15 a refutation); in-band + rel_l1 ~ 1.0 PROVES the mechanism.
    # Classification: decide IN-BAND first (loss AND acc inside the attractor
    #   band; same thresholds as before), then read the drift evidence:
    #   PASS_PROVEN       in-band AND 0.8 <= rel_l1 <= 1.5 — WOUT swept to ~zero
    #                     = annihilated = kp-decay mechanism PROVEN.
    #   ATTRIBUTION_FAIL  in-band AND rel_l1 <= 0.3 — attractor reached while the
    #                     readout is still near its init: kp-decay annihilation
    #                     is REFUTED (some other mechanism made the unigram plateau).
    #   AMBIGUOUS         everything else — out-of-band run (uninterpretable
    #                     either way) or rel_l1 in the grey zones 0.3-0.8 / > 1.5.
    local logp="$RUNS_DIR/$task.log" fl fa
    if [ "$launch_fail" -eq 1 ]; then
        t1_verdict="LAUNCH_FAIL"
    elif [ "$run_status" -ne 0 ] || ! completed_run "$logp"; then
        t1_verdict="INCOMPLETE"
    else
        fl="$(extract_final_loss "$logp")"
        fa="$(extract_final_acc "$logp")"
        if [ -z "$fl" ] || [ -z "$fa" ]; then
            t1_verdict="INCOMPLETE"   # completed flag but unreadable summary: fail safe
        elif [ -z "$wout_rel" ] || [ "$wout_rel" = "n/a" ]; then
            t1_verdict="AMBIGUOUS"    # rel_l1 unextractable: cannot prove OR refute
        else
            # Decide IN-BAND first (same loss/acc bounds as before): the WOUT
            # drift is only attribution evidence when the run actually sits on
            # the order-0 attractor. Fail-safe: anything uncomputable falls to
            # AMBIGUOUS below.
            if awk -v l="$fl" -v a="$fa" 'BEGIN { exit !((l+0 <= 3.35) && (l+0 >= 2.75) && (a+0 >= 0.10) && (a+0 <= 0.22)) }'; then
                if awk -v w="$wout_rel" 'BEGIN { exit !((w+0 >= 0.8) && (w+0 <= 1.5)) }'; then
                    t1_verdict="PASS_PROVEN"      # rel_l1 ~1.0: WOUT swept to ~zero = annihilated = proven
                elif awk -v w="$wout_rel" 'BEGIN { exit !(w+0 <= 0.3) }'; then
                    t1_verdict="ATTRIBUTION_FAIL" # in-band yet readout near init: kp-annihilation refuted
                else
                    t1_verdict="AMBIGUOUS"        # grey zones: 0.3 < rel_l1 < 0.8 (or > 1.5)
                fi
            else
                t1_verdict="AMBIGUOUS"            # out-of-band run: no attribution evidence either way
            fi
        fi
    fi
    return 0
}

gate_t2() {
    # t2 thresholds (task.md T2): learn-bias must move NOTHING at the attractor —
    # |delta loss| <= 0.15 and |delta acc| <= 0.03. A bigger delta means learn-bias
    # is entangled with the result and every later comparison is confounded.
    local logp="$RUNS_DIR/$task.log"
    if [ "$launch_fail" -eq 1 ]; then
        t2_verdict="LAUNCH_FAIL"
    elif [ -z "$t1_final_loss" ] || [ -z "$t1_final_acc" ]; then
        t2_verdict="INCOMPLETE"   # caller pre-checks this as well: belt and braces
    elif [ "$run_status" -ne 0 ] || ! completed_run "$logp"; then
        t2_verdict="INCOMPLETE"
    elif awk -v l2="$(extract_final_loss "$logp")" -v l1="$t1_final_loss" -v a2="$(extract_final_acc "$logp")" -v a1="$t1_final_acc" 'BEGIN { d = l2+0 - (l1+0); if (d < 0) d = -d; e = a2+0 - (a1+0); if (e < 0) e = -e; exit !(d <= 0.15 && e <= 0.03) }'; then
        t2_verdict="PASS"
    else
        t2_verdict="CONFOUND"
    fi
    return 0
}

gate_escape() {
    # t3/t3b/t3c/t3d/t4/t4b/t5/t5b/t6/t7/t8/t9/t9alt/t9altc/t10/t11w/f* gates: ESCAPED iff the sustained detector fires on a COMPLETED
    # run; STALLED iff completed but still on the plateau; INCOMPLETE/LAUNCH_FAIL
    # otherwise. A crashed run must never be read as STALLED evidence.
    local logp="$RUNS_DIR/$task.log" verdict
    if [ "$launch_fail" -eq 1 ]; then
        verdict="LAUNCH_FAIL"
    elif [ "$run_status" -ne 0 ] || ! completed_run "$logp"; then
        verdict="INCOMPLETE"
    elif escaped_run "$logp"; then
        verdict="ESCAPED"
    else
        verdict="STALLED"
    fi
    escape_verdict="$verdict"
    return 0
}

# --------------------------------------------------------------- verdict blocks

print_verdict_block_generic() {
    # $1 task, $2 verdict, $3 log path, $4 final loss, $5 final acc, $6 last eval,
    # $7.. = extra metric lines. ALL floats go through printf %.3f (never echo).
    local t="$1" v="$2" logp="$3" fl="$4" fa="$5" lev="$6" extra
    if [ "$#" -lt 6 ]; then
        printf 'internal error: print_verdict_block_generic needs >= 6 args\n' >&2
        return 1
    fi
    shift 6
    printf '== %s: %s ==\n' "$t" "$v"
    if completed_run "$logp"; then
        # Guard empty extraction (corrupt summary) against printf %.3f, which
        # errors on an empty numeric argument.
        [ -n "$fl" ] || fl="0"
        [ -n "$fa" ] || fa="0"
        printf 'final loss: %.3f   final acc: %.3f\n' "$fl" "$fa"
    else
        printf 'final loss/acc: n/a (no train done line => run incomplete)\n'
    fi
    if [ -n "$lev" ]; then
        printf 'last eval: %s\n' "$lev"
    else
        printf 'last eval: n/a\n'
    fi
    for extra in "$@"; do printf '%s\n' "$extra"; done
    return 0
}

# --------------------------------------------------------------- run one task: run + judge

run_and_verdict() {
    # $1 = task name. Runs it, extracts metrics, applies the task's gate, writes
    # runs/<task>.verdict, prints a readable verdict block. Sets globals:
    # task, run_status, launch_fail, task_verdict; on a completed t1 also the
    # t1_final_loss/t1_final_acc snapshot that gate_t2 compares against.
    local t="$1" logp
    logp="$RUNS_DIR/$t.log"
    t1_verdict="" t2_verdict="" escape_verdict=""
    wout_rel="n/a" w_rel="n/a"
    loss_hits="0" acc_hits="0"
    delta_loss="n/a" delta_acc="n/a"

    run_task "$t"

    task_final_loss="$(extract_final_loss "$logp")"
    task_final_acc="$(extract_final_acc "$logp")"
    task_last_eval="$(extract_last_eval "$logp")"
    loss_hits="$(extract_loss_hits "$logp")"
    acc_hits="$(extract_acc_hits "$logp")"
    [ -n "$loss_hits" ] || loss_hits=0   # keep the [ -ge 4 ] tests well-formed
    [ -n "$acc_hits" ] || acc_hits=0

    case "$t" in
        t1)
            wout_rel="$(extract_wout_rel "$logp")"
            w_rel="$(extract_w_rel "$logp")"
            [ -n "$wout_rel" ] || wout_rel="n/a"   # absent on truncated runs
            [ -n "$w_rel" ] || w_rel="n/a"
            gate_t1
            task_verdict="$t1_verdict"
            # t1 completes => snapshot the baseline for the t2 gate (only meaningful
            # on a completed run; empty otherwise so gate_t2 refuses to guess).
            if [ "$run_status" -eq 0 ] && completed_run "$logp"; then
                t1_final_loss="$task_final_loss"
                t1_final_acc="$task_final_acc"
            fi
            ;;
        t2)
            load_t1_baseline
            if [ -z "$t1_final_loss" ] || [ -z "$t1_final_acc" ]; then
                # Without a t1 baseline the confound gate cannot judge anything.
                echo "error: the t2 gate needs t1's final loss/acc — run t1 first: bash run_experiments.sh t1" >&2
                task_verdict="INCOMPLETE"
                write_verdict INCOMPLETE "$t" \
                    "trainer rc: $run_status" \
                    "t1 baseline missing (run t1 first) => t2 gate skipped"
                print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                    "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                    "t1 baseline: missing"
                return 0
            fi
            gate_t2
            task_verdict="$t2_verdict"
            delta_loss="$(awk -v x="$task_final_loss" -v y="$t1_final_loss" 'BEGIN { d = x+0 - (y+0); if (d < 0) d = -d; printf "%.3f", d }')"
            delta_acc="$(awk -v x="$task_final_acc" -v y="$t1_final_acc" 'BEGIN { d = x+0 - (y+0); if (d < 0) d = -d; printf "%.3f", d }')"
            ;;
        t3|t3b|t3c|t3d|t3e|t4|t4b|t5|t5b|t6|t7|t8|t9|t9alt|t9altc|t10|t11w|f1|f2|f3|f4|f5)
            gate_escape
            task_verdict="$escape_verdict"
            ;;
    esac

    # Persist verdict + the metrics that back it (spec: written even on launch fail).
    case "$task_verdict" in
        PASS_PROVEN)
            write_verdict PASS_PROVEN "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "WOUT rel_l1: $wout_rel (pass: in-band AND rel_l1 in [0.8, 1.5])" "W rel_l1: $w_rel" \
                "sustained loss_hits: $loss_hits/6" "sustained acc_hits: $acc_hits/6"
            ;;
        ATTRIBUTION_FAIL)
            write_verdict ATTRIBUTION_FAIL "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "WOUT rel_l1: $wout_rel (fail: in-band AND rel_l1 <= 0.3: readout alive at the attractor)" \
                "W rel_l1: $w_rel"
            ;;
        AMBIGUOUS)
            write_verdict AMBIGUOUS "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "WOUT rel_l1: $wout_rel (grey zone 0.3-0.8 / >1.5, out-of-band, or missing)" \
                "W rel_l1: $w_rel" "re-diagnose before proceeding"
            ;;
        PASS)
            write_verdict PASS "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "t1 baseline: loss $t1_final_loss / acc $t1_final_acc" \
                "delta loss: $delta_loss (gate <= 0.15)" "delta acc: $delta_acc (gate <= 0.03)"
            ;;
        CONFOUND)
            write_verdict CONFOUND "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "t1 baseline: loss $t1_final_loss / acc $t1_final_acc" \
                "delta loss: $delta_loss (gate <= 0.15)" "delta acc: $delta_acc (gate <= 0.03)"
            ;;
        ESCAPED)
            write_verdict ESCAPED "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "sustained loss_hits: $loss_hits/6 (loss < 2.7 over last 6 evals)" \
                "sustained acc_hits: $acc_hits/6 (acc > 0.20 over last 6 evals)"
            ;;
        STALLED)
            write_verdict STALLED "$t" \
                "final loss: $task_final_loss" "final acc: $task_final_acc" \
                "sustained loss_hits: $loss_hits/6 (loss < 2.7 over last 6 evals)" \
                "sustained acc_hits: $acc_hits/6 (acc > 0.20 over last 6 evals)"
            ;;
        INCOMPLETE)
            write_verdict INCOMPLETE "$t" \
                "trainer rc: $run_status" \
                "no train done line => run killed/truncated"
            ;;
        LAUNCH_FAIL)
            write_verdict LAUNCH_FAIL "$t" \
                "trainer rc: $run_status (126/127 => could not launch)" \
                "command: ${cmd[*]} ${task_args[*]}"
            ;;
    esac

    # Readable terminal verdict block, echoing every extracted number.
    case "$task_verdict" in
        PASS_PROVEN)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "WOUT rel_l1: $wout_rel   (pass: in-band AND rel_l1 in [0.8, 1.5])" "W rel_l1: $w_rel"
            ;;
        ATTRIBUTION_FAIL)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "WOUT rel_l1: $wout_rel   (fail: in-band AND rel_l1 <= 0.3: readout alive at the attractor)" \
                "W rel_l1: $w_rel"
            ;;
        AMBIGUOUS)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "WOUT rel_l1: $wout_rel   (grey zone, out-of-band, or missing)" "W rel_l1: $w_rel" \
                "neither proven nor refuted — re-diagnose before proceeding"
            ;;
        PASS|CONFOUND)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "t1 baseline: loss $t1_final_loss / acc $t1_final_acc" \
                "delta loss: $delta_loss   (gate: <= 0.15)" \
                "delta acc: $delta_acc   (gate: <= 0.03)"
            ;;
        ESCAPED|STALLED)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "sustained loss_hits: $loss_hits/6   (loss < 2.7 over last 6 evals)" \
                "sustained acc_hits: $acc_hits/6   (acc > 0.20 over last 6 evals)"
            ;;
        INCOMPLETE)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "trainer exit code: $run_status" \
                "no train done line => run killed/truncated"
            ;;
        LAUNCH_FAIL)
            print_verdict_block_generic "$t" "$task_verdict" "$logp" \
                "$task_final_loss" "$task_final_acc" "$task_last_eval" \
                "trainer exit code: $run_status (126/127 => could not launch)"
            ;;
    esac
    return 0
}

# --------------------------------------------------------------- status subcommand

recommended_next() {
    # The first task without a passing/escaped verdict = recommended next step.
    # PASS_PROVEN/PASS/ESCAPED mean the ladder can move past a task; any other
    # verdict word (or a missing verdict file) means: run it (next).
    local t w
    for t in $TASKS; do
        if [ ! -f "$RUNS_DIR/$t.verdict" ]; then
            echo "$t"
            return 0
        fi
        w="$(head -n 1 "$RUNS_DIR/$t.verdict")"
        case "$w" in
            PASS_PROVEN|PASS|ESCAPED) ;;
            *)
                echo "$t"
                return 0 ;;
        esac
    done
    return 0
}

show_recommended_next() {
    local next
    next="$(recommended_next)"
    if [ -z "$next" ]; then
        echo "recommended next step: none — every task has a passing/escaped verdict"
        return 0
    fi
    build_"$next"
    echo "recommended next step: $next"
    echo "  run:   bash run_experiments.sh $next"
    echo "  cmd:   ${cmd[*]} ${task_args[*]}"
    return 0
}

show_status() {
    # One compact line per existing log: task, verdict word (or INCOMPLETE when
    # no verdict file), final loss/acc when extractable, last eval line.
    local t verdict_word logp floss facc lev w
    printf '%-5s %-17s %-11s %-9s %s\n' task verdict final_loss final_acc "last-eval"
    for t in $TASKS; do
        logp="$RUNS_DIR/$t.log"
        if [ ! -f "$logp" ]; then
            printf '%-5s %-17s %-11s %-9s %s\n' "$t" "-" "-" "-" "(no log yet)"
            continue
        fi
        if [ -f "$RUNS_DIR/$t.verdict" ]; then
            w="$(head -n 1 "$RUNS_DIR/$t.verdict")"
            if verdict_status_word "$w"; then verdict_word="$w"; else verdict_word="INCOMPLETE"; fi
        else
            verdict_word="INCOMPLETE"   # log exists, verdict missing => killed run
        fi
        if completed_run "$logp"; then
            floss="$(extract_final_loss "$logp")"
            facc="$(extract_final_acc "$logp")"
            # Guard against empty extraction (corrupt summary) before printf %.3f.
            [ -n "$floss" ] || floss="0"
            [ -n "$facc" ] || facc="0"
            printf '%-5s %-17s %-11.3f %-9.3f %s\n' "$t" "$verdict_word" "$floss" "$facc" "$(extract_last_eval "$logp")"
        else
            lev="$(extract_last_eval "$logp")"
            if [ -z "$lev" ]; then lev="(no eval line)"; fi
            printf '%-5s %-17s %-11s %-9s %s\n' "$t" "$verdict_word" "n/a" "n/a" "$lev"
        fi
    done
    echo
    show_recommended_next
    return 0
}

# --------------------------------------------------------------- plan / help

show_plan() {
    # Print every task's fully resolved command (actual binary form chosen at
    # startup + env-resolved source) WITHOUT running anything.
    local t
    echo "resolved plan (binary form: ${bin_desc}; source: $SRC) — nothing executed:"
    echo
    for t in $TASKS; do
        build_"$t"
        printf '%-4s: %s %s\n' "$t" "${cmd[*]}" "${task_args[*]}"
    done
    build_all
    printf '%-4s: bash run_experiments.sh all   # t1 -> t2 -> t3 -> (t3b if not escaped) -> (t3c+t3d if t3b STALLED) -> (t3e if t3d STALLED) -> t4 -> fallback hint\n' all
    printf '%-4s: t7 = contingency (D), ladder ON HOLD — t4b + --l2-wout 0.1 still STALLED in the 11-21 band (final 15.599) with WOUT mass bounded (l1 431.6): the eta-out-0.025 11-21 band is MASS-INSENSITIVE (tracks dose, not mass); t7b/t7c deliberately unregistered; the (D)-mandated analysis is DONE (review 2026-12-18: one-step saturation event, mass-insensitive band; the decoded t1 channel: kp annihilates WOUT, the always-on readout bias fits the unigram table); t8 RESULT (2026-12-18): ESCAPED_EFF per the pre-registered success criterion (task.md, t8 ADVERSARIAL NOTE) — WOUT l1 EXACTLY 0.0000 (the eta_out=0.0 leak test passed), OUTBIAS 283.0462 grown continuously with NO ~win-225 bias-stop (38.5x the t5 value 7.3479 at the same eta-bias 0.05), final 3.032/0.158 = 0.0268 above the 3.005 unigram attractor; the literal gate_escape word is STALLED (0/6 + 0/6, as the adversarial note anticipated); the kp-free t1 mechanism is CONFIRMED (constructive replication) — next candidates t9 (eta-out 0.002 + eta-bias 0.05) / t9alt (eta-out 0.008 + sized l2-wout) recorded in the task.md t8 RESULT; t9 REGISTERED (that wiring pass), t9alt deliberately UNWIRED then (superseded: t9alt is REGISTERED now — see the t9/t9alt plan lines below). Fallbacks f1..f5 = t3 base + one knob each (task.md rule 2).\n' t7
    printf '%-4s: t9 RESULT (2026-12-18): (B) ATTRACTOR-ONLY (task.md t9 RESULT, task.md:428) — final 3.183/0.132 = the 3.005 unigram attractor band (H1 + 0.178; t8 was H1 + 0.027), NO below-3.005 descent (row-min 2.818 @ win 425 = a single-window flicker; gate 0/6 + 0/6; verdict word STALLED exactly as the adversarial note anticipated); NO 11-21-band row anywhere. WOUT l1 2194.90 (mean |w| ~0.0084) = 4.2x the registered ~524 point and above the 300-900 factor-2 band — the projection missed LOW: Adam null-space mass, not eta-linearity, sets the readout equilibrium (the t6/t7 lesson at dose 0.002). OUTBIAS 15.10 = 0.053x t8 (283.05) at the same eta-bias 0.05 — a stopped-early profile: ~2x the t5 freeze-law cap (7.35) at an ~18x reduced average pace, NOT a t5-class hard freeze at ~win 225 and NOT t8-continuous growth. SNR QUESTION ANSWERED: mass, not dose, is the drowning variable — dose 0.002 is 4x BELOW t5 dose 0.008 yet the WOUT mass landed in the same ~2200-2860 l1 class and the bias capped in the same intermediate band (15.10 vs 7.35); only the exact-zero WOUT substrate (t8) leaves the bias channel clean; 3.005 REMAINS the WOUT-bearing ceiling. NEXT = the (B)-mandated t9alt INVERSION: the t5-flat substrate (--eta-out 0.008, --eta-bias 0.05) + SIZED --l2-wout (provisional 0.2 -> k = clamp(eta_out x l2_wout) = 0.0016 per window, targeting the t7 low-mass landmark ~430-700 l1, mean |w| ~0.002 — the untested low-mass point between t8 exact-zero and the t9/t5 ~2200-2860 class) — t9alt REGISTERED (this wiring, task.md t9alt PRE-REGISTRATION): the (B)-mandated INVERSION = the t5-flat substrate (--eta-out 0.008, --eta-bias 0.05) + SIZED --l2-wout 0.2 (k_win = 0.008 x 0.2 = 1.6e-3/window; equilibrium ~600 l1, factor-2 band 300-1200 — the mass pocket between t8 exact-zero and the t9/t5 ~2200-2860 class); see the t9alt plan line below. Provenance: the prior provisional sizing on this line (--l2-wout 0.1-0.12 targeting ~430-700 l1 via the t7 half-life geometry) was superseded at registration by the mass-balance sizing 0.2 (the measured 0.7-2.0 l1/window walk from the t9 RESULT, not the t7 dose-law half-life, sets the equilibrium under the mass-not-dose finding). The (D)-step t9b 0.004 and the (C) analysis-first are both UNFIRED ((D) needs final 2.90-2.99, (C) needs a band row; neither occurred). Full reading in the task.md t9 RESULT block.\n' t9
    printf '%-4s: t9alt RESULT (2026-12-18, git 53a2773 — runs/t9alt.log:3; register: task.md t9alt PRE-REGISTRATION, task.md:462-474): the (B)-mandated mass-pocket test = the t5 command byte-mirrored with EXACTLY ONE mechanism delta --l2-wout 0.2 (the t5-flat substrate eta-out 0.008 + eta-bias 0.05 kept; --init-wout zero; zero-init family win-1 ~5.5). MASS-BALANCE SIZING (dose-linear projections DEAD per the t9 RESULT): Adam-walk growth 0.7-2.0 l1/window (t9 2194.9/3000, t5 2855.8/3000) balanced by per-window decay k_win = clamp(eta_out x l2_wout) = 0.008 x 0.2 = 1.6e-3 -> equilibrium ~600 l1, factor-2 band 300-1200 (growth uncertainty dominates) — the untested pocket between t8 exact-zero (bias unbounded, 283.05) and the t9/t5 ~2200-2860 class (bias capped 15.10/7.35): can a bounded-but-present WOUT coexist with the t8-proven bias channel and push BELOW the 3.005 unigram attractor. CLAMP WATCH (t7 lesson): eta_out/k_win = 5.0 < CLAMP_W 8.0 — only a 1.6x margin; any coordinate pile-up at the W-magnitude clamp ceiling => decay-geometry audit BEFORE loss interpretation. Contingency letters (A)/(B)/(B'\'')/(C)/(D) in task.md t9alt PRE-REGISTRATION; the literal verdict gate prints STALLED unless the loss clears ALL last-6 evals < 2.7 (or acc > 0.20 sustained) — the letters, not the verdict word, govern. OUTCOME (2026-12-18, t9alt RESULT task.md:475-504): (C)/(D) dead — WOUT l1 566.3669 = 94% of the ~600 point, INSIDE the 300-1200 band (the mass-balance sizing VALIDATED on first use; inverted gross walk 0.91 l1/window inside the measured 0.7-2.0 class); (A) dead (final 4.576/0.075 = the t5-class park, H1 + 1.571, NOT the 3.0-3.4 attractor band — the registered flat premise NOT met, honest premise-miss); the pocket DROWNS the bias: OUTBIAS 10.1995 = 0.036x t8 = ~204 full-rate window-equivalents, inside the t5-class ~win-225 freeze law (the intermediate-to-clean prediction falsified); (B2)-OPERATIVE per the registered OUTBIAS <= 15.1 discriminator (B-side 10.1995 << 15.1) => NEXT: LOWER the sizing — t9altc provisional --l2-wout 0.05 (k_win 4e-4 -> equilibrium ~150 l1, the last unmeasured mass point between t8 exact-zero and 566.4) — deliberately UNREGISTERED as of 2026-12-18; if ~150 also drowns, the (B) design axis (WOUT warmup / delayed decay ramp / temperature or |Y| clamp) becomes the engine lever. Diagnostics: win-1 5.549 = the registered EXPECT hit; W rel_l1 0.0320 in-family; IBIAS 0.0000; 11-21 band 0 rows; drift-column 0.0000 from win 450 = W-motion only. Verdict word STALLED (0/6 + 0/6, 17th consecutive) — the letters, not the verdict word, govern.\n' t9alt
    printf '%-4s: t9altc REGISTERED (2026-12-18, the (B-prime)-mandated lower sizing point per the t9alt RESULT register-and-wire discipline — task.md t9alt PRE-REGISTRATION; its own PRE-REGISTRATION is task.md t9altc PRE-REGISTRATION (2026-12-18); written BEFORE any t9altc run exists): a byte-mirror of build_t9alt with EXACTLY TWO deltas — --l2-wout 0.2 -> 0.75 and the output names t9alt -> t9altc. CORRECTED MASS-BALANCE SIZING (the interim 0.05 sketch on the t9alt RESULT line was ARITHMETICALLY WRONG: k_win 4e-4 x the gross walk would target mass* ~1750-5000 l1, the drowning class — superseded, mirroring the t9alt-wave 0.5->0.2 reconciliation): per-window gross Adam-walk growth g ~ 0.91 l1/window (t9alt-implied 566.37 x 1.6e-3 = 0.906; direct same-dose observations at eta-out 0.008: t5 0.952, t9 0.732 — dose-dependence weak, the Adam walk is NOT dose-linear); k_win = eta_out x l2_wout = 0.008 x 0.75 = 6.0e-3/window; equilibrium mass* = g / k_win ~ 151 l1; registered factor-2 band [75, 300] — the LAST unmeasured mass region on the ladder {0 (t8, bias unbounded 283.05), ~151 (t9altc), ~566 (t9alt, bias capped 10.20), 2200-2900 (t9/t5, caps 15.10/7.35)}: can a bounded-but-near-zero WOUT (~151 l1) coexist with the t8-proven bias channel, or does mass-tolerance behave as a step function at zero? CLAMP WATCH: eta_out/k_win = 1.33 << CLAMP_W 8.0 — no pile-up margin concern (the t7 hazard ratio ~10 produced ceiling pile-up). DECISIVE READOUT: the OUTBIAS l1 trajectory vs the family caps (t9 15.10 / t9alt 10.20 / t8 unbounded 283.05) and whether it survives past the ~204 full-rate window-equivalent freeze zone (the t5/t5b-class freeze at ~win 225). Contingency letters (A)/(B)/(B-prime)/(C)/(D) in task.md t9altc PRE-REGISTRATION; the literal verdict gate prints STALLED unless the loss clears ALL last-6 evals < 2.7 (or acc > 0.20 sustained) — the letters, not the verdict word, govern. Note: t9b is owed nothing (per the standing t9 register). Full reading in the task.md t9altc PRE-REGISTRATION block.\n' t9altc
    printf '%-4s: t10 REGISTERED PROBE (2026-12-18, task.md t10 PRE-REGISTRATION; written BEFORE any t10 run exists): the k-response DISCRIMINATOR — a byte-mirror of build_t9altc with EXACTLY ONE delta --l2-wout 0.75 -> 2.0 (the third k decade: k_win = eta_out x l2_wout = 0.008 x 2.0 = 1.6e-2/window, 2.67x t9altc and 10x t9alt; per-step k 2.5e-4 far below the 0.5 ceiling; clamp hazard eta_out/k_win = 0.5 far below CLAMP_W 8.0, so no t7-style pile-up is expected). MOTIVATION (task.md t9altc RESULT): t9altc landed WOUT l1 553.72 OUT-OF-BAND-HIGH (3.67x its ~151 point), killing the linear mass-balance law (mass* = g/k_win) and pointing to THRESHOLD-LOCKING near ~560 l1; t10 tests whether the equilibrium moves at the third k decade. Registered DISCRIMINATOR BANDS for the WOUT l1 landing: (A) in [350, 900] => threshold-locking confirmed across a 10x k range => static decay measured-dead for sub-560 pockets => the design axis (WOUT warmup/ramp, logit temperature clamp) becomes MANDATORY next; (B) below 350 => the flat region broke => bisect k between 6e-3 and 1.6e-2 (--l2-wout 0.75..2.0); (C) above 900 => record, NO loss interpretation, re-derive; (D) any 11-21-band row => anomaly => audit before interpretation. No point estimate is claimed this time: the probe IS the question. Secondary registered readout: OUTBIAS l1 cap predicted above 21.32 (the t9altc OUTBIAS 21.3165, exposure-integral logic); at or below 15.10 (the t9-class cap) at a lower final mass = the anti-trajectory datum strengthening pure mass-drowning. Contingency letters (A)/(B)/(C)/(D) in task.md t10 PRE-REGISTRATION; the literal verdict gate prints STALLED unless the loss clears ALL last-6 evals < 2.7 (or acc > 0.20 sustained) — no escape is expected from this probe, the letters not the verdict word govern.\n' t10
    printf '%-4s: t11w REGISTERED WARM-START DISCRIMINATOR (2026-12-18, task.md t11w PRE-REGISTRATION; written BEFORE any t11w run exists; riding the t10 RESULT NEXT): the campaign ONE pre-design discriminator BEFORE any design work — the harness FIRST --load task. base = the SAVED runs/t8.lsnn artifact (exists since the t8 run, runs/t8.log:145): the fitted unigram bias table (OUTBIAS l1 283.0462, runs/t8.log:142), WOUT l1 exactly 0.0 (:141), t8 final 3.032/0.158 (:136-137), stored meta eta 0.01 / eta_out 0.0 / eta_bias 0.05 (:8), saved state + corpus cursor 192000 of 1357 (:145). The t8 file stores eta_out 0.0 — and stored meta rates WIN on --load — so WITHOUT the override the CLI eta-out 0.002 would be silently ignored and the run would quietly continue the bias-only regime; the mechanism lever is therefore --reset-rates (the CLI-priority rate override; requires --load; each passed rate REPLACES the stored value, unpassed rates keep stored values; eta_bias keeps its stored 0.05 — re-passing it is redundant). THE COMMAND: train --load runs/t8.lsnn --source corpus.txt --window 64 --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.002 --eta-bias 0.05 --reset-rates --seed 42 --save runs/t11w.lsnn — with --hidden DROPPED (the loader enforces --hidden XOR --load, train.rs:1288; the topology rides the file) and --init-wout DROPPED (a no-op on load, train.rs:1395; the loaded WOUT IS the exact zero). BANNER (the merge-success proof): the hyper line states the POST-merge effective values (the train.rs merge runs before the banner); it MUST show `eta_out 0.002` + `eta 0.01` (+ eta_bias 0.05; l2_wout 0.0); a banner eta_out 0.000 or 0.008 = the flag failed to reach the loader = the (D) wiring/flag bug — abort interpretation, fix the harness (and REBUILD) before re-running. ADAM-BOOST TRANSIENT (pre-registered): the Adam moments are NOT persisted (m=v=0 at every load, gpu.rs:3127-3155) => the first post-load windows carry the bias-corrected full-size Adam steps while v rebuilds => win-1 may sit BELOW t8 final 3.032 immediately; the t9 win-1 4.637 against its ~5.5 family precedent calibrates the magnitude class (a first-window miss ~0.9 below its anchor); judge the trajectory, not win-1. Also expected: `state: warm (restored 1 stream(s))`; `train: resuming at corpus offset 192000 (warm start)` (the saved cursor, ring phase 192000 mod 1357 = 663); init-drift reference = the model AS LOADED (the OUTBIAS row = growth PAST 283.05, compare vs the t9 15.10 / t10 44.16 cap class, NOT to 283.05); steps_trained ends at 384000 (192000 base + 192000 added). Letters (A) TABLE SURVIVES: the final loss stays in ~2.95-3.20 AND the OUTBIAS row keeps growing past the loaded table with NO freeze (no plateau) while WOUT grows but the loss does not climb => warm-start/warmup-ramp direction validated => next: dose/window engineering on the warm model (e.g. an eta_out ramp), not a new axis; (B) TABLE ERODES: the final loss materially ABOVE t8 3.032 (e.g. > 3.5) with WOUT growth => WOUT re-learning re-drowns even the fully-fit channel => the temperature-clamp/logit-clamp axis becomes the design priority; (C) LOSS < 3.005: the final below the unigram attractor => the FIRST true sequence-learning escape in the campaign => freeze and analyze before any further run (dose-response on the warm substrate: which knobs moved it); (D) an 11-21-band row OR the banner merge-failure signature (eta_out shown 0.000) => artifact anomaly => full analysis, no loss interpretation; a banner failure = a wiring/flag problem, fix the harness before re-running; (A2) NULL: flat exactly at the t8 level with the OUTBIAS row plateaued => the dose is too weak to matter on the warm substrate => dose ladder 0.004/0.008 on the warm model. Dose context (the t9 cold-run landmarks): final 3.183/0.132, WOUT 2194.9, OUTBIAS cap 15.10; the threshold-lock class ~500-570 (t9altc/t10) = the expected drowned-mass class if WOUT grows large. Verdict gate: rides the standard gate_escape family (the literal gate prints STALLED unless the loss clears ALL last-6 evals < 2.7 (or acc > 0.20 sustained 4-of-6)) — the letters, not the verdict word, govern.\n' t11w
    return 0
}

show_help() {
    write_usage
    cat <<'HELP'

Automates the ladder from task.md against the lsnn GPU byte-trainer: each task
runs the trainer once, streams output into runs/<task>.log (with a provenance
header) and writes a judgement to runs/<task>.verdict.

Escape criterion (t3/t3b/t3c/t3d/t4/t4b/t5/t5b/t6/t7/t8/f1..f5): ESCAPED requires SUSTAINED improvement — among
the last 6 eval lines (evals print every 25 windows, so 6 evals = 600 windows) at
least 4 must show loss < 2.7, OR at least 4 must show acc > 0.20, each criterion
counted independently and never mixed. 4-of-6 is required because a known-dead
run produced a single lone `acc 0.203` spike (win 425) while parked on the
unigram plateau: single-line threshold hits lie.

t4 = the structural on-ramp: t3's shape with eta-out 0.008 and `--init-wout zero`
(fresh-model readout initialized to all zeros, so the saturated-softmax dead zone
is never reached by construction). The on-ramp needs small eta-out; usage:
`t3 + --eta-out 0.008 --init-wout zero`.

t4b = t4's pre-registered flat contingency: the identical t4 command (same seed,
steps, data and --init-wout zero) with ONLY --eta-out raised 0.008 -> 0.025.
Expect the same unsaturated start as t4 (win-1 loss ~5.4-5.6, near ln 256 =
5.545). Question: does eta-out 0.025 produce SUSTAINED escape (loss clearly
below the ~4.5 stall floor t4 recorded, e.g. toward 3.9 and lower, with acc
rising) or another flat stall (t4: 4.664/0.075, escape 0/6)? Flat again =>
the remaining on-ramps per task.md: L2/decay on WOUT, temperature/clamp.

t5 = the readout-bias decoupling (task.md 2026-12-17 pre-registration): the t4
command (weak-but-alive WOUT: eta-out 0.008, --init-wout zero) with the
readout bias free to move at its OWN rate --eta-bias 0.05 (~6x t4's 0.008).
The bias is NOT part of the 1024x256 WOUT saturation problem and the WOUT
dose seesaw has no learning window, so the one lever that can fit the 3.005
unigram plateau while the readout stays alive is bias-only learning. Same
sustained 4-of-last-6 escape gate as t4/t4b/t5; verdict auto-classifies
ESCAPED/STALLED. Contingencies per task.md: flat ~4.6-5 => eta-bias dose
raised once more; runaway 11-21 => WOUT-axis on-ramps (temperature/clamp)
stay next.

t5b = t5's pre-registered flat contingency: the identical t5 command (same
seed, steps, data, --init-wout zero, --eta-out 0.008) with ONLY --eta-bias
raised 0.05 -> 0.15 (3x t5's dose, 2026-12-17 RESULT: t5 STALLED flat,
4.498/0.075, escape 0/6). Expect the same unsaturated start as t5. Question:
does readout-bias dose 0.15 produce SUSTAINED escape (loss clearly below the
~4.5 stall floor, e.g. toward 3.9 and lower, with acc rising) or another
flat stall? Flat again => eta-bias axis closed at the tested doses; the
task.md fallbacks come next (kp-decay 0 / adam-eps 1e-4 / adam-beta2 0.99 /
steps-per-byte 3 / noise-std 0.01). Runaway 11-21 => dose too high — search
between 0.05 and 0.15.

t6 = t4's paired control: the identical t4 command (same seed, steps, data and
--init-wout zero) with ONLY --adam-eps raised 1e-8 -> 1e-4 (engine default
1e-8, src/main.rs:721) — the last zero-code lever after 12 STALLED runs.
Rationale: Adam's scale-free updates walk the weight null-space on tiny
gradients (t4b replicates t3e's saturation mass from a different init); the
1e-4 denominator floor suppresses that walk while leaving real-gradient
learning intact. Contingencies: flat + WOUT frozen (|w| << t4's ~0.0096) =>
walk-suppression confirmed, eps axis closed; flat + |w| ~= t4 => eps inert
at this scale, axis closed; sustained escape (the FIRST zero-code escape) =>
plan the eps dose-response (t6b 1e-5, t6c 1e-3) and recombine --eta-bias on
top; loss enters the 11-21 runaway band => anomaly, full log analysis first.

t7 = the first engine on-ramp: the identical t4b command (zero-init readout
at eta-out 0.025; t4b recorded the 11-21 runaway band) with ONLY --l2-wout
0.1 added (the decoupled WOUT weight decay, the eta-out 0.008 engines of
t5/t5b/t6 never left the band to test it). Rationale: reduce_out
multiplies WOUT by (1 - k) AFTER the Adam update, k = clamp(eta_out *
l2_wout, 0, 0.5) = 0.0025/step here — half-life ~= 277 steps — bounding the
walk-off instead of hoping the dose change does. Expect the same unsaturated
start as t6 (win-1 ~5.5), WOUT l1 plateauing near the projection ~800 (vs
t4b's saturated 6086), and no 11-21 band. Contingencies: escape => l2-wout
dose ladder next; flat with mass near the projection => recombine
--eta-bias or raise eta-out under decay; flat with mass >> 1500 => decay
inert — audit reduce_out; runaway 11-21 with bounded mass => anomaly (full
log analysis first).

t8 = the review's prediction test (the 2026-12-18 (D)-mandated code
review): replicate t1's decoded channel WITHOUT kp. t1 (3.240/0.144, the
only near-3 run in the ledger) worked because kp actively annihilated
WOUT every window (init drift rel_l1 1.0123) leaving the softmax logits
unsaturated, so the always-on readout bias fitted the unigram table
(BIAS l1 174.5 = the empirical frequency table); the kp-off flat family
instead freezes its bias growth at ~win 225 because ~one effective step
of WOUT mass drowns the bias-gradient SNR (t5: OUTBIAS 7.35 at eta-bias
0.05; t5b: 23.14 at 0.15 — same freeze window). t8 = t5's command with
EXACTLY ONE delta: --eta-out 0.008 -> 0.0 (a legitimate 0 = off switch;
WOUT frozen at exactly zero BY RATE — no --l2-wout decay flag added), so
the logits stay bias-only and unsaturated and the bias keeps a clean
gradient. Command:
  lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1
  --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.0
  --eta-bias 0.05 --init-wout zero --seed 42 --save runs/t8.lsnn
Expect: win-1 ~5.5 (unsaturated zero-init start); WOUT l1 ~0 all windows;
OUTBIAS grows with NO ~win-225 freeze (the decisive discriminator vs
t5/t5b), reaching ~100+ toward the t1 scale; loss descends from ~5.5 to
the 3.005-attractor band 3.0-3.2; acc ~0.14-0.19; no 11-21 band.
Adversarial note: t8 rides the standard escape gate (loss < 2.7 or acc >
0.20, sustained 4-of-last-6) — a SUCCESSFUL t8 (final ~3.1, acc ~0.15)
may legitimately print STALLED by those literal thresholds, so the
success criterion is pre-registered in task.md as final loss in [3.0,
3.3] WITH OUTBIAS l1 >= 50 and continued growth (the t1 signature
without kp); the verdict word stands as recorded. Contingencies:
(A) success as defined => t1's mechanism confirmed without kp — t8b next
(re-enable WOUT learning on top: --eta-out 0.001, eta-bias kept, to grow
a real readout beyond the unigram plateau); (B) flat 4.5-5.5 AND the
OUTBIAS re-freeze at ~win 225 => WOUT-at-zero STILL drowns the bias SNR
=> t1 needs kp's active per-window annihilation, or the bias channel is
broken in kp-off mode => the review's designated bug-detector outcome —
full bias-path runtime audit (reduce_bias, onehot delta, eval path)
BEFORE any new register; (C) any 11-21-band row WITH WOUT l1 ~ 0 =>
contradiction with the one-step-event picture (which needs WOUT mass)
=> true anomaly => full audit; (D) OUTBIAS >= 50 but the loss plateaus
above 3.4 => the bias saturates before fitting the table => eta-bias
ladder (t8b at 0.15) or a logit temperature clamp on-ramp.

t9 = the dose question (2026-12-18 register, riding the t8 RESULT
contingency (A)): re-admit a minimal WOUT dose on the t8 bias-only
substrate. t8 (eta-out 0.0: WOUT frozen EXACTLY zero by rate, eta-bias
0.05) ESCAPED_EFF — final 3.032/0.158 at the 3.005 unigram attractor,
OUTBIAS 283.05 grown continuously with NO ~win-225 bias-stop (38.5x t5
at the same eta-bias), WOUT l1 exactly 0.0 (the leak test passed): the
bias-only channel is sound and the kp-off stall cause is WOUT's
one-step null-space mass drowning the bias-gradient SNR. t9 = t8's
command with EXACTLY ONE delta: --eta-out 0.0 -> 0.002. Command:
  lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1
  --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.002
  --eta-bias 0.05 --init-wout zero --seed 42 --save runs/t9.lsnn
Projected WOUT equilibrium mass ~= eta_out x 262144 ~= 524 l1 (mean |w|
~0.002: unsaturated-but-present, factor-2 band 300-900 declared). The
question: does an unsaturated-but-present WOUT let learning descend
BELOW the 3.005 unigram attractor (first true sequence-learning escape;
H2_mle 2.174 = the corpus lower bracket), or does any WOUT activity
re-drown the bias gradient (the t5/t4 freeze)? The t7 lesson stands:
decay bounds mass, not events; the t8 lesson: the bias channel is sound
iff the logits stay unsaturated. Adversarial note: t9 rides the
standard escape gate (4-of-last-6, loss < 2.7 or acc > 0.20) — a final
~2.8-2.9 may legitimately print STALLED under those literal thresholds;
the pre-registered success criterion is final loss < 2.9
(ESCAPED_LEARNING) or the gate fires, recorded in the task.md t9
PRE-REG (with the verdict word kept as-is; the criterion is written
on top of the verdict word there). Contingencies: (A) final
loss < 2.9 or gate fires => first true sequence-learning escape —
dose-response next (t9b 0.004 / t9c 0.001, single deltas) and the H2
attack; (B) flat 3.0-3.4 => attractor only: dose 0.002 contributes
nothing measurable — next is the t9alt inversion (eta-out 0.008 + a
sized --l2-wout); (C) any 11-21-band row => a saturation event at even
0.002 => the one-step-event model STRENGTHENED — full log analysis
before anything else; (D) borderline final 2.90-2.99 => record BOTH the
gate verdict and the mass/OUTBIAS signature — a t9b dose-response (0.004)
decides. Standing bookkeeping correction: the drift column is
W-dominated (W 90.06% + WOUT 20.0% + bias 0.02% of the learnable
floats, src/train.rs:1011-1027) and reads 0.0000 spuriously — do NOT
read a "bias freeze" from it; use OUTBIAS l1 absolute values.

t9alt = the mass pocket (2026-12-18 register, riding the t9 RESULT
contingency (B)): the t5 command (eta-out 0.008, eta-bias 0.05, zero
init) byte-mirrored with EXACTLY ONE mechanism delta: --l2-wout 0.2 (the
decoupled WOUT weight decay — the t7 lesson inverted onto the flat
substrate: decay bounds the mass that dose alone left free). Command:
  lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1
  --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008
  --eta-bias 0.05 --init-wout zero --l2-wout 0.2 --seed 42 --save runs/t9alt.lsnn
Sizing in MASS terms (dose-linear mass projections are DEAD per the t9
RESULT: dose 0.002 is 4x below t5's 0.008 yet the WOUT mass landed in
the same ~2200-2860 l1 class): Adam-walk growth 0.7-2.0 l1/window (t9
2194.9/3000; t5 2855.8/3000) balanced by the per-window decay k_win =
clamp(eta_out x l2_wout) = 0.008 x 0.2 = 1.6e-3 -> equilibrium ~600 l1
(factor-2 band 300-1200 declared; growth uncertainty dominates). The
never-tried bounded-but-present configuration: can the mass pocket
coexist with the t8-proven bias channel and descend BELOW the 3.005
unigram attractor? The t8/t9 anchors: t8 (WOUT exactly 0) OUTBIAS 283.05
growing vs t9 (2194.9 l1) OUTBIAS plateau 15.10 — drowning is
mass-graded by PRESENT mass, not dose. Contingency summary: (A)
ESCAPED_LEARNING final loss < 2.9 or acc >= 0.20 => first true
sequence-learning escape => sizing/dose ladder (t9altb/t9altc) +
eta-bias re-tune under decay; (B) flat 3.0-3.4 with WOUT pinned in-band
AND OUTBIAS plateau > 15.1 => pocket insufficient => WOUT warmup/delayed
ramp or temperature/|Y| clamp (design first); (B') flat 3.0-3.4 with
OUTBIAS <= 15.1 (t9-class) => bias still drowned at ~600 => lower
sizing point (--l2-wout 0.05 => k_win 4e-4 => mass ~150); (C) WOUT l1 >
~1500 => decay sizing lost to walk uncertainty => re-derive sizing from
measured growth and re-register, no loss interpretation; (D) WOUT l1 <
~100 => decay dominates the walk => mass balance model wrong direction,
re-register. Watch item (the t7 clamp lesson): eta_out/k_win = 5.0 vs
CLAMP_W 8.0 — only a 1.6x margin; any coordinate pile-up at the
W-magnitude clamp ceiling => decay-geometry audit BEFORE loss
interpretation. Verdict-gate note: the literal verdict gate prints
STALLED unless the final loss < 2.7 (or the acc > 0.20 arm) is sustained
4-of-last-6 — at the 3.005 attractor effectively unreachable by
construction; the pre-registered contingency letters (task.md t9alt
PRE-REGISTRATION), NOT the verdict word, govern interpretation.

t9altc = the (B-prime)-mandated lower sizing point (2026-12-18 register,
riding the t9alt RESULT contingency (B-prime)): a byte-mirror of
build_t9alt with EXACTLY TWO deltas — --l2-wout 0.2 -> 0.75 and the
output names t9alt -> t9altc. Command:
  lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1
  --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008
  --eta-bias 0.05 --init-wout zero --l2-wout 0.75 --seed 42 --save runs/t9altc.lsnn
CORRECTED mass-balance sizing (the interim 0.05 sketch on the t9alt
RESULT line was ARITHMETICALLY WRONG — k_win 4e-4 x the gross walk would
target mass* ~1750-5000 l1, the drowning class; superseded, mirroring
the t9alt-wave 0.5->0.2 reconciliation): per-window gross Adam-walk
growth g ~ 0.91 l1/window (t9alt-implied: 566.37 x 1.6e-3 = 0.906;
direct same-dose observations at eta-out 0.008: t5 0.952, t9 0.732 —
dose-dependence weak, the Adam walk is NOT dose-linear); k_win =
eta_out x l2_wout = 0.008 x 0.75 = 6.0e-3/window; equilibrium mass* =
g / k_win ~ 151 l1; registered factor-2 band [75, 300]. The mass
ladder now reads {0 (t8, bias unbounded 283.05), ~151 (t9altc), ~566
(t9alt, bias capped 10.20), 2200-2900 (t9/t5, caps 15.10/7.35)} — the
question: does a bounded-but-near-zero WOUT coexist with the t8-proven
bias channel, or does mass-tolerance behave as a STEP FUNCTION at zero?
EXPECT: win-1 ~ 5.5 (the t5-family precedent at dose 0.008; the t9 win-1
4.637 was a 0.002-dose artifact); the early bias pop retained; the
known shared-seed eval rows are verdict-inert (family min ~win 175, max
~win 2775); eval-snapshot gap (verdict-final minus the win-3000 row) up
to ~0.3 known — verdict-final is authoritative. DECISIVE READOUT: the
OUTBIAS l1 trajectory vs the family caps (t9 15.10 / t9alt 10.20 / t8
unbounded 283.05) and whether it survives past the ~204 full-rate
window-equivalent freeze zone (the t5/t5b-class freeze at ~win 225).
Letters: (A) ESCAPED_LEARNING final < 2.9 or acc >= 0.20 => real
descent below the 3.005 unigram attractor at mass ~151 => engineering
wave (sizing ladder + eta-bias re-tune); (B) TOLERANT flat with an
OUTBIAS plateau > 20 (graded: > 50 = t8-class partial tolerance) =>
the channel tolerates small mass => WOUT warmup/ramp engineering
design note first; (B-prime) DROWNED-AT-151: flat with OUTBIAS l1
<= 15.1 => mass-tolerance is a step function at zero => only engine
levers remain (WOUT warmup/ramp, logit temperature clamp) with the
data lever (a bigger corpus) as companion; design note first; (C)
WOUT l1 > ~600 => sizing lost high => re-derive from landed growth
and re-register, NO loss interpretation; (D) WOUT l1 < ~40 => balance
wrong direction => re-derive, re-register. Standing corrections: the
drift column is W-dominated (bias state reads ONLY from OUTBIAS l1);
the literal verdict gate may print STALLED (needs loss < 2.7 or acc >
0.20 sustained 4-of-6) while the letters govern (the t8 ESCAPED_EFF
precedent). Hygiene: banner eta_out 0.008 / eta_bias 0.05 / l2_wout
0.75 / init-wout zero; git hash recorded; NO .log.prev expected on a
first attempt; IBIAS 0.0000 (learn-bias off); no NaN/warnings.

t10 = the k-response discriminator probe (2026-12-18 register, riding
the t9altc RESULT NEXT): the t9altc command byte-mirrored with EXACTLY
ONE delta --l2-wout 0.75 -> 2.0. Command:
  lsnn train --source corpus.txt --hidden 1024,1024 --window 64 --batch 1
  --steps 3000 --adam on --kp off --learn-bias off --eta 0.01 --eta-out 0.008
  --eta-bias 0.05 --init-wout zero --l2-wout 2.0 --seed 42 --save runs/t10.lsnn
The mass*(k) question is declared OPEN — the linear mass-balance sizing
law is DEAD per the t9altc RESULT (a 3.75x k increase moved the WOUT l1
landing only 2.2%), and t10 tests the third k decade (k_win = eta_out x
l2_wout = 0.008 x 2.0 = 1.6e-2/window, 2.67x t9altc and 10x t9alt). No
point estimate is claimed this time (a probe, not a sizing). EXPECT: the
banner stamps eta_out 0.008 / eta_bias 0.05 / l2_wout 2.0 / init-wout
zero; win-1 near 5.5 (the t5-family zero-init/0.008-dose precedent); no
11-21-band rows expected (the band needs the ~0.023 mean |w| class).
Letters (the WOUT l1 landing decides): (A) in [350, 900] =>
threshold-locking confirmed across a 10x k range => static decay
measured-dead for sub-560 pockets => the design axis (WOUT warmup/ramp,
logit temperature/|Y| clamp) becomes MANDATORY next; (B) below 350 =>
the flat region broke => bisect k between 6e-3 and 1.6e-2 (--l2-wout
between 0.75 and 2.0, e.g. 1.2 => k 9.6e-3); (C) above 900 => record,
NO loss interpretation, re-derive from measured data; (D) any 11-21-band
row => anomaly => audit before interpretation. Secondary registered
readout: the OUTBIAS l1 cap predicted above 21.32 (the t9altc OUTBIAS
21.3165, exposure-integral logic); at or below 15.10 (the t9-class
cap) at a lower final mass = an anti-trajectory datum strengthening
pure mass-drowning. Standing correction: the drift column is
W-dominated — bias state reads ONLY from OUTBIAS l1. Hygiene: banner
eta_out 0.008 / eta_bias 0.05 / l2_wout 2.0 / init-wout zero; git hash
recorded; NO .log.prev expected (no new engine flag); IBIAS 0.0000; no
autosaves; runtime ~6 min. Verdict note: the literal gate prints
STALLED unless loss < 2.7 on all last-6 evals or acc > 0.20 sustained
— no escape is expected from this probe; the letters govern.

t11w = the WARM-START discriminator (2026-12-18 register, riding the
t10 RESULT NEXT; the campaign ONE pre-design discriminator BEFORE any
design work; the harness FIRST --load task). base = the SAVED
runs/t8.lsnn artifact (exists since the t8 run, runs/t8.log:145): the
fitted unigram bias table (OUTBIAS l1 283.0462, runs/t8.log:142), WOUT
l1 exactly 0.0 (runs/t8.log:141), t8 final 3.032/0.158
(runs/t8.log:136-137), stored meta eta 0.01 / eta_out 0.0 / eta_bias
0.05 (runs/t8.log:8), saved state + corpus cursor 192000 of 1357
(runs/t8.log:145). Stored meta rates WIN on --load (the t8-trap
class): without the override the CLI eta-out 0.002 would be silently
ignored and the run would quietly continue the bias-only regime — the
mechanism lever is --reset-rates (the CLI-priority rate override,
requires --load: every explicitly passed rate REPLACES the model's
stored meta value; rates NOT passed keep the stored values, so
eta_bias keeps its stored 0.05 and re-passing it is redundant).
Command:
  lsnn train --load runs/t8.lsnn --source corpus.txt --window 64
  --batch 1 --steps 3000 --adam on --kp off --learn-bias off --eta 0.01
  --eta-out 0.002 --eta-bias 0.05 --reset-rates --seed 42
  --save runs/t11w.lsnn
--hidden is DROPPED vs the cold-run commands (the loader enforces
--hidden XOR --load, train.rs:1288; the topology 1024,1024 rides the
file); --init-wout is DROPPED (a no-op on load, train.rs:1395: the
loaded WOUT IS the exact zero). Banner (the merge-success proof): the
hyper line states the POST-merge effective values; it MUST show
`eta_out 0.002` AND `eta 0.01` (plus eta_bias 0.05, l2_wout 0.0); a
banner reading eta_out 0.000 (or 0.008) = the reset did not apply =
the (D) artifact anomaly — abort interpretation, fix the harness (and
REBUILD: --reset-rates is a NEW engine flag, the t7 stale-binary
lesson; cargo build --release, then
LSNN_BIN="$(pwd)/target/release/lsnn" bash run_experiments.sh t11w)
before re-running. Adam-boost transient (pre-registered): the Adam
moment buffers are NOT persisted — m = v = 0 at every load (t8.log:15,
gpu.rs:3127-3155) — so the first post-load windows take the
bias-corrected full-size Adam steps until v scales to the gradient
magnitude: win-1 MAY drop BELOW t8 final 3.032 immediately (the t9
win-1 4.637 against its ~5.5 family precedent calibrates a first-window
miss ~0.9 below its anchor); judge the trajectory, not win-1. Also
expected: `state: warm (restored 1 stream(s))` and
`train: resuming at corpus offset 192000 (warm start)` — the saved
corpus cursor (192000; corpus length 1357 matches) resumes the ring
(ring phase 192000 mod 1357 = 663); warm-load metric semantics: the
init-drift reference is the model AS LOADED, so the OUTBIAS row reads
the GROWTH PAST the fitted table (compare it to the t9 15.10 / t10
44.16 cap class — NOT to 283.05; WOUT rel_l1 prints n/a exactly as in
the zero-init family because the loaded init WOUT is all-zero, and the
WOUT row is small-but-nonzero iff the dose re-learning anything);
steps_trained ends at 384000 (192000 base + 192000 added), the
train-done line counts THIS session (windows 3000, bytes 192000) and
the final-loss line aggregates the same session. Letters
(the letters, not the verdict word, govern): (A) TABLE SURVIVES: final
loss ~2.95-3.20 AND the OUTBIAS row keeps growing past the loaded
table with NO freeze (no plateau) while WOUT grows but the loss does
NOT climb => the warm-start/warmup-ramp direction is validated =>
dose/window engineering on the warm model next (an eta_out ramp), not
a new axis; (B) TABLE ERODES: final loss materially ABOVE t8 3.032
(e.g. > 3.5) with WOUT growth => WOUT re-learning re-drowns even the
fully-fit channel => the temperature-clamp/logit-clamp axis becomes
the design priority; (C) LOSS < 3.005: the FIRST true sequence-learning
escape in the campaign (final below the unigram attractor) => freeze
and analyze before any further run (dose-response on the warm
substrate: which knobs moved it); (D) any 11-21-band row OR the banner
merge-failure signature (eta_out shown 0.000) => artifact anomaly =>
full analysis, no loss interpretation (a banner failure = a
wiring/flag bug, fix the harness before re-running); (A2) the honest
null: flat exactly at the t8 level with the OUTBIAS row plateaued =>
the dose 0.002 is too weak to matter on the warm substrate => a dose
ladder (0.004 / 0.008) on the warm model. Dose context (the t9
cold-run landmarks): final 3.183/0.132, WOUT l1 2194.9, OUTBIAS cap
15.10; the threshold-lock class ~500-570 (t9altc/t10) is the expected
drowned-mass class if WOUT grows large. Verdict gate: rides the
standard gate_escape family (loss < 2.7 or acc > 0.20, sustained
4-of-last-6) like every t3+ descendant; the letters govern.

Gate thresholds (t1): decide IN-BAND first — final loss in [2.75, 3.35] (order-0
entropy H1 = 3.005 +/- 0.35) AND final acc in [0.10, 0.22] (unigram argmax ~
0.158). In-band, judge the WOUT drift rel_l1 = ||final-init||_1 / ||init||_1
(measured against PINNED init): kp decays the readout TO ZERO, so annihilation
sweeps the whole init norm => rel_l1 ~ 1.0; PASS_PROVEN iff 0.8 <= rel_l1 <=
1.5. A PINNED readout would give rel_l1 ~ 0; in-band with rel_l1 <= 0.3 means
the attractor was reached with the readout alive — kp-decay annihilation is
REFUTED (ATTRIBUTION_FAIL). Out-of-band runs, and rel_l1 in the grey zones
(0.3, 0.8) or (1.5, inf), are AMBIGUOUS. t2 PASS iff |final_loss(t2) -
final_loss(t1)| <= 0.15 and |final_acc(t2) - final_acc(t1)| <= 0.03 — learn-bias
must change nothing.
HELP
    return 0
}

exit_bad_task() {
    write_usage
    exit 2
}

# --------------------------------------------------------------- all chain

run_all() {
    # t1 -> gate -> t2 -> gate -> t3 -> (t3b if not escaped) -> (t3c+t3d if
    # t3b STALLED) -> (t3e if t3d STALLED) -> t4 -> fallback hint. Gates are
    # never skipped: each stage's data is only interpretable if the previous
    # gate passed, so any failed/ambiguous gate stops the chain.
    echo "ladder: t1 -> gate -> t2 -> gate -> t3 -> (t3b if not escaped) -> (t3c+t3d if t3b STALLED) -> (t3e if t3d STALLED) -> t4 -> fallback hint"

    run_and_verdict t1
    if [ "$task_verdict" = "PASS_PROVEN" ]; then
        echo "-- t1 PASS_PROVEN: mechanism reproduced; proceeding to t2"
    elif [ "$task_verdict" = "AMBIGUOUS" ]; then
        echo "-- t1 AMBIGUOUS: re-diagnose (see numbers above) before touching anything else"
        return 1
    else
        echo "-- t1 $task_verdict: stopping — attribution gate failed (fix t1 first)"
        return 1
    fi

    run_and_verdict t2
    if [ "$task_verdict" = "PASS" ]; then
        echo "-- t2 PASS: learn-bias confound excluded; proceeding to t3"
    else
        echo "-- t2 $task_verdict: stopping in all-mode — confound gate failed"
        return 1
    fi

    run_and_verdict t3
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t3 ESCAPED: plateau broken — per task.md the next lever is T4 tuning/data, not more knobs"
        return 0
    fi
    if [ "$task_verdict" != "STALLED" ]; then
        # INCOMPLETE/LAUNCH_FAIL t3 = no gate data; running t3b would skip a failed gate.
        echo "-- t3 $task_verdict: stopping in all-mode — t3 must complete before t3b is comparable"
        return 1
    fi
    echo "-- t3 STALLED at the plateau; trying t3b (eta-out 0.1, nothing else changed)"

    run_and_verdict t3b
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t3b ESCAPED: plateau broken — per task.md the next lever is T4 tuning/data"
        return 0
    fi
    if [ "$task_verdict" != "STALLED" ]; then
        # INCOMPLETE/LAUNCH_FAIL t3b = no gate data; t3c/t3d replicate t3's exact
        # dynamics, so they can only be read against a completed t3 STALLED state.
        echo "-- t3b $task_verdict: stopping in all-mode — t3b must complete STALLED before t3c/t3d are comparable"
        return 1
    fi
    echo "-- t3b $task_verdict: eta-out 0.1 did not escape either; probing the two one-knob discriminators (t3c/t3d)"

    run_and_verdict t3c
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t3c ESCAPED: eta magnitude was the t3 runaway cause — per task.md the next lever is T4 tuning/data"
        return 0
    fi
    if [ "$task_verdict" != "STALLED" ]; then
        # INCOMPLETE/LAUNCH_FAIL t3c = no gate data; same convention as t3/t3b.
        echo "-- t3c $task_verdict: stopping in all-mode — t3c must complete before t3d is comparable"
        return 1
    fi
    echo "-- t3c $task_verdict: eta-out 0.008 did not escape; compare its drift lines with t3's runaway before concluding"

    run_and_verdict t3d
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t3d ESCAPED: learning BIAS damped/parked the t3 runaway — per task.md the next lever is T4 tuning/data"
        return 0
    fi
    echo "-- t3d $task_verdict: learn-bias did not break the plateau either"
    echo "the eta-out map middle (0.008..0.05) is unmeasured; probing it with t3e = t3 + --eta-out 0.025"

    run_and_verdict t3e
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t3e ESCAPED: the mid-gap eta-out 0.025 broke the plateau — per task.md the next lever is T4 tuning/data"
        return 0
    fi
    echo "-- t3e $task_verdict: eta-out 0.025 did not escape either — running t4, the structural on-ramp (--init-wout zero: the saturated-softmax dead zone is never reached by construction)"

    run_and_verdict t4
    if [ "$task_verdict" = "ESCAPED" ]; then
        echo "-- t4 ESCAPED: zero-init readout broke the plateau — the on-ramp is the structural fix; per task.md the next lever is T4 tuning/data"
        return 0
    fi
    echo "-- t4 $task_verdict: --init-wout zero did not escape either — on-ramp exhausted; the remaining candidates are L2/decay on WOUT and temperature/clamp"
    echo "try fallbacks one at a time: f1..f5"
    echo "  reminder: each fallback is one run, one knob change (so any improvement is attributable):"
    echo "    f1 = t3 + --kp on --kp-decay 0      f2 = t3 + --adam-eps 1e-4"
    echo "    f3 = t3 + --adam-beta2 0.99         f4 = t3 + --steps-per-byte 3"
    echo "    f5 = t3 + --noise-std 0.01"
    echo "  e.g.: bash run_experiments.sh f1"
    echo "  help: bash run_experiments.sh help   # t3e = t3 + --eta-out 0.025 (midpoint)"
    return 0
}

# --------------------------------------------------------------- main dispatch

case "${1:-}" in
    t1|t2|t3|t3b|t3c|t3d|t3e|t4|t4b|t5|t5b|t6|t7|t8|t9|t9alt|t9altc|t10|t11w|f1|f2|f3|f4|f5)
        run_and_verdict "$1"
        # A trainer failure or crashed run is recorded in its verdict file — the
        # script itself succeeded and must not end with a traceback.
        exit 0
        ;;
    all)    run_all ;;    # exit code mirrors the chain outcome (1 when a gate stops it)
    status) show_status ;;
    plan)   show_plan ;;
    help)   show_help ;;
    *)      exit_bad_task ;;
esac
