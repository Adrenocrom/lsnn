# Part-2 Wave Review (2.1 spike-skip + 2.3 K steps/byte) — ADVERSARIAL REVIEW

Reviewer: hostile-but-fair senior GPU/systems reviewer. Date: 2026-12-09.
Scope: wave 1 (2.1 spike-skip) + wave 2 (2.3 `--steps-per-byte`) against part2_design.md
(binding spec). I am read-only on source/tests; all findings re-derived from code, not
comments. Test suite executed once via TestTool(Rust): **221/221 green**
(70 unit + 1 batch_control_e2e + 3 chat_e2e + 13 cli_e2e + 54 cpu_contract +
80 gpu_contract; both comment-only tmp targets compile to 0 tests). The claimed count
matches exactly.

---

## VERDICT: **BLOCK**

The engine core (WGSL guards, dense refs, kinds plumbing, validation, memory guard,
workgroup pins) is clean and honestly built — I verified nearly every engine-level claim
against the code and the hardware suite. But the wave's own headline claim —
"K=1 (default) keeps every command stream byte-identical ⇒ all existing pins stay green
by construction" — is **false for the run/chat learn paths**: the caller refactor
substituted a wrong target slice into the engine call, silently corrupting the learning
signal in two of four modes at the DEFAULT setting, and no test in the suite can see it
(all e2e learn assertions count steps, never loss values or learned weights). A green
221/221 does not clear the callers; ship is blocked until C1 (and ideally M1/M2) are
fixed with a loss-value pin added.

---

## FINDINGS (severity-ranked)

### CRITICAL

**C1 — run/chat learn feeds train on the WRONG target byte (self-prediction), at every K
including default K=1.**
`src/run.rs:566-574` and `src/chat.rs:678-686`: the wave replaced the legacy engine call
`run_window_steps(&line[done..], Some(&targets[done..done+steps]), ...)` (targets =
next-byte vector, built at run.rs:554-557 as `line[1..] + tail_target`) with
`run_window_steps_kinds(&exp, Some(&exp_targets[..]), ...)`, where
`exp_targets = chunk.iter().flat_map(|&b| repeat(b).take(k))` — the **fed bytes
themselves**, repeated K times. At each boundary step (kind Scored) the engine uploads
that byte as the target column: GPU `loss_delta` computes DELTA against
p(current_byte | context-including-current_byte) instead of p(next_byte | context), the
P4..P8 passes learn self-prediction, and `host_outputs`' Scored arm recomputes the
printed loss from the same wrong target (`tg[slot]`). Consequences, re-derived:
(1) run/chat learn runs teach self-prediction — deterministic, but a silent semantic
regression of the learning signal; (2) the K=1 command streams and learned weights in
run/chat learn feeds are NOT byte-identical to the pre-wave engine, contradicting the
wave-2 contract and gpu.rs module docs ("kinds == None keeps every existing caller
byte-identical" holds, but these callers no longer pass the legacy bytes); (3) every
printed per-line loss value in learn mode is wrong (hit/acc flags use `targets[done+m]`
and are correct — the mismatch is itself a smell a loss-pin would surface).
Contrast: `src/train.rs:597-599` does it RIGHT (`targets[wtt*b + bb]` at boundary) and
T25(i)/(iii) build correct fixtures engine-side — the bug is exactly in the two files
T25 does not drive via their real feed_line code. Note the same two files feed
`exp_targets` even for the all-Frozen (learn off) path where targets are ignored — so
learn-off is unaffected, which further explains how the suite stayed green:
`cli_e2e.rs::b_run_repl_learn_stats_quit`, `c_run_learn_off_on_save`,
`chat_e2e.rs::k_chat_turns_and_stats` assert steps_trained counts and tape shapes only.
**What I re-derived:** legacy slice from the git diff hunk; per-step upload rule
(`slot[b+s] = tg[t·b+s]`, gpu.rs:1911-1935); host Scored recompute reads the passed
targets (gpu.rs:2170-2190); train.rs's correct construction for comparison.
**Test that would catch the class:** a cli/chat e2e or engine-level test pinning the
per-line loss VALUE of a learn feed against the pre-wave behavior (or simply asserting
`out.losses[boundary] == -ln p(next_byte)` for a known fixture), plus a run-mode
learn-vs-legacy W-bits pin. Proposed: `cli_e2e::run_learn_loss_value_pin`.

### MAJOR

**M1 — Empty-line REPL feed is a hard error at K>1 (both run and chat).**
`src/run.rs:500-514` and `src/chat.rs:621-633`: `let group = vec![b'\n'; k]` is passed
as the *pre-expansion byte slice* into `expand_steps_per_byte(&group, k, ...)` — which
expands EVERY byte into K steps — yielding `exp.len() == k·k` bytes and `k·k` kinds,
then declares `steps = k`. The engine's first validation (`bytes.len() != t_len·b`,
gpu.rs:1832) rejects it: every empty line (a documented legitimate feed — scored when
learn is on, frozen otherwise) returns `Err(GpuError::Memory("bytes length must be
steps*batch"))` and aborts the REPL session whenever `--steps-per-byte > 1`. Correct
call: `expand_steps_per_byte(&[b'\n'], k, ...)`. At K=1 the shape degenerates correctly,
which is why nothing green covers it, and bench/train never feed empty lines. The
comment cites §D.4 "empty-line feed becomes one K-step group" — the code builds K
groups instead.
**Test that would catch:** any e2e or engine-level arm feeding `&[]`/empty line with
`--steps-per-byte 2` (exit/loss shape), e.g. extend chat_e2e with a K=2 session
containing an empty line.

**M2 — T25(v) deviates from binding spec §E(v) and leaves train.rs's K>1 burn-in patch
uncovered; one claimed sub-pin does not exist in code.**
Design §E (v) prescribes: "T17 harness at K=3, burn=1 byte group after reset" — i.e. a
masked→unmasked transition INSIDE the window. Implemented instead
(tests/gpu_contract.rs:5629-5707): ALL FOUR byte groups masked (burn = T, the fully
masked T17(v) shape) and kinds hand-built in the test (MaskedLearn for every step),
not produced by train.rs's per-group patch (`mask_group = wtt < burn_bytes`,
train.rs:585-593). Failure classes left uncovered: (a) train.rs's burn_bytes mask patch
logic has zero K>1 coverage (at burn=T an inverted patch, e.g. `wtt >= burn_bytes`, is
indistinguishable in this arm); (b) the only-SOME-groups-masked semantics (MaskedLearn
prefix + Scored suffix in one call) is never exercised at K>1. Additionally the in-test
comment claims "assert only finiteness/determinism: ... a RERUN of the same protocol
gives bit-identical W bytes" (tests/gpu_contract.rs:5700-5701) — no rerun exists; the
code asserts only `w_finite`. Vacuous sub-claim.
**Test that would catch:** T25(v′) at burn=1 asserting: masked group-0 losses exactly
0.0, WOUT/BIAS bit-frozen across it, boundary losses finite>0 from group 1 onward, and
a real second run compared bit-for-bit.

**M3 — User-facing doc claim "eligibility traces (NEUR.x1) PAUSE during held steps" is
false in shipped code.**
traces (P7) is dispatched *unconditionally* in encode_step (src/gpu.rs:1645, outside
both `if learn` blocks) and writes `NEUR.x1 = alpha*x1 + z` (src/shaders.wgsl:904) on
every step, including held/ Frozen steps of K-groups. Only `X1IN` (trace_input, gated
behind `if learn`, gpu.rs:1626-1627) and EPSA (update_eprop, gated) actually pause. The
design itself is internally contradictory (§D.1 "NEUR.x1 and X1IN do not update /
traces PAUSE" vs §D.2(2)/§D.4 reduced pass set "P0,P1,P2,P3,**traces**"), and the
implementation resolved it mechanically (reduced set incl. traces — the
shader-unchanged reading), but then propagated the false half of the claim into:
README.md:368 ("eligibility traces NEUR.x1/X1IN deliberately PAUSE during held
steps"), src/gpu.rs:97-98 ("NEUR.x1/X1IN do not update"), and the train/run/chat/gen
cfg-doc comments. Material consequence for users: boundary-step eligibility
`e = ψ·(x1^{t−1} − β·ε_a)` DOES include trace history accumulated across held steps, so
K>1 gradients are not "aligned to macro-steps" in the x1 channel — deterministic and
bit-reproducible, hence everything green, but the documented rationale ("input
residuals do not inflate") covers only X1IN. Either the docs must say "X1IN and EPSA
pause; NEUR.x1 continues to integrate z across held steps" or the engine must gate
traces on kinded held steps (a dispatch-shape change 2.3 declared out of scope).
**Test that would catch:** a behavioral pin (K=2 held step where group byte fires:
assert x1 advanced across the held step — pinning the REAL semantics), or a doc-drift
pin after the doc fix.

### MINOR

**m1 — `run_burnin_window` silently narrows a legal legacy call: (learn=false,
targets=None, masks>0) now errors.**
The kinds wrapper (src/gpu.rs:1755-1769) builds a `MaskedLearn × masked + Scored ×
rest` vector regardless of `learn`; on a frozen call the Scored tail trips the new
"Scored kinds require targets; none given" guard (src/gpu.rs:1884-1892). The pre-2.3
engine accepted this call (frozen masked window: sentinel upload, no learning). No
in-tree caller is affected (train.rs always passes learn=true + targets; T17 likewise),
and the item is `#[allow(dead_code)]` contract API — but the pub doc comment still
implies "learn = true REQUIRES Some(targets)" (i.e. learn=false need not), so a future
frozen caller hits a regression with no test. Correct shape would be Frozen+sentinel
kinds for a frozen call (needs either a new kind or the legacy None+masked path).
**Test:** an engine-level frozen masked-window arm.

**m2 — K>1 noise-substream cadence change is "documented" in the design but not in the
README.**
`noise_window_index` advances once per `encode_window` (gpu.rs:1999-2003); at K>1 a
window of T bytes runs `ceil(T/(window/K))` calls, so the SplitMix64 noise substream
ordinal advances per CHUNK, not per window — deterministic and self-consistent, but a
user's `--noise-std>0` K=3 run keys a different substream schedule than the design's
"window ordinal" story, and design §D.4 explicitly labeled this "documented, documented"
while README.md's §--steps-per-byte (lines 362-386) never mentions it. Only
--noise-std>0 + K>1 runs are affected (run/chat/gen hardcode noise_std 0.0 at
run.rs:282 / chat.rs:345 / gen.rs:85). Doc gap; T18's kinds=None determinism is
unaffected and stays green.
**Test:** README content pin, or T18-style substream-extension arm at K=2 (if the doc
is fixed instead: a one-line README edit).

**m3 — Skip-ENGAGEMENT has no automated fence (honest limit of a bit-exact skip).**
T23 is bit-identity-only: a guard that never fires is bit-identical to dense by
construction, so no bit test can prove the skip is *taken*; the textual drift guard pins
presence of `if (zc != 0.0)` exactly twice (tests/gpu_contract.rs:270-278), and the perf
evidence (0.562→0.635/0.639 learn windows/s, frozen 10.0/10.9 windows/s on the RTX 5060
Ti) lives only in the comment-only tests/tmp_bench_part2.rs header. The design's §F.6
A/B was executed and recorded — but its fence is a comment, not a test. Accepted risk
per design §E; recorded here so nobody mistakes T23 for an engagement pin. (What T23
DOES catch, re-derived: inverted compares — mixed/all-firing arms diverge from dense;
non-binary z — CT_Z_BINARY + mixed arms; dense-ref divergence; silent-term corruption —
all-silent CUR==uploaded-zero pin with negative W entries making the −0.0 accumulation
real; wrong z fixture — firing ≠ silent non-vacuity asserts. It cannot catch: guard
removed-but-textually-present-with-constant-false-z, and performance regressions.)

### NIT

**n1 — `run_burnin_window` doc comment describes a nonexistent "kinds = None tail slot"**
(src/gpu.rs:1740-1746): there is exactly one kinds vector whose tail is `StepKind::Scored`
(src/gpu.rs:1763). Doc-only lie; code is correct.

**n2 — `tests/gpu_contract.rs` is not strictly append-only.** Two pre-existing lines
changed: the import (`use gpu::{Engine, GpuError, StepKind};` at file head) and EOF
newline normalization (`}` previously without trailing newline). The
shader_source_drift_guard body was extended in place — but that extension is itself
mandated by the design (§E (iv): "drift-guard extensions to shader_source_drift_guard
(same file, no new T)"). No existing test body/assertion was altered; T3–T22 bodies
byte-identical in the diff. Judged faithful-equivalent, noted for the record.

**n3 — Cargo.lock carries an unrelated serde 1.0.229→1.0.230 bump** inside the wave
diff; unrelated to Part 2, harmless (no code change), but every hunk should trace to
the wave.

Also noted (not defects, verified): the impl-agent-reported deviations I judgment-call
as **(a) faithful-equivalent readings**:
- kinds per engine STEP with phase-major emission instead of §D.2(4)'s per-slot
  `bytes.len()*K` kinds — the design's own D.2(2) mandates kinds.len()==steps, so D.2(4)
  was self-inconsistent; the implementation resolved it in the conservative direction.
  Sound because the expansion is stream-uniform (every stream's group m occupies exactly
  steps [mK, mK+K)), so one kind per step fully describes the row; train.rs documents
  the reasoning and T25 pins the B=1 degenerate case. Verified train.rs emission is
  correct (real targets at boundary steps — unlike C1's callers!).
- Frozen-slot learn-call losses = GPU 0.0 column instead of recompute: the ONLY reading
  consistent with §D.1/T25(iii) ("losses exactly 0.0 at held slots"); the design's
  §D.2(3) "recompute when targets provided" would have manufactured nonzero garbage at
  held slots. The sentinel upload guarantees the GPU column is exactly 0.0.
- MaskedLearn slots take the GPU column regardless of no_target_steps: identical value
  (kernel writes 0.0 on the no-target branch); the legacy `step < no_target_steps`
  branch remains for kinds=None.
- run_window_steps retained as `#[allow(dead_code)]` contract API: exercised by T24(ii),
  T25 manual-reference arms, T10, T16-class tests; production now enters through
  run_with_kinds(None) — byte-identical legacy rule preserved verbatim in the None arm
  of the upload loop (gpu.rs:1929-1940), kinds-length validation enforced
  (gpu.rs:1816-1821, GpuError::Memory, house wording class).
- T25(iv) hot-start (×16 input weights) — necessary and correctly justified: cold
  [3,6,3] is silent ⇒ ψ≈0 ⇒ no eligibility ⇒ WOUT drift pin would be vacuous.
- src/tests.rs governance literal edit (`mode_governance_rejects_foreign_flags`
  expected GEN acceptance list grew by `--steps-per-byte`): forced by a legitimate
  flag-list growth; the pin's semantics (foreign flag rejected with the exact accepted
  list wording) is preserved; documented in-test. Acceptable.

---

## INVARIANTS RE-DERIVED FROM CODE (tasks 4a–4f)

**4a deliver/readout skip — VERIFIED.** z domain: the ONLY `.z` writer is `integrate`'s
`zf = select(0.0, 1.0, z)` (shaders.wgsl:529,538; grep confirms no other `.z =`), so z ∈
{+0.0, +1.0} exactly, never −0.0. Guard sites: `let zc = NEUR[...].z; if (zc != 0.0) { acc
= acc + W[...]*zc; }` (shaders.wgsl:461-464, 562-565) — the compare feeds control flow
only; the only new local is f32 `zc` (a load), no bool value materialized; no
`let keep`/`select(…)`/new loop-carried bools anywhere in either hot loop (verified by
reading both kernels in full + the drift-guard's textual ban). Skipping changes zero
floating-point ops on the taken path: the suppressed op is exactly one
multiply + one add per silent term; on fired terms nothing changes; the accumulator
starts at literal `+0.0`, only adds finite products, and skipped terms would have added
±0.0 (`(+0)+(−0)=+0`, `acc` can never be −0.0) — bit-identical under any
fma-contraction choice since the guarded expression text equals the dense text
byte-for-byte. Silent-arm passthrough: deliver writes only `CUR[dst] = CUR[dst] + acc`
— with acc = +0.0 the add is exact identity (CUR untouched in value; note the kernel
still performs the read-modify-write, "untouched" is about VALUE, and T23 pins raw
bytes); readout writes `Y = P.kappa*Y + acc` — kappa·Y+0.0 == kappa·Y exactly; T24(ii)
pins the production-engine version (v==+0.0 bits, z==0 bits, Y==kappa·bias bits, pred
== n_out−1). Guard scope: deliver's branch is workgroup-uniform (all 64 lanes share
gid.z layer + gid.y batch and iterate the same c — verified from the kernel decode);
readout's is per-lane at B>1, uniform at B=1 — matches design §B.1. Dense refs: TRUE
verbatim copies (compared line-by-line against the guarded kernels' outer structure and
the design's original loop text; identical dispatch guards, identical expression text,
no guard). Not dispatched in production: Pipelines has no dense fields (grep: only a
doc mention at gpu.rs:85). T23 compares RAW BYTES (read_back_bytes → Vec<u8>
assert_eq) and the arms are non-vacuous: mixed fixture fires 2 of 80 units
((j·29+7)%37==0 ⇒ j∈{24,61}), W seed spans −0.375..+0.375 with negative entries (so the
dense silent path genuinely forms −0.0 terms), firing≠silent asserted for both kernels,
and each arm re-uploads the full fixture between runs (read-modify-write hygiene) with
a skip→dense→skip run-invariance check. Residual gap: see m3 (engagement).

**4b dense refs — VERIFIED** (see above; T23 cannot pass with a wrong fixture: the
`assert_ne!(fire, silent)` arms prove dispatch liveness, the silent CUR==zeros pin
proves ±0.0 accumulation, and an inverted guard is caught by mixed/firing divergence).

**4c kinds machinery — VERIFIED with the C1 exception.** K=1 identity: encode_window's
None arm reproduces the legacy two-rule upload `Some(tg) if !masked => tg[..], _ =>
NO_TARGET` byte-for-byte (gpu.rs:1929-1940) and `learn_gates[t] = learn` (the loop
pre-fill); kinds-path at K=1 (all-Scored) differs from None ONLY in taking the kinds
match arms, where Scored → `Some(tg)` upload + learn gate true — same bytes; T25(i)
pins raw bits across plain vs all-Scored vs 4× single-step calls (the train loop's
K=1 chunk shape) vs burn-in-0 wrapper, all engine-level. Stale-DELTA trace: DELTA is
written ONLY by loss_delta with a real target (sentinel branch writes LOSS=0 and leaves
DELTA untouched — unchanged kernel); Frozen kind ⇒ learn_gates[t]=false ⇒ P4..P8 (the
only DELTA readers) never dispatched that step, and loss_delta (P3, ungated) with the
sentinel performs no DELTA write ⇒ a held step cannot consume OR re-teach stale DELTA;
the next Scored step rewrites DELTA in its own P3 before P4 reads it (per-step pass
order, one compute pass per step). MaskedLearn learns-through passes but sentinel
target ⇒ DELTA untouched ⇒ consumes the PREVIOUS boundary's DELTA — the legacy
masked-window semantics at ×K, by design; in train.rs MaskedLearn occurs only for
`wtt < burn_bytes` groups of a post-reset window, and the reset protocol zeroes DELTA
before it (reset_state → chunk delta, gpu.rs:2680-2682) ⇒ cold DELTA in every train-
path masked group. No engine-level guard forbids MaskedLearn on a non-reset window
(that is unobservable to the engine) — convention only, risk accepted by design and
fenced by T25(v) at engine level (though train.rs's patch itself is uncovered — M2).
Validation: kinds.len()==steps enforced (gpu.rs:1816-1821); Scored-without-targets and
learn-without-targets-not-all-Frozen both rejected (gpu.rs:1849-1892); K>window
rejected at CLI (validate_flags) and, if it ever slipped through, the engine's
steps<=window check plus the .max(1) floors turn it into a Memory error, never
corruption. Noise substreams: identical at K=1 (one call per window, per-call payload,
index advance per call, unchanged); at K>1 MORE calls per window ⇒ faster substream
ordinal advance — deterministic, design-sanctioned §D.4, README gap recorded as m2;
with noise_std==0 the zero path consumes no draws and payload rows are constants, so
chunk shapes cannot diverge values (this is what makes T25(ii)/(iii) valid).
MAX_STEPS_PER_BYTE=16: purely a CLI cap; expand/boundary use k generically
(saturating_sub / step_by), bytes_per_call = window/K generic floor — no power-of-two
assumption anywhere (checked).

**4d T25 — mostly non-vacuous, one vacuous sub-claim (M2).** (i) includes
run_burnin_window(masks=0)==run_window raw-bits ✓; (ii) kinded FFF vs 3× manual frozen
calls, raw bits on neur/y/x1in, losses asserted exactly 0.0 ✓ (noise off per design —
required, since the kinded call advances noise_window_index once vs manual's many);
(iii) kinded F,F,S vs manual frozen+scored: raw-bit W/WOUT/bias equality ✓, held
losses exactly 0.0 + boundary finite>0 ✓, learn=false control leaves W bit-identical
to init ✓ (assert at tests/gpu_contract.rs:5481-5491) — and it could NOT pass if the
kinds path silently bypassed kernels, because the manual comparison learns too: a
kinds-path bypass would leave m_kind at init while m_manual moved.
Caveat: T25(iii)'s fixtures build targets correctly, so THIS test cannot see C1.
(iv) hot-start non-vacuity ✓ (drift pins >0 with the same hot-started init as
reference), expansion shape pinned per call, steps_trained-untouched meta pin ✓;
(v) engine-side MaskedLearn handling pinned (losses 0.0, WOUT/BIAS bit-frozen ✓) but
weaker than spec (M2) and its W-determinism sub-claim is unimplemented.

**4e flag governance — VERIFIED.** `--steps-per-byte` in TRAIN_FLAGS (main.rs:181-184),
RUN_FLAGS (186-188), GEN_FLAGS via explicit addition (192-194), KNOWN_FLAGS (196-203);
CHAT_FLAGS const alias untouched and pinned by ptr::eq in BOTH pre-existing
(src/tests.rs:309) and new tests; parse arm via num_u32; single-pass validation with
two distinct house-shaped errors (0/17 range, K>window); banner line in all four modes;
README: four flag tables + parameters row + a full semantics section; USAGE extended and
pinned by run_help_contains_table additions. The edited governance literal is
acceptable (n2 rationale).

**4f contract safety — VERIFIED.** Diff contains ZERO hunks in savefile.rs (VERSION 4,
sections, Meta untouched); zero new buffers (no Buffers::new hunk; T26 pins
no-var<workgroup> + guard formula message verbatim, breakeven arithmetic re-derived:
syn·4 = 325,058,560; guard(23) = 4,400,873,472 > 2^32; guard(22) = 4,223,664,128 ≤
2^32 ✓); reduce_* kernels untouched (no WGSL hunks below the header note; T14/T15 +
batch harness green); dew_quant/f16 pack/unpack and host mirrors untouched (no hunks);
update_eprop untouched (no WGSL hunks belong to wave 2 — wave-2 hunks are rust+docs
only: shaders.wgsl hunks are exactly the 2.1 header comment, the two guard edits, and
the dense-ref additions; all wave-1); 4 GiB formula untouched in code and re-pinned by
T26(i) including the exact message string; host_outputs' legacy tail preserved for
kinds=None. Bench/probe files compile to 0 tests (verified in the run output:
"running 0 tests" for both tmp targets) and are comment-only by inspection.

**Test suite (task 5):** 221/221 green in one run — 70 unit, 1 batch harness (374 s,
the slow one), 3 chat, 13 cli, 54 cpu-contract, 80 gpu-contract. Matches the claim.

**Not fully re-derivable (explicit honesty):** (1) bit-exactness of guarded-vs-unguarded
under fma contraction is compiler/driver-dependent by nature — I verified the *argument*
(text identity + ±0.0 term algebra + order preservation) from source and the *empirical*
pin on the real RTX 5060 Ti via T23's raw-byte comparisons; (2) NVIDIA-615 SIGILL safety
is an empirical property of a buggy driver compiler — the WGSL text satisfies the
documented-safe control-flow-only shape, and all 80 GPU tests constructed pipelines from
this very module on the affected hardware (the canary passed); neither can be proven
from source alone.

---

## REGRESSION FENCE (what protects each invariant)

| invariant | protecting tests (existing unless noted) |
|---|---|
| skip bit-identity vs dense (3 arms × 2 kernels, raw bytes) | T23 + run-invariance + non-vacuity asserts |
| z binary premise / guard shape / exactly-two guards / no bool-value materialization / dense refs guard-free | shader_source_drift_guard (CT_Z_BINARY, CT_SKIP_GUARD count==2, "let keep" ban, dense-section negative pin) |
| production-engine skip (silent exact zeros, kappa·bias, learn det bits, all-layers-advance) | T24 (i)-(iv) |
| NVIDIA-615 canary | every GPU pipeline construction (80 gpu tests on the 5060 Ti) + textual `let keep`/bool_keep ban |
| K=1 kinds plumbing identity (all four call shapes incl. burn-in-0) | T25 (i) raw-bit pins (engine level; **does NOT cover run/chat feed_line targets — C1's hole**) |
| kinds-len / stale-DELTA / Scored-needs-targets validation | direct GpuError paths in encode_window (error-class exercised only implicitly — no dedicated negative test exists; add one) |
| Frozen intermediates never re-teach stale DELTA (engine semantics) | T25 (ii)+(iii) manual-composition bit pins; T17 (legacy masked window) |
| train-path MaskedLearn at K>1 (mask patch, transition) | **NO TEST (M2 hole)** — proposed T25(v′) burn=1 + transition |
| K=3 e2e learning + expansion shape | T25 (iv) (hot start, drift>0, shape) |
| engine-side MaskedLearn composition (frozen WOUT/BIAS) | T25 (v) (weaker than spec; rerun claim vacuous) |
| 4 GiB guard message + breakeven + zero-new-buffers + wg count | T26 (i)+(ii)+(iii) |
| batch-mean reduce (543/558/576) | T14, T15, batch_ctrl_b1_b8_b32 harness — WGSL untouched |
| legacy kinds=None byte-identity (T3-T22) | untouched tests, all green |
| savefile VERSION 4 / sections / Meta | no diff + T6/T16/T22 green |
| noise determinism (kinds=None) | T18 (K>1 cadence doc: m2 gap) |
| flag governance + alias + usage | p2_steps_per_byte_parse_default_values_and_governance, p2_steps_per_byte_governed_flags_mode_sets, mode_flagsets_match_contract, chat_flagset_matches_run, run_help_contains_table, mode_governance_rejects_foreign_flags (edited literal) |
| **run/chat learn target correctness** | **NO TEST (C1 hole)** — proposed run_learn_loss_value_pin e2e/engine arm |
| **empty-line feed at K>1** | **NO TEST (M1 hole)** — proposed K=2 empty-line session test |
| EPSA packing / dew_quant mirrors frozen | T22 (both fns), T14, T16 — untouched |

---

## SUMMARY OF FINDINGS BY SEVERITY

- CRITICAL: 1 (C1 run/chat learn target corruption — silent, default K affected,
  untestable by the current suite)
- MAJOR: 3 (M1 empty-line K>1 hard error; M2 T25(v) spec deviation + vacuous rerun
  claim + uncovered train.rs K>1 mask patch; M3 x1-pause doc claim contradicts code)
- MINOR: 3 (m1 run_burnin_window frozen-call narrowing; m2 K>1 noise cadence doc gap;
  m3 no automated skip-engagement fence)
- NIT: 3 (n1 burnin doc lie; n2 test-file not strictly append-only — import line +
  EOF newline, mandated extension; n3 unrelated Cargo.lock bump)

**Bottom line:** engine wave-1/wave-2 core is shippable-quality and honestly fenced;
the caller layer in run.rs/chat.rs is not. Fix C1 (one-line-class change: build
exp_targets from the next-byte `targets` slice repeated per K) plus M1's byte count,
re-run the suite, add the loss-value pin; M2/M3 can follow as test/doc PRs.

---

# FIX WAVE (2026-12-09)

Fix wave over this report's findings. All edits via SearchAndReplaceTool (replace-file
tools never touched existing files); tests/gpu_contract.rs strictly APPEND-ONLY (no
existing test body edited). Suite executed TWICE via TestTool(Rust) after the fixes —
**225/225 green both runs**: 70 unit + 1 batch_control_e2e + 3 chat_e2e + 13 cli_e2e +
54 cpu_contract + 83 gpu_contract (80 previous + T27 + T28 + T29; the comment-only
tmp_bench_part2/baseline_probe targets still compile to 0 tests). All previous counts
hold (221 → 225 = +T27/T28/T29; cli_e2e 13 → 14 = +the M1 e2e pin; gpu_contract 80 →
83 = +T27/T28/T29).

## FIX-C1 (CRITICAL) — run/chat learn feeds trained on the WRONG target byte

**Root cause:** the wave-2 caller refactor substituted a self-prediction target slice
into the engine call — `exp_targets = chunk × K repeated fed bytes` at run.rs:566-574 /
chat.rs:678-686 — instead of the legacy next-byte targets the pre-2.3 code passed
(`Some(&targets[done..])` from `targets = line[1..] + tail_target`), so the scored
boundary step learned `p(fed_byte | context)` instead of `p(next_byte | context)` at
every K including the default K = 1.

**Fix:** both callers now build the NEXT-byte target slice per expanded row
(`src/run.rs` and `src/chat.rs`, feed_line chunk loop): the boundary step's target is
the byte AFTER the group — the next expanded-row byte in-line, the next chunk's first
byte at an interior chunk end (exactly the legacy full-line target vector's sliced
entry), and `tail_target` (the line's real `'\n'` / stream follow-up byte) at the line's
final slot — never an invented byte. Held (Frozen) slots carry the inert fed byte (the
engine uploads NO_TARGET for learn-path Frozen steps). The SAME slice is passed for
frozen calls (`learn = false`), reproducing the legacy `Some(&targets[..])` frozen
upload + host-recompute tape. The empty-line feed's boundary target is the feed's
documented `tail_target = b'\n'`. K=1 with the fix degenerates to the exact legacy
slice (each step is its group's boundary; interior entries = next bytes; final =
tail), which is the regression bar.

**Pins:**
- **`tests/gpu_contract.rs::t27_run_chat_next_byte_target_pins`** (NEW, engine-level —
  justified in-test: the demanded raw-loss/W-bit pins need engine access the CLI e2e
  cannot provide): (a1) K=1 learn feed of `abc` through the REAL `run.rs::feed_line`
  is **bit-identical** (f64 loss_sum bits + W/WOUT/bias/hbias raw bits) to the legacy
  `run_window_steps(chunk, Some(next-byte targets), learn)` replay on a twin engine,
  with a non-vacuity pin (WOUT moved off init); (a2) same for a 12-byte line > window 8
  (interior-chunk boundary target = next chunk's first byte); (a3) K=1 frozen feed ==
  legacy replay bitwise, model byte-frozen; (a4) K=1 empty feed (learn on/off) ==
  legacy 1-step replay bitwise; (b1) K=3 learn feeds through BOTH `run.rs::feed_line`
  and `chat.rs::feed_line` == the manual frozen,frozen,NEXT-byte-scored composition —
  bitwise W bits AND loss values; (b2) **NEGATIVE case**: the C1-buggy
  fed-byte-as-target composition produces DIFFERENT loss bits AND different W bits —
  proving the test detects a C1 regression; (b3) K=3 empty feeds (both callers,
  learn on/off) succeed and match the manual composition bitwise.
- **`tests/cli_e2e.rs::q_run_k3_empty_line_does_not_error`** (NEW) pins the
  user-visible K=3 session behavior end-to-end.
- **`t28 (A2)`** additionally pins the whole train loop at K=1 == the pre-2.3-shaped
  t17 rig bitwise (train.rs was already correct; this extends the K=1 fence to the
  real CLI-loop path end-to-end).

**Verification:** all three suites above green in both full runs; no e2e test had to be
changed (none had encoded the buggy C1 semantics — they asserted step counts and tape
SHAPES only, exactly as the review derived).

## FIX-M1 (MAJOR) — empty-line REPL feed hard-errored at K>1

**Root cause:** both callers fed `vec![b'\n'; k]` as the PRE-expansion byte slice, which
`expand_steps_per_byte` expanded to k·K steps against a declared `steps = k` — the
engine's `bytes length must be steps*batch` guard aborted every session with
`--steps-per-byte > 1` on any empty line.

**Fix:** run.rs ~500 and chat.rs ~621 now expand the SINGLE `b'\n'` byte
(`expand_steps_per_byte(&[b'\n'], k, …)` ⇒ exactly one K-group = k expanded steps), so
declared and expanded lengths agree.

**Pins:** `t27 (b3)` — engine-level empty feeds at K=3, both callers, learn on/off:
no error, one scored byte, bitwise == manual composition; `tests/cli_e2e.rs::
q_run_k3_empty_line_does_not_error` — a real `run --steps-per-byte 3` session whose
stdin leads with an empty line then a normal line: exit 0, no M1 error text, both tape
lines printed, steps_trained ≥ 5.

## FIX-M2 (MAJOR) — train.rs's K>1 burn-in kinds patch uncovered + vacuous T25(v) claim

**Root cause discovered on implementation:** reading train.rs's kinds construction with
the review's derivation ("train.rs MaskedLearn occurs only for `wtt < burn_bytes` groups
of a post-reset window") against the shipping text showed the implemented patch was
`mask_group = wtt < burn_bytes` — UNGATED, i.e. the mask leaked into EVERY window
whenever `--burn-in > 0` (deviating from both the pre-2.3 loop — `if masked_steps > 0
{ run_burnin_window(…, masked_steps) } else { run_window(…) }` — and the review's own
derivation). One-line fix in `src/train.rs` (`mask_group = wtt < masked_steps`, where
masked_steps is 0 off reset windows — gate comment documents the leak it closes); this
restores the K=1 legacy trajectory for burn-in runs and the honest reset-window-only
masking. Plus: T25 (v)'s in-test claim "a RERUN of the same protocol gives bit-identical
W bytes" did not exist in code (as the review said) and the claimed train.rs K>1 patch
coverage did not exist.

**Pins:**
- **`tests/gpu_contract.rs::t28_train_burnin_ksteps_patch`** (NEW):
  - (A1) REAL `train::run_train` at K=3, hot-started (×16 input — T25(iv)/T24(iv)
    idiom, documented in-test), λ_reg = 0 (freeze-total: DELTA cold + λ = 0 ⇒ LJ = 0
    exactly, so ALL learned families freeze; the λ>0 W-creep case stays T17/T19
    territory per the e-prop-state-gotchas contract), reset-every = 1 (the window that
    is both reset AND masked ⇒ the cold-DELTA T17(v) masked shape): burn = 8 = T
    (≥ 2) ⇒ steps=1 vs steps=2 runs differ by exactly one [reset + fully-masked
    window] and the final models are **byte-equal** (W/WOUT/BIAS bit-frozen across the
    masked window); burn = 2 companion (2 masked + 6 scored groups) provably MOVES the
    model (non-vacuity + unfreeze-behind-the-prefix, with the hot-started init
    comparison pinning that the plain window 0 learned).
  - (A1b) the same real run_train call twice ⇒ final models bitwise identical (the
    review's (b) demand on the REAL path).
  - (A2) `run_train` at K=1 (burn=2, reset-every=3, 12 windows) == the pre-2.3-shaped
    `t17_train(2, Some(3))` rig **bitwise** — the gating-leak negative case: the
    ungated `wtt < burn_bytes` patch THIS FIX REMOVED would fail here (mask in every
    window ⇒ different trajectory), so the pin also guards the fix.
  - (A3) K=3 partial burn (burn=2, reset-every=3, 12 hot-started windows): run-to-run
    bitwise identity AND burn=0 vs burn=2 final models differ (the mask is not a no-op).
  - (B) engine-level per-call replay of run_train's EXACT per-call construction at
    K=3/burn=2/cold-DELTA: the masked call's boundary losses are **exactly 0.0** (all
    slots), W/WOUT/BIAS are bit-frozen across the masked K-group call, and the FIRST
    unmasked scored call moves all three families — the masked→unmasked transition,
    the review's (c) — with run-to-run bitwise identity of the whole protocol.
- T25 (v) itself is NOT edited (append-only); its vacuous rerun sub-claim is superseded
  by T28's (A1b)/(A3)/(B) rerun pins, which cover the same composition at K=3 end to
  end, including the real-path call.

**Verification:** green in both runs. Note: arm B's first draft exposed MY test-side
schedule error (a mask without the same-window reset = the stale-DELTA masked shape,
losses ≠ 0) — fixed to the honest cold-DELTA pairing; the final arms pin the real
T17-protocol semantics.

## FIX-M3 (MAJOR) — false doc claim "eligibility traces (NEUR.x1) PAUSE during held steps"

**Root cause:** the docs propagated the design §D.1 half ("NEUR.x1 and X1IN do not
update / traces PAUSE") that the implementation had resolved the other way (reduced
pass set INCLUDES `traces`, which writes `NEUR.x1 = α·x1 + z` unconditionally); only
X1IN (trace_input, behind the learn gate) and EPSA (update_eprop, a learning pass)
actually pause.

**Fix:** corrected every shipped instance of the claim to the true mechanism:
`README.md` `## --steps-per-byte K semantics` (held steps: membrane, Y, rate EMA AND
`NEUR.x1` continue (`x1 = α·x1 + z`); only `X1IN` + `EPSA` pause because their kernels
are learning passes; the boundary eligibility therefore includes trace history
accumulated ACROSS held steps — deterministic); `src/gpu.rs` module doc (~97) and the
`run_window_steps_kinds` design-note doc comment. Grep-verified: no instance of the
false phrasing survives in shipped text (the remaining grep hits are this report's own
quotes and part2_design.md §D.1, which is the historical design text the review flagged
as internally contradictory — out of scope for shipped-text correction: the design file
is a design artifact, not shipped text; noted honestly as a residual).

**Pins:** doc-only fix, no behavioral change; no test pins the phrasing itself. The
mechanism (traces unconditional → x1 advances on held steps) is pinned INDIRECTLY by
the existing T24 (iv)/T25 (iii) bit pins — the review's suggested behavioral x1-pin
was considered and dropped: gating traces is a declared out-of-scope dispatch change,
and a doc-drift pin on prose adds no failure-detection value beyond the review's fix;
noted honestly as an accepted residual.

## FIX-m1 (MINOR) — run_burnin_window narrowed a legal legacy call shape

**Root cause:** the kinds rebuild always emitted a `Scored` tail regardless of the
learn gate, so the pre-2.3-legal frozen masked call `(learn=false, targets=None,
masks>0)` tripped the new `Scored kinds require targets` guard.

**Fix:** `src/gpu.rs::run_burnin_window` now picks the tail kind from the learn gate —
`Scored` on learn calls (real targets), `Frozen` on frozen calls. The Frozen-tail
frozen-call shape reproduces the legacy masked-window semantics exactly (upload arm
`Some(tg) => tg[t·b+s]` with learn=false = the legacy `Some(tg) if !masked` rule when
targets are present; NO_TARGET when they are not; no learning passes anywhere; the host
Frozen arm's recompute / 0.0-coercion is the legacy frozen path op-for-op). The
accepted/rejected call-shape matrix is now documented verbatim in the wrapper's doc
comment (the review's demanded comment matrix).

**Pins:** **`tests/gpu_contract.rs::t29_engine_kinds_validation_guards`** (NEW — in
gpu_contract because every arm asserts exact `GpuError` payloads and raw snapshots the
CLI e2e cannot reach): (m1-a) `(learn=false, None, masks=2)` accepted again and
**bit-identical** (losses + NEUR bytes) to the legacy per-step frozen composition;
(m1-b) `(learn=false, Some(tg), masks=2)`: masked-prefix losses exactly 0.0, tail
losses = legacy recompute, bit-identical to the per-step composition; (m1-c) the
genuinely-invalid `(learn=true, None, masks=2)` still rejected with the exact
stale-DELTA message. T29 chose its own file placement — justified in its header (the
review allowed either; the guards are engine-API surface).

## FIX-n1 + FIX-m2-doc (NIT/MINOR) — doc corrections

- **n1:** `src/gpu.rs::run_burnin_window`'s doc described a nonexistent "kinds = None
  tail slot"; rewritten to the real mechanism (explicit tail kind per learn gate) as
  part of the m1 fix (same doc block, one consistent edit).
- **m2-doc:** `README.md`'s `--steps-per-byte` section gains the noise-substream
  cadence note next to the semantics: the seeded noise field keys on the engine CALL
  ordinal, so at K>1 it advances PER CHUNK rather than per window (deterministic and
  self-consistent; K=1 identical to the legacy cadence) — exactly the review's "one-
  line README edit" remedy for m2.

## GOVERNANCE-VISIBLE EDITS (honest report)

- `src/run.rs` / `src/chat.rs`: `Totals` (struct + `new` + `loss_sum`) and `feed_line`
  are now `pub(crate)` — a TEST HOOK ONLY so T27 can drive the REAL production feed
  paths from the gpu-contract target (which textually includes the modules).
  Behavior-neutral: the production call sites are unchanged and no field values change.
  This is the review-sanctioned pattern ("your call, justify"): the alternative —
  duplicating feed_line's logic in the test — would have pinned a copy, not the
  production code, defeating C1's purpose.
- `src/train.rs`: the one-line `mask_group = wtt < masked_steps` gate fix (FIX-M2's
  root-cause section) — a real production-semantics fix, not a test-only edit; reported
  here because it goes beyond "fix exactly the listed findings" in letter (it was found
  BY implementing M2's review demanded coverage, and it is required to make M2's pins
  true).
- No existing test body was altered. `tests/gpu_contract.rs` grew only by appended
  helpers/fixtures + T27/T28/T29; the `use gpu::{…, StepKind};` import line and EOF
  newline were already the review-n2-judged faithful-equivalent deviations.
- Cargo.lock: the pre-existing unrelated serde bump unchanged (no new edits).

## BLOCK STATUS

| finding | status |
|---|---|
| C1 run/chat learn target corruption | FIXED + pinned (T27 a1-a4/b1/b2/b3, e2e q, T28 A2) |
| M1 empty-line K>1 hard error | FIXED + pinned (T27 b3 + cli_e2e q) |
| M2 T25(v) deviation / vacuous claim / uncovered train patch | FIXED + pinned (train.rs gate fix + T28 A1/A1b/A2/A3/B) |
| M3 x1-pause doc claim contradicts code | FIXED (README + gpu.rs docs; no false phrasing survives) |
| m1 run_burnin_window narrowing | FIXED + pinned (T29 m1-a/b/c + doc matrix) |
| m2 noise cadence README gap | FIXED (README note) |
| m3 no skip-engagement fence | NOT ADDRESSED (accepted risk per design §E; out of the demanded fix list) |
| n1 burnin doc lie | FIXED (with m1) |
| n2 test-file strictness | unchanged (already judged faithful-equivalent) |
| n3 unrelated Cargo.lock bump | unchanged, untouched |

**Verdict: all CRITICAL/MAJOR findings and their demanded pins are resolved with the
suite double-green (225/225 × 2). Residuals: m3 (accepted, documented), the prose-level
doc-drift pin for M3 (considered, dropped as non-additive), and
part2_design.md §D.1's own contradictory sentence (a design artifact this wave does not
rewrite). BLOCK conditions on C1/M1/M2/M3/m1/n1/m2-doc are cleared.**
