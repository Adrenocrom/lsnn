# lsnn — Part 2 design: Compute & Shader Throughput (spike-skip, staging, K steps/byte)

Status: DESIGN ONLY (no code/tests touched). Author: design pass over the post-Part-1 tree
(fused shared fixed-point DELW + packed f16-pair EPSA shipped 2026-12-09).
Scope = improvements.md Part 2 bullets 1–3. Part 3 (BPE etc.) out of scope.

Headline conclusions (derived from the code, not assumed):

1. **Bullet 2.1 (spike-skip) reduces to exactly TWO kernels** — `deliver` and `readout`.
   The forward pass for the input layer is already event-driven (one-hot gather, one
   weight element per thread, no presyn loop), and the e-prop/eligibility kernels are
   **mathematically not z-gateable** (they consume continuous leaky traces, not spikes —
   proven in A.2). The cheap per-iteration skip captures ~99 % of the win at 10 Hz; the
   active-spike-list variant is **rejected** with numbers (B.3).
2. **Bullet 2.2 (tiling/subgroups) mostly does not transfer** to this kernel structure:
   one thread = one output row ⇒ zero cross-lane weight reuse; z is already a hardware
   broadcast; every reduction loop is order-pinned (T14/T15). The single concrete
   `var<workgroup>` candidate is an instruction-count hoist of the `update_eprop`
   BLOCKTBL scan (C.2), implemented as an optional stretch.
3. **Bullet 2.3 (K steps per byte)** is a host-side change + a per-STEP kind gate
   (`Scored / Frozen / MaskedLearn`) inside one engine call + a K-expansion helper.
   Intermediate steps of a byte group are **Frozen** (reduced pass set), never
   MaskedLearn — a learn pass on a NO_TARGET step consumes *stale DELTA* (the known
   gotcha) and would re-teach the previous boundary's readout error K−1 extra times.
   K=1 (default) keeps every command stream byte-identical ⇒ all existing pins stay
   green by construction.

---

## A. Exact current-state map

### A.1 Compute shaders (src/shaders.wgsl, `@workgroup_size(64)` everywhere; dispatches in
`gpu.rs::encode_step`). Flat kernels decode `g = lane0(gid) = gid.x + gid.y·CHUNK` with
`CHUNK = 4194240 = 65535·64` lanes and are driven by `dispatch_flat(pass, n, batch)` =
`n·batch` lanes; per-layer kernels dispatch `(wg(max_layer), batch, layer_count)`.
Numbers below for the Part-1 reference fixture [1024, 2048] hidden, B=32:
`syn_total = 10,223,616` (input-block 262,144 + recurrent-0 1,048,576 + FF 2,097,152 +
feedback 2,097,152 + recurrent-1 4,194,304 + ReadoutMain 524,288 — the packed blocks end at
the single ReadoutMain block; the pre-removal ReadoutSkip 262,144 is gone and syn_total moved
from 10,485,760 accordingly);
kinds-1..3 e-prop span = 9,437,184 syn (UNCHANGED by the readout-skip removal: span end =
ReadoutMain.w_off before and after); `osyn = 786,432` (unchanged).

| # | kernel | dispatch (lanes × Wg64) | one thread = | reads | writes | dominant bytes/step @ [1024,2048] B=32 |
|---|--------|--------------------------|--------------|-------|--------|-----------------------------------------|
| P0a | `zero_current` | ht×B | (hidden unit, b) | — | CUR | CUR w 0.25 MB |
| P0b | `deliver_input` | layer0×B | (layer0 unit, b) | STEPDATA.cur, one W element | CUR += | ≈128 KB scattered W reads (1 elem/thread) |
| P0c | `deliver` | (max_layer, B, layers) | **(dst neuron i in layer L, b)**; inner: for every kind-1..3 block with dst==L, `for c in cols: acc += W[wo+i·cols+c] · NEUR[state(src_off+c, b)].z` | W (kinds 1..3), NEUR.z | CUR += | **W 37.7 MB/step (9.44 M syn × 4 B)**; NEUR.z broadcast |
| P1 | `integrate` | (max_layer, B, layers) | (unit, b) | CUR, NOISE, IBIAS, BETA, LAYPAR, NEUR | NEUR (v,a,x1,z,psi,rate,refr) | NEUR rw 2 MB |
| P2 | `readout` | n_out×B | **(readout k, b)**; inner `for j in 0..ht: acc += WOUT[k·ht+j] · NEUR[state(j,b)].z` | WOUT, NEUR.z, BIASBUF | Y | **WOUT 3.1 MB/step (786 K syn)** |
| P3 | `loss_delta` | 1-D: exactly `batch` lanes | (b); softmax k-loop is its fixed inner loop | Y, STEPDATA.tgt | LOSS, DELTA | Y 32 KB |
| P4 | `learn_signal` | ht×B | (unit, b) | FB, DELTA, NEUR.rate | LJ | FB 3.1 MB |
| P5a | `trace_input` | n_in×B | (input i, b) | STEPDATA.cur, LAYPAR[0] | X1IN | tiny |
| P5b | `update_input` | in_syn×B (in_syn = 262,144) | (input syn s, b) | X1IN, LJ, NEUR.psi | atomicAdd DELW | 262 K i32 atomics/stream |
| P5c | `update_eprop` | (eprop_span/2)×B — **one lane = one EPSAP u32 word = 2 synapses (A.2.2)** | (eprop word s0, b); runs `decode_block` (BLOCKTBL scan) once per half | EPSAP, NEUR (x1 pre/post, psi), LJ, BETA, LAYPAR, BLOCKTBL | EPSAP packed store, atomicAdd DELW | **EPSAP ≈654 MB read + ≈654 MB write/step** (5,111,808 pair-words × 4 B × 32 streams); ≈9.44 M i32 atomicAdds/stream; 151 M lane invocations |
| P6 | `update_out` | osyn×B | (out syn k,j, b) | DELTA, NEUR (x1, z) | DELWOUT, BIASBUF.delbias | DELWOUT w ≈101 MB/step |
| P7b3 | `update_ibias` | ht×B (gated `--learn-bias`) | (unit, b) | LJ, NEUR.psi | DELBIAS | tiny |
| P7 | `traces` | (max_layer, B, layers) | (unit, b) | NEUR, LAYPAR | NEUR.x1 (+ seed `EPSAP[b·eps_pairs()] = 0`) | NEUR rw 2 MB |
| P8a | `reduce_apply` | syn×1 | (syn) | DELW (atomicLoad), W | W (clamp), DELW←0 | W rw 41.9 MB + DELW 41.9 MB |
| P8b | `reduce_out` | osyn×1 | (out syn; inner asc-b loop) | DELWOUT | WOUT | 3.1 + 3.1 MB |
| P8c | `reduce_bias` | 1-D: exactly n_out lanes | (k; inner asc-b loop) | BIASBUF | BIASBUF | tiny |
| P8d | `reduce_ibias` | ht×B (gated) | (unit j; inner asc-b loop) | DELBIAS | IBIAS | tiny |

Frozen steps (`learn=false`) run **P0, P1, P2, P3, `traces` only** (P4–P8 skipped by
`encode_step`'s `if learn` gate). The learn-path whale is `update_eprop`
(≈1.34 GB/step moved); the forward whale is `deliver` (37.7 MB/step). At 32 steps/window
the learn path moves ≈43 GB/window — bandwidth-bound, exactly as improvements.md
assumes at ~13 windows/s.

### A.2 Wasted work from silent neurons, per layer type (r ≈ 1 %/step at r_target 10 Hz)

- **Input layer: already event-driven.** Bytes are one-hot (`trace_input`:
  `onehot = (i == cur)`), `deliver_input` reads exactly ONE weight element per (unit, b)
  — no presyn loop exists to skip. The dense costs of the input block live in the
  *learning path* (`update_input` over all 262,144 input syn/step, `X1IN` decay): those
  are driven by the continuous trace `X1IN = α·X1IN + onehot`, which is **never exactly
  zero once any byte was seen** ⇒ not skip-exact. Do not touch.
- **Hidden (recurrent + FF + FB, `deliver`)**: 9.44 M syn ⇒ 37.7 MB W reads/step, of which
  ≈ 99 % (at 1 % firing) multiplies an exact 0.0 and fetches a dead 4-B word from an
  otherwise-unused row-stream transaction; same fraction of the FMAs. This is
  improvements.md's "biggest immediate speedup" and it applies on frozen steps too
  (generation/chat replies are long frozen streams).
- **Readout (`readout`)**: 786 K syn ⇒ 3.1 MB WOUT reads/step, same (1−r) waste.
- **Learning path (`update_eprop`, `update_out`, `update_input`)**: NOT z-skippable.
  Eligibility is `e = ψ_j·(x1^{t−1}_i − β_j·ε_a)` (update_eprop, comment "P4 fix:
  eligibility is the PRESYN trace") and `e_out = κ_m·x1^{t−1} + z^t` (update_out) — both
  consume presyn *traces* `x̄` (α^t-decayed integrals of past spikes — strictly > 0 for
  any spike history except the algebraically-exact cold start) and adaptive ε_a
  (EPSA f16-pair state). Skipping synapses whose presyn z == 0 would delete trace-borne
  gradient terms ⇒ **changes the gradient, NOT bit-exact**. This confirms the task's
  suspicion: per-synapse skips stay OUT of update_eprop/update_out/update_input, except
  for the one exact sub-case in B.6 (postsyn `ψ_j == 0.0`, which zeroes the DELW
  contribution via dew_quant(±0.0) = 0 but NOT the EPSA recurrence).

Total forward waste at 1 % firing: ≈ 41 MB/step of reads + ≈ 10.2 M FMAs/step
(9.44 M + 0.79 M syn) ⇒ ≈ 1.3 GB/window avoidable on the forward side alone.

---

## B. 2.1 Spike-skip design — "skip rows", not "spike lists"

### B.1 Skip condition and placement (exact WGSL edits)

z-domain proof (from `integrate`): `let zf = select(0.0, 1.0, z);` — NEUR.z is **exactly
+0.0 or +1.0** every step, never −0.0, never graded. W/WOUT are finite (the savefile
loader rejects non-finite sections; `reduce_apply/reduce_out` clamp |W| ≤ 8). Therefore
`W_ij·z ∈ {W_ij, ±0.0}` and: for any accumulator `acc` this code can produce (it starts at
the literal `+0.0` of `var acc = 0.0;` and only adds ±0.0 or finite-multiply terms),
`acc + ±0.0 == acc` bit-exactly in IEEE round-to-nearest (`(+0) + (−0) = +0`, and `acc`
can never be −0.0). Equivalently under FMA contraction:
`fma(W_ij, ±0.0, acc) == acc` exactly. ⇒ guarding the fused expression on `zc != 0.0`
is **bit-identical** to evaluating it.

**`deliver` — inside the kind-1..3 block loop, replace the c-loop with:**
```wgsl
for (var c = 0u; c < cols; c = c + 1u) {
    let zc = NEUR[state(src_off + c, b)].z;
    if (zc != 0.0) {                          // feeds CONTROL FLOW only (NVIDIA-615-safe)
        acc = acc + W[wo + i * cols + c] * zc; // expression text kept verbatim
    }
}
```
**`readout` — the inner j loop, same pattern** with `let zc = NEUR[state(j, b)].z;`.

Rules the implementation agent must not break:
1. The comparison result is **never materialized as a bool value** (no `let keep = ...`,
   no `select(…)` driven by it, no extra loop-carried bools) — the NVIDIA 615.78.08
   SIGILL bug needs the compare to become a *value* inside a bool-heavy loop; feeding it
   to `if` control flow only is the documented-safe shape. Keep each kernel's dynamic-bool
   count no higher than today's.
2. Accumulation ORDER unchanged (ascending c / ascending j): order preservation is what
   makes the skip itself bit-neutral, since every skipped term is an additive zero.
3. The guarded expression is byte-identical text to the unguarded one (dense-ref identity
   depends on it under any future FMA-contraction change).

**Divergence cost:** in `deliver` all 64 lanes of a workgroup share (gid.z layer, gid.y b)
and iterate the same c ⇒ the branch is **workgroup-uniform** — zero divergence, and it
culls an entire 64-lane W fetch wave per silent presyn. In `readout` at B=1 the 64 lanes
share the same z per j (uniform); at B>1 the b-lanes differ (per-lane predicated skip —
still saves load+FMA per silent lane).

### B.2 No new buffers, no dispatch changes

Both kernels keep threadcount, workgroup size 64, and dispatch shape. `encode_step`, the
bind group, and the 4 GiB pre-flight guard formula
(`DELW syn·4 + EPSA b·ceil(syn/2)·4 + DELWOUT b·osyn·4`) are **unchanged — Part 2 adds
zero GPU buffers, repo-wide** (stated here so the implementation agent does not
"helpfully" add one; T26 pins it).

### B.3 Active-spike list + deterministic compaction: REJECTED (numbers)

Determinism is *achievable* for a list variant — a prefix-sum scan produces an
ascending-index active list, so accumulation order stays ascending ⇒ bit-exact. It is
rejected on cost/benefit: (a) one extra compaction pass per (layer, stream) per step with
two-phase scan; (b) either host readback of per-(layer,b) counts (a `poll` sync inside the
per-step encode loop — the engine contract forbids host syncs inside windows), or a fixed
capacity dispatch sized for worst-case firing (⇒ no win at high firing) with overflow
fallback to the dense path; (c) new buffers ⇒ guard-formula change + upload/reset
machinery (`reset_state`, Buffers::new, snapshot) for each. What it buys over the B.1
skip is only the residual iteration overhead: per silent c the skip still costs one
NEUR.z gather (~L1-filtered) + one compare, saving ≈ 37.7 MB/step DRAM reads; the list
removes only the remaining z-gather/branch work — ≈ 2 MB/step DRAM-visible (L1/L2
absorb the 32-B-stride gathers) + a few branch cycles, i.e. **< 5 % on top**, at the cost
above. Rejected for Part 2; revisit only with post-2.1 profiler evidence that `deliver`
remains bound by the z iteration itself.

### B.4 Residual z-gather note (recorded, rejected)

Post-skip, `deliver` still reads `NEUR[...].z` per c — a 32-B-struct stride gather (4 B
used of 32 B fetched). A per-step compacted z-plane buffer (ht×B×4 B ≈ 256 KB, written by
a tiny post-`traces` pass, indexed by the skip loops) would fix that. Rejected: new buffer
+ guard entry + reset/upload machinery + an extra pass, to save < 2 MB/step.

### B.5 Test-reference "dense" entry points (for the bit-identity pin)

Add `deliver_dense` and `readout_dense` to shaders.wgsl: verbatim copies of the two
kernels' ORIGINAL un-guarded loops (no new bools, original expression text), each ~10 LOC
plus a header comment marking them TEST-ONLY. They are **not** wired into
`gpu.rs::Pipelines` (production stays single-path); the T23 rig compiles the same WGSL
module and binds both variants into its own pipelines. This gives the honest "skip vs
dense" A/B without a runtime toggle: a uniform-driven branch would add exactly the
second dynamic bool per hot loop that the 615 bug pattern warns against, for zero
production benefit.

### B.6 Optional 2.1b — `update_eprop` postsyn-ψ==0 atomicAdd skip (stretch; measure first)

Inside the per-half block, gate ONLY the DELW contribution:
`if (nb.psi != 0.0) { atomicAdd(&DELW[s], dew_quant(LJ[...] * e)); }`
Exactness: `nb.psi == 0.0` ⇒ `e = 0.0·(finite trace terms) = ±0.0` (x1, eps_prev, LJ all
finite by engine invariants) ⇒ `dew_quant(±0.0) = 0` (round(±0.0)=±0.0, i32(±0.0)=0,
clamp identity) ⇒ `slot + 0 == slot` exactly (i32) ⇒ DELW state unchanged ⇒ reduce_apply
output unchanged. The EPSA recurrence MUST still run (it does not vanish at ψ=0) and the
single packed store `EPSAP[b * eps_pairs() + (s0 >> 1u)] = ...` stays unconditional (the
A.2.2 one-lane-one-word contract). At silent/resting equilibria the tent ψ is 0.0 for most
lanes, so this removes most of the ≈9.44 M atomicAdds/stream/step (contention on the
shared accumulator). Implement only if the §F benchmark shows `update_eprop` still
bottlenecked after 2.1 — evidence-driven, keep-or-drop by measurement.

---

## C. 2.2 Workgroup staging / subgroups — analysis and the surviving micro-design

### C.1 Re-read analysis (what actually gets re-read)

| loop | operand | reuse across lanes? | verdict |
|---|---|---|---|
| `deliver` c-loop | `W[wo+i·cols+c]` | none — lane i reads only row i (one-lane-one-row matvec) | staging W tiles (16–64 KB `var<workgroup>`) buys nothing: rows are already contiguous per lane and hardware L1 streams them; a tile would add sync + redundant staging traffic |
| `deliver` c-loop | `NEUR[...].z` | 64-lane broadcast per c | hardware broadcast already optimal; staging z tiles counted: baseline = `cols` broadcasts/workgroup, staged = `cols/64` tile-gathers of 64 stride-32-B loads = same transaction count, worse coalescing ⇒ **loss** |
| `readout` j-loop | `WOUT[k·ht+j]` | broadcast across the ≤B b-lanes sharing k (flat batch-major decode) | hardware-coalesced; per-lane rows contiguous ⇒ no win |
| `update_eprop` | BLOCKTBL (≈150 M lane invocations × 2·n_blocks vec4u decodes/step at the reference fixture) | yes | **only concrete staging candidate** — instruction count, not bandwidth |
| `reduce_out`, `reduce_bias`, `reduce_ibias`, `loss_delta` | fixed ascending-b/k inner loops | — | **order-pinned by T14/T15 semantics**; any subgroup/shuffle reduction reorders the accumulation — forbidden (see G-2) |
| `deliver`/`readout` acc | per-lane serial sum | — | reassociation forbidden (B.1 rule 2) |

### C.2 Verdict + the one micro-design (optional stretch)

`var<workgroup>` staging delivers no bandwidth win anywhere in this file; do **not**
restructure `deliver`/`readout` around shared tiles — bullet 2.2's premise ("redundant
global VRAM reads during recurrent and readout matmuls") does not hold for a
one-lane-one-row matvec whose only shared operand (z) is already a broadcast. The single
worthwhile change, IF the §F measurement still shows the learn path instruction-bound
after 2.1, is hoisting the BLOCKTBL block-scan of `update_eprop` (and `decode_block`)
into workgroup-staged tables:

```wgsl
const MAX_BLOCKS: u32 = 64u;                        // topology cap; validate host-side
var<workgroup> wsel0: array<vec4u, MAX_BLOCKS>;     // [kind, src, dst, cols]
var<workgroup> wsel1: array<vec4u, MAX_BLOCKS>;     // [rows, w_off, 0, 0]
// lane 0 (or the first n_blocks lanes) cooperatively loads BLOCKTBL once per workgroup
// per dispatch; decode_block(s) then reads wsel/wsel1 with the SAME ascending-k scan.
```

Bit-exactness: staging must not reorder arithmetic — it doesn't (same decode semantics,
same k-order ⇒ identical `BlockSel` values ⇒ identical eligibility math, identical packed
store). Workgroup size stays 64; one lane still owns exactly one EPSAP word (= 2
synapses; the A.2.2 lane contract), and the "slots ≥ mend stay 0.0" invariant is preserved
because the decode logic is verbatim. `MAX_BLOCKS` must be validated against
`topo.blocks.len()` host-side at construction (a `GpuError::Validation`).
Estimated gain is small (ALU-side); ship only on measurement. **No subgroup usage ships
in Part 2** (C.3), and NO staging buffer may alias EPSAP/NEUR semantics.

### C.3 Subgroups: not applicable; the runtime feature-gate pattern anyway

`enable subgroups;` + `subgroupAdd` help cross-lane *reductions*; there are none whose
order is free (all reductions are fixed-order pinned loops). Wave-coherent early-exit
(`subgroupAny`) adds nothing: the `deliver` skip branch is already workgroup-uniform.
**Decision: no subgroups in Part 2.** If a future kernel needs them, the wgpu-30 gate is:

```rust
// GpuCtx::new: query, never require:
let sg = adapter.features().contains(wgpu::Features::SUBGROUP);
// keep required_features: Features::empty(); build the subgroup variant's pipelines
// from a separate module string (with `enable subgroups;` + intrinsics) ONLY when sg;
// otherwise reuse today's pipelines (bit-identical legacy fallback path).
```

Requesting the feature unconditionally would hard-fail construction on adapters without
it; the fallback must be the literal current shaders.

---

## D. 2.3 K steps per byte (`--steps-per-byte K`, default 1 = OFF)

### D.1 Semantics (decided once, here — the implementation agent must not re-derive)

A fed byte occupies K simulation steps: steps `m·K .. m·K+K−2` of each byte group are
**Frozen** (reduced pass set P0,P1,P2,P3,traces — membrane v/a/z/psi/rate, readout Y and
rate dynamics run; NO learning passes; NEUR.x1 and X1IN do **not** update — eligibility
traces PAUSE during held steps, by design: e-prop accumulation stays aligned to
macro-steps), step `m·K+K−1` is **Scored** when learning (target column + full pass set
P0..P8) or **Frozen** in frozen callers. Intermediate steps MUST be Frozen, **never
MaskedLearn**: a learn pass on a NO_TARGET step consumes stale DELTA (the documented
P7 gotcha) and would re-teach the previous boundary's readout error K−1 extra times
per group. Burn-in composes at byte-group granularity: a burn-in byte's whole K-group is
**MaskedLearn** (learn passes run on ALL K steps, target column = sentinel on each —
exactly today's masked-step semantics applied K times; with cold DELTA from reset_state
the WOUT/readout-bias freeze and the legitimate rate-term W creep on masked steps are the
T17(v)/T19-pinned behaviors, now at ×K step count — documented, deterministic).

Rationale recorded for reviewers: the representation win of K comes precisely from the
hidden dynamics + readout integrator + rate EMA running K−1 extra steps on the same
input, giving recurrent state time to settle between bytes. Trace pausing means input
residuals do not inflate across held steps — the K=1 engine is recovered *exactly* at
K=1 because one byte group of length 1 degenerates to a single Scored step.

### D.2 Engine plumbing (src/gpu.rs)

1. `pub enum StepKind { Scored, Frozen, MaskedLearn }` (top of gpu.rs; pub because the
   gpu-contract tests textually include gpu.rs).
2. Generalize the encode core:
   `fn encode_window(&mut self, bytes, targets, learn, steps: u32, kinds: Option<&[StepKind]>)`.
   - `kinds == None` ⇒ **byte-identical to today** for every existing caller: target
     column upload = `Some(tg) if !masked => tg[t·b+s], _ => NO_TARGET` with
     `no_target_steps` semantics (run_window/run_window_steps pass the old 0;
     run_burnin_window keeps working — it becomes a thin wrapper, see (4));
     per-step learn gate = `learn`.
   - `kinds == Some(k)` (len must == steps, validated with today's `GpuError::Memory`
     wording style): per step t — target column = sentinel iff `k[t] == MaskedLearn`
     (if `targets` is None and k[t] != Frozen ⇒ `GpuError::Validation`, same class as the
     stale-DELTA guard), else `tg[t·b+s]` when provided; `learn_t = learn && k[t] != Frozen`
     handed to `encode_step(t, learn_t)`.
   - `run_burnin_window(bytes, targets, learn, masks)` = wrapper that expands the first
     `min(masks, T)` STEPS into a `MaskedLearn` prefix kinds vector and calls
     `encode_window(.., Some(&kinds))` — **byte-identical to the current implementation**
     (the old `no_target_steps` parameter disappears into kinds).
3. `host_outputs(y_f32, gpu_losses, targets, t_len, b, kinds: Option<&[StepKind]>)` gains
   the same slice; scoring rule per slot: `Scored` ⇒ host recompute from
   `targets[slot]` (old learn path, unchanged); `MaskedLearn` ⇒ GPU loss column verbatim
   (0.0) and no recompute (old P7 masked path); `Frozen` ⇒ old frozen path (recompute
   when targets provided, else GPU loss/0.0). `kinds == None` ⇒ old logic exactly.
4. New engine-level helpers (pub, next to the engine — shared by all four modes so the
   expansion exists exactly once):
   ```rust
   /// Expand `bytes` into K simulation steps: per byte K−1 Frozen steps + 1 boundary
   /// step (kind `boundary_kind`: Scored on learn paths, Frozen on frozen paths).
   /// Returns (expanded byte row [batch-major, same interleave as callers build today],
   /// kinds vector of len bytes.len()*K).
   pub fn expand_steps_per_byte(bytes: &[u8], k: u32, boundary_kind: StepKind)
       -> (Vec<u8>, Vec<StepKind>)
   /// Indices (into the expanded arrays) of every group-boundary step.
   pub fn boundary_slots(steps_expanded: u32, k: u32) -> Vec<usize>
   ```
   Held steps repeat the group's byte in the cur column and carry NO_TARGET in their SLOT
   upload via the Frozen kind (targets slice on learn paths is built by the caller for
   boundary steps only; Frozen slots ignore targets on the GPU because the sentinel wins).
5. **No new buffers, no noise-buffer change.** Engine calls are chunked so that
   `bytes_per_call = window / K` (floor, ≥ 1; enforced by the CLI cap `K ≤ window`) and
   `steps_per_call = bytes_per_call·K ≤ window`. With K=1 this is exactly one call per
   window as today ⇒ the `noise_window_index` advance, STEPDATA slot grid usage, and
   staging layout are unchanged ⇒ bit-identical noise payload schedule and command
   streams.

### D.3 CLI governance (src/main.rs) — mirrors the flag-governance skill exactly

- Flag: `--steps-per-byte K`. Add to `TRAIN_FLAGS`, `RUN_FLAGS` (chat inherits via the
  `CHAT_FLAGS = RUN_FLAGS` const ALIAS — do not touch the alias), `GEN_FLAGS`, and
  `KNOWN_FLAGS`; `Flags` gains `steps_per_byte: u32` (Default ⇒ 1); parse arm via
  `num_u32`; single-validation-pass check in `validate_flags`:
  `K ∈ 1..=16` **and** `K ≤ f.window` (error message mirrors house style, e.g.
  `"--steps-per-byte must be in 1..=16 and not exceed --window, got {k}"`; the `≤ window`
  bound is what makes `bytes_per_call = window/K ≥ 1` hold).
- **Not persisted** in the savefile (train-schedule flag class, like `--noise-std`;
  `Meta` untouched; a K≠1 run against a K=1-trained model changes the temporal input
  pattern — the user's explicit choice; the banner states it).
- dispatch wiring: `TrainCfg`, `RunCfg`, `ChatCfg`, `GenCfg` each gain the field;
  run/chat/gen pass it into their engine loops; train uses it in the window split.
- Banner line in all four modes (`print_banner` extra entry):
  `"steps-per-byte: {K} (each input byte held {K} simulation steps; scored at the group boundary)"`.
- README.md `## Parameters` table + main.rs USAGE: one row.

### D.4 Every affected site (exhaustive)

| site | change |
|---|---|
| `train.rs::run_train` window loop | corpus ring math UNCHANGED (pos0 += T·B per window — windows are byte-windows as today). Per window: build bytes/targets T·B as today, then split the T bytes-per-stream into `ceil(T / bytes_per_call)` engine calls; per call: `expand_steps_per_byte(..., Scored)` per stream row (batch-major interleave as today's fill loop) + one `encode_window(.., Some(&kinds))`-level call. Burn-in (`masked_steps = min(burn, T)` at byte granularity): the first `masked_steps` byte groups become MaskedLearn (kinds vector patched per group). Metrics UNCHANGED: score only boundary slots (`boundary_slots` maps slot indices; burn-in groups excluded exactly as today — `slots`, `tot_slots`, `hits`, `loss_sum` keyed on boundary & non-burn slots). `trained_added += cfg.window` (counts scored macro-steps = BYTES, matching chat's per-byte steps_trained convention — NOT raw sim steps; documented). |
| `train.rs` reset windows | reset order unchanged (reset_state → read_model baseline → masked window). MaskedLearn groups keep learn passes on all K steps (rate-term W creep ×K — deterministic, pinned shape preserved). |
| `run.rs::feed_line` | chunk `line` by `bytes_per_call`; per chunk `expand_steps_per_byte(line_chunk, K, Scored if learn else Frozen)`; empty-line feed (`&[b'\n']`) becomes one K-step group. Tape/acc/loss prints iterate boundary slots only (per byte, as today). `steps_trained` accumulates boundary bytes via the existing `record_line`/autosave counters. |
| `chat.rs::feed_line` | identical mirror of run.rs feed_line. |
| `chat.rs` seam (`generate_reply` + frozen seam feed) | frozen `'\n'` seam: K Frozen steps in one call. `generate_reply`: each generated byte fed as K Frozen steps in ONE `run_window_steps(&[next·K], None, false, K)`-shaped call (byte repeated K times in the expanded row); the next argmax pick reads `out.pred[K−1]` (the boundary step's pred). Replace `debug_assert_eq!(out.pred.len(), 1)` with the K-shaped contract (`== K as usize`, boundary index K−1) and adjust the internal-error message accordingly. |
| `gen.rs::run_generate` | prompt push: chunked `run_window_steps(prompt_chunk_expanded, None, false, bytes·K)`. Temperature-0 loop: K Frozen steps per generated byte, pred from the boundary (last) step. `temperature > 0`: sampling still reads `snapshot_state().y` AFTER the byte's full group (last-step Y). |
| Batched pipelines (B>1) | expansion is per stream; the STEPDATA slot grid already keys [t][b]; the expanded row is built batch-major exactly as train.rs builds today (interleave). No engine-level batch special-casing. |
| stats/logging semantics | afterward: engine "step" = 1 simulation step; "byte"/macro-step = 1 scored group boundary; `steps_trained` counts scored macro-steps (bytes); `win N loss/acc` lines, `repeat_baseline`, drift lines are per-byte (unchanged meaning at any K); the noise substream ordinal keys per engine CALL (unchanged cadence at K=1 and per D.2(5); at K>1 more calls per window ⇒ substream advances faster — deterministic, documented). |

### D.5 Savefile impact

None. No new sections, `VERSION = 4` unchanged, state sections unchanged (K lives in no
buffer), `Meta` untouched. T16/T21/T22 round-trips unaffected. (If a *session* wants to
record K for provenance it may do so in its own artifact later — NOT in this part.)

### D.6 Existing tests that must not change (and won't, by construction)

K=1 default keeps command streams byte-identical: `gpu_contract.rs` T3, T4, T5, T6, T7,
T8/T8b, T10, T11, T12, T13, T14, T15, T16, T17, T18, T19, T20, T21, T22 (both fns);
`cpu_contract.rs` (2 fns); `cli_e2e.rs` (13 fns incl. the three P7 smokes);
`chat_e2e.rs` (3); `batch_control_e2e.rs` (harness); `src/tests.rs` flag tests (the new
default field is additive; `mode_flagsets_match_contract`, `chat_flagset_matches_run`,
`defaults_match_contract` stay green if the new default is 1 and the mode sets include the
flag on the right sides). `run_help_contains_table` stays green (USAGE row added
consistently).

---

## E. Test plan (tests/gpu_contract.rs; highest existing T number = T22 ⇒ new: T23–T26)

All GPU tests use the established `gpu_lock(name)` serialization + soft-skip on
`GpuError::NoAdapter` (`from_result`/`skip` helpers). The T23 rig clones the `T14Rig`
machinery (own device/pipelines/buffers from the shared WGSL source).

- **T23 `t23_spike_skip_bit_identity`** (skip-vs-dense, rig-level):
  (i) mixed-z fixture: upload `NEUR[..].z = 1.0 iff (j·29 + 7) % 37 == 0 else 0.0`
  (≈ 2.7 % firing — silent/firing mix), identical W/CUR state twice; dispatch `deliver`
  vs `deliver_dense` into separate CUR copies (and `readout` vs `readout_dense` into
  separate Y copies) ⇒ **bit-identical** (`f32::to_bits` over all lanes).
  (ii) all-silent arm: z ≡ 0.0 ⇒ bit-identical, and CUR must equal its uploaded input
  EXACTLY (the `±0.0`-accumulation proof — non-vacuous because W contains negative
  entries, so the dense path literally adds −0.0 terms).
  (iii) all-firing arm: z ≡ 1.0 ⇒ bit-identical (catches short-circuit bugs on the firing
  path itself).
  (iv) drift-guard extensions to `shader_source_drift_guard` (same file, no new T):
  `CT_Z_BINARY = "let zf = select(0.0, 1.0, z);"`,
  `CT_EPROP_STORE = "EPSAP[b * eps_pairs() + (s0 >> 1u)] ="`,
  `CT_SKIP_GUARD = "if (zc != 0.0)"` (present exactly twice — deliver + readout),
  `CT_DENSE_REF = "fn deliver_dense("` and `"fn readout_dense("` present, and a pin that
  the dense bodies contain no `if (zc` guard (regex/string count).
- **T24 `t24_spike_skip_engine_regression`** (production engine, skip always on):
  (i) frozen determinism: two identical engines, same 1-step frozen window ⇒ byte-identical
  `pred`/`losses` (T3/T4 shape through the new hot path).
  (ii) all-silent production case: cold engine, `run_window_steps(&[0u8], None, false, 1)`
  ⇒ `snapshot.y[k] == kappa·bias[k]` bit-exactly for all k (host recompute with
  `kappa_of(20.0, dt_ms)` and the same f32 multiply order).
  (iii) learn determinism: two identical engines, identical learn window ⇒ W/WOUT/bias
  deltas bit-identical (T5 shape); losses finite.
  (iv) T13-inspired arm: a [48, 32]-class asymmetric fixture frozen run must keep ALL
  layers advancing (z of layer-1 neurons changes) — the skip must not stall any layer's
  c-loop (silent partial-layer regression class).
- **T25 `t25_steps_per_byte_semantics`**:
  (i) K=1 plumbing identity: `run_window(bytes, Some(tg), true)` vs the same request as
  an all-`Scored` kinds vector (new pub kinded entry or the wrapper chain) ⇒
  **bit-identical** W/WOUT/bias/Y/losses/pred. Also `run_burnin_window(..., 0)` vs
  `run_window` ⇒ bit-identical (the kinds-wrapped burn-in wrapper is an identity at
  masks=0).
  (ii) K=3 frozen equivalence (noise_std = 0 engines): ONE kinded call with a byte group
  (F,F,Frozen-boundary) vs THREE sequential `run_window_steps(.., None, false, 1)` calls
  of the same byte ⇒ final `snapshot.neur/y/x1in` **bit-identical** (`losses` are 0.0 on
  both sides; noise must be off so the per-call payload/stream cadence cannot differ).
  (iii) K=3 learn gating + signal timing: one learn sequence of 3 byte groups (kinds
  F,F,S per group) vs the manual sequence "2× frozen 1-step calls + 1× scored 1-step
  call (targets given)" per byte ⇒ **bit-identical W/WOUT/bias** AND: `losses` exactly
  0.0 at held/sentinel slots, finite > 0 exactly at boundary slots; a learn=false control
  of the same K=3 schedule ends with W bit-identical to init (no hidden learning path).
  (iv) K=3 e2e learning sanity: T17/T19-style rig ([3,6,3], W=4, B=2, abcabc 96-byte
  ring, ~12 windows, K=3): all losses finite, W/WOUT drift > 0, and per window
  `out.losses.len() == T·B·K` with exactly T·B boundary slots (asserts the expansion’s
  shape) and accuracy at the boundary slots ≥ the majority-or-better behavior of the T17
  harness class (report, do not pin, to stay CI-robust).
  (v) burn-in × K composition: T17 harness at K=3, burn=1 byte-group after reset:
  masked-group slots' losses exactly 0.0; WOUT + readout BIAS bit-frozen across the
  masked group (T17(v) shape at K=3); W may drift (rate term) — assert only
  finiteness/determinism for W.
- **T26 `t26_memory_guard_and_lane_contract_pins`**:
  (i) 4 GiB guard: host-compute a topology/batch combination with
  `syn·4 + B·ceil(syn/2)·4 + B·osyn·4 > 2^32` ⇒ `Engine::from_model` must fail with the
  exact message "combined DELW + EPSA + DELWOUT allocation exceeds the 4 GiB guard"
  (fires BEFORE `GpuCtx::new` ⇒ no allocation; pure-CPU test, no adapter needed); a just-
  under case must not raise that error (may then fail on NoAdapter — acceptable).
  (ii) zero-new-buffers pin: with the T23 drift-guard strings + a header comment pin that
  Part 2 adds only `deliver_dense`/`readout_dense` entries, document (test doc-comment)
  that any future buffer MUST extend the guard formula AND this test.
  (iii) workgroup pin: count `@compute @workgroup_size(64)` occurrences in
  `include_str!("../src/shaders.wgsl")` and pin the count (19 today + 2 dense refs = 21
  — exact number to be re-derived at implementation time by counting; the pin is the
  count, so any WgSize change fails loudly).
- **Regression fence (must stay green, files/functions not to be edited)**: T3, T4, T5,
  T6, T7, T8/T8b, T10, T11, T12, T13, T14 `t14_reduce_kernels_batch_mean_on_gpu`, T15
  `t15_engine_batch_invariance_end_to_end`, T16 `t16_full_state_roundtrip_is_a_warm_start`,
  T17 `t17_burnin_masking_and_resets`, T18 `t18_state_noise_seeded_deterministic`,
  T19 `t19_learnable_hidden_bias`, T20 `t20_reset_frozen_firing_probe`,
  T21 `t21_reset_reconvergence_probe`, T22 `t22_epsa16_pair_boundaries` +
  `t22_delw_saturation_pin`; cli smokes `n_train_reset_burnin_smoke`,
  `o_train_learn_bias_smoke`, `p_train_drift_summary_smoke`; harness
  `batch_ctrl_b1_b8_b32`. The T14/T15 batch-mean semantics
  (reduce_apply/reduce_out/reduce_bias at shaders.wgsl ~543/558/576) are untouched by
  Part 2 — any accidental edit there is caught by T14 + `batch_ctrl_b1_b8_b32`.

---

## F. Benchmark protocol (established pattern: temporary test file; TestTool runs `cargo test` in debug, no shell tool)

Create **`tests/tmp_bench_part2.rs`** (temporary; DELETE before ship). Pattern: textual
module includes (`#[path = "../src/rng.rs"] mod rng;` … `#[path = "../src/gpu.rs"] mod
gpu;`) exactly like tests/gpu_contract.rs, driving `gpu::Engine` in-process (no CLI spawn;
the binary is not even needed except for the §F.8 release run).

1. **Rig**: `Topology::from_hidden(&[1024, 2048], NeuronParams::default())`,
   `Model::new_random(topo, 0x_BEEF, Meta { eta: 0.005, eta_out: 0.001,
   lambda_reg: 0.001, ..Default })`, `Engine::from_model(m, 32, 32, 0.0, seed, false)`.
   Post-Part-1 state footprint ≈ 0.9–1 GiB (DELW 41.9 MB + EPSAP 671 MB + DELWOUT 101 MB
   + W/WOUT/FB/NEUR/CUR ≈ 90 MB + stagings) — fits the 16 GB RTX 5060 Ti reference.
2. **Data**: deterministic in-memory ring from `SplitMix64` (≥ (T+1)·B = 1057 bytes/step
   cursor; allocate e.g. 1 MB) built exactly like train.rs's window fill so the learn
   path is exercised realistically; abcabc-style rotation optional per arm.
3. **Learn throughput**: 10 warmup windows, then `Instant::now` around 50
   `engine.run_window(&bytes, Some(&targets), true)` calls. Record mean/min **windows/s**,
   and **window-slot rate = windows/s × T × B** (= corpus bytes/s; each window scores
   T·B = 1024 slots), plus an implied-GB/s figure from the A.1 table (≈ 43 GB/learn
   window ⇒ windows/s × 43).
4. **Frozen throughput**: same, 50 frozen windows (isolates the P0–P3 forward path — the
   path 2.1 accelerates).
5. **Phases**: fine-grained per-kernel timing would require `Features::TIMESTAMP_QUERY`
   + encode_window plumbing — **out of scope**; report the two coarse numbers. If B.6
   (ψ-skip) is prototyped, measure it as a variant in the rig (not in production code).
6. **2.1 A/B**: re-run this file before/after the 2.1 edit lands; record
   `frozen windows/s before → after; learn windows/s before → after` in the PR.
   Honest expectation: frozen windows/s up roughly in proportion to how much of the
   forward-path wall time is bandwidth-bound (at 1–5 % firing the DRAM-side saving is
   37.7–40 MB/step ≈ 1.2–1.3 GB/window learn / same scale frozen); the learn path will
   stay bounded by `update_eprop`'s 1.34 GB/step EPSAP traffic, so learn windows/s move
   less than frozen — that asymmetry is itself the expected, reportable result.
7. **2.3 K trade (after D lands)**: same protocol at K=1 vs K=3 through the expansion
   path: record learn windows/s (macro-windows), corpus bytes/s per scored byte
   (windows/s × T × B — unchanged semantics), and **simulation-steps/s = windows/s × T ×
   B × K** (the "multi-step simulation per byte" metric), plus the e2e §F.8 comparison.
8. **Release reference** (batch_control_e2e's `refresh_release` pattern, out-of-tree
   `CARGO_TARGET_DIR` release build; spawn the real binary on a 400-window
   `lsnn train --source abc.txt --hidden 64,64 --steps-per-byte {1,3}` wall-time
   comparison): debug-mode in-process numbers are host-dispatch-biased — the batch-mean
   validation measured b32 ≈ 2× b1 wall time for 32× the data ⇒ host dispatch partially
   dominates — so release wall-time is the honest throughput reference. Record
   windows/s from the child log's win-line cadence + wall secs (the harness already
   parses `win N ...` lines via `parse_child_log`).

---

## G. Risk register (top ways Part 2 breaks the contract → detection)

| # | risk | why dangerous | detection |
|---|------|---------------|-----------|
| 1 | Skip condition drifts into skipping nonzero z (inverted compare, or z stops being binary) | silently corrupts every forward result while staying deterministic (determinism tests can't see it) | T23 (i)–(iii) bit-identity incl. all-firing arm; `CT_Z_BINARY` drift guard on `let zf = select(0.0, 1.0, z);` |
| 2 | Reordering any fixed-order accumulation "while optimizing" (reduce kernels' ascending-b loops, `loss_delta` softmax k-order, `deliver` c-order) | deterministic-but-different values; T14 (±1e-5) / T15 (1.5e-6) tolerances may NOT catch an ulp-level reorder — the weakest fence in the suite | design prohibition (B.1 rules, C.1 do-not-touch list); T23 compares against the VERBATIM dense entries; any PR touching reduce/loss kernels must re-run `batch_ctrl_b1_b8_b32` and justify value identity |
| 3 | NVIDIA 615 SIGILL: a new hot-loop guard materialized as a bool VALUE (`let keep = zc != 0.0;`, `select(…)` on it) or a runtime toggle bool in hot loops | vkCreateComputePipelines SIGILL — process death before any Rust/wgpu error | control-flow-only guards mandated (B.1 rule 1); dense refs are toggle-free; every GPU test that constructs pipelines is a canary — run ≥ 1 GPU test immediately after any WGSL edit; the drift-guard strings keep the safe shape pinned |
| 4 | K-group intermediates implemented as MaskedLearn instead of Frozen | stale-DELTA poisoning: re-teaches the previous boundary's error K−1× per group — silent, plausible-looking training corruption | T25 (iii) equivalence to manual frozen+scored sequences; T25 (v) masked-group WOUT-frozen pin; T17 stays green |
| 5 | kinds plumbing drift at K=1 (target-column upload rule divergence, kinds-length unvalidated, host mask off-by-one) | regresses EVERY scoring/metric path, breaks T4/T16/T22 class identity pins | T25 (i) all-Scored + burn-in-0 identity pins (losses included); kinded `kinds.len() == steps` validation; frozen branch keeps the old `Some(tg) if !masked` upload exactly |
| 6 | Guard/size bookkeeping: a "handy" buffer added later (z-plane, spike list) without extending the 4 GiB guard | oversized topologies fail late at driver-alloc time instead of the friendly pre-flight error (the guard skill's whole point) | T26 (i) exact-message guard pin + (ii) zero-new-buffers documentation pin; design states zero new buffers repo-wide |
| 7 | Tooling (process): using ReplaceFileTool for surgical edits (it replaces WHOLE files — the P7 waves transiently destroyed shared files twice), or absolute paths with file tools (only relative paths work) | catastrophic file loss | implementation agent must use SearchAndReplaceTool for every edit; one shader edit = one hunk; re-run `cargo test` compile-check (unit + targeted GPU) after each file |
| 8 | Only-if quantization is touched — Part 2 does NOT touch it: WGSL `round` = RTNE vs Rust `f32::round` = half-away-from-zero; `DEW_I_CLAMP` (2^26−1) not f32-representable | host/shader mirror desync on exact `.5` boundaries (dew_quant/f16_pack mirrors) | out of scope by design — `dew_quant`, `f16_pack/unpack` and their host mirrors stay byte-frozen; T22/T14 pins fail loudly if touched |

---

## H. Recommended implementation order within Part 2 + LOC estimates

1. **2.1 (skip) FIRST** — biggest, cheapest win, zero contract surface:
   `src/shaders.wgsl`: deliver guard (+4), readout guard (+4), `deliver_dense`/
   `readout_dense` (+~40 incl. docs), header note (+10);
   `tests/gpu_contract.rs`: T23 + T24 + drift-guard extensions (~230; reuses T14Rig
   machinery). Bench §F.6 A/B afterwards. **≈ 290 LOC.**
2. **Decision gate**: re-measure (§F). If `update_eprop` now dominates and the ψ==0
   atomic skip would help, implement **B.6** (+~12 WGSL, +~50 rig/test) — optional,
   evidence-driven.
3. **2.3 (K steps/byte) SECOND** — host-side, moderate surface:
   gpu.rs `StepKind` + kinded `encode_window`/`host_outputs`/wrappers +
   `expand_steps_per_byte`/`boundary_slots` (~100), train.rs (~45), run.rs (~30),
   chat.rs (~35), gen.rs (~25), main.rs flag plumbing incl. validate + banner (~35),
   README (+10), T25 (~260). **≈ 540 LOC.**
4. **2.2 (staging) LAST / usually never**: implement only the C.2 BLOCKTBL hoist if
   measurement shows the learn path ALU-bound (+~35 WGSL incl. `MAX_BLOCKS` host
   validation, +~60 rig pin); otherwise record the C.1/C.3 analysis as a shaders.wgsl
   header comment (+~20 doc lines) and close the bullet with the measured evidence.
5. Finally: T26 (~140), full `cargo test` sweep once (the suite is slow — targeted runs
   during development: `cargo test t23`-style filters; full green REQUIRED at ship),
   README Caveats note: Part 2 preserves savefile VERSION 4 and the 4 GiB guard formula
   verbatim; Part 2 adds zero GPU buffers.
