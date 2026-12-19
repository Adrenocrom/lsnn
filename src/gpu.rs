//! P2 GPU engine: wgpu 30 compute engine for the lsnn e-prop pipeline.
//!
//! Structure mirrors plan.md "GPU layout": ONE compute bind group (uniform
//! `ParamsStatic` + storage buffers; `STEPDATA`/`LOSS` carry per-step dynamic
//! offsets `t * 256`), one compute pass per shader entry point per step, all
//! steps of a window encoded into ONE command encoder, ONE submit, and both
//! readback stagings (`STAGE_Y`, `STAGE_LOSS`, sized exactly once at
//! construction — MAP_READ buffers cannot also be COPY_SRC, so they never
//! regrow) mapped in a single map_async + poll cycle. Integer fixed-point
//! atomics only (A.2.1: `atomicAdd`/`atomicLoad`/`atomicStore` on i32 in the
//! shared DELW accumulator — integer add is associative + commutative, so
//! the accumulation is ORDER-INDEPENDENT ⇒ bit-reproducible; NO floating
//! atomics anywhere); every other batch reduction is a fixed-order loop, so
//! identical command streams are bit-reproducible.
//!
//! P7 B2 `--noise-std` (state noise): the host CPU derives a seeded Gaussian
//! current payload f32 per window (`build_noise_buffer`: SplitMix64 over
//! `salt(salt(seed, SALT_NOISE), window_index)` Box–Muller pairs, ×
//! noise_std) and uploads it into shader binding 21 (`NOISE`, read-only
//! storage) before the window's steps dispatch. NOISE is a DYNAMIC-OFFSET
//! slot binding — exactly the LOSS/STEPDATA/ADAMC pattern: `encode_step`
//! supplies the per-step offset `(t % NOISE_ROWS) *
//! noise_row_stride(hidden_total)` (one row = the whole hidden span,
//! `ht·4` bytes rounded up to the 256 B dynamic-offset alignment — 2048
//! hidden ⇒ an 8 KiB row stride), so the
//! bound window shows row (slot) `t = the dispatched step's dynamic-offset
//! slot index`, and row t's `info.x + j` entries perturb step t's membrane
//! current of every hidden neuron (`integrate`: `v0 = alpha·v + CUR +
//! noise`; the row is keyed by the SLOT index, not by the kernel's lane —
//! see `noise_row_stride`). The payload is ROW-PADDED, not dense: one row
//! = `row_f = noise_row_stride(hidden_total) / 4` f32 words, row s's ht
//! samples occupy words `[s·row_f, s·row_f + ht)`, and the `[ht, row_f)`
//! tail of every row stays zero — PAD words the kernel never reads (it
//! indexes only `info.x + j < ht` inside the bound one-row window). The
//! row padding is what makes the SINGLE CONTIGUOUS upload (one
//! `queue.write_buffer` at byte 0 in `set_window_noise`) land every row on
//! the device offset its step binds (`s · noise_row_stride`): rows are
//! stored exactly as they are dynamically addressed, so the byte layout
//! agrees with the slot grid without per-row writes (a DENSE packing — row
//! s's samples at f32 offset `s·ht` — would agree with the addressing only
//! when `ht % 64 == 0` and silently corrupt every misaligned row
//! otherwise). The payload holds `NOISE_ROWS = 64` rows ALWAYS
//! (independent of the window length): steps ≤ 64 (every CLI-legal window
//! shape in practice) map row s = step s byte-exactly; a `min(steps,
//! NOISE_ROWS)`-row upload leaves any not-covered row at its zero-fill.
//! The perturbation flows in BOTH plain and burn-in-masked windows
//! regardless of the target masking (ideas.md: perturb the DYNAMICS, never
//! the loss math — `host_outputs` stays verbatim). ZERO PATH = uploaded
//! all-zeros payload (the `+ 0.0` f32 identity, one uniform code path for
//! every run), chosen over unbinding so a non-uploaded buffer could never
//! be read uninitialized; `noise_std == 0` skips the RNG only (no draws
//! consumed ⇒ `SALT_NOISE` streams stay identical for later windows) and
//! produces the same all-zero content as a legacy run sees with the noise
//! machinery bypassed (`v0 + 0.0` is the IEEE identity for every finite
//! value, so pre-B2 runs are bit-identical; T3/T4/T6/T7 pins stay green
//! unchanged).
//!
//! P7 B3 `--learn-bias` (learnable hidden bias I_bias): a per-hidden-neuron
//! learned current `I_bias_j`, applied on EVERY membrane update
//! (`integrate`: `v0 = alpha·v + CUR + noise + IBIAS[j]` — the add rides
//! the same line B2 touched, AFTER the noise term; an all-zeros IBIAS is
//! the bit-exact pre-B3 identity via `+ 0.0`). IBIAS (binding 22) follows
//! the LEARNED-PARAMETER pattern — the deliberate opposite of B2's NOISE
//! (per-window payload, which must never hold learned state): the buffer is
//! allocated + zero-filled in [`Buffers::new`] (so the always-applied add is
//! never an uninitialized read), uploaded/read through
//! [`Engine::upload_model`]/[`Engine::read_model`] (`Model::hbias`) and
//! persisted in savefile section 8 (v4: `SEC_HBIAS`); [`Engine::reset_state`]
//! zeroes the per-stream gradient scratch DELBIAS (binding 23) in the
//! B1-added DELTA-clear chunk but NEVER touches IBIAS (a parameter, exactly
//! like the weights). LEARNING the bias is gated by `--learn-bias`
//! (train-only flag): the engine applies the e-prop mirror
//! `DELBIAS[j,b] = LJ[j,b] · ψ_j` per step (`update_ibias`, after
//! `update_out` — the LJ/ψ values both kernels read are the same per-step
//! ones the DELW path uses) and `reduce_ibias` applies
//! `ΔI_bias = −(meta.eta/T)·mean_b(DELBIAS)` at the same place in the pass
//! order where the readout bias learn runs (P8, per step next to
//! reduce_apply/reduce_out/reduce_bias) — derivation documented on the
//! kernels and plan.md. Modes: train with `--learn-bias on` learns it;
//! run/chat/generate construct with learning off (hbias = whatever the
//! model file provides — v4 values or zeros) and never learn it further.
//!
//! Timing contract (delay-1 hidden / delay-0 input, see shaders.wgsl docs):
//! delivery reads presyn `z^{t-1}` still held in NEUR; `update_input` runs
//! after `trace_input` (post-update X1IN) while `update_eprop`/`update_out`
//! run BEFORE `traces` (pre-update `x1^{t-1}`).
//!
//! Layout conventions (uniform across every per-unit buffer): state arrays
//! are BATCH-major (`idx = b * n + unit`), synapse arrays BATCH-major
//! (`idx = b * (pairs | syn) + unit`). DELW packs the Input block's
//! eligibilities in slot 0 (from X1IN) followed by blocks 1..3 (e-prop,
//! indexed by packed W offset), so reduce_apply is a single contiguous pass.
//! A.2.1: DELW is the SHARED fixed-point accumulator (ONE i32 per synapse,
//! atomically added by every batch stream and read-mean-reset by
//! reduce_apply per step); A.2.2: EPSAP stores the persistent eligibility as
//! packed f16 PAIRS (`b * ceil(syn/2) + s/2`, low half even, high half odd)
//! — savefile section 7 stays f32 (exact: f16→f32), so the on-disk format
//! and VERSION are unchanged.
//!
//! dead_code: the v2 review deleted the stale staging types, so the
//! module-wide allow is GONE; contract-API items that only the test targets
//! exercise carry item-scoped `#[allow(dead_code)]` (binary crate: the lint
//! cannot see other targets).
//!
//! Part 2 (2.1) spike-skip: the WGSL `deliver`/`readout` kernels carry the
//! per-presyn `zc != 0.0` skip guard (bit-identical to the unguarded
//! multiply-add — NEUR.z is exactly ±0.0/1.0 and skipped terms are additive
//! ±0.0; see shaders.wgsl's §B.1 header note). The TEST-ONLY dense
//! reference entry points `deliver_dense`/`readout_dense` live in the same
//! shader module but are deliberately NOT added to [`Pipelines`] (and no
//! new binding, buffer, or dispatch exists): production stays a single
//! guarded path, and the T23 bit-identity rig compiles this same
//! include_str!'d WGSL and binds both variants into its own pipelines.
//! Part 2 adds ZERO GPU buffers repo-wide (the 4 GiB pre-flight guard
//! formula `DELW syn·4 + EPSA b·ceil(syn/2)·4 + DELWOUT b·osyn·4` is
//! unchanged and pinned by T26; FIX wave 3.2/3.3 extended the guard with
//! the six always-allocated optimizer buffers — ADAMC + Adam m/v planes —
//! see the from_model_cfg guard comment; T26 was re-pinned in the same
//! wave).
//!
//! Part 2 (2.3) K steps per byte (`--steps-per-byte K`, default 1 = the
//! pre-2.3 engine): a fed byte occupies K simulation steps — the K−1 held
//! steps of each byte group are [`StepKind::Frozen`] (the reduced pass set
//! P0,P1,P2,P3,traces: membrane + readout integrator + rate EMA AND the
//! recurrent trace NEUR.x1 = α·x1 + z keep running on EVERY step including
//! held ones — the `traces` kernel is dispatched unconditionally; only the
//! input-trace X1IN (`trace_input`, behind the learn gate) and the adaptive
//! eligibility EPSA (`update_eprop`, a learning pass) pause) and the
//! group-boundary step is [`StepKind::Scored`] on learn paths or [`StepKind::Frozen`] on frozen
//! paths. Intermediate steps are NEVER [`StepKind::MaskedLearn`]: a learn
//! pass on a NO_TARGET step consumes stale DELTA (the documented P7 gotcha)
//! and would re-teach the previous boundary's readout error K−1 extra times
//! per group (pinned by gpu_contract T25 (iii)). [`StepKind::MaskedLearn`]
//! is reserved for burn-in composition (a burn-in byte's whole K-group:
//! learn passes + sentinel target on ALL K steps — exactly the old
//! masked-step semantics applied K times). The per-STEP kind lives only in
//! the host-side target-column upload rule + the per-step `learn` gate of
//! [`Engine::encode_step`]; the shaders are UNTOUCHED by 2.3 (no WGSL text
//! change, no new buffer, no dispatch change — T26's pins still apply), and
//! `kinds == None` keeps every existing caller byte-identical by
//! construction (K=1 identity pinned by T25 (i)). Callers chunk their bytes
//! so `bytes_per_call = window / K` (floor, ≥ 1, enforced by the CLI cap
//! `K ≤ window`) and `steps_per_call = bytes_per_call · K ≤ window`; the
//! helpers [`Engine::expand_steps_per_byte`] and [`Engine::boundary_slots`]
//! (or [`Self::run_with_kinds`]-style calls) exist exactly once, here.
//!
//! 3.2/3.3 optimizer plane (`--adam` / `--kp`, both DEFAULT OFF — the
//! bit-identical legacy contract): the four P8 reduce kernels gained an
//! `if (P.adam == 1u)` adaptive-optimizer branch (bias-corrected Adam over
//! per-parameter moment buffers, weights-proportional memory only:
//! bindings 25/26 hidden W, 27/28 WOUT, 29 the packed [readout m|readout
//! v|hidden m|hidden v] bias moments) and reduce_out a `--kp` Kolen–Pollack
//! branch (the SAME dw the WOUT update computes + the same decay `a =
//! 1 − kp_decay` applied to BOTH WOUT and FB — binding 17 flipped to
//! read_write; with --kp OFF no kernel writes FB). The per-step Adam bias
//! corrections c1 = 1−β1^t / c2 = 1−β2^t are HOST-computed (no pow() in
//! WGSL) and uploaded per learn step into the ADAMC slot grid (binding 24,
//! the LOSS/STEPDATA dynamic-offset pattern; slot t = [c1, c2, 0, 1]):
//! the engine counts learn steps host-side ([`Engine::adam_t`], incremented
//! once per step whose learn passes RUN incl. MaskedLearn, never Frozen)
//! inside `encode_window`, so the constants carry the correct per-STEP
//! ordinal INCLUDING the current step (first learn step: t = 1 ⇒ c = 1 − β,
//! the standard Adam form). Adam state is ENGINE RUNTIME STATE: zero-filled
//! at construction, re-zeroed by [`Engine::upload_model`] (moments NOT
//! persisted in the v4 savefile — the documented warm-restart semantics),
//! never touched while `--adam` is off. KP cadence = reduce_out cadence;
//! the one-step FB staleness of learn_signal's LJ (P4 reads FB written by
//! P8 of the previous step) is documented on the WGSL kernel + README.
//! Tests T30..T35 pin the legacy bit-compat, the first-step formula, moment
//! accumulation, FB immutability while off, the KP mirror formula and the
//! save/load warm-restart.

use crate::rng::{salt, SplitMix64};

use crate::savefile::{Meta, Model, StateBlob};
use crate::topology::Topology;
use std::fmt;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

const SHADER_WGSL: &str = include_str!("shaders.wgsl");

/// Part 2 (2.3): per-STEP kind of one simulation step inside a kinded
/// engine call. The kind selects (a) the STEPDATA target-column upload and
/// (b) the per-step learn-pass gate of [`Engine::encode_step`]:
///
/// * [`StepKind::Scored`] — the group-boundary step of a learn path (K > 1)
///   or every step of a plain learn window (K = 1): target column =
///   `tg[t·b+s]`, learn passes run (P0..P8).
/// * [`StepKind::Frozen`] — a held (intermediate) step of a byte group, or
///   any step of a frozen caller: full forward pass (P0,P1,P2,P3,traces) +
///   NO learning passes; on learn paths the target column uploads the
///   NO_TARGET sentinel (frozen slots ignore the caller's targets on the
///   GPU: the held step has no scored loss AND must not leave stale-DELTA /
///   sentinel-vs-target ambiguity — §D.2(2)+(4)).
/// * [`StepKind::MaskedLearn`] — burn-in composition only: a burn-in byte's
///   whole K-group (learn passes run + sentinel target on ALL K steps —
///   exactly the old `no_target_steps` masked-step semantics applied K
///   times). NEVER used for a K-group's intermediate steps: a learn pass on
///   a no-target step consumes the stale DELTA of the previous real step
///   (the documented P7 gotcha) and would re-teach that error K−1 extra
///   times per group.
///
/// `pub` because the gpu-contract tests textually include gpu.rs (§D.2(1)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    /// Learn step with a real target column (the scored group boundary).
    Scored,
    /// Forward-only step: no learning passes, sentineled target column on
    /// learn paths (held step / frozen caller).
    Frozen,
    /// Learn step with the NO_TARGET sentinel (burn-in composition: learn
    /// passes + sentinel on the same steps).
    MaskedLearn,
}

/// Batch cap (plan.md stream batching); larger requests fail early.
pub const MAX_BATCH: u32 = 32;
/// A.2.1 fixed-point DELW scale (2^23): the WGSL `dew_quant` multiplies a
/// gradient contribution by this before rounding to i32, and `reduce_apply`
/// divides the accumulated total by it (times f32(batch)) for the mean.
/// The host keeps the same constants to (a) seed T14-style test rig
/// buffers, (b) zero/reset the shared accumulator and (c) pin the overflow
/// proof `MAX_BATCH * DEW_I_CLAMP < 2^31` in a plain #[test] so the shader
/// constants can never drift apart.
pub const DEW_SCALE: i64 = 8_388_608; // 2^23, mirrors WGSL DEW_SCALE
/// A.2.1 per-contribution i32 clamp (2^26 − 1), mirrors WGSL DEW_I_CLAMP.
pub const DEW_I_CLAMP: i64 = 67_108_863;
/// A.2.1 host-side quantizer: mirrors WGSL `dew_quant` bit-for-bit
/// (`clamp(i32(round(d · 2^23)), ±(2^26 − 1))`) so test rigs can seed the
/// shared accumulator with exactly the words the shader would write.
/// Two mirror subtleties: WGSL `round` is round-half-to-EVEN (Rust's
/// `f32::round` is half-away-from-zero — off at exact `.5` boundaries,
/// which 2^-k-grid gradients can hit), and DEW_I_CLAMP = 2^26 − 1 is not
/// f32-representable (would round up to 2^26), so the clamp compares in
/// f64 before casting.
#[allow(dead_code)] // contract API: exercised by GPU-contract test rigs
pub fn dew_quant_host(d: f32) -> i32 {
    let q = d * DEW_SCALE as f32;
    if !q.is_finite() {
        // ±inf (huge finite d overflows q) or NaN: clamp/saturate, mirroring
        // the WGSL clamp's saturation intent (i32(round(inf)) is undefined
        // in naga's semantics — the honest host mirror pins the clamp).
        if q.is_nan() {
            return 0;
        }
        return if q.is_sign_negative() { -(DEW_I_CLAMP as i32) } else { DEW_I_CLAMP as i32 };
    }
    // WGSL round (ties to even) on the non-negative magnitude, sign
    // re-applied — identical to ties-to-even on the signed value.
    let a = q.abs();
    let f = a.floor();
    let frac = a - f;
    let mut r = if frac > 0.5 {
        f + 1.0
    } else if frac < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    };
    if q.is_sign_negative() {
        r = -r;
    }
    // Clamp in f64 (exact), then cast: |r| ≥ 2^26 − 1 ⇒ ±(2^26 − 1).
    let ra = (r.abs() as f64).max(0.0);
    if ra >= DEW_I_CLAMP as f64 {
        return if q.is_sign_negative() { -(DEW_I_CLAMP as i32) } else { DEW_I_CLAMP as i32 };
    }
    r as i32
}

// ------------------------------------------------------------------ f16 (A.2.2)
//
// Manual RTNE f16 helpers — the HOST mirror of the WGSL `f16_pack` /
// `f16_unpack` pair in shaders.wgsl (same unbiased-exponent arithmetic,
// same round-to-nearest-even on the 10-bit mantissa, same ±65504
// saturation). EPSA travels through the engine as packed f16 PAIRS but the
// savefile keeps f32 (section 7, f16→f32 is exact), so `read_state`
// unpacks and `upload_state` packs without any on-disk format change.
// T16's bit-exact round-trip pins the mirror against the WGSL maths.

/// Pack one f32 into f16 bits (u32 with the f16 in the LOW 16 bits),
/// mirroring WGSL `f16_pack` bit-for-bit. Non-finite input saturates to
/// ±65504 (call sites pre-validate finite; the branch keeps a bug visible
/// as a clamp instead of a wrap).
#[allow(dead_code)] // contract API: upload_state + test rigs
pub fn f16_pack_host(v: f32) -> u32 {
    let bits = v.to_bits();
    let sgn = (bits >> 31) << 15; // f16 sign bit = bit 15 (of 16)
    let exp_field = (bits >> 23) & 0xFF;
    let mant23 = bits & 0x7F_FFFF;
    if exp_field == 0xFF {
        return sgn | 0x7BFF; // Inf/NaN saturate
    }
    if exp_field == 0 {
        // f32 subnormal: always RTNE-rounds to ±0 (≪ 2^-25).
        return sgn;
    }
    let mut e = exp_field as i32 - 112; // exp2 + 15
    if e <= 0 {
        // Subnormal-target f16: shift the 24-bit significand, RTNE.
        let combined = 0x80_0000 | mant23;
        // 14 - e >= 14 here (e <= 0), so the shift is positive; the only
        // needed clamp is 31 (huge shifts round to 0 via RTNE).
        let sh = (14 - e).min(31) as u32;
        let m10 = (combined + (1u32 << (sh - 1)) - 1 + ((combined >> sh) & 1)) >> sh;
        if m10 == 0x400 {
            return sgn | (1 << 10); // rounded up into the normal range
        }
        return sgn | (m10 & 0x3FF);
    }
    if e >= 31 {
        return sgn | 0x7BFF; // overflow — saturate before rounding
    }
    let mut m10 = (mant23 + 0x0FFF + ((mant23 >> 13) & 1)) >> 13; // 0..=0x400
    if m10 == 0x400 {
        m10 = 0; // mantissa rounded up into 1024 ⇒ bump the exponent
        e += 1;
        if e >= 31 {
            return sgn | 0x7BFF; // the (65504, 65536) band ⇒ ±65504
        }
    }
    sgn | ((e as u32) << 10) | m10
}

/// Unpack the f16 in the LOW 16 bits of `word` to f32, mirroring WGSL
/// `f16_unpack` exactly (exact for every f16 value incl. subnormals: the
/// 10-bit mantissa normalizes to the implicit 1 at bit 10 with the f32
/// exponent starting at 113, one less per extra normalize shift).
#[allow(dead_code)] // contract API: read_state + test rigs
pub fn f16_unpack_host(word: u32) -> f32 {
    let sgn = (word >> 15) & 1;
    let exp_field = (word >> 10) & 0x1F;
    let mant10 = word & 0x3FF;
    if exp_field == 0 {
        if mant10 == 0 {
            return f32::from_bits(sgn << 31); // ±0
        }
        // Subnormal f16: mant10 · 2^-24, normalized to the implicit bit.
        let mut m = mant10;
        let mut e: i32 = 113; // 127 − 14 (one less per extra normalize shift)
        while m < 0x400 {
            m <<= 1;
            e -= 1;
        }
        m = (m << 13) & 0x7F_FFFF; // align + drop the implicit bit
        return f32::from_bits((sgn << 31) | (((e as u32) & 0xFF) << 23) | m);
    }
    let exp_f32 = ((exp_field as i32) - 15 + 127) as u32;
    f32::from_bits((sgn << 31) | (exp_f32 << 23) | (mant10 << 13))
}

/// Dynamic-offset slot stride: STEPDATA holds `batch cur + batch target` u32
/// words (2·batch ≤ 64 words = ≤ 256 B, EXACTLY full at the MAX_BATCH=32
/// cap — see the `4·MAX_BATCH ≤ STEP_STRIDE` pin) and LOSS holds `batch`
/// f32 (≤ 128 B); 256 B satisfies the
/// dynamic-offset alignment for storage AND uniform bindings, so one offset
/// `t * 256` serves both dynamic entries.
pub const STEP_STRIDE: u64 = 256;
/// P7 B2: the binding-21 NOISE row stride in BYTES — one row = the whole
/// hidden span (`hidden_total · 4`) rounded UP to the 256 B dynamic-offset
/// alignment (the same alignment [`STEP_STRIDE`] satisfies). The stride is
/// TOPOLOGY-DERIVED, not a fixed constant: `encode_step` multiplies the
/// per-step dynamic offset by it, `Buffers::new` derives the whole buffer
/// size from it and `dyn_row_buf(21, …)` bounds the binding window with it
/// — all three must agree on the same value. HOST-SIDE ONLY: WGSL never
/// computes the stride (there is no shader-side `noise_row_stride()` —
/// integrate reads the bound one-row window row-relatively), the host
/// must both pad rows to it and slide the window by it; e.g. 2048
/// hidden ⇒ `8192` (= 32 × 256), 8 hidden ⇒ `256` (rounded up from 32).
/// [`NOISE_ROWS`] rows at this stride = the whole payload allocation.
pub fn noise_row_stride(hidden_total: u32) -> u64 {
    let ht = u64::from(hidden_total);
    // The round-up arithmetic is guarded by construction (the row span
    // ht · 4 is bounded by the topology caps at ≈ 65535 · 4 bytes, far
    // below u64::MAX) — asserted with an always-true checked form so the
    // expression can never wrap silently, mirroring the staged-size guard
    // style.
    debug_assert!(ht <= u32::MAX as u64 / 4);
    NOISE_ROW_STRIDE_ALIGN * (ht * 4).div_ceil(NOISE_ROW_STRIDE_ALIGN)
}

/// P7 B2: number of per-window NOISE slot rows the binding-21 payload
/// always holds (independent of the window length — see
/// [`noise_row_stride`]). `build_noise_buffer` maps payload row s = step s
/// for steps ≤ 64 and cycles `s % NOISE_ROWS` beyond (an engine call
/// dispatches at most `window` steps; rows beyond the first [`NOISE_ROWS`]
/// ordinals reuse their wrapped row). The kernel's row index is the
/// DYNAMIC-OFFSET SLOT index — the bound row the host supplies in
/// `encode_step` — so a 64-row payload keeps EVERY (layer × neuron ×
/// batch) integrate lane in bounds for any call ≤ 64 steps, the real
/// engine shape. (`pub` so the test rigs share the row-count contract.)
pub const NOISE_ROWS: u64 = 64;

/// P7 B2: the dynamic-offset row-stride alignment class the stride
/// guarantees (256 B — the storage-dynamic alignment [`STEP_STRIDE`]
/// already satisfies; see `assemble`'s alignment debug_assert).
const NOISE_ROW_STRIDE_ALIGN: u64 = 256;

/// P7 B2 (checked construction): the binding-21 payload's total allocation
/// as BYTES — [`NOISE_ROWS`] × [`noise_row_stride`] — `GpuError::Memory`
/// on overflow (mirroring every staged-size guard). The total also bounds
/// the largest per-step dynamic offset `t · stride` (t < [`NOISE_ROWS`]),
/// so fitting u32::MAX keeps every `encode_step` offset cast safe.
fn noise_bytes(hidden_total: u32) -> Result<u64, GpuError> {
    let total = noise_row_stride(hidden_total)
        .checked_mul(NOISE_ROWS)
        .ok_or(GpuError::Memory("noise buffer size overflow"))?;
    debug_assert!(
        total <= u32::MAX as u64,
        "NOISE payload {total} B exceeds the u32 dynamic-offset range"
    );
    Ok(total)
}

/// Chunked zero-fill granularity for [`Engine::reset_state`]; a
/// `COPY_BUFFER_ALIGNMENT` (4) multiple small enough for every device's copy.
const RESET_CHUNK: u64 = 0x400_000;
/// No-target marker written into the target slot (kernel skips loss/delta).
/// This is ALSO the burn-in sentinel (P7): `run_burnin_window` uploads
/// u32::MAX = this bit pattern for a reset window's masked prefix steps.
const NO_TARGET: u32 = 0xFFFF_FFFF;
/// wgsl flat-dispatch chunk stride: each `gid.y` row carries CHUNK g-values
/// (= 65535 workgroups × 64 lanes); must equal the shader-side `CHUNK`.
const SHADER_CHUNK: u64 = 4_194_240;
/// Per-staging memory guard for the window-scaled readback stagings
/// (STAGE_Y/STAGE_LOSS): a request beyond this is a CPU-side
/// [`GpuError::Memory`], mirroring the DELW/EPSA/DELWOUT 4 GiB guard (v2
/// review fix:
/// stage sizes were window·batch scaled with UNCHECKED multiplication, so a
/// huge batch×window would overflow/error only inside the driver). 1 GiB
/// covers any sane batch×window×256 Y readback (the batch cap alone bounds
/// it at 32 slots × window × 1 KiB).
const STAGING_GUARD_BYTES: u64 = 1024 * 1024 * 1024;

// ------------------------------------------------------------------ errors

/// Hand-rolled GPU error type (no anyhow/thiserror per plan contract).
#[derive(Debug)]
pub enum GpuError {
    /// No suitable adapter (none present, or only CPU/software adapters).
    NoAdapter(String),
    /// Adapter/device request failed.
    Request(String),
    /// wgpu validation error surfaced through an error scope.
    Validation(String),
    /// Batch size exceeds [`MAX_BATCH`] (or is zero).
    BatchTooLarge(u32),
    /// Buffer sizing / shape mismatch.
    Memory(&'static str),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter(s) => write!(f, "no suitable GPU adapter: {s}"),
            GpuError::Request(s) => write!(f, "GPU request failed: {s}"),
            GpuError::Validation(s) => write!(f, "GPU validation error: {s}"),
            GpuError::BatchTooLarge(b) => {
                write!(f, "batch {b} exceeds the engine cap of {MAX_BATCH}")
            }
            GpuError::Memory(s) => write!(f, "GPU memory guard: {s}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Pure batch-cap check so the cap is unit-testable without a GPU.
pub fn check_batch(batch: u32) -> Result<(), GpuError> {
    if batch == 0 || batch > MAX_BATCH {
        return Err(GpuError::BatchTooLarge(batch));
    }
    Ok(())
}

// ------------------------------------------------------------ uniform PODs

/// 64 B uniform (the membrane leak fills the old vec4-style pad slot; field
/// list mirrors `struct ParamsStatic` in shaders.wgsl field-for-field).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParamsStatic {
    n_in: u32,
    n_out: u32,
    batch: u32,
    n_blocks: u32,
    n_hidden_total: u32,
    layer_count: u32,
    refrac_steps: u32,
    /// Membrane leak `exp(-dt/tau_m)` feeding ONLY the readout eligibilities
    /// (shader `update_out`): κ_m ≡ α makes `e_out = κ_m·x1^{t-1} + z^t` the
    /// post-update presyn trace exactly for ANY τ_m. The readout INTEGRATOR
    /// keeps its own leak `kappa` below (τ_out = 20 ms). (v2 review fix: the
    /// old `pad0: u32` slot forced both onto `kappa`, which was exact only
    /// when τ_m == τ_out.) SCOPE NOTE: "exactly" covers the TRACE identity
    /// (e_out == x1^t) only — the e-prop readout ELIGIBILITY is the
    /// integrator trace at the integrator's own leak κ_int (= this struct's
    /// `kappa`, fixed τ = 20 ms); κ_m == κ_int only at the default
    /// tau_m = 20 ms, so e_out is eligibility-EXACT there and a latent
    /// divergence for non-default tau_m (update_out doc carries the full
    /// retraction).
    kappa_m: f32,
    eta: f32,
    eta_out: f32,
    lambda_reg: f32,
    /// rate target in PER-STEP spike-fraction units (Hz · dt_ms / 1000;
    /// gpu.rs converts the Hz-valued header field).
    r_target: f32,
    /// rate-EMA leak `exp(-dt/tau_r)`, tau_r = 100 ms
    alpha_r: f32,
    /// `1 - alpha_r`
    c_r: f32,
    dt_ms: f32,
    /// readout INTEGRATOR leak `exp(-dt/20 ms)`, host-computed
    kappa: f32,
    // 3.2/3.3 optimizer plane: `adam`/`kp` are the u32 0/1 feature gates
    // (`--adam` / `--kp`); β1/β2/eps ride the same uniform as the LR
    // fields. The bias corrections c1/c2 come PER STEP through the ADAMC
    // slot grid (binding 24) — a per-step value in this per-window struct
    // would be stale, so the engine uploads the c1/c2 values per learn
    // step (see encode_window / adam_constants) and this struct stays
    // per-window (64 B → 96 B with uniform-layout padding; the WGSL
    // `struct ParamsStatic` extended field-for-field, and the T14 rig's
    // mirror with it).
    adam: u32,
    adam_beta1: f32,
    adam_beta2: f32,
    adam_eps: f32,
    kp: u32,
    kp_decay: f32,
    /// `--eta-bias` (train): the readout-bias learning rate in the same
    /// per-WINDOW mean form as eta/eta_out (`meta.eta_bias / window`,
    /// params_of). Only `reduce_bias` reads it; the WOUT updates keep
    /// `eta_out`. Occupies the FIRST of the two former uniform pad words —
    /// the kappa_m precedent — so the uniform's total 96 B size (and every
    /// bind-group size pin) is unchanged; the WGSL `struct ParamsStatic`
    /// is extended field-for-field, and the T14 rig's mirror with it.
    eta_bias: f32,
    /// `--l2-wout` (train): DECOUPLED weight-decay rate on WOUT ONLY,
    /// traveling RAW (meta.l2_wout, NOT divided by the window length —
    /// unlike eta_bias's window-mean form): `reduce_out` computes
    /// k = clamp(P.eta_out · P.l2_wout, 0, 0.5) per optimizer step — once
    /// per LEARN step (each learn-gated step's own P8 reduce_out dispatch;
    /// Frozen steps run no P8 ⇒ no decay), NOT once per window — where
    /// P.eta_out is ALREADY the per-window rate (meta.eta_out / window), so
    /// the PER-STEP shrink is 1/T-scaled (k DEPENDS on --window) and the
    /// CLI dose is window-independent only as the PER-WINDOW COMPOUND over
    /// the window's T optimizer steps: (1 − k)^T ≈ 1 − eta_out·l2_wout
    /// (first-order fold below the per-step 0.5 cap; worked example:
    /// eta_out 0.025, l2_wout 0.1, T 64 ⇒ k = 3.90625e−5/step, compound
    /// ≈ 0.99750 — the ≈0.0025-per-window dose the t7 calibration
    /// measures). IS the second former pad word (the previous
    /// `adam_pad1`, renamed in place) — the uniform stays EXACTLY 96 B
    /// (min_binding_size 96 pinned; the struct has NO free pad word left
    /// after this — do not grow it without re-pinning every binding).
    /// 0.0 (the default) folds the kernel's decay factor to exactly 1.0
    /// ⇒ bit-identical legacy trajectories on every path (the default-off
    /// gpu-contract trajectory pins stay green untouched).
    l2_wout: f32,
}

// The uniform's binding contract is a HARD 96-byte pin (BGL::uniform(0,
// false, 96) + the WGSL struct's roundUp(16) size + the T14 rig's mirror):
// any future field addition must re-pin every binding (user approval), so
// the size cannot be allowed to drift silently — a compile-time assert
// (the eta_bias precedent kept the pin comment-only; the l2_wout wave makes
// it structural since the struct has NO free pad word left).
const _: () = assert!(std::mem::size_of::<ParamsStatic>() == 96);

// ------------------------------------------------------------------ window

/// Frozen/learned window outputs: per-slot losses (0.0 without a target OR
/// for a burn-in step — the P7 masked prefix of a reset window) and the
/// argmax byte prediction per slot (ties → lowest byte).
#[derive(Debug, Clone, PartialEq)]
pub struct WindowOut {
    /// `len = T * B`, index `t * B + b`; `0.0` where no target was given or
    /// the step is inside a burn-in (NO_TARGET) prefix.
    pub losses: Vec<f32>,
    /// `len = T * B` argmax(Y) byte per slot.
    pub pred: Vec<u8>,
}

/// GPU state snapshot for tests (`neur` is the raw NEUR array in packed
/// order: v, a, x1, z, psi, rate, refr-as-f32, pad).
///
/// P4 review addition: `lj` mirrors the LJ learning-signal buffer
/// (`hidden_total × batch`, last executed step) so learning-sanity tests can
/// inspect e-prop signal magnitudes (plan.md investigation hook).
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub neur: Vec<f32>,
    pub delta: Vec<f32>,
    pub y: Vec<f32>,
    pub x1in: Vec<f32>,
    pub lj: Vec<f32>,
}

// ------------------------------------------------------------ adapter pick

/// HighPerformance adapter with the default backends; CPU (software) adapters
/// are refused so headless CI soft-skips instead of quietly emulating.
fn pick_adapter(
    instance: &wgpu::Instance,
) -> Result<wgpu::Adapter, GpuError> {
    let mut best: Option<wgpu::Adapter> = None;
    let mut best_rank: Option<(usize, usize)> = None;
    for a in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())) {
        let info = a.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            continue;
        }
        // Prefer Vulkan/Metal/DX12 over GL, dedicated over integrated.
        let rank = (
            matches!(
                info.backend,
                wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12
            ) as usize,
            (info.device_type == wgpu::DeviceType::DiscreteGpu) as usize,
        );
        if best_rank.is_none() || rank > best_rank.unwrap() {
            best_rank = Some(rank);
            best = Some(a);
        }
    }
    best.ok_or_else(|| {
        GpuError::NoAdapter("no non-CPU adapter found (GPU tests will soft-skip)".to_string())
    })
}

// -------------------------------------------------------------------- ctx

/// Device + queue wrapper; `adapter_label` reports the adapter for banners.
pub struct GpuCtx {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_label: String,
}

impl GpuCtx {
    /// Default backends, HighPerformance preference (CPU adapters refused),
    /// device limits = `adapter.limits()` (guarantees the highest
    /// `max_storage_buffers_per_shader_stage` / `max_storage_buffer_binding_size`
    /// the adapter allows — the lsnn bind group alone needs 28 storage
    /// buffers (29 total entries incl. the uniform; three of them are the
    /// LOSS/STEPDATA/ADAMC dynamic-offset slots) and post-A DELW/EPSA still
    /// exceed 128 MiB on big nets (per-synapse slots, no longer
    /// batch-scaled eligibility terms).
    pub fn new() -> Result<GpuCtx, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pick_adapter(&instance)?;
        let info = adapter.get_info();
        let adapter_label = format!("{} ({:?})", info.name, info.backend);
        println!("lsnn gpu: adapter {adapter_label}");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("lsnn-device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| GpuError::Request(e.to_string()))?;
        Ok(GpuCtx {
            device,
            queue,
            adapter_label,
        })
    }

    /// Human-readable adapter name/backend (host side only; no GPU ids).
    pub fn adapter_label(&self) -> &str {
        &self.adapter_label
    }
}

// ------------------------------------------------------------- pipelines

/// One compute pipeline per WGSL entry point (each gets its own pass).
struct Pipelines {
    zero_current: wgpu::ComputePipeline,
    deliver_input: wgpu::ComputePipeline,
    deliver: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    readout: wgpu::ComputePipeline,
    loss_delta: wgpu::ComputePipeline,
    learn_signal: wgpu::ComputePipeline,
    trace_input: wgpu::ComputePipeline,
    update_input: wgpu::ComputePipeline,
    update_eprop: wgpu::ComputePipeline,
    update_out: wgpu::ComputePipeline,
    /// P7 B3: hidden-bias eligibility/gradient accumulation (one lane per
    /// (hidden neuron, batch stream), runs after `update_out`).
    update_ibias: wgpu::ComputePipeline,
    traces: wgpu::ComputePipeline,
    reduce_apply: wgpu::ComputePipeline,
    reduce_out: wgpu::ComputePipeline,
    reduce_bias: wgpu::ComputePipeline,
    /// P7 B3: apply the hidden-bias gradient (`ΔI_bias = −eta · mean_b
    /// DELBIAS`), runs after `reduce_bias` in the P8 reduce pass order.
    reduce_ibias: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device, layout: &wgpu::PipelineLayout) -> Pipelines {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lsnn-shaders"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WGSL.into()),
        });
        let make = |name: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Pipelines {
            zero_current: make("zero_current"),
            deliver_input: make("deliver_input"),
            deliver: make("deliver"),
            integrate: make("integrate"),
            readout: make("readout"),
            loss_delta: make("loss_delta"),
            learn_signal: make("learn_signal"),
            trace_input: make("trace_input"),
            update_input: make("update_input"),
            update_eprop: make("update_eprop"),
            update_out: make("update_out"),
            update_ibias: make("update_ibias"),
            traces: make("traces"),
            reduce_apply: make("reduce_apply"),
            reduce_out: make("reduce_out"),
            reduce_bias: make("reduce_bias"),
            reduce_ibias: make("reduce_ibias"),
        }
    }
}

// ------------------------------------------------ bind group layout DSL

/// Tiny builder DSL for the lsnn compute bind group layout: every entry is a
/// COMPUTE-visible buffer whose `min_binding_size` mirrors shaders.wgsl
/// element sizes exactly (f32 = 4, vec4 = 16, `struct Neur` = 32).
struct BGL;

impl BGL {
    /// Uniform entry (`var<uniform>`), e.g. the single 64 B `ParamsStatic`.
    fn uniform(
        binding: u32,
        has_dynamic_offset: bool,
        min_binding_size: u64,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset,
                min_binding_size: wgpu::BufferSize::new(min_binding_size),
            },
            count: None,
        }
    }

    /// Read-only storage entry (`var<storage, read>`).
    fn ro(binding: u32, min_binding_size: u64) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(min_binding_size),
            },
            count: None,
        }
    }

    /// Read-write storage entry (`var<storage, read_write>`); `None`
    /// min_binding_size = runtime-sized array.
    fn rw(binding: u32, min_binding_size: Option<u64>) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: min_binding_size.and_then(wgpu::BufferSize::new),
            },
            count: None,
        }
    }

    /// Read-write storage with dynamic offset (per-step `LOSS`/`STEPDATA`).
    fn storage_dynamic(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        }
    }

    /// READ-ONLY storage with dynamic offset — the per-step `NOISE`
    /// (binding 21) slot-row window, exactly the LOSS/STEPDATA/ADAMC
    /// dynamic-offset pattern but `var<storage, read>`: the entry binds a
    /// one-row fixed window and `set_bind_group`'s dynamic offset (row
    /// `t · noise_row_stride`, supplied by `encode_step`) selects the
    /// row/slot the shaders decode. Kept SEPARATE from
    /// [`Self::storage_dynamic`] so each helper's rw/ro semantics stay
    /// unambiguous.
    fn storage_ro_dynamic(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        }
    }
}

/// Bind-group entry helper for the dynamic-offset buffers: the entry binds a
/// FIXED one-slot window at sub-offset 0 and the real per-step offset is
/// supplied to `set_bind_group` in the layout's dynamic-entry order — the
/// final range [offset, offset+size) stays inside the buffer (validation
/// rejects dynamic offsets that shift an entire-buffer binding out of
/// bounds). LOSS/STEPDATA/ADAMC windows are `STEP_STRIDE` (= 256 B); NOISE
/// rides the same pattern with the TOPOLOGY-DERIVED row stride
/// `noise_row_stride(hidden_total)` as its window size (`dyn_row_buf`) —
/// the dynamic offset `t · stride` selects the row/slot the integrate
/// kernel decodes.
fn dyn_buf(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset: 0,
            size: wgpu::BufferSize::new(STEP_STRIDE),
        }),
    }
}

/// NOISE (binding 21) variant of [`dyn_buf`]: the bound one-slot window is
/// ONE PAYLOAD ROW (`noise_row_stride` bytes wide, ≥ the row's whole
/// `ht·4` per-step span) instead of the 256 B STEPDATA slot — the
/// per-step dynamic offset supplied by `encode_step` (`t · row_stride`)
/// slides it to row t of the slot grid.
fn dyn_row_buf(binding: u32, buf: &wgpu::Buffer, row_bytes: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: buf,
            offset: 0,
            size: wgpu::BufferSize::new(row_bytes),
        }),
    }
}

// ----------------------------------------------------------------- buffers

/// All storage buffers in one bundle; batch-major layout throughout
/// (DELW excepted — A.2.1 shares one slot per synapse across streams).
struct Buffers {
    stepdata: wgpu::Buffer,
    loss: wgpu::Buffer,
    cur: wgpu::Buffer,
    neur: wgpu::Buffer,
    /// A.2.1: the SHARED fixed-point DELW gradient accumulator (shader
    /// binding 6, `array<atomic<i32>>`): ONE i32 slot per W-packed synapse
    /// (syn * 4 bytes, NOT batch-scaled). Batch streams atomicAdd their
    /// per-step contributions (scale 2^23, per-contribution clamp
    /// ±(2^26 − 1), overflow-free since 32·(2^26 − 1) < 2^31) and
    /// reduce_apply read-mean-resets each slot per learn step.
    delw: wgpu::Buffer,
    /// A.2.2: EPSA as packed f16 PAIRS (shader binding 7, `array<u32>`):
    /// batch * ceil(syn/2) u32 words; low half = even synapse, high = odd.
    /// The recurrence runs in f32 every step; only STORAGE quantizes.
    epsa: wgpu::Buffer,
    /// Learning signal `C_j` per hidden neuron × batch (shader binding 8).
    lj: wgpu::Buffer,
    delwout: wgpu::Buffer,
    bias: wgpu::Buffer,
    delta: wgpu::Buffer,
    y: wgpu::Buffer,
    x1in: wgpu::Buffer,
    w: wgpu::Buffer,
    wout: wgpu::Buffer,
    beta: wgpu::Buffer,
    blocktbl: wgpu::Buffer,
    laypar: wgpu::Buffer,
    htbl: wgpu::Buffer,
    fb: wgpu::Buffer,
    /// P7 B2 state-noise buffer (`NOISE`, shader binding 21): the per-window
    /// Gaussian current payload as a SLOT-ROW grid — `NOISE_ROWS = 64`
    /// rows (independent of the window length) × one row per hidden span
    /// (`noise_row_stride(hidden_total)` bytes wide; row-relative f32
    /// elements `info.x + j`). The payload is DYNAMIC-OFFSET-ADDRESSED
    /// (exactly the LOSS/STEPDATA/ADAMC pattern): a row's f32 slot content
    /// is HOST-derived (deterministic SplitMix64 per window; nothing on
    /// the GPU samples randomness), row s = step s for `steps ≤ 64` and
    /// the HOST-DERIVED payload is ROW-PADDED to the same stride the
    /// dynamic offsets step in (`row_f = noise_row_stride/4` f32 per row,
    /// ht samples + zero pad — `build_noise_buffer`), so the single
    /// contiguous upload lands row s at the device offset `encode_step`
    /// binds (`s · noise_row_stride`). `encode_step` supplies
    /// the per-step offset `t * noise_row_stride(ht)` so the dispatched
    /// step t binds its OWN row. NOT in [`Buffers::new`] (no seed access).
    noise: wgpu::Buffer,
    /// P7 B3 learnable hidden bias (IBIAS, shader binding 22): one f32 per
    /// hidden neuron, the ALWAYS-APPLIED learned current. A learned
    /// PARAMETER exactly like W/WOUT/BIASBUF (B2's NOISE is the per-window
    /// payload pattern and must never hold learned state): owned by
    /// [`Buffers::new`] (zero-filled — zeros ⇒ the bit-exact pre-B3
    /// identity), uploaded by [`Engine::upload_model`], read back by
    /// [`Engine::read_model`] into `Model::hbias`, persisted in savefile
    /// section 8 and NEVER zeroed by [`Engine::reset_state`].
    ibias: wgpu::Buffer,
    /// P7 B3 bias-gradient scratch (DELBIAS, shader binding 23): one f32
    /// per hidden neuron × batch stream, batch-major
    /// (`g = b * n_hidden_total + j`, the LJ layout). Cleared by
    /// [`Engine::reset_state`] with the other gradient scratch (it is
    /// per-STEP scratch, overwritten by `update_ibias` on every learn step
    /// and applied by `reduce_ibias` in the same step).
    delbias: wgpu::Buffer,
    /// 3.2 --adam per-STEP constant slot grid (ADAMC, shader binding 24):
    /// one 256 B slot per window step (the LOSS/STEPDATA dynamic-offset
    /// pattern); slot t = [c1, c2, 0.0, 1.0] with c1 = 1−β1^t and
    /// c2 = 1−β2^t where t = the ADAM learn-step ordinal INCLUDING the
    /// current step (host-computed per learn step — NO pow() in WGSL —
    /// uploaded into the slot by `Engine::encode_window` before the steps
    /// dispatch). NOT optimizer memory: a per-step host-computed constant
    /// grid, exactly the NOISE pattern class.
    adamc: wgpu::Buffer,
    /// 3.2 --adam first/second moment buffers for the PACKED hidden W
    /// (bindings 25 M_W / 26 V_W): one f32 per packed synapse each —
    /// weights-proportional memory (NOT batch streams). Engine RUNTIME
    /// STATE of the optimizer: zero-filled at construction, re-zeroed by
    /// [`Engine::upload_model`], never persisted in the savefile (v4 is
    /// NOT bumped — Adam moments are runtime state; a reloaded model
    /// warm-restarts its optimizer, the documented Adam convention).
    adam_m_w: wgpu::Buffer,
    /// 3.2 --adam second moments for the packed W (binding 26 V_W).
    adam_v_w: wgpu::Buffer,
    /// 3.2 --adam first moments for the readout WOUT (binding 27 M_WOUT):
    /// one f32 per out-synapse ([k][j], the WOUT index space).
    adam_m_wout: wgpu::Buffer,
    /// 3.2 --adam second moments for the readout WOUT (binding 28 V_WOUT).
    adam_v_wout: wgpu::Buffer,
    /// 3.2 --adam packed BIAS moments (binding 29 M_IBX) — one buffer for
    /// the two small moment families instead of four tiny bindings:
    /// [readout m at [0, n_out)] [readout v at [n_out, 2·n_out)]
    /// [hidden m at [2·n_out, 2·n_out + ht)] [hidden v at
    /// [2·n_out + ht, 2·n_out + 2·ht)]. reduce_bias decodes m at k,
    /// v at n_out + k; reduce_ibias decodes m at 2·n_out + j and
    /// v at 2·n_out + ht + j (the shaders' documented offsets).
    adam_bias: wgpu::Buffer,
}

impl Buffers {
    /// Create every storage buffer for the given topology + batch window.
    /// `HTBL` is built on the host from the topology's per-layer offsets as
    /// `[neuron_off, size, 0, 0]` vec4u rows (exactly what shaders.wgsl
    /// reads: HTBL[l].x = neuron_off, HTBL[l].y = layer size).
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        topo: &Topology,
        batch: u32,
        window: u32,
        topo_weights: &[f32],
        topo_wout: &[f32],
        topo_bias: &[f32],
        topo_fb: &[f32],
        topo_hbias: &[f32],
    ) -> Result<Buffers, GpuError> {
        let ht = u64::from(topo.hidden_total());
        let syn = topo.synapse_count();
        let osyn = topo.out_syn_count();
        let n_in = u64::from(topo.input);
        let n_out = u64::from(topo.readout);
        let b = u64::from(batch);
        let slots = u64::from(window) * b;
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let mk = |label: &'static str, bytes: u64| -> Result<wgpu::Buffer, GpuError> {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: storage,
                mapped_at_creation: false,
            });
            // Freshly allocated storage is UNINITIALIZED and every one of
            // these buffers is READ before it is written somewhere in the
            // pipeline (NEUR.z drives delivery at t=0, EPSAP feeds e-prop,
            // the shared DELW accumulator feeds reduce_apply, LOSS/Y slots
            // feed the readback …), so zero them via queue writes (COPY_DST
            // is part of `storage`; queue.write_buffer lands before the
            // next submit). RESET_CHUNK keeps each individual copy moderate.
            let zeros = vec![0u8; RESET_CHUNK.min(bytes) as usize];
            let mut off = 0u64;
            while off < bytes {
                let take = (zeros.len() as u64).min(bytes - off);
                queue.write_buffer(&buf, off, &zeros[..take as usize]);
                off += take;
            }
            Ok(buf)
        };
        // HTBL: per hidden layer [neuron_off, size, 0, 0] (host-built;
        // `hidden_offsets()` supplies column 0 and sizes come from `hidden`).
        let htbl = upload_u32(
            device,
            "htbl",
            bytemuck::cast_slice(&htbl_rows(topo)),
            wgpu::BufferUsages::STORAGE,
        );
        // BIASBUF initial content: [model bias][delbias scratch = zeros].
        if topo_bias.len() as u64 != n_out {
            return Err(GpuError::Memory("model bias length must equal readout"));
        }
        // v2 review fix: model weight-buffer lengths MUST match the topology
        // exactly — an undersized W/WOUT would let the kernels read past the
        // uploaded content (uninitialized GPU memory ⇒ silently wrong
        // outputs) and an oversized one would silently ignore the tail.
        // FB is a [readout × hidden_total] row-major [k][j] matrix (the v1
        // square hidden_total² shape read OOB whenever readout > hidden_total).
        if topo_weights.len() as u64 != syn {
            return Err(GpuError::Memory(
                "model weights length must equal topology.synapse_count()",
            ));
        }
        if topo_wout.len() as u64 != osyn {
            return Err(GpuError::Memory(
                "model wout length must equal topology.out_syn_count()",
            ));
        }
        if topo_fb.len() as u64 != n_out * ht {
            return Err(GpuError::Memory(
                "model fb length must equal readout * hidden_total",
            ));
        }
        let mut bias_data = topo_bias.to_vec();
        bias_data.resize((n_out * (b + 1)) as usize, 0.0);
        let bias = upload_u32(
            device,
            "bias",
            bytemuck::cast_slice(&bias_data),
            storage,
        );
        // P7 B2: the noise buffer is created here (buffer-shape/ownership
        // lives with the other bindings) but its CONTENTS are host-derived
        // per window with the --seed/--noise-std split. The buffer holds
        // EXACTLY NOISE_ROWS = 64 slot rows × noise_row_stride(hidden)
        // bytes (INDEPENDENT of the window length) — the dynamic-offset
        // row grid the integrate kernel reads (one row = the whole hidden
        // span, row width rounded up to the 256 B dynamic-offset
        // alignment), NOT a [window × hidden] plane any more; row s's f32
        // span [s·stride, s·stride + ht·4) holds step s's per-neuron
        // samples. noise_bytes() is the single byte-length contract shared
        // with the bind-group entry (dyn_row_buf bounds the fixed
        // one-row window with the same stride). `mk`'s queued zero-fill
        // gives the all-zeros DEFAULT payload, i.e. the pre-first-window
        // behaviour is the legacy `v0 + 0.0` identity (and construction
        // itself never consumes an rng draw).
        let noise_bytes = noise_bytes(topo.hidden_total() as u32)?;
        let noise = mk("noise", noise_bytes)?;
        // P7 B3: the learnable hidden bias (IBIAS) + its per-stream gradient
        // scratch (DELBIAS). IBIAS is a LEARNED PARAMETER: its initial
        // content comes from the model (`topo_hbias`, uploaded below with
        // `upload_u32` — unlike `mk`, which zero-fills); a fresh/legacy model
        // carries zeros ⇒ the bit-exact pre-B3 identity
        // (`integrate`'s `+ IBIAS[j]` with every entry at 0.0). The buffer
        // always exists and is always bound (the always-applied add), only
        // its LEARNING is gated. DELBIAS is per-step scratch: `mk`'s
        // zero-fill is the correct cold-start content (update_ibias
        // overwrites it every learn step before reduce_ibias reads it).
        let ht_u32 = topo.hidden_total() as u32;
        if topo_hbias.len() as u64 != u64::from(ht_u32) {
            return Err(GpuError::Memory(
                "model hbias length must equal topology.hidden_total()",
            ));
        }
        let ibias = upload_u32(device, "ibias", bytemuck::cast_slice(topo_hbias), storage);
        let delbias = mk(
            "delbias",
            b * ht
                .checked_mul(4)
                .ok_or(GpuError::Memory("delbias size overflow"))?,
        )?;
        // ── 3.2 --adam optimizer state (bindings 24..=29) ────────────────
        //
        // All Adam buffers are WEIGHTS-PROPORTIONAL (never batch-scaled):
        // the moments m/v for the packed hidden W (2 × syn f32), the dense
        // readout WOUT (2 × osyn f32), and the two small bias families
        // packed into ONE M_IBX buffer (2 × (n_out + ht) f32 — the
        // [readout m|readout v|hidden m|hidden v] layout the kernels
        // document). `mk`'s zero-fill is the correct cold Adam state
        // (m = v = 0). ADAMC is the per-STEP constant grid: one 256 B
        // slot per window step (the LOSS/STEPDATA pattern; slot t =
        // [c1, c2, 0, 1]) — NOT optimizer memory, refreshed per learn
        // step by encode_window (see adam_constants). upload_model
        // re-zeroes the four moment buffers (fresh optimizer on model
        // load — the moments are engine runtime state, NOT saved in the
        // v4 file; the v4 format is unchanged).
        let adam_bias_len = n_out.checked_add(n_out).and_then(|p| p.checked_add(ht)) // 2·n_out + ht element prefixes below
            .and_then(|p| p.checked_add(ht));
        // ADAMC has ONE 256 B slot per WINDOW STEP (the dynamic-offset t·256
        // grid; batch streams share the per-step constants, so the buffer is
        // window-sized, NOT batch-scaled). The encode_window upload writes
        // exactly steps × STEP_STRIDE bytes.
        let adamc = mk(
            "adamc",
            u64::from(window)
                .checked_mul(STEP_STRIDE)
                .ok_or(GpuError::Memory("adamc size overflow"))?,
        )?;
        let adam_m_w = mk(
            "adam_m_w",
            syn.checked_mul(4)
                .ok_or(GpuError::Memory("adam m_w size overflow"))?,
        )?;
        let adam_v_w = mk(
            "adam_v_w",
            syn.checked_mul(4)
                .ok_or(GpuError::Memory("adam v_w size overflow"))?,
        )?;
        let adam_m_wout = mk(
            "adam_m_wout",
            osyn.checked_mul(4)
                .ok_or(GpuError::Memory("adam m_wout size overflow"))?,
        )?;
        let adam_v_wout = mk(
            "adam_v_wout",
            osyn.checked_mul(4)
                .ok_or(GpuError::Memory("adam v_wout size overflow"))?,
        )?;
        let adam_bias = mk(
            "adam_bias",
            adam_bias_len
                .and_then(|l| l.checked_mul(4))
                .ok_or(GpuError::Memory("adam bias moments size overflow"))?,
        )?;
        Ok(Buffers {
            // STEPDATA/LOSS: one 256 B slot per window step × batch.
            stepdata: mk(
                "stepdata",
                slots
                    .checked_mul(STEP_STRIDE)
                    .ok_or(GpuError::Memory("stepdata size overflow"))?,
            )?,
            loss: mk(
                "loss",
                slots
                    .checked_mul(STEP_STRIDE)
                    .ok_or(GpuError::Memory("loss size overflow"))?,
            )?,
            // Every scalar buffer below is sized in BYTES (f32 = 4 B, one
            // NEUR struct = 32 B): CUR/LJ hold hidden_total × batch floats,
            // NEUR batch × hidden × 32 B — and the two A.2 buffers:
            // DELW (A.2.1) is syn × 4 B (SHARED i32 accumulator, one slot
            // per synapse, no longer batch-scaled), EPSAP (A.2.2) is
            // batch × ceil(syn/2) × 4 B (packed f16 pairs).
            cur: mk(
                "cur",
                b * ht
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("cur size overflow"))?,
            )?,
            neur: mk(
                "neur",
                b * ht
                    .checked_mul(32)
                    .ok_or(GpuError::Memory("neur size overflow"))?,
            )?,
            delw: mk(
                "delw",
                syn.checked_mul(4)
                    .ok_or(GpuError::Memory("delw size overflow"))?,
            )?,
            epsa: mk(
                "epsa",
                b.checked_mul(syn.div_ceil(2))
                    .and_then(|p| p.checked_mul(4))
                    .ok_or(GpuError::Memory("epsa size overflow"))?,
            )?,
            // Learning signal LJ: hidden neurons × batch (binding 8).
            lj: mk(
                "lj",
                b * ht
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("lj size overflow"))?,
            )?,
            delwout: mk(
                "delwout",
                b * osyn
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("delwout size overflow"))?,
            )?,
            // BIASBUF = [n_out bias][n_out × batch delbias scratch].
            bias,
            delta: mk(
                "delta",
                b * n_out
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("delta size overflow"))?,
            )?,
            y: mk(
                "y",
                b * n_out
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("y size overflow"))?,
            )?,
            x1in: mk(
                "x1in",
                b * n_in
                    .checked_mul(4)
                    .ok_or(GpuError::Memory("x1in size overflow"))?,
            )?,
            w: upload_u32(
                device,
                "w",
                bytemuck::cast_slice(topo_weights),
                storage,
            ),
            wout: upload_u32(
                device,
                "wout",
                bytemuck::cast_slice(topo_wout),
                storage,
            ),
            beta: upload_u32(
                device,
                "beta",
                bytemuck::cast_slice(&topo.beta_mask()),
                wgpu::BufferUsages::STORAGE,
            ),
            blocktbl: upload_u32(
                device,
                "blocktbl",
                bytemuck::cast_slice(&topo.block_table_bytes()),
                wgpu::BufferUsages::STORAGE,
            ),
            laypar: upload_u32(
                device,
                "laypar",
                bytemuck::cast_slice(&topo.layer_table()),
                wgpu::BufferUsages::STORAGE,
            ),
            htbl,
            fb: upload_u32(device, "fb", bytemuck::cast_slice(topo_fb), storage),
            noise,
            ibias,
            delbias,
            // 3.2: the Adam moment/constant buffers (zero-filled by `mk` —
            // the documented cold state).
            adamc,
            adam_m_w,
            adam_v_w,
            adam_m_wout,
            adam_v_wout,
            adam_bias,
        })
    }
}

/// Upload helper: `create_buffer_init` from raw bytes.
fn upload_u32(
    device: &wgpu::Device,
    label: &'static str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage,
    })
}

/// HTBL host-side builder: per hidden layer `[neuron_off, size, 0, 0]`.
fn htbl_rows(topo: &Topology) -> Vec<u32> {
    topo.hidden
        .iter()
        .zip(topo.hidden_info.iter())
        .flat_map(|(&size, info)| vec![info.neuron_off, size, 0, 0])
        .collect()
}

// ------------------------------------------------------------------ engine

/// 3.2/3.3 optimizer-plane configuration (the `--adam*` / `--kp*` CLI flags,
/// threaded through the mode loops into the engine). A TRAIN-SCHEDULE value
/// (the `--noise-std` flag class): NOT persisted in the savefile — engine
/// RUNTIME state only. The Adam moment buffers + the learn-step counter
/// start FRESH at every engine construction / model load (the standard Adam
/// warm-restart convention; documented in savefile.rs + README).
///
/// All fields validated by [`OptimCfg::validate`] (also CLI-validated
/// upstream) — an invalid value is a `GpuError::Validation`, never a silent
/// NaN path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimCfg {
    /// 3.2 `--adam`: the adaptive-optimizer gate (off = the bit-identical
    /// legacy reduce path).
    pub adam: bool,
    /// 3.2 `--adam-beta1` (default 0.9): Adam first-moment decay, 0 ≤ β1 < 1.
    pub adam_beta1: f32,
    /// 3.2 `--adam-beta2` (default 0.999): Adam second-moment decay,
    /// 0 ≤ β2 < 1.
    pub adam_beta2: f32,
    /// 3.2 `--adam-eps` (default 1e-8): Adam denominator epsilon, finite > 0.
    pub adam_eps: f32,
    /// 3.3 `--kp`: the Kolen–Pollack weight-mirror gate (off = FB is never
    /// written; WOUT's legacy expression).
    pub kp: bool,
    /// 3.3 `--kp-decay` (default 0.001): KP decay, finite, 0 ≤ d < 1
    /// (a = 1 − d must shrink the matrices, never grow/invert them).
    pub kp_decay: f32,
}

impl Default for OptimCfg {
    /// The all-off legacy configuration — bit-identical to the pre-3.2
    /// engine (every existing engine constructor rides this default).
    fn default() -> OptimCfg {
        OptimCfg {
            adam: false,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1e-8,
            kp: false,
            kp_decay: 0.001,
        }
    }
}

impl OptimCfg {
    /// Engine-side validation mirror of the CLI's single validation pass
    /// (defense in depth against direct engine construction): β ∈ [0, 1),
    /// eps finite > 0, KP decay finite ∈ [0, 1).
    fn validate(&self) -> Result<(), GpuError> {
        for (name, b) in [("--adam-beta1", self.adam_beta1), ("--adam-beta2", self.adam_beta2)] {
            if !b.is_finite() || !(0.0..1.0).contains(&b) {
                return Err(GpuError::Validation(format!(
                    "adam_beta1/adam_beta2 must be finite in [0, 1), got {name} = {b}"
                )));
            }
        }
        if !(self.adam_eps.is_finite() && self.adam_eps > 0.0) {
            return Err(GpuError::Validation(format!(
                "adam eps must be finite > 0, got {}",
                self.adam_eps
            )));
        }
        if !self.kp_decay.is_finite() || !(0.0..1.0).contains(&self.kp_decay) {
            return Err(GpuError::Validation(format!(
                "kp decay must be finite in [0, 1), got {}",
                self.kp_decay
            )));
        }
        Ok(())
    }
}

/// 3.2: selector for [`Engine::read_adam_moments`] (which moment buffer to
/// read back). Contract/test API.
#[allow(dead_code)] // contract API: exercised only by the test targets
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdamBuf {
    /// First moments of the packed hidden W (binding 25, syn elements).
    MW,
    /// Second moments of the packed hidden W (binding 26, syn elements).
    VW,
    /// First moments of the readout WOUT (binding 27, osyn elements).
    MWOUT,
    /// Second moments of the readout WOUT (binding 28, osyn elements).
    VWOUT,
    /// The packed bias moments (binding 29, 2·(n_out + ht) elements,
    /// [readout m|readout v|hidden m|hidden v]).
    Bias,
}

/// Batched GPU engine: owns all buffers + pipelines; a single bind group with
/// dynamic offsets for STEPDATA/LOSS.
pub struct Engine {
    ctx: GpuCtx,
    topology: Topology,
    meta: Meta,
    batch: u32,
    window: u32,
    /// P7 B2 state-noise amplitude (f32, `--noise-std`, default 0.0 = the
    /// zero path). NOT persisted in the savefile header (train-schedule
    /// value, --seed-class): a loaded model runs with the CLI's value.
    noise_std: f32,
    /// P7 B2 noise stream seed (`--seed`); the per-window substream is
    /// `salt(salt(seed, SALT_NOISE), window_index)` in `build_noise_buffer`.
    noise_seed: u64,
    /// P7 B2: the ENGINE-LEVEL window ordinal (0-based) — advanced once per
    /// `encode_window` call (= once per dispatched window; train.rs's own
    /// in-training reset schedule counts the same windows only at
    /// `--steps-per-byte 1` — at K > 1 a train window is split into
    /// ceil(T / bytes_per_call) engine calls, each with its own ordinal
    /// and substream). Keys the
    /// per-window noise substream, so window w's payload is a pure
    /// function of (seed, w). The ordinal is ENGINE-RUNTIME state: it
    /// restarts at 0 on every engine build — including a cross-process
    /// `--load` resume (the savefile deliberately does not persist it) —
    /// so a resumed `--noise-std > 0` run replays payloads w = 0.. from
    /// the resume point rather than continuing the original run's
    /// sequence. Payloads are i.i.d. per window, so this affects only
    /// which perturbations play when, never results' validity; only an
    /// in-process cursor restart (train.rs's in-training resets, same
    /// engine) continues the ordinal.
    noise_window_index: u64,
    /// P7 B3: whether the learnable hidden bias (IBIAS) is LEARNED on learn
    /// windows (`--learn-bias on`, train only). The IBIAS buffer always
    /// exists and is always APPLIED (zeros ⇒ the bit-exact pre-B3 identity);
    /// this gate only switches the update_ibias/reduce_ibias dispatches.
    /// run/chat/generate construct with false — hbias is whatever the model
    /// provides (v4 values or zeros) and is never learned further there.
    learn_bias: bool,
    /// 3.2 `--adam`: the adaptive-optimizer gate (u32 0/1 uploaded in the
    /// Params uniform). Off (the default) keeps every reduce kernel on its
    /// legacy branch bit-for-bit; the moment buffers exist either way
    /// (weights-proportional only) and are never touched while off.
    adam: bool,
    /// 3.2 Adam hyperparameters (`--adam-beta1`/`--adam-beta2`/
    /// `--adam-eps`, CLI-validated). Persisted NOWHERE (optimizer schedule
    /// flags — the `--noise-std` class); a loaded model runs with the CLI's
    /// current values.
    adam_beta1: f32,
    adam_beta2: f32,
    adam_eps: f32,
    /// 3.2: the ENGINE-LEVEL ADAM learn-step ordinal t (1-based at use
    /// time). Increments exactly once per engine step whose learn passes
    /// RUN (incl. [`StepKind::MaskedLearn`] steps — the reduce kernels run
    /// there; [`StepKind::Frozen`] steps never count). Keys the per-step
    /// bias corrections c1 = 1−β1^t / c2 = 1−β2^t (t INCLUDING the current
    /// step, the standard Adam form). Persists across `run_window_steps`
    /// calls; resets at engine build / model load (moment buffers reset
    /// with it — the warm-restart contract).
    adam_t: u32,

    /// 3.3 `--kp`: the Kolen–Pollack weight-mirror gate (u32 0/1 in the
    /// Params uniform). Off keeps reduce_out's WOUT expression textually
    /// unchanged and leaves FB write-free.
    kp: bool,
    /// 3.3 KP decay `a = 1 − kp_decay` (`--kp-decay`, CLI-validated
    /// finite, 0 ≤ d < 1). Persisted NOWHERE (schedule flag class).
    kp_decay: f32,

    params_buf: wgpu::Buffer,
    bufs: Buffers,
    // Kept alive for symmetry with `bg` (wgpu keeps no layout ref; future
    // introspection/debug hooks may need it) — but nothing reads it yet:
    // item-scoped dead_code allow keeps the module-wide allow removed.
    #[allow(dead_code)]
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    pipelines: Pipelines,
    stage_y: wgpu::Buffer,
    stage_loss: wgpu::Buffer,
    /// Number of batch streams restored from the model's saved state
    /// (0 = the model carried no state → cold start).
    restored_streams: u32,
}

impl Engine {
    /// Primary constructor: engine from a loaded/built `Model` with stream
    /// batch B and temporal window T. Batch/memory guards run BEFORE any GPU
    /// context exists (cheap CPU errors, unit-testable).
    ///
    /// A model that CARRIES a full network state (NEUR/Y/X1IN/EPSA — see
    /// [`crate::savefile::StateBlob`]) is restored into the engine right
    /// after assembly, so the reload is a WARM start: the recurrent and
    /// adaptive buffers continue exactly where the saved run left off
    /// instead of silently cold-booting (which regresses training). A
    /// state-less model (a fresh model, or a v2 file) starts cold.
    ///
    /// P7 B2 `noise_std` / `noise_seed` are TRAIN-SCHEDULE values (the
    /// `--noise-std`/`--seed` CLI flags), deliberately NOT persisted in the
    /// savefile — `--seed` is documented as not persisted and the noise
    /// amplitude rides the same class: every mode constructs the engine
    /// with its CLI value and legacy engines (run/chat/generate, tests)
    /// pass 0.0 (the exact zero path).
    ///
    /// Length discipline: the noise buffer is sized by
    /// (NOISE_ROWS, hidden_total) — 64 slot rows independent of the
    /// window — but a [P7 B2] payload must only ever be uploaded with the
    /// DISPATCHED window length capped at NOISE_ROWS (`run_window_steps`
    /// partial windows read only rows t < steps; longer uploads would be
    /// queue-written out of bounds) — `set_window_noise` documents the
    /// per-call contract.
    ///
    /// P7 B3 `learn_bias` (the `--learn-bias` CLI flag, train only): gates
    /// LEARNING of the hidden bias on learn windows. The IBIAS buffer is
    /// always built from the model's `hbias` (v4 values or zeros) and
    /// always applied; false (every non-train constructor: run/chat/
    /// generate + `Engine::build`) keeps the bias frozen at its restored
    /// content. Deliberately NOT persisted in the savefile (train-schedule
    /// flag, same class as `--noise-std`): a loaded model's bias VALUES
    /// are persisted in section 8, the gate is per-run.
    pub fn from_model(
        model: Model,
        batch: u32,
        window: u32,
        noise_std: f32,
        noise_seed: u64,
        learn_bias: bool,
    ) -> Result<Engine, GpuError> {
        // The 6-arg form is the legacy constructor: optimizer OFF (the
        // default OptimCfg — bit-identical legacy paths). Callers that learn
        // with the new 3.2/3.3 optimizers construct via
        // [`Engine::from_model_cfg`].
        Engine::from_model_cfg(
            model,
            batch,
            window,
            noise_std,
            noise_seed,
            learn_bias,
            OptimCfg::default(),
        )
    }

    /// The general constructor with the 3.2/3.3 optimizer configuration.
    /// `optim` is a TRAIN-SCHEDULE value (the `--adam*`/`--kp*` CLI flag
    /// class, like `--noise-std`): NOT persisted in the savefile — every
    /// mode constructs the engine with its CLI-parsed values, and the
    /// optimizer STATE (the Adam moment buffers + the learn-step counter)
    /// starts FRESH at every engine construction (see the doc above and
    /// the Adam warm-restart caveat in README).
    pub fn from_model_cfg(
        mut model: Model,
        batch: u32,
        window: u32,
        noise_std: f32,
        noise_seed: u64,
        learn_bias: bool,
        optim: OptimCfg,
    ) -> Result<Engine, GpuError> {
        check_batch(batch)?;
        if window == 0 {
            return Err(GpuError::Memory("window must be >= 1"));
        }
        if !noise_std.is_finite() || noise_std < 0.0 {
            return Err(GpuError::Validation(format!(
                "noise_std must be finite >= 0, got {noise_std}"
            )));
        }
        // 3.2/3.3: optimizer hyperparameter sanity (the CLI layer validates
        // too — this keeps the engine honest against direct construction,
        // the same guard class as the noise_std check above).
        optim.validate()?;
        let topo = model.topology.clone();
        let meta = model.meta.clone();
        topo.validate().map_err(|e| GpuError::Validation(e.to_string()))?;
        // A.2 pre-flight guard (re-enabled, post-A allocation; FIX wave
        // 3.2/3.3): the SHARED DELW accumulator (syn × 4 bytes, no longer
        // batch-scaled) + EPSA's packed f16 pairs (batch × ceil(syn/2) × 4)
        // + the per-stream DELWOUT scratch (batch × osyn × 4) + the SIX
        // ALWAYS-allocated optimizer buffers (3.2/3.3, bindings 24..=29:
        // ADAMC window·256 B, M_W + V_W 2·syn·4 B, M_WOUT + V_WOUT
        // 2·osyn·4 B, M_IBX (2·n_out + 2·ht)·4 B — allocated unconditionally
        // by Buffers::new even with the optimizer plane OFF) together stay
        // ≤ 4 GiB. Per T26's pinned contract: any new buffer MUST extend
        // this formula and the T26 pin (the T26 extension is sanctioned by
        // that contract text for exactly this case).
        let guard_bytes = topo
            .synapse_count()
            .checked_mul(4)
            .and_then(|delw| {
                (u64::from(batch).checked_mul(topo.synapse_count().div_ceil(2)))
                    .and_then(|pairs| pairs.checked_mul(4))
                    .and_then(|epsa| delw.checked_add(epsa))
            })
            .and_then(|acc| {
                (u64::from(batch).checked_mul(topo.out_syn_count()))
                    .and_then(|d| d.checked_mul(4))
                    .and_then(|out| acc.checked_add(out))
            })
            // 3.2/3.3 optimizer planes (weights-proportional + ADAMC),
            // always allocated (`window` is exactly the CLI/engine T —
            // no conservative cap bound needed).
            .and_then(|acc2| {
                topo.synapse_count()
                    .checked_mul(8)
                    .and_then(|w| acc2.checked_add(w))
            })
            .and_then(|acc3| topo.out_syn_count().checked_mul(8).and_then(|w| acc3.checked_add(w)))
            .and_then(|acc4| {
                (u64::from(topo.readout))
                    .checked_mul(2)
                    .and_then(|p| p.checked_add(u64::from(topo.hidden_total()) * 2))
                    .and_then(|bias| bias.checked_mul(4))
                    .and_then(|b| acc4.checked_add(b))
            })
            .and_then(|acc5| {
                u64::from(window)
                    .checked_mul(STEP_STRIDE)
                    .and_then(|c| acc5.checked_add(c))
            })
            .ok_or(GpuError::Memory("batch × synapse count overflow"))?;
        if guard_bytes > 4 * 1024 * 1024 * 1024 {
            return Err(GpuError::Memory(
                "combined DELW + EPSA + DELWOUT + always-allocated optimizer buffers (ADAMC, Adam m/v planes) allocation exceeds the 4 GiB guard",
            ));
        }
        let ctx = GpuCtx::new()?;
        // The blob is TAKEN OUT of the model (not cloned) before the engine
        // is assembled — assemble borrows the model for the parameter
        // uploads — and the engine becomes the only owner of the restored
        // buffers. The blob is a few tens of MB at most, so the move keeps
        // the peak footprint at one copy.
        let state = model.state.take();
        let mut engine = Engine::assemble(
            ctx,
            topo,
            meta,
            batch,
            window,
            &model,
            noise_std,
            noise_seed,
            learn_bias,
            optim.adam,
            optim.adam_beta1,
            optim.adam_beta2,
            optim.adam_eps,
            optim.kp,
            optim.kp_decay,
        )?;
        if let Some(st) = state {
            let restored = engine.upload_state(&st)?;
            engine.restored_streams = restored;
        }
        Ok(engine)
    }

    /// Deterministic random-init convenience constructor.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn build(
        topology: Topology,
        seed: u64,
        batch: u32,
        window: u32,
    ) -> Result<Engine, GpuError> {
        let model = Model::new_random(topology, seed, Meta::default());
        // learn_bias = false: `Engine::build` is the frozen/test constructor
        // — a bias-learning test opts in via from_model's 6-arg form.
        // Optimizer OFF (OptimCfg::default()): the 3.2/3.3 tests opt in via
        // from_model_cfg.
        Engine::from_model(model, batch, window, 0.0, seed, false)
    }

    /// 3.2/3.3 test constructor: `Engine::build` + an explicit optimizer
    /// configuration. Contract API for the optimizer contract tests.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn build_cfg(
        topology: Topology,
        seed: u64,
        batch: u32,
        window: u32,
        optim: OptimCfg,
    ) -> Result<Engine, GpuError> {
        let model = Model::new_random(topology, seed, Meta::default());
        Engine::from_model_cfg(model, batch, window, 0.0, seed, false, optim)
    }

    /// Wire device buffers, layout, bind group and pipelines.
    fn assemble(
        ctx: GpuCtx,
        topology: Topology,
        meta: Meta,
        batch: u32,
        window: u32,
        model: &Model,
        noise_std: f32,
        noise_seed: u64,
        learn_bias: bool,
        adam: bool,
        adam_beta1: f32,
        adam_beta2: f32,
        adam_eps: f32,
        kp: bool,
        kp_decay: f32,
    ) -> Result<Engine, GpuError> {
        let device = &ctx.device;
        let n_out = u64::from(topology.readout);
        let slots = (window as u64) * (batch as u64);

        // FIX-n5: the four dynamic-offset buffers (LOSS/STEPDATA/ADAMC +
        // the NOISE row grid) address their slots with per-step offsets —
        // `t * STEP_STRIDE` for the 256 B entries and
        // `t * noise_row_stride(hidden_total)` for NOISE — that is only
        // ever valid while BOTH strides are multiples of the dynamic-
        // offset alignments (wgpu's default limits guarantee 256; a
        // future `Limits` tightening would make every dynamic dispatch
        // invalid). Construction-time insurance: cheap in dev builds, a
        // no-op in release (never an error path).
        let limits = device.limits();
        let noise_stride = noise_row_stride(topology.hidden_total() as u32);
        debug_assert!(
            STEP_STRIDE as u32 % limits.min_uniform_buffer_offset_alignment == 0
                && STEP_STRIDE as u32 % limits.min_storage_buffer_offset_alignment == 0,
            "STEP_STRIDE ({STEP_STRIDE}) is not a multiple of the device's \
             dynamic-offset alignments (uniform {} / storage {}) — the \
             t·STEP_STRIDE dynamic offsets on LOSS/STEPDATA/ADAMC would be \
             invalid",
            limits.min_uniform_buffer_offset_alignment,
            limits.min_storage_buffer_offset_alignment,
        );
        debug_assert!(
            noise_stride as u32 % limits.min_storage_buffer_offset_alignment == 0,
            "noise_row_stride ({noise_stride}) is not a multiple of the \
             device's storage dynamic-offset alignment ({}) — the \
             t·noise_row_stride dynamic offsets on NOISE would be invalid",
            limits.min_storage_buffer_offset_alignment,
        );

        let bufs = Buffers::new(
            device,
            &ctx.queue,
            &topology,
            batch,
            window,
            &model.weights,
            &model.wout,
            &model.bias,
            &model.fb,
            &model.hbias,
        )?;

        // assemble() carries the 3.2/3.3 optimizer config (the caller's CLI
        // flags threaded through Engine::from_model → assemble).
        let params = Engine::params_of(
            &topology,
            &meta,
            batch,
            window,
            adam,
            adam_beta1,
            adam_beta2,
            adam_eps,
            kp,
            kp_decay,
        );
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // stagings — sized exactly once at construction (MAP_READ cannot
        // regrow). Window-scaled sizes use checked math with a 1 GiB guard
        // (mirroring the DELW + EPSA + DELWOUT + optimizer-buffers 4 GiB guard): a silly
        // batch×window×readout
        // request must be a CPU-side GpuError, not a driver OOM.
        let stage_y_bytes = slots
            .checked_mul(n_out)
            .and_then(|s| s.checked_mul(4))
            .ok_or(GpuError::Memory("stage_y size overflow"))?;
        let stage_loss_bytes = slots
            .checked_mul(4)
            .ok_or(GpuError::Memory("stage_loss size overflow"))?;
        if stage_y_bytes > STAGING_GUARD_BYTES || stage_loss_bytes > STAGING_GUARD_BYTES {
            return Err(GpuError::Memory(
                "window × batch × readout staging exceeds the 1 GiB guard \
                 (reduce batch or window)",
            ));
        }
        let stage_y = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_y"),
            size: stage_y_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_loss = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_loss"),
            size: stage_loss_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- bind group layout (29 entries; dynamic STEPDATA + LOSS + ADAMC + NOISE) ----
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lsnn-bgl"),
            entries: &[
                // 0 = uniform ParamsStatic (96 B: the 3.2/3.3 optimizer
                // fields appended — adam/beta1/beta2/eps/kp/kp_decay +
                // the eta_bias + l2_wout pad-slot rate fields (l2_wout IS
                // the former adam_pad1 word, renamed in place) — still
                // EXACTLY 96 B: the struct is now fully packed)
                BGL::uniform(0, false, 96),
                // 2 = LOSS (dynamic), 3 = STEPDATA (dynamic)
                BGL::storage_dynamic(2),
                BGL::storage_dynamic(3),
                // 21 = P7 B2 NOISE ro f32 — DYNAMIC-OFFSET slot-row binding
                // (the LOSS/STEPDATA/ADAMC READ-ONLY pattern): the entry
                // binds a one-row window and `encode_step` supplies the
                // per-step offset `t · noise_row_stride(ht)` (row = one
                // whole hidden span; row t = step t's per-neuron samples —
                // the kernel decodes its row by the SLOT index the offset
                // selects, not by a lane). Non-empty by construction —
                // Buffers::new sizes (64 rows, always) and zero-fills it,
                // so naga's non-empty-storage rule holds.
                BGL::storage_ro_dynamic(21),
                // 24 = 3.2 ADAMC per-step constant grid (dynamic; the same
                // 256 B slot window pattern as LOSS/STEPDATA)
                BGL::storage_dynamic(24),
                // 4 = BETA ro f32, 14 BLOCKTBL ro vec4u×2, 15 LAYPAR ro vec4f,
                // 20 HTBL ro vec4u
                BGL::ro(4, 4),
                BGL::ro(14, 16),
                BGL::ro(15, 16),
                BGL::ro(20, 16),
                // 22 = P7 B3 IBIAS (learned parameter, always applied),
                // 23 = DELBIAS (per-step gradient scratch) — rw f32
                BGL::rw(22, None),
                BGL::rw(23, None),
                // 5 W, 6 DELW (shared atomic<i32> accumulator), 7 EPSAP
                // (packed f16 pairs), 8 LJ, 9 DELTA, 10 Y, 11 WOUT,
                // 12 DELWOUT, 13 BIASBUF, 16 CUR, 18 X1IN (rw), 19 NEUR rw 32,
                // 17 FB (rw since 3.3 --kp: reduce_out mirrors the WOUT
                // update into FB — with --kp OFF no kernel writes it)
                BGL::rw(5, None),
                BGL::rw(6, None),
                BGL::rw(7, None),
                BGL::rw(8, None),
                BGL::rw(9, None),
                BGL::rw(10, None),
                BGL::rw(11, None),
                BGL::rw(12, None),
                BGL::rw(13, None),
                BGL::rw(16, None),
                BGL::rw(17, None),
                BGL::rw(18, None),
                BGL::rw(19, Some(32)),
                // 3.2 --adam moment buffers: 25 M_W / 26 V_W (syn),
                // 27 M_WOUT / 28 V_WOUT (osyn), 29 M_IBX (packed bias
                // moments) — rw f32, weights-proportional, zero-filled at
                // construction (the cold optimizer state) and re-zeroed by
                // upload_model (moments are runtime state, never saved).
                BGL::rw(25, None),
                BGL::rw(26, None),
                BGL::rw(27, None),
                BGL::rw(28, None),
                BGL::rw(29, None),
            ],
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lsnn-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                dyn_buf(2, &bufs.loss),
                dyn_buf(3, &bufs.stepdata),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bufs.beta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bufs.w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bufs.delw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bufs.epsa.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: bufs.lj.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: bufs.delta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: bufs.y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: bufs.wout.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: bufs.delwout.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: bufs.bias.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: bufs.blocktbl.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: bufs.laypar.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: bufs.cur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: bufs.fb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: bufs.x1in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: bufs.neur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: bufs.htbl.as_entire_binding(),
                },
                // 21 = the DYNAMIC per-step NOISE row (the LOSS/STEPDATA
                // window pattern): the entry binds a FIXED one-ROW window
                // (`noise_row_stride(ht)` bytes ≧ the row's whole ht·4
                // per-step span) at sub-offset 0, and `encode_step`
                // supplies the per-step DYNAMIC offset `t · stride` — the
                // bound range [t·stride, t·stride + stride) is row t of
                // the 64-row slot grid (row t = step t's per-neuron
                // samples). Buffers::new always allocates
                // NOISE_ROWS · stride (= 64 rows, window-independent), so
                // every t ≤ 63 stays in bounds; content uploaded per
                // window by set_window_noise (see the P7 B2 note).
                dyn_row_buf(21, &bufs.noise, noise_row_stride(topology.hidden_total() as u32)),
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: bufs.ibias.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: bufs.delbias.as_entire_binding(),
                },
                // 24 = 3.2 ADAMC: the DYNAMIC per-step constant slot (the
                // LOSS/STEPDATA window pattern; encode_window supplies the
                // per-step dynamic offset for the reduce dispatches and
                // uploads slot t's [c1, c2, 0, 1] content before the steps).
                dyn_buf(24, &bufs.adamc),
                // 3.2 --adam moments (never read/written while --adam is
                // off — the buffers exist so the bind group is flag-
                // independent).
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: bufs.adam_m_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: bufs.adam_v_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: bufs.adam_m_wout.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 28,
                    resource: bufs.adam_v_wout.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 29,
                    resource: bufs.adam_bias.as_entire_binding(),
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lsnn-pl"),
            bind_group_layouts: &[Some(&bgl)][..],
            immediate_size: 0,
            ..Default::default()
        });
        let pipelines = Pipelines::new(device, &layout);

        let engine = Engine {
            ctx,
            topology,
            meta,
            batch,
            window,
            noise_std,
            noise_seed,
            noise_window_index: 0,
            learn_bias,
            // 3.2/3.3: the optimizer plane (engine runtime state only —
            // adam_t starts at 0, so the FIRST learn step uses t = 1; the
            // moment buffers start at their construction zero-fill).
            adam,
            adam_beta1,
            adam_beta2,
            adam_eps,
            adam_t: 0,
            kp,
            kp_decay,
            params_buf,
            bufs,
            bgl,
            bg,
            pipelines,
            stage_y,
            stage_loss,
            // A freshly assembled engine is COLD; from_model overwrites this
            // with the number of streams actually restored from the model's
            // saved state (0 = the model carried no state).
            restored_streams: 0,
        };
        Ok(engine)
    }

    fn params_of(
        topo: &Topology,
        meta: &Meta,
        batch: u32,
        window: u32,
        adam: bool,
        adam_beta1: f32,
        adam_beta2: f32,
        adam_eps: f32,
        kp: bool,
        kp_decay: f32,
    ) -> ParamsStatic {
        let alpha_r = crate::topology::alpha_of(100.0, topo.dt_ms);
        // P4 fix (e-prop Alg. 1 scale): the engine applies ΔW = −η·Σ_t L·e ONCE
        // PER WINDOW on the GPU (P8 reduce apply), so a per-step η of the
        // mandated CLI size acted like window-scaled η·T (η·32) with per-step
        // ±0.05 clamps churning the weights — the measured collapse driver.
        // Alg. 1's mean-over-window form (−η/T·Σ_t L·e) needs η/T here.
        // v2 review fix: the READOUT ELIGIBILITY leak is the MEMBRANE leak
        // κ_m ≡ α (so `e_out = κ_m·x1^{t-1} + z^t` equals the post-update
        // presyn trace x1^t for ANY τ_m, not just τ_m == τ_out = 20 ms — the
        // old shared-kappa params were exact only in that coincidence, which
        // held for the default topology). For τ_m = 20 ms this is
        // bit-identical to the old behaviour (same exp formula). SCOPE
        // NOTE (update_out doc retraction): the x1^t TRACE identity holds
        // for any τ_m, but the eligibility-true leak is the readout
        // integrator's κ (this struct's `kappa` = kappa_of(20.0, dt), a
        // PINNED 20-ms constant), while this κ_m tracks tau_m — the two
        // coincide exactly at the default tau_m = 20 ms (κ_m == κ_int
        // there, and only there).
        let kappa_m = crate::topology::alpha_of(topo.neuron.tau_m_ms, topo.dt_ms);
        ParamsStatic {
            n_in: topo.input,
            n_out: topo.readout,
            batch,
            n_blocks: topo.blocks.len() as u32,
            n_hidden_total: topo.hidden_total(),
            layer_count: topo.hidden.len() as u32,
            refrac_steps: topo.neuron.refrac_steps,
            kappa_m,
            eta: meta.eta / window as f32,
            eta_out: meta.eta_out / window as f32,
            lambda_reg: meta.lambda_reg,
            // v2 review fix (units): NEUR.rate is a per-step EMA of spike
            // fractions and learn_signal compares it against P.r_target, so
            // the Hz-valued header field needs the Hz → per-step conversion
            // (per-step spike fraction = Hz · dt_ms / 1000); the old /1000.0
            // silently assumed dt_ms == 1.0.
            r_target: topo.neuron.r_target * topo.dt_ms / 1000.0,
            alpha_r,
            c_r: 1.0 - alpha_r,
            dt_ms: topo.dt_ms,
            // readout INTEGRATOR leak stays τ_out = 20 ms (shader `readout`).
            kappa: crate::topology::kappa_of(20.0, topo.dt_ms),
            // 3.2/3.3: the optimizer gates + hyperparameters (CLI-validated
            // upstream; defaults keep both gates OFF = the legacy path).
            adam: u32::from(adam),
            adam_beta1,
            adam_beta2,
            adam_eps,
            kp: u32::from(kp),
            kp_decay,
            // --eta-bias (the pad-slot field, see the struct doc): the same
            // per-window treatment as eta/eta_out. The model's meta.eta_bias
            // is the RESOLVED effective rate at build/inject time (train.rs
            // load_or_build_model stamps meta.eta_out there when the CLI
            // flag is absent), so params_of needs no fallback: a meta
            // stamped by an older code path is handled upstream, and a
            // loaded eta_bias==0 with eta_out==0 stays a frozen model.
            eta_bias: meta.eta_bias / window as f32,
            // --l2-wout: the second former pad word (the previous
            // `adam_pad1`, renamed in place). The decay rides RAW
            // (meta.l2_wout) — reduce_out combines it with the ALREADY
            // per-window P.eta_out ONCE PER LEARN STEP, so the PER-STEP
            // dose k = clamp((eta_out/T)·l2_wout, 0, 0.5) IS
            // window-dependent (1/T-scaled), and it is the window's
            // COMPOUND of these per-step shrinks, (1 − k)^T ≈
            // 1 − eta_out·l2_wout, that stays window-independent at a
            // fixed CLI dose. 0.0 (the default / the old-savefile
            // sentinel) = decay off.
            l2_wout: meta.l2_wout,
        }
    }

    /// 3.2: the per-STEP Adam bias-correction pair (c1, c2) for the 1-based
    /// learn-step ordinal `t` INCLUSIVE of the current step:
    /// c1 = 1 − β1^t, c2 = 1 − β2^t. Host-computed in f32 (the FIRST learn
    /// step has t = 1 ⇒ c = 1 − β, the standard Adam form — NOT the
    /// no-bias-correction shortcut). No pow() exists in WGSL, so this is
    /// why the constants travel per step (see `adam_constants`).
    /// SATURATION (FIX-n4): `adam_t` counts with `u32::saturating_add`, so
    /// `t` plateaus at u32::MAX instead of wrapping; the exponent here is
    /// clamped to i32::MAX (identity for every u32 t ≤ i32::MAX — i.e. for
    /// every reachable t below the plateau) so the cast can never produce a
    /// NEGATIVE i32 at the plateau (u32::MAX reinterprets to i32 −1).
    /// Verified by a temporary probe instrument (retired to the
    /// comment-only tests/tmp_powi_guard_probe.rs): Rust f32 `powi` does
    /// NOT follow IEEE pow's clamp
    /// semantics — negative exponents compute algebraic reciprocals
    /// (0.9^−1 = 1.111…), while `powi(i32::MAX)` — the clamped-plateau
    /// exponent — underflows β^n to exactly +0.0 for 0 ≤ β < 1 (exact
    /// square-and-multiply over ~2^31 doublings), giving 1 − 0.0 = 1.0
    /// exactly. So at saturation c1 = c2 = 1.0 (the fully-corrected limit),
    /// never β^(−t) garbage. Every t < u32::MAX keeps the pre-n4 bits:
    /// both n4 edits are identity all the way to the plateau.
    fn adam_c_pair(&self, t: u32) -> (f32, f32) {
        let e = t.min(i32::MAX as u32) as i32;
        let c1 = 1.0 - self.adam_beta1.powi(e);
        let c2 = 1.0 - self.adam_beta2.powi(e);
        (c1, c2)
    }

    /// Stream batch B of this engine.
    pub fn batch(&self) -> u32 {
        self.batch
    }

    /// Temporal window T of this engine.
    #[allow(dead_code)] // contract API: window() has no mode caller yet
    pub fn window(&self) -> u32 {
        self.window
    }

    /// Adapter name + backend as reported at construction.
    pub fn adapter_label(&self) -> &str {
        self.ctx.adapter_label()
    }

    /// Number of batch streams restored from the model's saved state
    /// (0 = the model carried no state, i.e. the engine started cold).
    #[allow(dead_code)] // contract API: no mode caller yet (the save path
    // attaches the blob to the model on the host side)
    pub fn restored_streams(&self) -> u32 {
        self.restored_streams
    }

    /// P7 B2: the engine's state-noise amplitude (`--noise-std`).
    /// `0.0` = the zero path (all-zero NOISE payload, bit-identical to the
    /// pre-B2 runs); > 0 = per-step Gaussian current perturbation on the
    /// hidden neurons. Test/observability hook (train.rs logs the noise std
    /// line).
    #[allow(dead_code)] // contract API: test/observability hook only
    pub fn noise_std(&self) -> f32 {
        self.noise_std
    }

    /// P7 B3: whether this engine LEARNS the hidden bias on learn windows
    /// (`--learn-bias`, train mode). The IBIAS buffer is always applied
    /// regardless; this gate only switches the update_ibias/reduce_ibias
    /// dispatches. Test/observability hook.
    #[allow(dead_code)] // contract API: test/observability hook only
    pub fn learn_bias(&self) -> bool {
        self.learn_bias
    }

    /// 3.2: whether this engine optimizes with Adam (`--adam`). Test/
    /// observability hook (the mode banners print the optimizer plane).
    #[allow(dead_code)] // contract API: test/observability hook only
    pub fn adam(&self) -> bool {
        self.adam
    }

    /// 3.2: the current Adam learn-step ordinal t (the number of learn
    /// steps that have RUN on this engine — the next learn step uses
    /// t + 1). Resets at build/model load. Test/observability hook.
    #[allow(dead_code)] // contract API: test/observability hook only
    pub fn adam_t(&self) -> u32 {
        self.adam_t
    }

    /// 3.3: whether this engine mirrors WOUT updates into FB
    /// (Kolen–Pollack, `--kp`). Test/observability hook.
    #[allow(dead_code)] // contract API: test/observability hook only
    pub fn kp(&self) -> bool {
        self.kp
    }

    /// 3.2: readback of an Adam moment buffer (element count inferred by
    /// the caller — the engines' own shapes: m_w/v_w = syn, m_wout/v_wout
    /// = osyn, bias = 2·(n_out + ht)). Contract API for the optimizer
    /// tests (the warm-restart / moments-nonzero pins read these).
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn read_adam_moments(&self, which: AdamBuf) -> Result<Vec<f32>, GpuError> {
        let (buf, n) = match which {
            AdamBuf::MW => (&self.bufs.adam_m_w, self.bufs.adam_m_w.size() / 4),
            AdamBuf::VW => (&self.bufs.adam_v_w, self.bufs.adam_v_w.size() / 4),
            AdamBuf::MWOUT => (
                &self.bufs.adam_m_wout,
                self.bufs.adam_m_wout.size() / 4,
            ),
            AdamBuf::VWOUT => (
                &self.bufs.adam_v_wout,
                self.bufs.adam_v_wout.size() / 4,
            ),
            AdamBuf::Bias => (&self.bufs.adam_bias, self.bufs.adam_bias.size() / 4),
        };
        self.read_buf_f32(buf, n as usize)
    }

    /// 3.2: readback of the WHOLE ADAMC per-step constant grid (`window`
    /// slots × 16 f32 words of the 64-byte slot; only [c1, c2, 0, 1] of
    /// each learn step's slot is written by the engine). Contract API for
    /// the per-step bias-correction pins (T31/T32's ordinal-walking arm).
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn read_adam_constants(&self) -> Result<Vec<f32>, GpuError> {
        let n = self.bufs.adamc.size() / 4;
        self.read_buf_f32(&self.bufs.adamc, n as usize)
    }

    /// P7 B2: readback of the WHOLE binding-21 NOISE slot-grid as RAW u32
    /// BITS (`NOISE_ROWS` × `noise_row_stride/4` f32 words — read as u32
    /// not f32 so the row-padding words can be pinned BIT-EXACTLY to
    /// +0.0 (0u32): a raw-bits contract, exactly the [`Self::read_buf_u32`]
    /// pattern used for NEUR's u32 lanes). Contract API for T18b's
    /// row-grid layout pin: row s's ht SAMPLE words must actually land in
    /// the buffer (nonzero under noise), the `[ht, row_f)` tail of every
    /// uploaded row must stay EXACT +0.0 (pad, never read by the kernel)
    /// and every untouched row s ≥ min(steps, 64) must stay at the
    /// construction zero-fill — the three assertions that catch the
    /// dense-vs-padded upload drift this helper was pinned against.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn read_noise_grid(&self) -> Result<Vec<u32>, GpuError> {
        let n = self.bufs.noise.size() / 4;
        debug_assert_eq!(
            n,
            NOISE_ROWS * (noise_row_stride(self.topology.hidden_total() as u32) / 4),
            "read_noise_grid: the buffer's word count is not the row-grid contract"
        );
        self.read_buf_u32(&self.bufs.noise, n as usize)
    }

    /// P7 B2: build the window's deterministic Gaussian noise payload
    /// (CPU-side, per the plan's determinism contract "no host sync / no GPU
    /// sampling"): the per-SLOT rows of the binding-21 grid — ROW-PADDED
    /// row-major, one row = `row_f = noise_row_stride(hidden_total)/4` f32
    /// words with the row's ht samples at words `[s · row_f, s · row_f +
    /// ht)` and the `[ht, row_f)` tail of every row ZERO (PAD words the
    /// integrate kernel never reads — it indexes only `info.x + j < ht`
    /// inside the bound one-row window), one per-(slot, neuron) N(0,
    /// noise_std) sample from Box–Muller pairs of a SplitMix64 stream
    /// DERIVED PER WINDOW —
    /// `seed' = salt(salt(seed, SALT_NOISE), window_index)` — so any
    /// window's noise is reproducible in isolation from (seed,
    /// window_index) (tests re-run a single window; `--state`-resumed
    /// cursor restarts reproduce the same payloads).
    ///
    /// ROW-PADDED (NOT dense): the zero pad per row is exactly what makes
    /// the single contiguous upload (`set_window_noise`'s one
    /// `queue.write_buffer` at byte 0) land row s at device byte
    /// `s · noise_row_stride` — the offset `encode_step` binds for step s.
    /// A DENSE packing (row s's samples at f32 offset `s · ht`) would land
    /// row s at byte `s · ht · 4`, which equals the bound offset only when
    /// `ht % 64 == 0` (e.g. the [512, 2048] rig, ht = 2560) and SILENTLY
    /// misaligns every row ≥ 1 otherwise (the [3, 6, 3] rig, ht = 12: row 1
    /// dense byte 48, bound byte 256 — the kernel would read zero-fill
    /// padding or a misaligned cross-row slice). The STREAM CONSUMPTION is
    /// UNCHANGED: ordinals·n_hidden gaussian draws in the same order (all
    /// ht samples of ordinal s before ordinal s+1's); the pad words consume
    /// NO draws.
    ///
    /// ROW KEYING (the dynamic-offset contract): the payload rows are the
    /// SLOT rows `encode_step`'s dynamic offsets bind — row s = SLOT s =
    /// step s for `steps ≤ NOISE_ROWS` (= 64, the common case: every
    /// call dispatches ≤ window steps ⇒ byte-exact per-step keying, one
    /// DISTINCT row per step ordinal within the first 64); a call of
    /// `steps > 64` steps cycles its rows `s % 64` (step t ≥ 64 re-reads
    /// step `t % 64`'s row — per-ordinal distinctness holds within the
    /// first 64 steps and repeats after; the CLI's usual windows are ≤ 64
    /// so the wrap is the rare tail path). `encode_window` uploads
    /// `min(steps, 64) ROW-PADDED rows — every bound row the dispatched
    /// steps read carries THE CALL's fresh content (never stale: rows
    /// beyond `min(steps, 64)` simply keep the zero-fill default payload).
    /// A too-short payload can no longer leave a READ row uninitialized —
    /// every row the reads visit is inside `min(steps, 64)` and therefore
    /// freshly rewritten (or zero) this call.
    ///
    /// ZERO PATH: noise_std == 0.0 consumes NO draws (the SplitMix64 is
    /// never constructed) and returns all zeros — the exact all-zero
    /// payload `mk`'s construction zero-fill provides, so `--noise-std 0`
    /// runs behave bit-identically to pre-B2 runs while ALWAYS traversing
    /// the same upload path (`set_window_noise`).
    fn build_noise_buffer(&self, steps: u32, window_index: u64) -> Vec<f32> {
        let n_hidden = self.topology.hidden_total() as usize;
        // The row-padded payload width (f32 words per row): exactly the
        // dynamic-offset row stride the bind group slides per step, divided
        // into f32 words. Storing row s at f32 offset s · row_f is what
        // makes set_window_noise's SINGLE contiguous queue.write_buffer
        // land every row at the device offset encode_step binds.
        let row_f = (noise_row_stride(self.topology.hidden_total() as u32) / 4) as usize;
        if self.noise_std <= 0.0 {
            // ZERO PATH: no rng stream is even constructed (no draws
            // consumed ⇒ the SALT_NOISE family stays untouched for later
            // windows with std > 0); the payload is the exact all-zero
            // content of the construction zero-fill, uploaded again —
            // the same uniform code path as every other run, still
            // ROW-PADDED to the stride grid. (Row count is
            // min(steps, NOISE_ROWS) — see the ROW KEYING note; the
            // all-zeros content makes the row count content-irrelevant.)
            return vec![0.0f32; (steps.min(NOISE_ROWS as u32) as usize) * row_f];
        }
        // Per-window substream: the outer derivation separates the noise
        // family from the init/reset streams (the salts diverge by
        // construction — salt multiplies by the golden-ratio constant
        // before XOR), the inner one makes window w's payload independent
        // of every other window's and reproducible from (seed, w) alone.
        let stream_seed = salt(
            salt(self.noise_seed, crate::rng::SALT_NOISE),
            window_index,
        );
        let mut r = SplitMix64::new(stream_seed);
        // Draw exactly min(steps, NOISE_ROWS) step-ordinal blocks (block t
        // = step t's per-neuron samples): steps ≤ 64 keep every row keyed
        // by its step ordinal byte-exactly; a steps > 64 call draws only
        // its first 64 rows — step t ≥ 64 RE-READS row t % 64 (the
        // documented first-64-wins row keying, identical content to the
        // payload row the step's slot binds; the stream's fixed
        // min(steps, 64) consumption is the deterministic per-window fact
        // a --state-resumed run reproduces). The pad words ([ht, row_f)
        // tail) are pre-zeroed and NEVER drawn.
        let ordinals = (steps.min(NOISE_ROWS as u32)) as usize;
        let mut out = vec![0.0f32; ordinals * row_f];
        let std = self.noise_std;
        for s in 0..ordinals {
            for w in 0..n_hidden {
                // Each draw consumes exactly the two u64 words documented on
                // SplitMix64::gauss (fixed consumption ⇒ the substream replay
                // stays reproducible); multiply AFTER the unit-normal draw.
                // Word placement: row s's ht samples at
                // [s·row_f, s·row_f + n_hidden) — the row-padded slot-grid
                // layout, NOT the dense s·n_hidden packing.
                out[s * row_f + w] = r.gauss() * std;
            }
        }
        out
    }

    /// P7 B2: upload the noise payload for THIS window before its steps
    /// dispatch (called by `encode_window`, the single choke point shared by
    /// run_window / run_window_steps / run_burnin_window — the noise flows
    /// in both plain and masked windows). `payload` must have been built
    /// with [`Self::build_noise_buffer`] for the same `steps` count: the
    /// ROW-PADDED rows the dispatched steps bind via `encode_step`'s
    /// dynamic offsets (one row = `row_f = noise_row_stride/4` f32; row
    /// s's ht samples sit at f32 span
    /// `[s · row_f, s · row_f + ht)` = device bytes
    /// `[s · noise_row_stride, s · noise_row_stride + ht·4)`, so ONE
    /// contiguous write at byte 0 keys every row to its slot byte-exactly;
    /// the `[ht, row_f)` tail of each uploaded row is zero PAD the kernel
    /// never reads: the kernel's
    /// `[t_slot · n_hidden_total + info.x + j]` terms index only within
    /// the row's `ht·4`-byte span). The length is validated against the
    /// BUFFER (`min(steps, 64) · row_f ≤ NOISE_ROWS · row_f` always holds;
    /// the per-slot rows are refreshed on every call; a call's
    /// steps ≤ the payload's rows read only freshly rewritten content —
    /// the wgpu non-empty-storage rule keeps the buffer alive at
    /// construction, so the content MUST be refreshed per window for
    /// any noise path that is not all-zeros).
    fn set_window_noise(&mut self, payload: &[f32]) -> Result<(), GpuError> {
        if payload.len() > self.bufs.noise.size() as usize / 4 {
            return Err(GpuError::Memory(
                "noise payload exceeds the engine's noise buffer (more than \
                 NOISE_ROWS slot rows?)",
            ));
        }
        if payload.is_empty() {
            // steps >= 1 guarantees non-empty payloads on every real path;
            // the guard keeps the queue-write never-empty here.
            return Ok(());
        }
        self.ctx
            .queue
            .write_buffer(&self.bufs.noise, 0, bytemuck::cast_slice(payload));
        Ok(())
    }

    // -------------------------------------------------------------- step encode

    fn encode_step(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        t: u32,
        learn: bool,
    ) {
        // Dynamic offsets come as `DynamicOffset` (= u32) in wgpu 30 — in
        // BINDING-ORDER: 2 = LOSS, 3 = STEPDATA, 21 = P7 B2 NOISE, 24 = 3.2
        // ADAMC (the t-slot of the per-step [c1, c2, 0, 1] constant grid;
        // the reduce kernels decode their `t_slot()` base element from the
        // same offset). LOSS/STEPDATA/ADAMC ride the 256 B STEPDATA slot
        // stride; NOISE slides by ONE PAYLOAD ROW per step instead
        // (`noise_row_stride = ht·4 rounded up to the 256 B dynamic-offset
        // alignment` — the row t the integrate kernel decodes as its
        // dynamic-offset slot index, so row content is selected by the
        // per-step host offset, not by any kernel lane). The NOISE offset
        // WRAPS at NOISE_ROWS (= 64 slot rows — the buffer's whole grid):
        // rows s = step s are per-ordinal DISTINCT for the first 64 steps
        // of a call and step t of a longer call re-binds row t % 64 — the
        // exact row `build_noise_buffer` keyed to that step (first-64-wins
        // row keying) — AND every offset stays inside the 64-row buffer
        // (an unwrapped t ≥ 64 `t · stride` would fall out of bounds and
        // fail wgpu's dynamic-offset validation; LOSS/STEPDATA/ADAMC need
        // no wrap — their grids are window-slots wide, t < steps ≤ window).
        let t_step = t * STEP_STRIDE as u32;
        let t_noise =
            (t % NOISE_ROWS as u32) * (noise_row_stride(self.topology.hidden_total() as u32) as u32);
        let offsets = [
            t_step,  // 2 = LOSS (256 B slot)
            t_step,  // 3 = STEPDATA (256 B slot; `cur_of`/`tgt_of` b-rows)
            t_noise, // 21 = NOISE (one payload row per step; wraps mod 64)
            t_step,  // 24 = 3.2 ADAMC (256 B slot; [c1, c2, 0, 1])
        ];
        pass.set_bind_group(0, &self.bg, &offsets);
        let b = self.batch;
        let topo = &self.topology;
        let layer_count = topo.hidden.len() as u32;
        let layer0 = topo.hidden[0];
        // v2 review fix (per-layer dispatch): the x-extent of `deliver`,
        // `integrate` and `traces` must cover the LARGEST hidden layer, not
        // layer0 — the kernels guard `gid.x >= HTBL[layer].y`, so a
        // layer0-sized dispatch advanced only a layer0-sized PREFIX of any
        // larger layer; everything beyond (e.g. rows 512..2048 on [512,2048])
        // stayed at its zero initial state forever (silent partial-layer
        // state loss). Smaller layers only idle their excess lanes under the
        // guard, so the cost is the max, not the sum.
        let max_layer = topo
            .hidden
            .iter()
            .copied()
            .max()
            .expect("topology.validate() guarantees >= 1 hidden layer of size >= 1");
        let layers = |pass: &mut wgpu::ComputePass<'_>, pipe: &wgpu::ComputePipeline| {
            pass.set_pipeline(pipe);
            pass.dispatch_workgroups(Self::wg(max_layer), b, layer_count);
        };
        let flat = |pass: &mut wgpu::ComputePass<'_>,
                    pipe: &wgpu::ComputePipeline,
                    n: u32| {
            pass.set_pipeline(pipe);
            dispatch_flat(pass, n, b);
        };
        let ht = topo.hidden_total();
        let syn_all = topo.synapse_count() as u32;
        // update_eprop covers the contiguous kinds-1..3 W span (block 1 w_off
        // .. ReadoutMain w_off — ReadoutMain is the LAST packed block, so
        // mend == syn_total), PAIR-VECTORIZED since A.2.2: one lane owns
        // one EPSAP word (two synapses), so the dispatch is
        // ceil(span / 2) × batch lanes — the lane's even/odd halves split
        // the span exactly; an odd span's trailing synapse is the lane's
        // out-of-span tail half (kept zeroed, see the shader doc).
        // update_input covers the input block's own packed span
        // [0, layer0*input) (see shaders.wgsl docs — slot-0 eligibilities
        // live outside the e-prop span).
        let eprop_span =
            topo.blocks[topo.blocks.len() - 1].w_off - topo.blocks[1].w_off;
        let eprop_lanes = eprop_span.div_ceil(2);
        let in_syn = layer0 * topo.input;

        // P0
        flat(pass, &self.pipelines.zero_current, ht);
        flat(pass, &self.pipelines.deliver_input, layer0);
        {
            // `deliver` is a per-layer kernel too (gid.z = layer) — same
            // max_layer x-extent as the layers() closures.
            pass.set_pipeline(&self.pipelines.deliver);
            pass.dispatch_workgroups(Self::wg(max_layer), b, layer_count);
        }
        // P1
        layers(pass, &self.pipelines.integrate);
        // P2
        flat(pass, &self.pipelines.readout, n_out_of(topo));
        // P3 — loss_delta decodes ONLY b = lane0(gid) (the softmax's k loop
        // is its fixed inner loop), so it needs exactly `batch` lanes: the
        // old flat(readout) dispatch over-invoked by ×n_out (v2 review fix;
        // the guard trimmed it, so results were right — the tightening makes
        // the lane contract explicit and the dispatch cheap).
        dispatch_flat_1d(pass, &self.pipelines.loss_delta, b);
        if learn {
            // P4 learn signal
            flat(pass, &self.pipelines.learn_signal, ht);
            // P5 input traces THEN input eligibility (post-update X1IN)
            flat(pass, &self.pipelines.trace_input, topo.input);
            flat(pass, &self.pipelines.update_input, in_syn);
            // P5 e-prop eligibilities for kinds 1..3, one lane per EPSAP
            // word (ceil(span/2) × batch) over the packed span
            // [eprop_start, ReadoutMain.w_off) (pre-update x1)
            flat(pass, &self.pipelines.update_eprop, eprop_lanes);
            // P6 readout eligibilities (pre-update x1) + delbias
            flat(pass, &self.pipelines.update_out, n_out_of(topo) * ht);
            // P7 B3 hidden-bias gradient accumulation (one lane per
            // (hidden neuron, batch stream), the LJ layout — LJ and ψ are
            // both final for this step at this point: LJ written by P4,
            // ψ by P1; the bias learn rides the same per-step facts the
            // DELW path consumed in this step's P5 passes). Gated by
            // --learn-bias (train only): the gate switches ONLY the
            // learning, never the always-applied IBIAS read in integrate.
            if self.learn_bias {
                flat(pass, &self.pipelines.update_ibias, ht);
            }
        }
        // P7 spike traces (per layer)
        layers(pass, &self.pipelines.traces);
        if learn {
            // P8 reduce/apply (full packed W incl. input block slot 0)
            flat(pass, &self.pipelines.reduce_apply, syn_all);
            flat(pass, &self.pipelines.reduce_out, n_out_of(topo) * ht);
            // reduce_bias decodes ONLY k = lane0(gid) (batch is its fixed
            // inner loop) ⇒ exactly n_out lanes; the old
            // flat(readout × batch) dispatch over-invoked by ×batch.
            dispatch_flat_1d(pass, &self.pipelines.reduce_bias, topo.readout);
            // P7 B3: apply the hidden-bias gradient at the same place in
            // the pass order where the readout bias learn runs (P8;
            // dispatch_flat_1d, ONE lane per hidden neuron (j = lane0(gid),
            // batch as the fixed inner loop) — one owner per IBIAS/
            // M_IBX entry, fixed batch order ⇒ deterministic; the
            // kernel's documented lane contract, dispatch-shaped by the
            // P7 B3 reduce_ibias over-dispatch fix). Same
            // --learn-bias gate as the accumulation above (update_ibias
            // overwrites every DELBIAS entry each learn step before this
            // reduce reads it, so a skipped accumulate + skipped apply is
            // exactly the frozen-bias contract; applying without
            // accumulating would read a stale scratch).
            if self.learn_bias {
                dispatch_flat_1d(pass, &self.pipelines.reduce_ibias, ht);
            }
        }
    }

    fn wg(n: u32) -> u32 {
        n.div_ceil(64)
    }

    /// Public mirror of [`Self::wg`] for the test rigs' per-layer dispatches
    /// (the T23 spike-skip rig drives the `deliver` entry point directly
    /// over the gpu.rs-shaped bind group). Contract API: `wg` itself is a
    /// private detail; the rigs must stay dispatch-identical to
    /// [`Self::encode_step`].
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn wg_for_tests(n: u32) -> u32 {
        n.div_ceil(64)
    }

    // ------------------------------------------------------------- run window

    /// Run a full window of `T = self.window` steps ([`Self::run_window_steps`]
    /// with no partial-step truncation) — same semantics, `steps = self.window`.
    ///
    /// Part 2 (2.3): kinded plumbing — the plain paths land here via the
    /// `kinds = None` wrapper chain (`run_with_kinds(None)`), which keeps
    /// them byte-identical to the pre-2.3 engine (§D.2(2)); the kinded K>1
    /// callers (train/run/chat/gen loops) land via
    /// `run_window_steps_kinds(..., Some(&kinds), steps)`. T25 (i) pins the
    /// two shapes' bit-identity at K=1.
    #[allow(dead_code)] // contract API: exercised by train.rs + the test targets
    pub fn run_window(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
    ) -> Result<WindowOut, GpuError> {
        self.run_with_kinds(bytes, targets, learn, self.window, None)
    }

    /// Run a full window of `T = self.window` steps with an EXPLICIT per-step
    /// kind vector (len must equal `self.window`) — the K>1 train-path entry
    /// (`run_window` = this call with all-`Scored`/legacy `None` kinds).
    /// `targets` is required when the kinds carry [`StepKind::Scored`] on a
    /// learn path and is otherwise the scored boundary steps' target bytes
    /// (held/`Frozen` groups upload the sentinel regardless — §D.2).
    ///
    /// Design note (§D.2(4) vs §E T25 (iii)): the learn-path boundary
    /// (Scored) steps keep the real `targets` upload AND the K−1 held
    /// (`Frozen`) steps of each group are pinned by T25 (iii) to the
    /// manual sequence "2× frozen 1-step calls + 1× scored 1-step call",
    /// which runs the manual reference's frozen calls with NO targets.
    /// Both shapes must move W/WOUT/bias identically: on a held (`Frozen`)
    /// step the learning passes (P4..P8) never dispatch — so X1IN and the
    /// adaptive EPSA stop updating while the recurrent trace x1 keeps
    /// integrating z (the `traces` kernel is ungated) — the LJ buffer is
    /// left at the previous step's value, and the sentinel upload is
    /// therefore the only live difference; the readout loss column
    /// carries exactly the manual comparison's 0.0 GPU losses.
    #[allow(dead_code)] // contract API: exercised by the mode loops + T25
    pub fn run_window_steps_kinds(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
        kinds: &[StepKind],
        steps: u32,
    ) -> Result<WindowOut, GpuError> {
        self.run_with_kinds(bytes, targets, learn, steps, Some(kinds))
    }

    /// P7 (plan.md B1, "burn-in masking") wrapper, now EXPRESSED THROUGH THE
    /// 2.3 KINDS (§H burn-in composition): the first `min(masks,
    /// self.window)` steps become [`StepKind::MaskedLearn`] (learn passes +
    /// NO_TARGET sentinel on the WHOLE batch row each) and the remaining
    /// steps carry the tail kind — [`StepKind::Scored`] on a LEARN call
    /// (their real `targets` upload + the full pass set) or
    /// [`StepKind::Frozen`] on a FROZEN call — there is no `kinds = None`
    /// tail slot in the 2.3 engine: every step of a kinded call carries an
    /// explicit kind (FIX-n1: this doc previously described a nonexistent
    /// "kinds = None tail slot").
    ///
    /// `masks = 0` is exactly [`Self::run_window`]; `masks` may exceed T
    /// (the mask clamps to the window length).
    ///
    /// Accepted / rejected call-shape matrix (FIX-m1 — the kinds rebuild
    /// must not narrow the pre-2.3 legal shapes):
    /// accepted:
    ///   (learn = true,  targets = Some(tg), masks ≥ 0) — the train reset
    ///     window: MaskedLearn prefix + Scored tail, real targets at the
    ///     boundary/tail steps (the pre-2.3 `no_target_steps` shape).
    ///   (learn = false, targets = Some(tg), masks ≥ 0) — frozen masked
    ///     window with scoring: MaskedLearn prefix (no learn passes run, so
    ///     the kind reduces to the legacy NO_TARGET upload on those steps)
    ///     + Frozen tail; the host Frozen arm recomputes the tail losses
    ///     from `tg` exactly like the pre-2.3 frozen window (`Some(tg)
    ///     if !masked => tg[...]` upload rule + host recompute).
    ///   (learn = false, targets = None,    masks ≥ 0) — the LEGACY frozen
    ///     masked window that FIX-m1 restores: the pre-2.3 engine accepted
    ///     this (the sentinel upload made the mask a no-op with no targets
    ///     and the loss column stayed 0.0); the tail kind is Frozen, so
    ///     the `Scored kinds require targets` guard never fires and the
    ///     uploaded STEP_DATA + reported losses are bit-identical to the
    ///     pre-2.3 shape.
    /// rejected (by [`Self::encode_window`]'s guards, wording unchanged):
    ///   (learn = true,  targets = None,    masks ≥ 0) — the stale-DELTA
    ///     guard (a learn call whose kinds carry MaskedLearn/Scored needs
    ///     targets; the all-Frozen learn call remains the only legal
    ///     targets-None learn shape).
    ///   any call with `targets: None` whose kinds (here: a learn call's
    ///     Scored tail) score steps — `Scored kinds require targets; none
    ///     given`. The wrapper never produces that combination.
    /// Byte-identical to the pre-2.3 `no_target_steps` implementation by
    /// construction: the STEP_DATA upload branch
    /// `masked_kinds || plain_no_target` reduces to the old two-rule
    /// expression for every argument (`run_burnin_window` hits it via the
    /// masked_kinds prefix; `run_window_steps` via plain_no_target = 0;
    /// frozen no-target callers via the Some(tg) guard), pinned by T25 (i)'s
    /// identity pin plus every existing gpu_contract window test, and the
    /// restored frozen masked shape by the FIX-m1 T29 arm.
    #[allow(dead_code)] // contract API: exercised by train.rs + the test targets
    pub fn run_burnin_window(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
        masks: u32,
    ) -> Result<WindowOut, GpuError> {
        let masked = masks.min(self.window);
        let kinds = if masked == 0 {
            None
        } else {
            // FIX-m1: the tail kind follows the caller's learn gate —
            // Scored on a learn call (real targets), Frozen on a frozen
            // call. A Frozen tail on a frozen call reproduces the legacy
            // masked-window semantics exactly: the upload match arm
            // `Some(tg) => tg[t·b+s]` with learn == false is the legacy
            // `Some(tg) if !masked` rule verbatim (masked = only the
            // MaskedLearn prefix), the per-step learn gate is false on
            // every step (no learning passes run, so the MaskedLearn
            // prefix cannot consume stale DELTA), and the host Frozen arm
            // recompute (targets present) / 0.0 coercion (targets None)
            // is the legacy frozen loss path op-for-op.
            let tail_kind = if learn {
                StepKind::Scored
            } else {
                StepKind::Frozen
            };
            let mut kinds = vec![StepKind::MaskedLearn; masked as usize];
            kinds.resize(self.window as usize, tail_kind);
            Some(kinds)
        };
        self.run_with_kinds(bytes, targets, learn, self.window, kinds.as_deref())
    }

    /// Run exactly `steps` STEPS (1..= self.window) of the window pipeline in
    /// ONE encoder / ONE submit, using the FIRST `steps` dynamic-offset
    /// STEPDATA/LOSS slots and the staged readback slots 0..steps; nothing
    /// beyond `steps` is touched. Outputs/losses length = steps*batch.
    /// `targets: None` (frozen paths) writes NO_TARGET and the loss column
    /// carries 0.0 (host re-derives argmax/losses from the readback).
    /// Engine state (NEUR/Y/X1IN/EPSA) intentionally persists across calls
    /// — streaming callers (run REPL, generation) advance state per call.
    #[allow(dead_code)] // contract API: exercised by the test targets (T10, T24, T25 manual-reference arms)
    pub fn run_window_steps(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
        steps: u32,
    ) -> Result<WindowOut, GpuError> {
        self.run_with_kinds(bytes, targets, learn, steps, None)
    }

    /// The shared window body of [`Self::run_window`],
    /// [`Self::run_window_steps_kinds`] and [`Self::run_window_steps`]
    /// (2.3): `kinds == None` is byte-identical to the pre-2.3
    /// implementation (`no_target_steps = 0`, per-step learn gate = `learn`,
    /// target column = `Some(tg) if !masked => tg[t·b+s], _ => NO_TARGET`);
    /// `kinds == Some(k)` (len must == steps) per-step selects the target
    /// upload + the learn-pass gate (§D.2(2)). The doc comment on the old
    /// `no_target_steps` parameter is preserved here for the legacy slots.
    ///
    /// Legacy doc (pre-2.3): identical to the pre-P7 `run_window_steps`
    /// except for `no_target_steps`: every step `t < no_target_steps` had
    /// its WHOLE batch-row target column uploaded as the engine's NO_TARGET
    /// sentinel (u32::MAX = [`NO_TARGET`]) regardless of the caller's target
    /// bytes — burn-in masks STEPS (a full batch row each), so `batch`
    /// slots share the masked step. In 2.3 that behaviour lives in the
    /// `MaskedLearn` kinds wrapper [`Self::run_burnin_window`]; the
    /// resulting STEP_DATA bytes are IDENTICAL to the legacy rule.
    fn encode_window(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
        steps: u32,
        no_target_steps: u32,
        kinds: Option<&[StepKind]>,
    ) -> Result<WindowOut, GpuError> {
        if steps == 0 || steps > self.window {
            return Err(GpuError::Memory(
                "steps must be in 1..=window for run_window_steps",
            ));
        }
        if let Some(k) = kinds {
            if k.len() != steps as usize {
                return Err(GpuError::Memory(
                    "kinds length must equal steps (one kind per simulation step)",
                ));
            }
        }
        let t_len = steps as usize;
        let b = self.batch as usize;
        if bytes.len() != t_len * b {
            return Err(GpuError::Memory("bytes length must be steps*batch"));
        }
        // v2 review fix: input bytes must be inside the 256-channel one-hot
        // range too — deliver_input/trace_input decode cur < cols with that
        // same bound, so an out-of-range byte is silent garbage-in, not an
        // error; targets were already validated, bytes were not.
        if bytes.iter().any(|&x| x as u32 >= self.topology.input) {
            return Err(GpuError::Validation(
                "input byte out of input-channel range".to_string(),
            ));
        }
        // v2 review fix (stale-DELTA foot-gun): learn = true with
        // targets = None would drive every reduce_* with the STALE DELTA of
        // the last target-carrying step (loss_delta leaves DELTA untouched on
        // the no-target path), silently corrupting weights/bias. All real
        // frozen callers pass learn=false, so this only fires on wiring bugs.
        // (2.3: the same guard class extends to a kinded call whose kinds
        // carry Scored/MaskedLearn on a learn path without targets — the
        // GpuError::Validation wording mirrors the stale-DELTA guard per
        // §D.2(2). The all-Frozen learn call stays LEGAL (it is exactly the
        // manual frozen+scored comparison reference of T25 (iii) plus the
        // frozen learn paths; every step is gated to no learning passes, so
        // no reduce_* runs and no stale DELTA can be consumed).
        if learn && targets.is_none() {
            if kinds.is_some_and(|k| !k.is_empty() && k.iter().any(|sk| *sk != StepKind::Frozen)) {
                return Err(GpuError::Validation(
                    "stale-DELTA guard: a kinded learn call without targets \
                     must carry only Frozen kinds"
                        .to_string(),
                ));
            }
            if kinds.is_none() {
                return Err(GpuError::Validation(
                    "learn=true requires targets (stale-DELTA guard); none given"
                        .to_string(),
                ));
            }
        }
        if let Some(tg) = targets {
            if tg.len() != t_len * b {
                return Err(GpuError::Memory("targets length must be steps*batch"));
            }
            if tg.iter().any(|&x| x as u32 >= self.topology.readout) {
                return Err(GpuError::Validation(
                    "target byte out of readout range".to_string(),
                ));
            }
        }
        // 2.3 (§D.2(2) second half): a Scored kind needs a target column to
        // score — a kinded call carrying Scored without `targets` would
        // upload NO_TARGET and silently score nothing (mask-by-accident);
        // refuse it with the same Validation wording class as the guards
        // above. (Frozen-only + learn=false is the frozen callers' shape and
        // stays legal.)
        if kinds.is_some_and(|k| {
            k.iter().any(|sk| *sk == StepKind::Scored) && targets.is_none()
        }) {
            return Err(GpuError::Validation(
                "Scored kinds require targets; none given".to_string(),
            ));
        }
        // --eta-bias: with learning on, ANY resolved rate > 0 keeps the run
        // learnable — a bias-ONLY learner (--eta 0 --eta-out 0
        // --eta-bias 0.05 on an in-memory model) must not be rejected here
        // (the readout bias is a learned parameter with its own rate since
        // the --eta-bias decoupling). Message names all three rates.
        // --l2-wout is deliberately NOT part of this disjunction: the decay
        // is NOT a learning signal (it SHRINKS WOUT unconditionally), so a
        // decay>0 alone must never make a zero-rate meta learnable — the
        // spec keeps the guard's message and condition untouched.
        if learn
            && self.meta.eta == 0.0
            && self.meta.eta_out == 0.0
            && self.meta.eta_bias == 0.0
        {
            return Err(GpuError::Validation(
                "learn=true requires eta/eta_out/eta_bias > 0 in the model meta".to_string(),
            ));
        }
        // Pre-submit upload of every STEPDATA slot: [batch cur][batch target]
        // per 256 B slot (stride ≥ batch*2 u32, aligned, dynamic offsets t*256).
        // P7: for the burn-in prefix steps (`t < no_target_steps`) the WHOLE
        // batch-row target column is uploaded as NO_TARGET — the bytes still
        // feed the engine (cur column untouched; the corpus cursor advances
        // through burn-in) but their target column carries the sentinel, so
        // loss_delta skips LOSS/DELTA exactly like the frozen paths.
        //
        // 2.3 kinds (§D.2(2), one expression replacing the legacy rule):
        //   kinded step k[t]  → learn_t = learn && k[t] != Frozen;
        //                       upload = MaskedLearn ⇒ NO_TARGET,
        //                                Frozen on a learn path ⇒ NO_TARGET
        //                                (held steps ignore targets on the
        //                                GPU — §D.2(4)),
        //                                else Some(tg)[t·b+s].
        //   kinds == None     → the legacy rule EXACTLY (`Some(tg) if !masked
        //                       => tg[t·b+s], _ => NO_TARGET` with
        //                       masked = t < no_target_steps): every
        //                       pre-2.3 caller sees the same STEPDATA bytes
        //                       (T25 (i) pins the shapes' bit-identity).
        // The per-step learn gate rides the same loop (the Frozen kind
        // suppresses the learning passes; kinds == None keeps `learn` —
        // the legacy gate, bit-identical streams).
        let slot_u32 = (STEP_STRIDE / 4) as usize;
        let mut step_data = vec![0u8; t_len * STEP_STRIDE as usize];
        let mut learn_gates = vec![learn; t_len];
        {
            let words: &mut [u32] = bytemuck::cast_slice_mut(&mut step_data);
            for (t, slot) in words.chunks_mut(slot_u32).enumerate() {
                let masked = (t as u32) < no_target_steps;
                match kinds {
                    Some(k) => {
                        // Only the Frozen kind gates the learning passes
                        // (§D.2(2): learn_t = learn && k[t] != Frozen).
                        learn_gates[t] = learn && k[t] != StepKind::Frozen;
                        for s in 0..b {
                            slot[s] = bytes[t * b + s] as u32;
                            slot[b + s] = match targets {
                                // MaskedLearn (2.3 burn-in composition):
                                // learn passes + sentinel target column,
                                // exactly the legacy masked-step semantics.
                                _ if k[t] == StepKind::MaskedLearn => NO_TARGET,
                                // Frozen ON A LEARN PATH (a K-group's held
                                // step): the sentinel wins over the caller's
                                // target bytes (§D.2(4) — the held step's
                                // readout column is not scored and must not
                                // carry a live target; the T25 (iii)
                                // equivalence to the manual sequence is
                                // pinned against exactly this rule). With
                                // learn == false this arm is unreachable and
                                // the frozen paths' legacy rule applies
                                // below — the Frozen-on-frozen-call branch
                                // is the `targets.is_some()` tail.
                                Some(tg) if k[t] == StepKind::Frozen && learn => {
                                    let _ = tg;
                                    NO_TARGET
                                }
                                // Scored (learn-path boundary step) or
                                // Frozen on a frozen call: the caller's
                                // target byte (the frozen tail arm below
                                // makes learn=false Frozen callers see the
                                // same legacy rule the pre-2.3 engine had).
                                Some(tg) => tg[t * b + s] as u32,
                                None => NO_TARGET,
                            };
                        }
                    }
                    None => {
                        // Legacy rule, byte-for-byte.
                        for s in 0..b {
                            slot[s] = bytes[t * b + s] as u32;
                            slot[b + s] = match targets {
                                Some(tg) if !masked => tg[t * b + s] as u32,
                                _ => NO_TARGET,
                            };
                        }
                    }
                }
            }
        }
        // ── P7 B2: state-noise payload for this window ───────────────────
        //
        // The per-SLOT Gaussian payload is uploaded ONCE per window
        // (binding 21 is a DYNAMIC-OFFSET slot-row binding now — the
        // LOSS/STEPDATA/ADAMC pattern): encode_step binds step t's
        // dynamic offset to ROW t of the 64-row grid (row t = step t's
        // per-neuron samples for steps ≤ NOISE_ROWS=64, i.e. every
        // CLI-typical window byte-exactly; larger calls wrap rows mod 64
        // and stay in bounds — see build_noise_buffer's ROW KEYING). The
        // payload is ROW-PADDED (row_f = noise_row_stride/4 f32 per row;
        // ht samples + zero pad), stream consumption unchanged
        // (ordinals·n_hidden draws; the pad consumes no draws) — which is
        // what makes this ONE contiguous write land every row s at the
        // device offset its step binds (`s · noise_row_stride`; a dense
        // ht·4-per-row packing would only agree when ht % 64 == 0).
        // The upload holds min(steps, 64) rows so every row the dispatched
        // steps read is freshly written (or zero) THIS call — never
        // stale, never uninitialized. The payload length still follows
        // the DISPATCHED window length (`min(steps, NOISE_ROWS)`), never
        // a fixed window: a longer upload would be an out-of-bounds
        // queue write; run_burnin_window dispatches a FULL window (masked
        // steps are an upload-semantic concern of the STEPDATA target
        // column, not of the step count), so it also gets full-length
        // payloads; the noise FLOWS through masked windows (the ideas.md
        // point: perturb the dynamics, never the loss math) and through
        // frozen (learn=false) windows and in-training resets alike.
        // window_index = i (0-based window ordinal, train.rs's own counter)
        // keys the per-window SplitMix64 substream, so a `--state`-resumed
        // cursor restart reproduces the same payloads per index (documented
        // semantics; not keyed on the corpus cursor).
        let noise = self.build_noise_buffer(steps, self.noise_window_index);
        self.set_window_noise(&noise)?;
        // Advance the engine-level window ordinal AFTER the payload is
        // derived: window i is keyed by i (0-based), i.e. the first window
        // of an engine derives from index 0.
        self.noise_window_index += 1;

        self.ctx
            .queue
            .write_buffer(&self.bufs.stepdata, 0, &step_data);

        // ── 3.2 --adam: per-step bias-correction slot upload ─────────────
        //
        // The learn-step ordinal for this window's step t is
        // `adam_t + (number of learn steps among steps 0..=t)` — the
        // counter INCLUDING the current step (the first learn step of an
        // engine has t = 1 ⇒ c = 1 − β, the standard Adam bias correction;
        // NO no-bias-correction shortcut). MaskedLearn steps COUNT (their
        // reduce kernels run); Frozen steps DON'T (their reduce passes are
        // gated off). Uploaded into the ADAMC slot grid BEFORE the submit
        // (queue.write_buffer lands before the next submit, the same
        // ordering the STEPDATA upload above relies on) — the kernels read
        // slot t with the same dynamic offset the LOSS/STEPDATA decode
        // uses. With `--adam` OFF nothing is uploaded (all-zeros from
        // construction; the kernels never read the buffer).
        if self.adam {
            // The gate is ON: walk the steps once, writing slot t =
            // [c1, c2, 0.0, 1.0] for every LEARN step (frozen slots are
            // never read by any dispatch — reduce_* only runs on learn
            // steps — but we still write them so the buffer never holds
            // uninitialized content on any path).
            let slot_words: usize = (STEP_STRIDE / 4) as usize;
            let mut adam_data = vec![0u8; steps as usize * STEP_STRIDE as usize];
            let mut counter = self.adam_t;
            {
                let words: &mut [f32] = bytemuck::cast_slice_mut(&mut adam_data);
                for (t, slot) in words.chunks_mut(slot_words).enumerate() {
                    if learn_gates[t] {
                        // FIX-n4: saturate instead of wrapping — the ordinal
                        // plateaus at u32::MAX (adam_c_pair's c1/c2 → 1.0
                        // exactly there) rather than wrapping to 0 (a
                        // wrapped t would re-run the biased warm-start
                        // c < 1 constants — and t as i32 would even go
                        // NEGATIVE). Identity for every t < u32::MAX.
                        counter = counter.saturating_add(1);
                        let (c1, c2) = self.adam_c_pair(counter);
                        slot[0] = c1;
                        slot[1] = c2;
                        slot[2] = 0.0;
                        slot[3] = 1.0;
                    }
                }
            }
            self.ctx
                .queue
                .write_buffer(&self.bufs.adamc, 0, &adam_data);
            // The ordinal advances by the number of learn steps of this
            // call (across run_window_steps calls: streaming callers
            // keep counting; engine build / upload_model resets it).
            self.adam_t = counter;
        }

        let dev = &self.ctx.device;
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lsnn-window"),
        });
        let n_out = self.topology.readout as u64;
        let b64 = b as u64;
        let y_row = n_out * 4;
        for t in 0..steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lsnn-step-pass"),
                timestamp_writes: None,
            });
            // 2.3: the per-STEP learn gate (learn_gates[t] = learn &&
            // kinds[t] != Frozen on kinded calls, `learn` on the legacy
            // paths) — a Frozen step dispatches the reduced pass set
            // P0,P1,P2,P3,traces (§D.2(1)); kinds == None keeps the legacy
            // whole-window gate.
            self.encode_step(&mut pass, t, learn_gates[t as usize]);
            drop(pass);
            // P4 fix (plan.md P8 contract "copy per step: Y → STAGE_Y slot t"):
            // Y must be staged INSIDE the step loop — the previous single-pass
            // version copied Y after ALL steps, so every readback slot carried
            // the FINAL readout state (per-step predictions and host-recomputed
            // losses were wrong on every learn window; T10's 3-vs-6-step
            // equivalence exposed it once hidden neurons actually spike).
            encoder.copy_buffer_to_buffer(
                &self.bufs.y,
                0,
                &self.stage_y,
                t as u64 * b64 * y_row,
                b64 * y_row,
            );
        }
        // LOSS slots live at device byte `t * STEP_STRIDE` (dynamic-offset
        // slot layout); restage them CONTIGUOUSLY as [t*B f32] rows at the
        // front of the staging (the rest stays at its zero-fill).
        let loss_row = b as u64 * 4;
        for t in 0..t_len as u64 {
            encoder.copy_buffer_to_buffer(
                &self.bufs.loss,
                t * STEP_STRIDE,
                &self.stage_loss,
                t * loss_row,
                loss_row,
            );
        }
        self.ctx.queue.submit(Some(encoder.finish()));

        // ZERO-STEP-DEPENDING STATE (2.3 kinded-calls note): the noise payload
        // upload above and the Y/LOSS restaging below depend only on `steps`,
        // never on the kinds — a kinded call (K>1) and its manual step-wise
        // twin (K sequential 1-step calls) therefore differ ONLY in the
        // noise-payload ROW keying documented on D.2(5); with noise_std == 0
        // (the all-zero payload) the two shapes are bit-identical end to
        // end, which is exactly T25 (ii)/(iii)'s setup (noise_std = 0).

        // ONE map_async + ONE poll for BOTH stagings — sliced to exactly the
        // steps*batch slots this call produced (partial windows must not
        // read stale slots from earlier longer windows). Map errors are
        // captured into the guard cell (never swallowed), and an early exit
        // (e.g. the poll's `?`) unmaps both stagings via the Drop guards so a
        // still-mapped buffer cannot poison later map_async calls.
        let y_bytes = t_len as u64 * b64 * y_row;
        let l_bytes = t_len as u64 * loss_row;
        let ys = self.stage_y.slice(..y_bytes);
        let ls = self.stage_loss.slice(..l_bytes);
        let map_errs: MapErrCell = Default::default();
        let cell = some_map_cell(&map_errs);
        map_async_read(&ys, cell.clone());
        let guard_y = UnmapGuard::new(&self.stage_y, cell.clone());
        map_async_read(&ls, cell.clone());
        let guard_l = UnmapGuard::new(&self.stage_loss, cell.clone());
        dev.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Request(e.to_string()))?;
        let y_f32 = read_slice_f32(&ys, cell.clone())?;
        let l_f32 = read_slice_f32(&ls, cell)?;
        drop(guard_l);
        drop(guard_y);

        self.host_outputs(y_f32, l_f32, targets, t_len, b, no_target_steps, kinds, learn)
    }

    /// Host softmax loss + argmax (ties → lowest byte); requires finite Y.
    /// With targets the host recomputes the softmax loss from Y (bit-for-bit
    /// the formula the GPU LOSS slots carry); without a target the GPU LOSS
    /// column (kernel writes 0.0 on the `tgt >= n_out` path) is taken
    /// verbatim, with a NaN → 0.0 coercion so frozen windows always report
    /// finite losses even on drivers that never ran the loss kernel.
    /// P7: `no_target_steps` prefixes every step `t < no_target_steps` as a
    /// NO_TARGET step — the host takes those slots' GPU LOSS column (0.0)
    /// verbatim and skips the target-based recompute, mirroring the kernel's
    /// masked path exactly (callers' target bytes are ignored there; their
    /// `pred` argmax is still reported per step).
    ///
    // ── 2.3 (§D.2(3)): with a kinds slice the scoring rule is PER SLOT —
    /// `Scored` ⇒ host recompute from the caller's targets (the old learn
    /// path, unchanged); `MaskedLearn` ⇒ the GPU loss column verbatim (0.0
    /// from the kernel's no-target branch) and no recompute (the old P7
    /// masked path); `Frozen` ⇒ on a learn call the GPU loss column
    /// verbatim, EXACTLY 0.0 (the held step ran with the sentinel target:
    /// §D.2(4)); on a frozen call (learn == false) the frozen path —
    /// recompute when targets are provided (the run/chat/gen scoring
    /// contract), else the GPU column / 0.0 coercion. `kinds == None` ⇒
    /// the legacy logic exactly (and `learn` is then redundant: the legacy
    /// frozen path IS the learn=false path for the legacy rule).
    #[allow(clippy::too_many_arguments)]
    fn host_outputs(
        &self,
        y_f32: Vec<f32>,
        gpu_losses: Vec<f32>,
        targets: Option<&[u8]>,
        t_len: usize,
        b: usize,
        no_target_steps: u32,
        kinds: Option<&[StepKind]>,
        learn: bool,
    ) -> Result<WindowOut, GpuError> {
        if gpu_losses.len() != t_len * b {
            return Err(GpuError::Memory("loss staging length must be T*B"));
        }
        let n_out = self.topology.readout as usize;
        let mut losses = gpu_losses;
        let mut pred = vec![0u8; t_len * b];
        for slot in 0..t_len * b {
            let base = slot * n_out;
            let row = &y_f32[base..base + n_out];
            let mut best = 0usize;
            let mut bestv = f32::NEG_INFINITY;
            for (k, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(GpuError::Validation("readout Y is non-finite".to_string()));
                }
                if v > bestv {
                    bestv = v;
                    best = k;
                }
            }
            pred[slot] = best as u8;
            // 2.3 per-slot scoring rule (§D.2(3)); falls through to the
            // legacy logic when kinds is None.
            if let Some(k) = kinds {
                match k[slot / b] {
                    // MaskedLearn (burn-in composition): the GPU loss column
                    // is authoritative (0.0 from the kernel's no-target
                    // branch); the host does NOT recompute.
                    StepKind::MaskedLearn => {
                        if !losses[slot].is_finite() {
                            losses[slot] = 0.0;
                        }
                        continue;
                    }
                    // Frozen: on a LEARN call the GPU loss column is
                    // authoritative (EXACTLY 0.0 — the held step ran with
                    // the sentinel target per the §D.2(4) upload rule); on
                    // a frozen call the legacy frozen path (recompute when
                    // the caller provided targets — the run/chat/gen
                    // scoring contract — else the GPU column / 0.0
                    // coercion). The frozen-call recompute body is the
                    // legacy formula VERBATIM (identical f32 op order).
                    StepKind::Frozen => {
                        if learn {
                            if !losses[slot].is_finite() {
                                losses[slot] = 0.0;
                            }
                            continue;
                        }
                        match targets {
                            Some(tg) => {
                                let t = tg[slot] as usize;
                                let mx =
                                    row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                let mut ssum = 0.0f32;
                                for &v in row {
                                    ssum += (v - mx).exp();
                                }
                                let p = ((row[t] - mx).exp() / ssum).max(1e-30);
                                let loss = -p.ln();
                                if !loss.is_finite() {
                                    return Err(GpuError::Validation(
                                        "loss is non-finite".to_string(),
                                    ));
                                }
                                losses[slot] = loss;
                            }
                            None => {
                                if !losses[slot].is_finite() {
                                    losses[slot] = 0.0;
                                }
                            }
                        }
                        continue;
                    }
                    // Scored: the legacy learn-path recompute (falls through
                    // to the shared `if let Some(tg)` arm below).
                    StepKind::Scored => {}
                }
            }
            // P7: a burn-in step's GPU loss is authoritative (0.0 from the
            // kernel's no-target branch); the host does NOT recompute from
            // the caller's target bytes there.
            let step = (slot / b) as u32;
            if step < no_target_steps {
                if !losses[slot].is_finite() {
                    losses[slot] = 0.0;
                }
                continue;
            }
            if let Some(tg) = targets {
                let t = tg[slot] as usize;
                // P4 fix: match the loss_delta kernel formula exactly — it
                // clamps pt >= 1e-30 (the old host path took ln(0) = +inf on
                // saturated logits and hard-errored the window instead).
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut ssum = 0.0f32;
                for &v in row {
                    ssum += (v - mx).exp();
                }
                let p = ((row[t] - mx).exp() / ssum).max(1e-30);
                let loss = -p.ln();
                if !loss.is_finite() {
                    return Err(GpuError::Validation("loss is non-finite".to_string()));
                }
                losses[slot] = loss;
            } else if !losses[slot].is_finite() {
                // Frozen/generate path: the kernel's `tgt >= n_out` branch
                // writes LOSS = 0; coerce any non-finite leftover so the
                // contract's "frozen losses are finite/identical" holds.
                losses[slot] = 0.0;
            }
        }
        Ok(WindowOut { losses, pred })
    }

    // ------------------------------------------------------------------ K steps

    /// Part 2 (2.3): expand `bytes` into K simulation steps — per byte K−1
    /// [`StepKind::Frozen`] steps + 1 group-boundary step of kind
    /// `boundary_kind` ([`StepKind::Scored`] on learn paths, [`StepKind::Frozen`]
    /// on frozen paths). Returns the expanded interleaved byte row (same
    /// batch-major interleave as the callers' fill loops: slot `t·B + b`
    /// carries stream `b`'s byte at macro-step `t`; a held step repeats its
    /// group's byte in the cur column) and the kinds vector of len
    /// `bytes.len() · K` (the caller uploads `targets` for the boundary
    /// steps only; Frozen slots ignore targets on learn paths via the
    /// sentinel rule of [`Engine::encode_window`]).
    ///
    /// Shared by all four modes so the expansion exists exactly once
    /// (§D.2(4)); `bytes` must be empty or `k <= 16` sane (the CLI caps K,
    /// this helper only mirrors the expansion shape).
    #[allow(dead_code)] // contract API: exercised by the mode loops + T25
    pub fn expand_steps_per_byte(
        bytes: &[u8],
        k: u32,
        boundary_kind: StepKind,
    ) -> (Vec<u8>, Vec<StepKind>) {
        let mut out_bytes = Vec::with_capacity(bytes.len() * k as usize);
        let mut kinds = Vec::with_capacity(bytes.len() * k as usize);
        for &byte in bytes {
            // K−1 held steps: Frozen, byte repeated in the cur column.
            for _ in 0..k.saturating_sub(1) {
                out_bytes.push(byte);
                kinds.push(StepKind::Frozen);
            }
            // The group-boundary step.
            out_bytes.push(byte);
            kinds.push(boundary_kind);
        }
        (out_bytes, kinds)
    }

    /// Indices (into the expanded arrays) of every group-boundary step —
    /// the slots the callers score/metric-account (per byte, as at K = 1).
    /// For `bytes.len() · K` expanded steps this is
    /// `(0..bytes.len()).map(|m| m·K + K − 1)`.
    #[allow(dead_code)] // contract API: exercised by the mode loops + T25
    pub fn boundary_slots(steps_expanded: u32, k: u32) -> Vec<usize> {
        if k == 0 {
            return Vec::new();
        }
        (0..steps_expanded as usize)
            .step_by(k as usize)
            .map(|s| s + k as usize - 1)
            .take_while(|&s| s < steps_expanded as usize)
            .collect()
    }

    /// The `kinds = None` variant of the shared window body — the plain
    /// paths' single entry (§D.2(2): byte-identical legacy streams).
    fn run_with_kinds(
        &mut self,
        bytes: &[u8],
        targets: Option<&[u8]>,
        learn: bool,
        steps: u32,
        kinds: Option<&[StepKind]>,
    ) -> Result<WindowOut, GpuError> {
        self.encode_window(bytes, targets, learn, steps, 0, kinds)
    }

    // ------------------------------------------------------------- model I/O

    /// Rewrite W/WOUT/BIASBUF/FB from `model` (topology must match; meta is
    /// replaced and ParamsStatic re-synced so eta/eta_out/eta_bias apply to
    /// subsequent
    /// windows).
    ///
    /// It does NOT restore the recurrent state (NEUR/Y/X1IN/EPSA): the
    /// engine keeps running with whatever state it currently holds. Use
    /// [`Engine::upload_state`] for the full-network-state restore (the
    /// warm-start path).
    #[allow(dead_code)] // contract API: no mode caller yet (plan.md engine contract)
    pub fn upload_model(&mut self, model: &Model) -> Result<(), GpuError> {
        if model.topology != self.topology {
            return Err(GpuError::Validation(
                "upload_model: topology mismatch with engine".to_string(),
            ));
        }
        // v2 review fix: size-validate every section the same way
        // Buffers::new does at construction — upload_model is the streaming
        // entry for external models, and an undersized/oversized section
        // would otherwise queue-write an OOB view (panicking or silently
        // ignoring the tail) instead of failing here.
        let syn = self.topology.synapse_count();
        let osyn = self.topology.out_syn_count();
        let n_out = u64::from(self.topology.readout);
        let ht = u64::from(self.topology.hidden_total());
        if model.weights.len() as u64 != syn {
            return Err(GpuError::Memory(
                "upload_model: weights length must equal topology.synapse_count()",
            ));
        }
        if model.wout.len() as u64 != osyn {
            return Err(GpuError::Memory(
                "upload_model: wout length must equal topology.out_syn_count()",
            ));
        }
        if model.bias.len() as u64 != n_out {
            return Err(GpuError::Memory(
                "upload_model: bias length must equal readout",
            ));
        }
        if model.fb.len() as u64 != n_out * ht {
            return Err(GpuError::Memory(
                "upload_model: fb length must equal readout * hidden_total",
            ));
        }
        // P7 B3: the learnable hidden bias is a learned parameter section —
        // same length discipline as the other parameter uploads.
        if model.hbias.len() as u64 != ht {
            return Err(GpuError::Memory(
                "upload_model: hbias length must equal topology.hidden_total()",
            ));
        }
        self.meta = model.meta.clone();
        let params = Engine::params_of(
            &self.topology,
            &self.meta,
            self.batch,
            self.window,
            self.adam,
            self.adam_beta1,
            self.adam_beta2,
            self.adam_eps,
            self.kp,
            self.kp_decay,
        );
        self.ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        self.ctx
            .queue
            .write_buffer(&self.bufs.w, 0, bytemuck::cast_slice(&model.weights));
        self.ctx
            .queue
            .write_buffer(&self.bufs.wout, 0, bytemuck::cast_slice(&model.wout));
        self.ctx
            .queue
            .write_buffer(&self.bufs.bias, 0, bytemuck::cast_slice(&model.bias));
        self.ctx
            .queue
            .write_buffer(&self.bufs.fb, 0, bytemuck::cast_slice(&model.fb));
        // P7 B3: IBIAS always rides the parameter upload (zeros for a
        // legacy model — the add's `+ 0.0` identity keeps those runs
        // bit-identical); a learned vector from a v4 file overwrites it.
        self.ctx
            .queue
            .write_buffer(&self.bufs.ibias, 0, bytemuck::cast_slice(&model.hbias));
        // ── 3.2 --adam: FRESH OPTIMIZER STATE ON MODEL LOAD ─────────────
        //
        // The Adam moments are ENGINE RUNTIME STATE, deliberately NOT
        // persisted in the savefile (v4 is NOT bumped; no new section —
        // documented in savefile.rs + README): a loaded model warm-restarts
        // its optimizer at m = v = 0 and the learn-step ordinal t = 0 (the
        // next learn step is t = 1 ⇒ c = 1 − β). This is the standard Adam
        // reload convention (moments are optimizer bookkeeping, not model
        // knowledge) and it keeps every non-Adam field of the file
        // byte-identical. ALSO the documented KP semantics: FB is treated
        // exactly like WOUT (a learned parameter — the loaded matrix is
        // the one that continues to evolve under --kp).
        let zero_syn = vec![0u8; (syn * 4) as usize];
        let zero_osyn = vec![0u8; (osyn * 4) as usize];
        self.ctx
            .queue
            .write_buffer(&self.bufs.adam_m_w, 0, &zero_syn);
        self.ctx
            .queue
            .write_buffer(&self.bufs.adam_v_w, 0, &zero_syn);
        self.ctx
            .queue
            .write_buffer(&self.bufs.adam_m_wout, 0, &zero_osyn);
        self.ctx
            .queue
            .write_buffer(&self.bufs.adam_v_wout, 0, &zero_osyn);
        let zero_bias = vec![0u8; (((n_out + n_out + ht) + ht) * 4) as usize];
        self.ctx
            .queue
            .write_buffer(&self.bufs.adam_bias, 0, &zero_bias);
        self.adam_t = 0;
        Ok(())
    }

    /// Read back weights/wout/bias/fb into a `Model`; `meta` is the stored
    /// meta clone (the HOST maintains steps_trained), bias reads only the
    /// [bias] prefix of BIASBUF.
    ///
    /// P7 B3: `hbias` reads the full IBIAS learned-parameter buffer (one
    /// entry per hidden neuron), so a saved model carries the learned bias
    /// exactly like the other learned sections; a never-learned engine
    /// reads zeros back (lossless round-trip either way).
    ///
    /// The returned model carries NO state (`state: None`): the engine's
    /// live recurrent/adaptive buffers are read separately with
    /// [`Engine::read_state`] and attached by the caller (a save path
    /// wants the state and the parameters to be captured at the same
    /// moment, and a blind attach here would copy tens of MB on every
    /// parameter readback).
    pub fn read_model(&self) -> Result<Model, GpuError> {
        let syn = self.topology.synapse_count() as usize;
        let osyn = self.topology.out_syn_count() as usize;
        let ht = self.topology.hidden_total() as usize;
        let weights = self.read_buf_f32(&self.bufs.w, syn)?;
        let wout = self.read_buf_f32(&self.bufs.wout, osyn)?;
        let bias_len = self.topology.readout as usize;
        let bias = self.read_buf_f32(&self.bufs.bias, bias_len)?;
        // v2 review fix: FB is [readout × hidden_total] row-major [k][j] —
        // the v1 square hidden_total² shape read out of bounds whenever
        // readout > hidden_total (naga clamped the OOB access silently).
        let fb_len = self.topology.readout as usize * ht;
        let fb = self.read_buf_f32(&self.bufs.fb, fb_len)?;
        // P7 B3: the hidden-bias parameter readback (always; zeros ⇔ the
        // pre-B3 behaviour, which keeps a legacy save/load byte-stable).
        let hbias = self.read_buf_f32(&self.bufs.ibias, ht)?;
        Ok(Model {
            topology: self.topology.clone(),
            weights,
            wout,
            bias,
            fb,
            hbias,
            meta: self.meta.clone(),
            state: None,
        })
    }

    /// Read the FULL persistent network state (NEUR / Y / X1IN / EPSA) — the
    /// recurrent + adaptive buffers that carry the network's context across
    /// steps. Restoring them turns a reload into a WARM start instead of a
    /// cold boot.
    ///
    /// `cursor` / `corpus_len` are host-side training-position fields (the
    /// corpus ring position); the engine does not know about corpora, so they
    /// are left at 0 and the caller fills them in.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn read_state(&self) -> Result<StateBlob, GpuError> {
        let b = self.batch as usize;
        let ht = self.topology.hidden_total() as usize;
        // NEUR is read as RAW u32 WORDS: its last two lanes (the refractory
        // counter and the pad word) are u32 in the WGSL record, and a float
        // round-trip would reinterpret those bits as a denormal float and
        // destroy the counter.
        let neur = self.read_buf_u32(&self.bufs.neur, b * ht * StateBlob::NEUR_WORDS)?;
        let y = self.read_buf_f32(&self.bufs.y, b * self.topology.readout as usize)?;
        let x1in = self.read_buf_f32(&self.bufs.x1in, b * self.topology.input as usize)?;
        // A.2.2: EPSA is stored as packed f16 PAIRS — read the RAW u32
        // words (batch * pairs) and unpack with the host mirror of the
        // WGSL `f16_unpack` so the blob keeps the f32 shape (savefile
        // section 7 unchanged, f16→f32 is exact). The high half of a
        // trailing odd pair (no odd synapse) unpacks word >> 16 = 0.0.
        let pairs = self.topology.synapse_count().div_ceil(2) as usize;
        let words = self.read_buf_u32(&self.bufs.epsa, b * pairs)?;
        let mut epsa = Vec::with_capacity(b * self.topology.synapse_count() as usize);
        for (w_i, &word) in words.iter().enumerate() {
            let s_pair = w_i % pairs;
            epsa.push(f16_unpack_host(word & 0xFFFF));
            let odd = s_pair * 2 + 1 < self.topology.synapse_count() as usize;
            if odd {
                epsa.push(f16_unpack_host(word >> 16));
            }
        }
        Ok(StateBlob {
            batch: self.batch,
            cursor: 0,
            corpus_len: 0,
            neur,
            y,
            x1in,
            epsa,
        })
    }

    /// Restore a full network state into the engine's persistent buffers
    /// (NEUR / Y / X1IN / EPSA).
    ///
    /// The state layout is BATCH-major, so a blob captured with a different
    /// batch size is restored STREAM-WISE: the first `min(blob.batch,
    /// engine.batch)` streams are restored and the remaining engine streams
    /// are left cold (zeroed). A blob with FEWER streams than the engine
    /// therefore restores a prefix; the caller can report the count.
    ///
    /// Returns the number of batch streams actually restored.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn upload_state(&mut self, st: &StateBlob) -> Result<u32, GpuError> {
        let b = self.batch as usize;
        let ht = self.topology.hidden_total() as usize;
        let n_out = self.topology.readout as usize;
        let n_in = self.topology.input as usize;
        let syn = self.topology.synapse_count() as usize;
        if st.batch == 0 {
            return Err(GpuError::Validation(
                "upload_state: state batch must be >= 1".to_string(),
            ));
        }
        // The blob's LENGTHS must match the blob's OWN batch (the blob may
        // legitimately have a different batch than the engine — that is what
        // the prefix rule below is for), so the expected sizes are computed
        // for `st.batch`, NOT for the engine's batch.
        let (n_neur, n_y, n_x1in, n_epsa) = StateBlob::expected_len(&self.topology, st.batch);
        for (what, got, want) in [
            ("neur", st.neur.len(), n_neur),
            ("y", st.y.len(), n_y),
            ("x1in", st.x1in.len(), n_x1in),
            ("epsa", st.epsa.len(), n_epsa),
        ] {
            if got != want {
                return Err(GpuError::Validation(format!(
                    "upload_state: {what} length {got} != expected {want} for batch {}",
                    st.batch
                )));
            }
        }
        // Belt-and-braces: the blob's own validator (batch >= 1 + shapes).
        st.validate(&self.topology)
            .map_err(|e| GpuError::Validation(e.to_string()))?;
        // A.2.2: epsa values are stored as f16 — every value must be
        // finite (the loader already rejects non-finite on load, but a
        // host-built blob could still carry one) and f16-representable
        // (|v| ≤ 65504), otherwise the pack would saturate silently.
        if st
            .epsa
            .iter()
            .any(|&v| !v.is_finite() || v.abs() > 65504.0)
        {
            return Err(GpuError::Validation(
                "epsa value out of f16 range".to_string(),
            ));
        }
        let restore = st.batch.min(self.batch);
        if restore == 0 {
            return Err(GpuError::Validation(
                "upload_state: nothing to restore (batch 0)".to_string(),
            ));
        }
        let restore = restore as usize;
        // Zero the FULL target region of every buffer FIRST: the streams
        // that the prefix does not cover must end up COLD (zeroed), never
        // stale from a previous run. The prefix is written afterwards, so
        // the queue order (write_buffer calls are ordered) leaves the
        // restored streams holding the blob's bytes.
        //
        // The zero fill is CHUNKED (RESET_CHUNK bytes per write_buffer) —
        // the same granularity `reset_state` uses, so a big batch×synapse
        // region never becomes one oversized copy.
        let zeros = vec![0u8; RESET_CHUNK as usize];
        let zero_region = |buf: &wgpu::Buffer, bytes: u64| {
            if bytes == 0 {
                return;
            }
            let mut written = 0u64;
            while written < bytes {
                let take = RESET_CHUNK.min(bytes - written);
                self.ctx
                    .queue
                    .write_buffer(buf, written, &zeros[..take as usize]);
                written += take;
            }
        };
        zero_region(&self.bufs.neur, (b * ht * 32) as u64);
        zero_region(&self.bufs.y, (b * n_out * 4) as u64);
        zero_region(&self.bufs.x1in, (b * n_in * 4) as u64);
        // A.2.2: the EPSA buffer's byte count is batch × pairs × 4 (f16
        // pairs, not batch × syn × 4 f32).
        zero_region(&self.bufs.epsa, (b * syn.div_ceil(2) * 4) as u64);
        // The restored prefix: NEUR as raw u32 words (refr/pad are u32),
        // Y/X1IN as f32, and EPSA packed into f16 pair words (the host
        // mirror of the WGSL pack — `pack ∘ unpack` is the identity for
        // f16-valued f32s, so T16's bit-exact contract holds).
        let neur_words = restore * ht * StateBlob::NEUR_WORDS;
        self.ctx.queue.write_buffer(
            &self.bufs.neur,
            0,
            bytemuck::cast_slice(&st.neur[..neur_words]),
        );
        self.ctx.queue.write_buffer(
            &self.bufs.y,
            0,
            bytemuck::cast_slice(&st.y[..restore * n_out]),
        );
        self.ctx.queue.write_buffer(
            &self.bufs.x1in,
            0,
            bytemuck::cast_slice(&st.x1in[..restore * n_in]),
        );
        let mut epsa_words = Vec::with_capacity(restore * syn.div_ceil(2));
        for st_b in 0..restore {
            let row = &st.epsa[st_b * syn..(st_b + 1) * syn];
            for p in 0..syn.div_ceil(2) {
                let lo = row[p * 2];
                let hi = if p * 2 + 1 < syn { row[p * 2 + 1] } else { 0.0 };
                epsa_words.push((f16_pack_host(lo) & 0xFFFF) | (f16_pack_host(hi) << 16));
            }
        }
        self.ctx.queue.write_buffer(
            &self.bufs.epsa,
            0,
            bytemuck::cast_slice(&epsa_words),
        );
        Ok(restore as u32)
    }

    /// Zero all persistent state (NEUR/Y/X1IN/EPSA) and the per-step scratch
    /// regions (DELW/DELWOUT/DELBIAS [P7 B3] + P7: DELTA — see below) with
    /// queue-side zero fill in ascending address order; RESET_CHUNK keeps
    /// each `write_buffer` at a safe copy size. The LEARNED bias prefix of
    /// BIASBUF ([0, n_out)) is NOT cleared (v2 review fix: the old
    /// `n_out * (b + 1)` chunk zeroed that prefix too, silently wiping the
    /// bias reduce_bias just learned — read_model reads it back from that
    /// prefix, so save-after-reset persisted zeros), and neither is IBIAS
    /// (P7 B3: the learned hidden bias is a PARAMETER — resets clear state
    /// and scratch only, never parameters).
    ///
    /// This is the COLD-START operation — the exact opposite of
    /// [`Engine::upload_state`], which restores a saved warm state.
    pub fn reset_state(&mut self) {
        let b = self.batch as u64;
        let ht = self.topology.hidden_total() as u64;
        let syn = self.topology.synapse_count();
        let osyn = self.topology.out_syn_count();
        let n_in = self.topology.input as u64;
        let n_out = self.topology.readout as u64;
        let zeros = vec![0u8; RESET_CHUNK as usize];
        let chunk = |buf: &wgpu::Buffer, start_elem: u64, n: u64| {
            // Element offsets/counts are in f32 (4 B) units: NEUR's 8 f32
            // lanes per unit·batch included (b * ht * 8 f32 = 32 B each).
            let bytes = n * 4;
            if bytes == 0 {
                return;
            }
            let off = start_elem * 4;
            let mut written = 0u64;
            while written < bytes {
                let take = RESET_CHUNK.min(bytes - written);
                self.ctx
                    .queue
                    .write_buffer(buf, off + written, &zeros[..take as usize]);
                written += take;
            }
        };
        // NEUR/Y/X1IN/EPSA/DELW/DELWOUT: engine persistent state + scratch.
        // BIASBUF: only the delbias region [n_out, n_out*(b+1)); the learned
        // bias prefix survives resets (b == 0 ⇒ nothing to clear).
        // A.2 note: EPSA chunks are counted in f32-equivalent ELEMENTS but
        // the buffer now holds batch × ceil(syn/2) u32 words (packed f16
        // pairs) — batch × pairs words × 4 B; DELW (A.2.1) is the SHARED
        // fixed-point i32 accumulator: element count = syn (one slot per
        // synapse, no batch factor), syn × 4 B.
        chunk(&self.bufs.neur, 0, b * ht * 8);
        chunk(&self.bufs.y, 0, b * n_out);
        chunk(&self.bufs.x1in, 0, b * n_in);
        chunk(&self.bufs.epsa, 0, b * syn.div_ceil(2));
        chunk(&self.bufs.delw, 0, syn);
        chunk(&self.bufs.delwout, 0, b * osyn);
        // P7 B3: the hidden-bias gradient scratch joins the DELW/DELWOUT
        // scratch set (per-step values, re-written by update_ibias on every
        // learn step and applied by reduce_ibias in that same step — stale
        // entries are never read by a correct window, but the reset makes
        // the cold error state complete like DELTA's clear below). IBIAS
        // itself is NEVER cleared here: it is a learned PARAMETER, exactly
        // like the weights (a reset may not wipe the score that survives in
        // parameters — the whole point of ideas.md's I_bias fix).
        chunk(&self.bufs.delbias, 0, b * ht);
        if b > 0 {
            chunk(&self.bufs.bias, n_out, n_out * b);
        }
        // P7 (burn-in re-baseline): DELTA joins the scratch set. A no-target
        // learn step leaves DELTA untouched (the `t >= P.n_out` branch of
        // `loss_delta`) while the SAME step's update_out → reduce_out /
        // reduce_bias still read it — a stale DELTA from the previous real
        // step would re-teach that step's readout error during a NO_TARGET
        // prefix (see run_burnin_window). Zeroing DELTA makes the reset a
        // true COLD error state; loss_delta rewrites it on the next real
        // target. LOSS dynamic slots need no clearing (loss_delta writes
        // them on BOTH branches every step).
        chunk(&self.bufs.delta, 0, b * n_out);
    }

    /// One readback each of NEUR/DELTA/Y/X1IN through lazily created and
    /// reused staging buffers (MAP_READ, never COPY_SRC).
    pub fn snapshot_state(&self) -> Result<Snapshot, GpuError> {
        let ht = self.topology.hidden_total() as usize;
        let b = self.batch as usize;
        let n_in = self.topology.input as usize;
        let n_out = self.topology.readout as usize;
        let neur = self.read_buf_f32(&self.bufs.neur, ht * b * 8)?;
        let delta = self.read_buf_f32(&self.bufs.delta, n_out * b)?;
        let y = self.read_buf_f32(&self.bufs.y, n_out * b)?;
        let x1in = self.read_buf_f32(&self.bufs.x1in, n_in * b)?;
        let lj = self.read_buf_f32(&self.bufs.lj, ht * b)?;
        Ok(Snapshot { neur, delta, y, x1in, lj })
    }

    // ---------------------------------------------------------------- helpers

    /// Whole-buffer readback through a one-shot staging (snapshot path).
    /// The staging is created per call, so the [`UnmapGuard`]'s Drop —
    /// reached on BOTH the success path and any `?` — leaves nothing mapped.
    fn read_buf_f32(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>, GpuError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n as u64) * 4;
        let dev = &self.ctx.device;
        let stage = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback-enc"),
        });
        encoder.copy_buffer_to_buffer(buf, 0, &stage, 0, bytes);
        self.ctx.queue.submit(Some(encoder.finish()));
        let slice = stage.slice(..);
        let map_errs: MapErrCell = Default::default();
        let cell = some_map_cell(&map_errs);
        map_async_read(&slice, cell.clone());
        let guard = UnmapGuard::new(&stage, cell.clone());
        dev.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Request(e.to_string()))?;
        let out = read_slice_f32(&slice, cell)?;
        drop(guard);
        Ok(out)
    }

    /// Whole-buffer readback of raw u32 words through a one-shot staging.
    /// Used for NEUR, whose last two lanes are u32 (the refractory counter
    /// and the pad word) — reading it as f32 would reinterpret those bits as
    /// a denormal float and destroy the counter.
    fn read_buf_u32(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<u32>, GpuError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        // `n` counts WORDS here (not f32 elements): one word is 4 B.
        let bytes = (n as u64) * 4;
        let dev = &self.ctx.device;
        let stage = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-u32"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback-u32-enc"),
        });
        encoder.copy_buffer_to_buffer(buf, 0, &stage, 0, bytes);
        self.ctx.queue.submit(Some(encoder.finish()));
        let slice = stage.slice(..);
        let map_errs: MapErrCell = Default::default();
        let cell = some_map_cell(&map_errs);
        map_async_read(&slice, cell.clone());
        let guard = UnmapGuard::new(&stage, cell.clone());
        dev.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::Request(e.to_string()))?;
        let out = read_slice_u32(&slice, cell)?;
        drop(guard);
        Ok(out)
    }
}

fn n_out_of(topo: &Topology) -> u32 {
    topo.readout
}

// ------------------------------------------------- map/poll error plumbing
//
// v2 review fix (robustness): the map sites previously discarded the
// map_async callback result (`|_| {}`), so a failed map (or an early `?` on
// the poll) left a buffer whose map request was still pending — the NEXT
// map_async on that buffer fails with "buffer is already mapped" poison.
// Every map site now (1) captures the callback error into a shared
// [`MapErrCell`], (2) owns an [`UnmapGuard`] drop guard that unmaps its
// buffer on ANY exit path (wgpu 30's Buffer::unmap terminates pending
// map_async effects by contract), and (3) converts the captured error (and
// get_mapped_range errors — which return Result since wgpu 30) into a typed
// GpuError::Validation instead of `.expect` panics.

/// Shared captured-map-error cell (one per read-back; the map_async callback
/// writes it on the polling thread, the host reads it after the poll).
/// wgpu 30 has no `MapError` type — the callback carries
/// `Result<(), BufferAsyncError>` — so the message is stored as a String.
type MapErrCell = Arc<Mutex<Option<String>>>;

fn some_map_cell(cell: &MapErrCell) -> MapErrCell {
    cell.clone()
}

/// map_async(Read) with the callback error captured into `err_cell`.
fn map_async_read(slice: &wgpu::BufferSlice<'_>, err_cell: MapErrCell) {
    slice.map_async(wgpu::MapMode::Read, move |res| {
        if let Err(e) = res {
            if let Ok(mut slot) = err_cell.lock() {
                *slot = Some(e.to_string());
            }
        }
    });
}

/// Drop guard un-mapping its buffer no matter how the enclosing function
/// exits (return, `?`, panic unwind): an unmapped-later-by-owner buffer is
/// fine, a STILL-PENDING map is what poisons later map_async calls.
struct UnmapGuard<'a> {
    buf: &'a wgpu::Buffer,
    /// Keeps the error cell alive with the guard for diagnostics symmetry.
    _err_cell: MapErrCell,
}

impl<'a> UnmapGuard<'a> {
    fn new(buf: &'a wgpu::Buffer, err_cell: MapErrCell) -> UnmapGuard<'a> {
        UnmapGuard {
            buf,
            _err_cell: err_cell,
        }
    }
}

impl Drop for UnmapGuard<'_> {
    fn drop(&mut self) {
        // All BufferViews are dropped before the guards run (read_slice_f32
        // drops its view), so unmap cannot trip the view-count panic; a
        // pending map request is terminated (wgpu unmap contract).
        self.buf.unmap();
    }
}

/// Map a mapped slice into f32s (bytemuck; lengths are validated upstream).
/// Captured map-callback errors and `get_mapped_range` failures become typed
/// GpuErrors (the old path `.expect`-panicked on both).
fn read_slice_f32(
    slice: &wgpu::BufferSlice<'_>,
    err_cell: MapErrCell,
) -> Result<Vec<f32>, GpuError> {
    if let Ok(slot) = err_cell.lock() {
        if let Some(msg) = slot.as_ref() {
            return Err(GpuError::Validation(format!(
                "buffer map_async failed: {msg}"
            )));
        }
    }
    let view = slice
        .get_mapped_range()
        .map_err(|e| GpuError::Validation(format!("buffer view failed: {e}")))?;
    let v: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    Ok(v)
}

/// Map a mapped slice into raw u32 words (bytemuck; lengths are validated
/// upstream). Same error mapping as [`read_slice_f32`] — the words are
/// copied VERBATIM, so a u32 lane (e.g. NEUR's refractory counter) survives
/// the roundtrip bit-for-bit.
fn read_slice_u32(
    slice: &wgpu::BufferSlice<'_>,
    err_cell: MapErrCell,
) -> Result<Vec<u32>, GpuError> {
    if let Ok(slot) = err_cell.lock() {
        if let Some(msg) = slot.as_ref() {
            return Err(GpuError::Validation(format!(
                "buffer map_async failed: {msg}"
            )));
        }
    }
    let view = slice
        .get_mapped_range()
        .map_err(|e| GpuError::Validation(format!("buffer view failed: {e}")))?;
    let v: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&view).to_vec();
    drop(view);
    Ok(v)
}

// ------------------------------------------------------- dispatch utilities

/// Flat dispatch over `n` items × `batch` rows for the shader's `flat()`
/// decode (`g = gid.x + gid.y * CHUNK`): each `gid.y` row holds exactly
/// CHUNK g-values, i.e. 65535 workgroups of 64 lanes (the x-limit). One
/// x-dispatch suffices up to CHUNK items; beyond that, full rows in y with
/// the kernels' `g >= n` guards trimming the last row.
fn dispatch_flat(pass: &mut wgpu::ComputePass<'_>, n: u32, batch: u32) {
    let lanes = 64u64;
    let total = (n as u64) * (batch as u64);
    if total == 0 {
        return;
    }
    let wg_x = (total.div_ceil(lanes)).min(SHADER_CHUNK / lanes) as u32;
    if total <= SHADER_CHUNK {
        pass.dispatch_workgroups(wg_x, 1, 1);
        return;
    }
    let rows = total.div_ceil(SHADER_CHUNK) as u32;
    pass.dispatch_workgroups(SHADER_CHUNK as u32 / 64, rows, 1);
}

/// Minimal linear dispatch for kernels that decode ONLY `lane0(gid)` (no
/// `.batch` factor — the per-batch work is a fixed inner loop): exactly
/// `ceil(n / 64)` workgroups in x. Determinism is unaffected (fixed inner
/// loops, one lane owner per address), matching dispatch_flat's contract;
/// used by loss_delta (needs `batch` lanes) and reduce_bias (needs `n_out`
/// lanes) which the old flat() dispatches over-invoked.
fn dispatch_flat_1d(pass: &mut wgpu::ComputePass<'_>, pipe: &wgpu::ComputePipeline, n: u32) {
    if n == 0 {
        return;
    }
    pass.set_pipeline(pipe);
    pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
}
