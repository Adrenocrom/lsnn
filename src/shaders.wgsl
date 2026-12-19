// lsnn — P2 GPU kernels (WGSL, single file, include_str!-ed by src/gpu.rs).
//
// Bind group 0 (compute only; dynamic-offset entries 2 and 3, per-step offset
// = t * 256 B, slot stride 256 B):
//   0  uniform ParamsStatic (96 B: the legacy 64 B struct + the 3.2/3.3
//               optimizer plane AND the two pad-slot rate fields --eta-bias
//               and --l2-wout, see the struct's own docs below)
//   2  LOSS     rw f32, slot = [batch] loss values
//   3  STEPDATA rw u32, slot = [batch cur_byte][batch target] (no target = 0xFFFF)
//   4  BETA     ro f32 per hidden neuron (alpha mask: beta_j or 0)
//   5  W        rw f32 packed block order (row-major rows×cols inside each block)
//   6  DELW     rw atomic<i32> SHARED fixed-point gradient accumulator (A.2.1):
//               ONE i32 per W-packed synapse (NOT per batch stream); batch
//               streams atomicAdd their per-step contributions at P5
//               (fixed-point scale 2^23, contribution clamped to ±(2^26−1))
//               and reduce_apply read-mean-resets each slot every step
//               (integer fixed-point atomics only — never floating)
//   7  EPSAP    rw u32 packed f16 PAIRS per batch × ceil(syn/2) (persistent
//               adaptive eligibility; A.2.2: low half = synapse s (even),
//               high = s+1 (odd); the recurrence runs in f32 every step and
//               only STORAGE quantizes — manual RTNE helpers, no `enable f16`)
//   8  LJ       rw f32 per hidden neuron × batch (learning signal C_j)
//   9  DELTA    rw f32 n_out × batch
//   10 Y        rw f32 n_out × batch (persistent readout integrator)
//   11 WOUT     rw f32 n_out × hidden_total ([k][j]; presyn in packed hidden order)
//   12 DELWOUT  rw f32 per batch × out-syn
//   13 BIASBUF  rw f32 [n_out bias][n_out × batch delbias]
//   14 BLOCKTBL ro vec4u ×2 per block ([kind, src, dst, cols],[rows, w_off, 0,0])
//   15 LAYPAR   ro vec4f per hidden layer [alpha, rho, v_th(=1), gamma_pd]
//   16 CUR      rw f32 per hidden neuron × batch (per-step accumulator)
//   17 FB       rw f32 [n_out × hidden_total] ([k][j] feedback, row-major)
//               (3.3 --kp: read_write since Kolen–Pollack — reduce_out
//               mirrors WOUT's update into FB with the SAME dw + decay;
//               3.2/3.3 OFF ⇒ never written by any kernel — the read-only
//               era's semantics, one extra buffer the same shape WOUT has)
//   18 X1IN     rw f32 n_in × batch (persistent input traces)
//   21 NOISE    ro f32 [NOISE_ROWS=64 × hidden_total] per-window payload
//               rows; bound PER STEP through the binding's dynamic offset
//               (one-row window of noise_row_stride(ht) bytes; integrate
//               indexes row-relatively — info.x + j); uploaded per window
//               BEFORE the steps, host-seeded; see the B2 note above
//   22 IBIAS    rw f32 per hidden neuron (ALWAYS-APPLIED learned bias current
//               I_bias; saved in savefile section 8 — see the B3 note below)
//   23 DELBIAS  rw f32 per hidden neuron × batch (per-stream bias gradient)
//   19 NEUR     rw array<Neur> (32 B: v,a,x1,z,psi,rate,refr,pad) per unit × batch
//   20 HTBL     ro vec4u per hidden layer [neuron_off, size, 0, 0]
//
// 3.2 --adam optimizer moments (bindings 24..=29): weights-proportional f32
// Adam state, allocated + zero-filled by gpu.rs Buffers::new, uploaded to
// ZERO by upload_model (fresh Adam state on model load — NOT persisted in
// the savefile: warm-restart contract, see README + gpu.rs docs):
//   24 ADAMC    rw f32 [window × 4] per-step constant grid (dynamic offsets
//               t·256, the STEPDATA/LOSS pattern): slot t = [c1, c2, 0, 1],
//               c1 = 1−β1^t, c2 = 1−β2^t with t INCLUDING the current step
//               (host-computed — NO pow() in this file). The kernels read
//               ADAMC for their t-slot only (t = the dispatch's
//               dynamic-offset slot index, exactly LOSS/STEPDATA's decode).
//   25 M_W      rw f32 syn × 1st moments for W (packed synapse order)
//   26 V_W      rw f32 syn × 2nd moments for W
//   27 M_WOUT   rw f32 out_syn × 1st moments for WOUT ([k][j], WOUT order)
//   28 V_WOUT   rw f32 out_syn × 2nd moments for WOUT ([k][j], WOUT order)
//   29 M_IBX    rw f32 packed BIAS moments, one buffer for the two small
//               families: [readout m at [0, n_out)][readout v at
//               [n_out, 2·n_out)][hidden m at [2·n_out, 2·n_out + ht)]
//               [hidden v at [2·n_out + ht, 2·n_out + 2·ht)]. reduce_bias
//               lane k decodes m at k / v at n_out + k; reduce_ibias lane
//               j decodes m at 2·n_out + j / v at 2·n_out + ht + j.
//
// P7 B2 state noise (only buffer NOT owned by Buffers::new): per WINDOW the
// HOST (gpu.rs) derives a seeded Gaussian current payload [window ×
// hidden_total] from SplitMix64 (salt(seed, SALT_NOISE) further salted with
// window_index) and uploads it into binding 21 via set_window_noise before
// the window's steps dispatch. Row s carries the noise-current sample for
// every hidden neuron at SLOT s = step s for steps ≤ 64 (rows beyond 64
// wrap: step t reads row t % NOISE_ROWS = 64, keyed by the host-side % in
// encode_step's dynamic offset), so with B > 1 stream b reuses row t's
// sample — one noise field per STEP (per (t, neuron)), batch streams share
// it. The kernel add is BELOW; the zero path is exact: gpu.rs uploads all
// zeros (the bit pattern) for --noise-std 0, and `v0 + 0.0` is the identity
// for every finite membrane value, so legacy runs are bit-identical. Historical
// bug fixed here: the pre-fix kernel keyed rows by the flat lane
// (lane0(gid)) under a plain whole-buffer binding — every lane aliased/OOB-
// read one row (returning 0), silently inert only while the payload was all
// zeros; the dynamic-offset row binding + row-relative read restore the
// per-step keying. A non-uploaded
// buffer would read uninitialized storage, so gpu.rs ALWAYS uploads
// (all-zeros by construction) — there is no unbound noise path at runtime.
//
// P7 B3 learnable hidden bias (`--learn-bias`): bindings 22 (IBIAS, the
// learned per-hidden-neuron bias current) and 23 (DELBIAS, its per-stream
// gradient scratch) follow the LEARNED-PARAMETER pattern — the exact
// opposite of B2's NOISE (per-window payload; must never hold learned
// state): IBIAS is owned by Buffers::new (zero-filled at construction),
// uploaded/read via upload_model/read_model, persisted in savefile section
// 8 and NEVER zeroed by reset_state (it is a parameter, like the weights).
// The bias is ALWAYS applied (zeros ⇒ the bit-exact pre-B3 identity, see
// the owner-commented integrate line); only LEARNING it is gated by
// --learn-bias. e-prop eligibility of the bias = ψ_j (see update_ibias).
//
// Per-unit/per-batch buffers are batch-major: index = b * n + unit;
// EPSAP/DELWOUT are b * (pairs | syn) + unit. DELW is NOT batch-major:
// ONE shared accumulator slot per synapse (A.2.1), batch streams add into
// it with integer atomicAdd. Integer fixed-point atomics only (never
// floating: integer add is associative + commutative, so the accumulation
// order is irrelevant ⇒ identical command streams stay bit-reproducible);
// every other buffer still has one owner per address per pass and fixed
// iteration order everywhere, so identical command streams are bitwise
// reproducible.
//
// Step t pass order: zero_current → deliver_input → deliver → integrate →
// readout → loss_delta → [learn_signal → trace_input → update_input →
// update_eprop → update_out → update_ibias (P7 B3)] → traces →
// [reduce_apply → reduce_out → reduce_bias → reduce_ibias (P7 B3)]
// (p7 B2: integrate + NOISE — see the binding-21 note).
//
// 3.2/3.3 optimizer plane (P8 note): the four reduce_* kernels carry the
// `--adam` adaptive-optimizer branch (gated by `P.adam == 1`, uniform — NO
// new entry point, pipeline, or dispatch: the Adam moment/step math is
// folded directly INTO each kernel over its own parameter's moment buffers,
// expression-identical in all four; adam_update was merged per-kernel)
// and the `--kp` Kolen–Pollack branch (gated by `P.kp == 1`, reduce_out
// ONLY: the readout kernel already computes a dw per WOUT element, and FB's
// index space is IDENTICAL to WOUT's — [k][j] row-major both — so the same
// dw and the same decay mirror exactly). When both flags are OFF the legacy
// branch expressions run UNCHANGED (bit-identical to the pre-3.2 engine).
// Per-step Adam constants: c1/c2 (the bias corrections 1−β^t INCLUDING the
// current step) are HOST-computed (no pow() in this file) and uploaded into
// the per-step ADAMC slot grid (binding 24, dynamic offsets t·256 — the
// STEPDATA/LOSS pattern), exactly one slot value per learn step; the engine
// counts learn steps host-side (`adam_t`, gpu.rs) so Frozen steps never
// advance t. KP staleness: learn_signal (P4) reads FB written by reduce_out
// (P8) — this step's LJ therefore sees FB from the PREVIOUS learn step
// (one-step staleness, accepted: the read is a pass boundary behind the
// write, mirroring the DELW→reduce_apply within-step ordering).
//
// --l2-wout (the decoupled WOUT decay; P8 note): reduce_out applies
// `w ← w · (1 − k)` to WOUT ONLY — explicitly NOT to FB (the KP mirror
// matrix is the alignment reservoir, not the readout; the decay targets
// the WOUT saturation mass) and NOT on the bias — AFTER the WOUT update on
// EVERY branch (Adam/SGD, each kp arm) ONCE PER LEARN STEP (this P8
// dispatch is one learn step's optimizer step; Frozen steps run no P8):
// k = clamp(P.eta_out · P.l2_wout, 0, 0.5), the DECOUPLED AdamW form.
// Since P.eta_out travels the per-window mean (meta.eta_out/window), the
// PER-STEP shrink is 1/T-scaled and the CLI dose's window-independence
// lives in the window's COMPOUND, (1 − k)^T ≈ 1 − eta_out·l2_wout
// (first-order fold below the per-step 0.5 cap). Routing the term through
// the gradient
// would let Adam's per-coordinate normalization rescale it away (the exact
// pathology the t6 eps probe isolated), hence the direct multiply. The
// shrink is OUTSIDE the Adam moment math (m/v see only the gradient), so a
// decayed-then-regrown coordinate re-enters through its real gradient.
// k == 0 (l2_wout 0.0, the default) multiplies by exactly 1.0 — bit-identic-
// al legacy arithmetic on every branch. reduce_bias carries NO decay (the
// readout bias keeps its own --eta-bias dose).
//
// Layer dispatches: `deliver`, `integrate` and `traces` run as ONE pass each
// with gid.z = hidden layer index, gid.x = neuron within that layer and
// gid.y = batch. The x-extent must cover the LARGEST layer (gpu.rs dispatches
// wg(max_layer)); kernels guard gid.x >= HTBL[layer].y so smaller layers only
// idle their excess lanes — a layer0-sized x-extent would advance only a
// layer0-sized PREFIX of any larger layer and leave the rest of its neurons
// permanently at their zero initial state (silent partial-layer state loss).
// Timing conventions (delay-1 internal / delay-0 input):
//   * delivery reads presyn NEUR.z = z^{t-1} (z still holds the previous step)
//   * update_eprop / update_out read NEUR.x1 BEFORE `traces` (= x1^{t-1})
//   * update_input reads X1IN AFTER `trace_input` (current byte's trace)
//   * input-block eligibility uses postsyn psi_j but has no eps_a term.
//
// Part 2 (2.1) spike-skip: `deliver` and `readout` hold a per-presyn z-skip
// guard (the `zc != 0.0` compare feeding an `if`, see the kernel comments)
// around the accumulation. Bit-exactness proof (see
// part2_design.md §B.1): NEUR.z is written by `integrate`'s
// `zf = select(0.0, 1.0, z)` every step, so z is EXACTLY +0.0 or +1.0
// (never −0.0, never nonbinary); W/WOUT are finite (the savefile loader
// rejects non-finite sections; the reduce_* kernels clamp |W| ≤ 8), so each
// skipped term is an additive ±0.0 and
//   acc + (±0.0) == acc   resp.   fma(W_ij, ±0.0, acc) == acc
// bit-exactly in IEEE round-to-nearest (an accumulator starting at the
// literal 0.0 can never be −0.0). The skipped term's ORDER is unchanged
// (ascending c / ascending j), which is what makes the skip itself
// bit-neutral. NVIDIA-615 driver-safety: the comparison result is never
// materialized as a bool VALUE (a keep-style `let` binding or a `select(…)`
// driven by it) — it
// feeds CONTROL FLOW only (an `if` around the zc compare), the
// documented-safe shape on the SIGILL-affected 615.78.08 shader compiler;
// the guard does not raise either hot loop's dynamic-bool count. Divergence: in `deliver` all 64
// lanes of a workgroup share (gid.z layer, gid.y batch) and iterate the
// same c, so the branch is WORKGROUP-UNIFORM (zero divergence — a whole
// 64-lane W fetch wave is culled per silent presyn); in `readout` the lanes
// are uniform at B == 1 and predicated per lane at B > 1. The original
// un-guarded loops stay available as the TEST-ONLY dense reference entry
// points `deliver_dense` / `readout_dense` below (not compiled into the
// production engine pipelines — the T23 bit-identity rig binds them
// separately; part2_design.md §B.5).

const CLAMP_DW: f32 = 0.05;
const CLAMP_W: f32 = 8.0;
// Flat-dispatch chunk: 65535 workgroups × 64 lanes; stride used to decode
// gid.y chunks in kernels driven over large linear ranges.
const CHUNK: u32 = 4194240u;

// ---------------------------------------------------------- A.2.1: fused DELW
//
// DELW is a SHARED fixed-point gradient accumulator (one i32 slot per
// W-packed synapse, NOT per batch stream). Batch streams atomically add
// their per-step contributions (dew_quant); reduce_apply reads the total
// (already the batch SUM thanks to the adds) and divides by
// DEW_SCALE · f32(P.batch) for the batch MEAN, then resets the slot —
// "reset by reduce", so every step starts from the slot the previous
// reduce_apply zeroed.
//
// Determinism contract (A.2.1): integer atomicAdd is associative AND
// commutative, so the arrival order of concurrent stream adds CANNOT change
// the slot contents — the accumulation is order-independent and therefore
// bit-reproducible (a STRONGER property than the old no-atomics rule, which
// only held for single-owner writes). The only atomics in this file are
// atomicAdd / atomicLoad / atomicStore on i32; NO floating atomics anywhere.
//
// Numerics: the fixed-point mean f32(sum) / (DEW_SCALE · f32(P.batch)) is
// numerically identical to the old ascending-b f32 sum up to ≤ 1 ulp per
// element (2^-24 absolute error for |d| ≤ 8; the batch means contract test
// T15 carries the matching 1.5e-6 tolerance).
//
// Overflow proof (host-coupled): 32 · (2^26 − 1) < 2^31, so even the worst
// case — MAX_BATCH (= 32) streams each contributing the maximum clamped
// quantum DEW_I_CLAMP to one slot between two reduce_apply resets — cannot
// wrap an i32. gpu.rs keeps the matching MAX_BATCH / DEW_I_CLAMP constants
// and a plain #[test] asserts the inequality so the pair cannot drift.
const DEW_SCALE: f32 = 8388608.0; // 2^23 (fixed-point DELW scale)
const DEW_I_CLAMP: i32 = 67108863; // 2^26 - 1 (per-contribution i32 clamp)

/// Quantize one f32 DELW contribution to the fixed-point i32 quantum:
/// `round(d · 2^23)` clamped to ±(2^26 − 1) so B ≤ 32 accumulated
/// contributions can never wrap an i32 (see the overflow proof above).
/// (The old contribution f32s were pre-clamped ≤ ±0.05·eta scale — far
/// below the 8.0 DEW_SCALE range; the clamp is the honest bound, not a
/// saturating wrap.)
fn dew_quant(d: f32) -> i32 {
    return clamp(i32(round(d * DEW_SCALE)), -DEW_I_CLAMP, DEW_I_CLAMP);
}

/// f32 → half precision (f16) bits in the LOW 16 bits of a u32. Manual
/// round-to-nearest-even (RTNE), NO `enable f16` device feature. Exact and
/// deterministic for every finite input; overflow saturates to ±65504 (the
/// engine's eps values stay far below that; call sites pre-validate
/// finite — the Inf/NaN branch exists so a bug surfaces as a clamp, never
/// as a wrap).
///
/// Math notes (unbiased-exponent arithmetic, no hidden float tricks):
/// * f32 subnormal inputs (exp_field == 0, |v| < 2^-126) sit ≈ 12 decades
///   below f16's smallest value (2^-24), so RTNE always yields ±0.
/// * Subnormal-target f16 (exp2 ≤ −15): the 24-bit significand
///   (implicit-1 | mant23) shifts right by 14 − e and rounds RTNE on the
///   10-bit grid; a rounding up to 2^10 becomes the smallest normal (2^-14).
/// * Normal target: RTNE the low 13 mantissa bits; a rounding up to 2^10
///   bumps the exponent (and saturates at the f16 max).
fn f16_pack(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let sgn = (bits >> 31u) << 15u; // f16 sign bit = bit 15 (of 16)
    let exp_field = (bits >> 23u) & 0xFFu;
    let mant23 = bits & 0x7FFFFFu;
    if (exp_field == 0xFFu) {
        return sgn | 0x7BFFu; // Inf/NaN saturate to ±65504
    }
    if (exp_field == 0u) {
        // f32 subnormal: always RTNE-rounds to ±0 (≈1e-38 ≪ 2^-25).
        return sgn;
    }
    var e = i32(exp_field) - 112; // exp2 + 15 (exp_field − 127 + 15)
    if (e <= 0) {
        // Subnormal-target f16 (exp2 ≤ −15): shift the 24-bit significand
        // to the subnormal grid, RTNE on the dropped low bits.
        let combined = 0x800000u | mant23;
        // sh = 14 − e ≥ 14 here (e ≤ 0); computed as 14 + k for e = −k.
        // (u32 negation wraps two's-complement, so this is overflow-free
        // for any i32 e; the min-clamp only bounds huge shifts.)
        let sh = min(14u + u32(0 - e), 31u);
        let m10 = (combined + (1u << (sh - 1u)) - 1u + ((combined >> sh) & 1u)) >> sh;
        if (m10 == 0x400u) {
            // Rounded up into the normal range: smallest normal (2^-14).
            return sgn | (1u << 10u);
        }
        return sgn | (m10 & 0x3FFu);
    }
    if (e >= 31) {
        // exp2 ≥ 16 ⇒ ≥ 2^16 > f16 max: saturate BEFORE rounding (the
        // (65504, 65536) band is handled by the post-round bump below).
        return sgn | 0x7BFFu;
    }
    // Normal target: RTNE the low 13 dropped bits on the 10-bit grid.
    var m10 = (mant23 + 0x0FFFu + ((mant23 >> 13u) & 1u)) >> 13u; // 0..=0x400
    if (m10 == 0x400u) {
        // Rounding overflowed into 1024: mantissa 0, exponent bumped.
        m10 = 0u;
        e = e + i32(1);
        if (e >= 31) {
            return sgn | 0x7BFFu; // the (65504, 65536) band ⇒ ±65504
        }
    }
    return sgn | (u32(e) << 10u) | m10;
}

/// f16 bits (low 16 of h) → f32, EXACT for every f16 value including its
/// subnormals (unbiased exponent arithmetic: normal exp = field − 15 + 127;
/// subnormals normalize the 10-bit mantissa to the implicit 1 at bit 10 —
/// f32 exponent 127 − 14 = 113 for the top subnormal's k = 9, one less per
/// extra normalize shift).
fn f16_unpack(h: u32) -> f32 {
    let sgn = (h >> 15u) & 1u;
    let exp_field = (h >> 10u) & 0x1Fu;
    let mant10 = h & 0x3FFu;
    if (exp_field == 0u) {
        if (mant10 == 0u) {
            return bitcast<f32>(sgn << 31u); // ±0
        }
        // Subnormal f16: value = mant10 · 2^-24; normalize the 10-bit
        // mantissa to [2^10, 2^11) (implicit bit at position 10), the f32
        // exponent starting at 113 and dropping one per shift.
        var m = mant10;
        var e = 113i;
        loop {
            if (m >= 0x400u) {
                break;
            }
            m = m << 1u;
            e = e - i32(1);
        }
        m = m << 13u; // align the 10-bit significand to the 23-bit grid
        m = m & 0x7FFFFFu; // drop the implicit bit
        return bitcast<f32>((sgn << 31u) | ((u32(e) & 0xFFu) << 23u) | m);
    }
    // Normal f16: exp_field − 15 + 127, 10-bit mantissa left-shifted 13.
    let exp_f32 = u32(i32(exp_field) - i32(15) + i32(127));
    return bitcast<f32>((sgn << 31u) | (exp_f32 << 23u) | (mant10 << 13u));
}

struct ParamsStatic {
    n_in: u32,
    n_out: u32,
    batch: u32,
    n_blocks: u32,
    n_hidden_total: u32,
    layer_count: u32,
    refrac_steps: u32,
    // Membrane leak kappa_m = alpha (exp(-dt/tau_m)); the readout eligibilities
    // (update_out's e_out = kappa_m·x1 + z) decay with the presyn membrane
    // trace, not the (separate) readout integrator leak `kappa` (v2 review
    // fix; see update_out docs). Equal only at the default tau_m = 20 ms
    // (where kappa_m == kappa == the eligibility-true integrator leak);
    // a latent eligibility divergence for non-default tau_m, comment-level
    // only (see the update_out doc retraction).
    kappa_m: f32,
    eta: f32,
    eta_out: f32,
    lambda_reg: f32,
    r_target: f32,
    alpha_r: f32,
    c_r: f32,
    dt_ms: f32,
    kappa: f32,
    // 3.2/3.3 optimizer plane (host-validated): `adam`/`kp` are the 0/1
    // feature gates (`--adam` / `--kp`); β1/β2/eps ride the same uniform as
    // the LR fields. The bias-corrections c1/c2 come per STEP through the
    // ADAMC slot grid (binding 24) — NOT through this uniform (a per-step
    // value in a per-window struct would be stale).
    adam: u32,
    adam_beta1: f32,
    adam_beta2: f32,
    adam_eps: f32,
    kp: u32,
    kp_decay: f32,
    // --eta-bias (train): the readout-bias learning rate, SAME window-mean
    // treatment as eta/eta_out (P.eta_bias = meta.eta_bias / window,
    // host-computed in gpu.rs params_of). Occupies the FIRST of the two
    // former uniform-address-space pad words — the kappa_m precedent — so
    // the uniform's total 96 B size is unchanged. Only reduce_bias reads
    // it; the WOUT updates keep P.eta_out.
    eta_bias: f32,
    // --l2-wout (train): DECOUPLED weight decay on WOUT ONLY (AdamW-style,
    // applied OUTSIDE the Adam moment math so Adam's per-coordinate
    // normalization cannot rescale it — the exact pathology under
    // investigation). reduce_out multiplies WOUT by (1 - k) at its ONE
    // PER-LEARN-STEP dispatch (inside encode_window's step loop; Frozen
    // steps skip P8 entirely), AFTER its WOUT update, on EVERY branch
    // (Adam/SGD, each kp arm), with k = clamp(P.eta_out * P.l2_wout, 0,
    // 0.5); P.l2_wout travels RAW (meta.l2_wout, NOT divided by the
    // window length — unlike eta_bias's window-mean form) but P.eta_out
    // is ALREADY the per-window rate, so the PER-STEP shrink is
    // 1/T-scaled: k = (eta_out/T)·l2_wout DEPENDS on --window, and
    // window-independence at a fixed CLI dose belongs to the window's
    // compound over its T optimizer steps, (1 − k)^T ≈ 1 − eta_out·l2_wout
    // (first-order fold — worked example: eta_out 0.025, l2_wout 0.1,
    // T 64 ⇒ k = 3.90625e−5 per step, compound ≈ 0.9975, i.e. a ≈0.0025
    // per-window decay). Occupies the SECOND (last) former pad
    // word — the uniform's total 96 B size is unchanged (min_binding_size
    // 96 stays pinned; do NOT grow this struct without re-pinning every
    // binding). 0.0 ⇒ k = 0 (decay off — the exact legacy arithmetic,
    // since ×1.0 is exact); read by reduce_out only.
    l2_wout: f32,
}

struct Neur {
    v: f32,
    a: f32,
    x1: f32,
    z: f32,
    psi: f32,
    rate: f32,
    refr: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> P: ParamsStatic;
@group(0) @binding(2) var<storage, read_write> LOSS: array<f32>;
@group(0) @binding(3) var<storage, read_write> STEPDATA: array<u32>;
@group(0) @binding(4) var<storage, read> BETA: array<f32>;
@group(0) @binding(5) var<storage, read_write> W: array<f32>;
// A.2.1: DELW is the SHARED fixed-point i32 gradient accumulator (one slot
// per packed synapse, shared across batch streams — see the header note).
@group(0) @binding(6) var<storage, read_write> DELW: array<atomic<i32>>;
// A.2.2: EPSAP packs the persistent adaptive eligibility EPSA as f16 PAIRS
// (low half = even synapse, high half = odd synapse); batch × pairs words.
@group(0) @binding(7) var<storage, read_write> EPSAP: array<u32>;
@group(0) @binding(8) var<storage, read_write> LJ: array<f32>;
@group(0) @binding(9) var<storage, read_write> DELTA: array<f32>;
@group(0) @binding(10) var<storage, read_write> Y: array<f32>;
@group(0) @binding(11) var<storage, read_write> WOUT: array<f32>;
@group(0) @binding(12) var<storage, read_write> DELWOUT: array<f32>;
@group(0) @binding(13) var<storage, read_write> BIASBUF: array<f32>;
@group(0) @binding(14) var<storage, read> BLOCKTBL: array<vec4u>;
@group(0) @binding(15) var<storage, read> LAYPAR: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> CUR: array<f32>;
// 3.3 --kp: FB is read_write since Kolen–Pollack (reduce_out mirrors the
// WOUT update into FB with the same dw + decay; with --kp OFF no kernel
// writes it — the read-only era's semantics unchanged).
@group(0) @binding(17) var<storage, read_write> FB: array<f32>;
@group(0) @binding(18) var<storage, read_write> X1IN: array<f32>;
@group(0) @binding(19) var<storage, read_write> NEUR: array<Neur>;
@group(0) @binding(20) var<storage, read> HTBL: array<vec4u>;

// P7 B2 state noise (--noise-std): the per-window Gaussian current payload is
// uploaded by the HOST (gpu.rs) per window; the binding's per-step dynamic
// offset (a one-row window of noise_row_stride(ht) bytes, offset
// (t % NOISE_ROWS) * noise_row_stride(ht)) selects step `t`'s row (one noise
// field per STEP, batch streams share it). `integrate` adds NOISE[info.x + j]
// (row-relative) into the membrane input current, perturbing the DYNAMICS on
// every step — including the NO_TARGET (burn-in) and frozen learn-false steps
// and INDEPENDENT of target masking (ideas.md: the perturbation must hit the
// state update, not the loss math — host_outputs stays verbatim). The zero
// path is bit-exact: v0 + 0.0 is the IEEE identity for finite v0; the buffer
// always holds NOISE_ROWS = 64 uploaded rows, refreshed by set_window_noise
// every call (set-window noise, never uninitialized).
@group(0) @binding(21) var<storage, read> NOISE: array<f32>;

// P7 B3 learnable hidden bias (--learn-bias): IBIAS is a learned PARAMETER
// vector (one entry per hidden neuron), always applied by `integrate`
// regardless of the learn gate; DELBIAS is its per-stream gradient scratch
// (batch-major, b * n_hidden_total + j — the same batch-major layout LJ
// uses). Zeros ⇔ the pre-B3 bit-exact behaviour (`v0 + 0.0`; the buffer is
// always bound + zero-filled at construction so the add is never an
// uninitialized read — the same reasoning as the NOISE binding above).
@group(0) @binding(22) var<storage, read_write> IBIAS: array<f32>;
@group(0) @binding(23) var<storage, read_write> DELBIAS: array<f32>;

// 3.2 --adam optimizer state (see the binding-table block above for the
// exact shapes/offsets). All buffers are weights-proportional (NOT
// batch-scaled), zero-filled at engine construction and re-zeroed by
// upload_model (fresh Adam state on load; never saved in the v4 file).
// With `--adam` OFF these buffers are never read or written (the kernels'
// legacy branch touches none of them).
@group(0) @binding(24) var<storage, read_write> ADAMC: array<f32>;
@group(0) @binding(25) var<storage, read_write> M_W: array<f32>;
@group(0) @binding(26) var<storage, read_write> V_W: array<f32>;
@group(0) @binding(27) var<storage, read_write> M_WOUT: array<f32>;
@group(0) @binding(28) var<storage, read_write> V_WOUT: array<f32>;
@group(0) @binding(29) var<storage, read_write> M_IBX: array<f32>;

fn lane0(g: vec3<u32>) -> u32 {
    return g.x + g.y * CHUNK;
}

/// Batch-major state index of hidden neuron `n` in batch `b`.
fn state(n: u32, b: u32) -> u32 {
    return b * P.n_hidden_total + n;
}

/// Total packed synapses = last block w_off + rows*cols (packing is
/// contiguous and validated host-side).
fn syn_total() -> u32 {
    let last = 2u * (P.n_blocks - 1u);
    let bt0 = BLOCKTBL[last];
    let bt1 = BLOCKTBL[last + 1u];
    return bt1.y + bt0.w * bt1.x;
}

/// A.2.2: number of f16-PAIR words of EPSAP: `ceil(syn_total / 2)` (the
/// trailing odd synapse of an odd-span topology shares a pair word whose
/// high half must stay 0.0 — see the A.2.2 invariant in update_eprop).
fn eps_pairs() -> u32 {
    return (syn_total() + 1u) / 2u;
}

fn cur_of(b: u32) -> u32 {
    return STEPDATA[b];
}

fn tgt_of(b: u32) -> u32 {
    return STEPDATA[P.batch + b];
}

/// 3.2: base index of THIS step's ADAMC slot (the buffer rides the same
/// dynamic-offset slot grid as LOSS/STEPDATA — gpu.rs supplies the per-step
/// offset `t * 256`; element u32 offsets inside the slot: [0] = c1,
/// [1] = c2, [2] = 0, [3] = 1 — see the binding-table block).
fn t_slot() -> u32 {
    return 0u;
}

// ---------------------------------------------------------------- P0: zero

@compute @workgroup_size(64)
fn zero_current(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    if (g >= P.n_hidden_total * P.batch) {
        return;
    }
    CUR[g] = 0.0;
}

// ------------------------------------------------- P0: input block delivery

/// Gather delivery of the current byte through the Input block (kind 0):
/// CUR[j, b] += W[w_off + j*cols + cur_byte].
@compute @workgroup_size(64)
fn deliver_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n0 = HTBL[0u].y;
    let n = n0 * P.batch;
    if (g >= n) {
        return;
    }
    let j = g / P.batch;
    let b = g % P.batch;
    let bt0 = BLOCKTBL[0u];
    let bt1 = BLOCKTBL[1u];
    if (bt0.x != 0u) {
        return;
    }
    let cols = bt0.w;
    let cur = cur_of(b);
    var add = 0.0;
    if (cur < cols) {
        add = W[bt1.y + j * cols + cur];
    }
    let dst = state(j, b);
    CUR[dst] = CUR[dst] + add;
}

// ------------------------------------------------- P0: hidden block delivery

/// Matvec delivery of z^{t-1} presyn activity through every Recurrent /
/// FeedForward / Feedback block whose dst_layer == gid.z. One owner per CUR
/// entry per pass; blocks are visited in canonical (fixed) order.
@compute @workgroup_size(64)
fn deliver(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layer = gid.z;
    if (layer >= P.layer_count) {
        return;
    }
    let info = HTBL[layer];
    let i = gid.x;
    if (i >= info.y) {
        return;
    }
    let b = gid.y;
    var acc = 0.0;
    for (var k = 0u; k < P.n_blocks; k = k + 1u) {
        let bt0 = BLOCKTBL[k * 2u];
        let bt1 = BLOCKTBL[k * 2u + 1u];
        let kind = bt0.x;
        if (kind < 1u || kind > 3u) {
            continue;
        }
        if (bt0.z != layer) {
            continue;
        }
        if (i >= bt1.x) {
            continue;
        }
        if (bt0.y >= P.layer_count) {
            continue;
        }
        let src_off = HTBL[bt0.y].x;
        let cols = bt0.w;
        let wo = bt1.y;
        for (var c = 0u; c < cols; c = c + 1u) {
            // Part 2 (2.1) spike-skip: silent presyn (z == 0.0 exactly) adds
            // an exact ±0.0 term, so the guarded expression is BIT-IDENTICAL
            // to evaluating it (see the §B.1 proof in the file header). The
            // branch is workgroup-uniform here (every lane of a workgroup
            // shares gid.z/gid.y and iterates the same c ⇒ same z) and
            // feeds CONTROL FLOW only (NVIDIA-615-safe: never materialized
            // as a bool value). Accumulation order stays ascending-c; the
            // guarded expression text is byte-identical to the unguarded
            // line in the TEST-ONLY `deliver_dense` reference below.
            let zc = NEUR[state(src_off + c, b)].z;
            if (zc != 0.0) {
                acc = acc + W[wo + i * cols + c] * zc;
            }
        }
    }
    let dst = state(info.x + i, b);
    CUR[dst] = CUR[dst] + acc;
}

// ------------------------------------------------------------ P1: integrate

/// LIF/ALIF integration including subtractive reset, tentative pseudo-
/// derivative (respecting the PRE-step refractory state) and rate EMA.
/// One per (layer, batch-row) lane of the P1 membrane update (the ONLY P7 B2
/// shader change): `v0 = alpha·v + CUR + noise` — the per-window Gaussian
/// noise current rides the exact line where accumulated
/// input current enters the state update, so the DELIVERED current (a
/// one-hot byte kick through W_in and z^{t-1} kicks through W_rec) is
/// perturbed BEFORE the threshold/reset/psi math consumes it. Never reads
/// STEPDATA or the targets: noise perturbs the DYNAMICS everywhere — frozen
/// steps, burn-in (NO_TARGET) prefix steps and real steps alike (ideas.md
/// continuous perturbation training; host_outputs stays the verbatim loss
/// authority).
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layer = gid.z;
    if (layer >= P.layer_count) {
        return;
    }
    let info = HTBL[layer];
    let j = gid.x;
    if (j >= info.y) {
        return;
    }
    let b = gid.y;
    // P7 B2: the STEP coordinate arrives through the binding-21 dynamic
    // offset (encode_step supplies (t % NOISE_ROWS) * noise_row_stride(ht)):
    // the bound window IS the current step's noise row, so the kernel only
    // indexes WITHIN the row — row-relative over the hidden span, exactly
    // the `info.x + j` term (see lane0/encode_step for the LOSS/STEPDATA
    // per-slot pattern this rides alongside).
    let par = LAYPAR[layer];
    let alpha = par.x;
    let rho = par.y;
    let vth = par.z;
    let gamma = par.w;
    let idx = state(info.x + j, b);
    let neu = NEUR[idx];
    let beta = BETA[info.x + j];
    let a_old = neu.a;
    // P7 B2: the bound NOISE row (the row the dynamic offset selects —
    // step t's payload, uploaded per window by the host, never
    // uninitialized: the buffer holds NOISE_ROWS = 64 rows and
    // set_window_noise refreshes them every call). Bit-exact zero path:
    // `+ 0.0` is the identity for every finite value.
    let noise = NOISE[info.x + j];
    // P7 B3 (learnable hidden bias I_bias, owner-commented line): the bias
    // current is added AFTER the noise term, so the per-step membrane input
    // is v0 = alpha·v + CUR + noise + IBIAS[j]. The +0.0 f32 identity makes
    // an all-zeros IBIAS bit-exact with the pre-B3 equation (the buffer is
    // always bound + zero-filled; the LEARNING of a nonzero bias is gated
    // by --learn-bias, never the application).
    let v0 = alpha * neu.v + CUR[idx] + noise + IBIAS[info.x + j];
    let a_thr = vth + beta * a_old;
    let may = neu.refr == 0u;
    let z = may && (v0 >= a_thr);
    let v_new = select(v0, v0 - a_thr, z);
    var psi = 0.0;
    if (may) {
        psi = gamma / vth * max(0.0, 1.0 - abs(v0 - a_thr) / vth);
    }
    let zf = select(0.0, 1.0, z);
    let a_new = rho * a_old + zf;
    var refr_new = 0u;
    if (z) {
        refr_new = P.refrac_steps;
    } else if (neu.refr > 0u) {
        refr_new = neu.refr - 1u;
    }
    let rate_new = P.alpha_r * neu.rate + P.c_r * zf;
    NEUR[idx] = Neur(v_new, a_new, neu.x1, zf, psi, rate_new, refr_new, neu.pad);
}

// -------------------------------------------------------------- P2: readout

/// Leaky readout integrator over ALL hidden presyn (dense WOUT over the
/// whole hidden state — the packed blocks end at the single ReadoutMain
/// block, so nothing beyond hidden[last] is packed).
@compute @workgroup_size(64)
fn readout(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n = P.n_out * P.batch;
    if (g >= n) {
        return;
    }
    let k = g / P.batch;
    let b = g % P.batch;
    var acc = 0.0;
    for (var j = 0u; j < P.n_hidden_total; j = j + 1u) {
        // Part 2 (2.1) spike-skip: same exact-±0.0 / bit-identity argument
        // as the `deliver` guard (see the §B.1 proof in the file header).
        // Control-flow-only guard (NVIDIA-615-safe, no bool value); the
        // branch is workgroup-uniform at B == 1 and predicated per lane at
        // B > 1 (b-lanes of a workgroup differ). Accumulation order stays
        // ascending-j; expression text byte-identical to `readout_dense`.
        let zc = NEUR[state(j, b)].z;
        if (zc != 0.0) {
            acc = acc + WOUT[k * P.n_hidden_total + j] * zc;
        }
    }
    acc = acc + BIASBUF[k];
    let yidx = b * P.n_out + k;
    Y[yidx] = P.kappa * Y[yidx] + acc;
}

// ----------------------------------------------------------- P3: loss/delta

/// Softmax readout loss: DELTA = p - onehot(target); LOSS = -log(p_target).
/// Without a target (t >= n_out) the kernel writes LOSS = 0 and leaves DELTA
/// stale-but-unused (frozen generation path). NOTE for dispatch: this kernel
/// decodes ONLY `b = lane0(gid)` — it needs `batch` lanes, not n_out*batch
/// (gpu.rs dispatches exactly that to avoid the old n_out× over-dispatch).
@compute @workgroup_size(64)
fn loss_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = lane0(gid);
    if (b >= P.batch) {
        return;
    }
    let t = tgt_of(b);
    if (t >= P.n_out) {
        LOSS[b] = 0.0;
        return;
    }
    let m = P.n_out;
    let base = b * m;
    var mx = Y[base + 0u];
    for (var k = 1u; k < m; k = k + 1u) {
        let y = Y[base + k];
        if (y > mx) {
            mx = y;
        }
    }
    var ssum = 0.0;
    for (var k = 0u; k < m; k = k + 1u) {
        ssum = ssum + exp(Y[base + k] - mx);
    }
    var pt = 0.0;
    for (var k = 0u; k < m; k = k + 1u) {
        let p = exp(Y[base + k] - mx) / ssum;
        var onehot = 0.0;
        if (k == t) {
            onehot = 1.0;
        }
        DELTA[base + k] = p - onehot;
        if (k == t) {
            pt = p;
        }
    }
    LOSS[b] = -log(max(pt, 1e-30));
}

// -------------------------------------------------- P4: learning signal C_j

/// LJ[state(j,b)] = Σ_k FB[k][j] * δ_k,b + lambda_reg * (rate_j − r_target).
/// Layout: BATCH-MAJOR via the shared `state()` index (= b*n_hidden_total+j,
/// exactly what update_input/update_eprop read); a j-major writer would feed
/// row b's readers row 0's values on every batch > 1 engine. Update kernels
/// apply ΔW = −eta * LJ * e; the rate term must be a DESCENT term on the
/// firing penalty (too-fast firing ⇒ positive LJ ⇒ W decreases), i.e.
/// plan.md Hard decisions `L_j + lambda_reg*(rate_j − r_target)`.
/// Units match: P.r_target arrives in per-step spike-fraction units (gpu.rs)
/// and NEUR.rate is a unit-DC-gain EMA of per-step spikes.
@compute @workgroup_size(64)
fn learn_signal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n = P.n_hidden_total * P.batch;
    if (g >= n) {
        return;
    }
    let j = g / P.batch;
    let b = g % P.batch;
    var acc = 0.0;
    for (var k = 0u; k < P.n_out; k = k + 1u) {
        acc = acc + FB[k * P.n_hidden_total + j] * DELTA[b * P.n_out + k];
    }
    let rate = NEUR[state(j, b)].rate;
    LJ[state(j, b)] = acc + P.lambda_reg * (rate - P.r_target);
}

// ------------------------------------------------- P5: input traces (delay 0)

/// X1IN[i,b] = alpha(layer 0 membrane) * X1IN[i,b] + onehot(cur_byte). Runs
/// BEFORE update_input so kind-0 eligibility sees the post-update trace; the
/// current byte's column carries the fresh one-hot contribution.
@compute @workgroup_size(64)
fn trace_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n = P.n_in * P.batch;
    if (g >= n) {
        return;
    }
    let i = g / P.batch;
    let b = g % P.batch;
    let alpha_in = LAYPAR[0u].x;
    let cur = cur_of(b);
    var onehot = 0.0;
    if (i == cur) {
        onehot = 1.0;
    }
    let idx = b * P.n_in + i;
    X1IN[idx] = alpha_in * X1IN[idx] + onehot;
}

// --------------------------------------------- P5: input-block eligibilities

/// Kind-0 three-factor rule: DELW[s] += LJ_j · ψ_j · X1IN[i] (post-update
/// trace; delay 0 ⇒ no eps_a term; postsyn layer-0 rows). A.2.1: batch
/// streams ACCUMULATE into the shared fixed-point accumulator via integer
/// atomicAdd (order-independent ⇒ bit-reproducible); reduce_apply reduces
/// (already summed) and resets at the pass boundary each learn step.
@compute @workgroup_size(64)
fn update_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let bt0 = BLOCKTBL[0u];
    let bt1 = BLOCKTBL[1u];
    let rows = bt1.x;
    let cols = bt0.w;
    let n = rows * cols * P.batch;
    if (g >= n) {
        return;
    }
    let s = g / P.batch;
    let b = g % P.batch;
    let i = s % cols;
    let j = s / cols;
    let psi = NEUR[state(j, b)].psi;
    let x1 = X1IN[b * P.n_in + i];
    let lj = LJ[state(j, b)];
    atomicAdd(&DELW[bt1.y + s], dew_quant(lj * psi * x1));
}

// -------------------------------------- P5: hidden-block eligibilities (e-prop)

/// BLOCKTBL block-scan for ONE synapse index `s`: the containing kind-1..3
/// block (canonical fixed scan order ⇒ deterministic), shared by both
/// halves of the pair-vectorized update_eprop lane. `hit` = 1 iff `s` is
/// inside the kinds-1..3 span (0 for the odd-span tail half beyond `mend`).
/// (Kept verbatim from the pre-A.2.2 per-lane decode, now factored into a
/// helper so one lane runs it exactly twice.)
struct BlockSel {
    sel0: vec4u, // [kind, src_layer, dst_layer, cols]
    sel1: vec4u, // [rows, w_off, 0, 0]
    hit: u32,
}

fn decode_block(s: u32) -> BlockSel {
    var out = BlockSel(vec4u(0u), vec4u(0u), 0u);
    for (var k = 0u; k < P.n_blocks; k = k + 1u) {
        let bt0 = BLOCKTBL[k * 2u];
        let bt1 = BLOCKTBL[k * 2u + 1u];
        if (bt0.x >= 1u && bt0.x <= 3u) {
            let lo = bt1.y;
            let hi = lo + bt0.w * bt1.x;
            if (s >= lo && s < hi) {
                out.sel0 = bt0;
                out.sel1 = bt1;
                out.hit = 1u;
            }
        }
    }
    return out;
}

/// e-prop for Recurrent/FeedForward/Feedback (kinds 1..3), delay-1 indexing:
///   e  = psi_j * (x1_pre(i) − beta_j * eps_a_prev)   (β=0 ⇒ psi*x1)
///   eps_a ← (rho_j − psi_j*beta_j) * eps_a_prev + psi_j * x1_pre(i)
/// with postsyn rho_j/beta_j; DELW[s] += LJ_j·e. The synapse range is the
/// contiguous W span from block 1 up to the ReadoutMain block; the matching
/// block is found by scanning BLOCKTBL in canonical order (fixed order ⇒
/// deterministic). Runs BEFORE `traces` so NEUR.x1 is still x1^{t-1}.
///
/// A.2.2 PAIR VECTORIZATION: one lane owns one EPSAP word — synapse pair
/// (s0, s0+1), s0 = mstart + 2·(g / P.batch) (mstart = the Input block's
/// w_off = layer0·input and `validate()` pins input = 256, so mstart is
/// always even and s0 is always even), b = g % P.batch. Both
/// halves run the SAME block-scan/decode (via decode_block, fixed order)
/// and the SAME per-half recurrence in f32; a single packed store writes
/// the word, so the host-side pair-word contract (one lane = one word) is
/// race-free AND deterministic. Slots ≥ mend (the odd-span tail half):
/// eps_new = 0.0 (the pre-A.2.2 invariant that the region beyond the e-prop
/// span stays zeroed) — also what the seeding pass guarantees.
/// A.2.1: the DELW contribution rides integer atomicAdd on the shared
/// fixed-point accumulator (order-independent ⇒ bit-reproducible).
@compute @workgroup_size(64)
fn update_eprop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let mstart = BLOCKTBL[3].y;
    let mend = BLOCKTBL[(P.n_blocks - 1u) * 2u + 1u].y;
    let n = ((mend - mstart + 1u) / 2u) * P.batch;
    if (g >= n) {
        return;
    }
    let s0 = mstart + 2u * (g / P.batch);
    let b = g % P.batch;
    var eps_new0 = 0.0; // the even half's (s0) fresh eps_a value
    var eps_new1 = 0.0; // the odd half's (s0+1) fresh eps_a value
    for (var h = 0u; h < 2u; h = h + 1u) {
        let s = s0 + h;
        let picked = decode_block(s);
        if (picked.hit == 1u && picked.sel0.z < P.layer_count
            && picked.sel0.y < P.layer_count) {
            let cols = picked.sel0.w;
            let within = s - picked.sel1.y;
            let j = within / cols;
            let i = within % cols;
            let post = HTBL[picked.sel0.z].x + j;
            let pre = HTBL[picked.sel0.y].x + i;
            let nb = NEUR[state(post, b)];
            // P4 fix: eligibility is the PRESYN trace (Eq. 22–25:
            // e = ψ_j(x̄_i − β_j·ε_a)); a earlier revision read the postsyn
            // NEUR.x1 here, which made every synapse onto a neuron share one
            // eligibility and destroyed the e-prop gradient for hidden
            // blocks. A.2.2: eps_prev is UNPACKED from this lane's own word
            // (the low half for the even lane, the high half for the odd).
            let pre_n = NEUR[state(pre, b)];
            let beta_j = BETA[post];
            let rho_j = LAYPAR[picked.sel0.z].y;
            let word = EPSAP[b * eps_pairs() + (s0 >> 1u)];
            let eps_prev = f16_unpack(select(word & 0xFFFFu, word >> 16u, h == 1u));
            let e = nb.psi * (pre_n.x1 - beta_j * eps_prev);
            atomicAdd(&DELW[s], dew_quant(LJ[b * P.n_hidden_total + post] * e));
            // Recurrence in f32 every step; only STORAGE quantizes (f16).
            let eps_new = (rho_j - nb.psi * beta_j) * eps_prev + nb.psi * pre_n.x1;
            if (h == 0u) {
                eps_new0 = eps_new;
            } else {
                eps_new1 = eps_new;
            }
        } else {
            // Out of span (the odd-span tail half beyond mend, or a layer
            // marker hit): the A.2.2 invariant — slots ≥ mend stay 0.0.
        }
    }
    // ONE packed store per lane per step: low half = s0 (even), high = s0+1.
    EPSAP[b * eps_pairs() + (s0 >> 1u)] =
        (f16_pack(eps_new0) & 0xFFFFu) | (f16_pack(eps_new1) << 16u);
}

// --------------------------------------------------- P6: readout eligibilities

/// DELWOUT[b][k*ht+j] = δ_k * e_out_j and delbias[k,b] = δ_k. The readout
/// eligibility is the κ_M-leaky presyn trace INCLUDING the current spike:
///   e_out^t = κ_m·e_out^{t-1} + z^t   (exact e-prop readout form z̄ = exp-leaky EMA of z)
/// WHAT THIS FACTOR IS: gpu.rs feeds κ_m ≡ α = exp(-dt/τ_m) — the MEMBRANE
/// leak (ParamsStatic kappa_m, from topo.neuron.tau_m_ms — NOT the readout
/// integrator's leak; v2 review fix), and z is this step's post-integrate
/// presyn spike (NEUR.z, the integrate kernel's write). Because this kernel
/// runs BEFORE `traces` (x1 still x1^{t-1}), the expression
/// κ_m·x1^{t-1} + z^t equals the post-update presyn trace x1^t exactly —
/// an identity of the trace recurrence x1 ← alpha·x1 + z for ANY τ_m (the
/// v2 fix retired the old shared-P.kappa version, whose κ·x1^{t-1} + z^t
/// omitted the correct membrane leak whenever τ_m ≠ τ_out).
/// WHAT IT IS NOT (retraction): "equals x1^t" does NOT mean this e_out is
/// the model family's true readout ELIGIBILITY for any τ_m. The true
/// e-prop readout eligibility is the integrator trace with its OWN decay
/// constant — the readout integrator's leak κ_int (`P.kappa`, host-computed
/// as `kappa_of(20.0, dt)` in gpu.rs params_of: a PINNED 20-ms integrator
/// leak (τ = 20 ms at every build — `Topo.NeuronParams.tau_m_ms` is
/// hard-pinned to 20.0 at main.rs `neuron()`, and params_of passes the
/// literal 20.0), the κ the `readout` kernel applies to Y). κ_int and
/// kappa_m are DIFFERENT parameters — κ_int stays pinned, kappa_m tracks
/// tau_m — and this kernel instead uses the membrane-leak factor: the two
/// decays happen to NUMERICALLY coincide at the DEFAULT
/// tau_m = 20 ms (κ_m = alpha_of(tau_m_ms = 20, dt) == kappa_int = the
/// kappa_of(20.0, dt) pin, topology.rs asserts the identity, so the trace
/// value is bit-identical); every
/// campaign run uses that default, so recorded results are unaffected.
/// For tau_m ≠ 20 ms, e_out would decay at the membrane rate instead of the
/// readout-eligibility rate — a KNOWN LATENT DIVERGENCE, comment-level only
/// (runtime behaviour at the defaults is exact, and no non-default tau_m
/// path is exercised by any test or run). Runs BEFORE `traces` (x1 still
/// x1^{t-1}, z already z^t from integrate).
@compute @workgroup_size(64)
fn update_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let osyn = P.n_out * P.n_hidden_total;
    let n = osyn * P.batch;
    if (g >= n) {
        return;
    }
    let s = g / P.batch;
    let b = g % P.batch;
    let k = s / P.n_hidden_total;
    let j = s % P.n_hidden_total;
    let d = DELTA[b * P.n_out + k];
    let pre = NEUR[state(j, b)];
    let e = P.kappa_m * pre.x1 + pre.z;
    DELWOUT[b * osyn + s] = d * e;
    BIASBUF[P.n_out + k * P.batch + b] = d;
}

// ------------------------------------------------------------ P7 B3: I_bias

/// P7 B3: per-stream gradient of the learnable hidden bias. DERIVATION
/// (mirrors the DELW three-factor rule of update_eprop / update_input):
/// for a synapse weight w_ji the hidden state's membrane input before the
/// threshold math is v0_j = alpha·v_j + Σ_i w_ji·x_i (+ noise, + I_bias_j),
/// so the tent pseudo-derivative ψ_j = ∂(threshold math)/∂v0_j is the
/// backprop factor from the spike through the membrane equation, and the
/// per-synapse eligibility is e_ji = ψ_j · (input trace, ε_a terms). For
/// the BIAS the membrane input's dependence is ∂v0_j/∂I_bias_j = 1 — the
/// bias has NO presyn trace and NO ε_a multiplier (ideas.md: the bias
/// current is input-INdependent), so the eligibility collapses to exactly
/// ψ_j (the postsyn spike tent factor, the same value update_eprop
/// multiplies into every eligibility of neuron j). The e-prop three-factor
/// form therefore gives
///     ∂L_t/∂I_bias_j  =  C_j(t) · ψ_j(t)          (per stream b, per step)
/// with C_j = LJ[j,b] — the same learning signal (feedback broadcast +
/// rate regulariser) the DELW kernels consume, which is exactly what
/// "integrated by the same e-prop coefficient style as DELW" means here:
/// DELW accumulates LJ·e per step and reduce_apply applies
/// −(meta.eta/T)·mean_b(DELW) per step (the per-step applies ARE the
/// per-window Σ_t accumulation — the P8 reduce runs inside the step loop),
/// so DELBIAS accumulates LJ·ψ identically and reduce_ibias applies the
/// identical coefficient (P.eta = meta.eta / window, host-computed in
/// params_of — the η field the other hidden-side learned params use).
/// Masked (NO_TARGET) steps: loss_delta leaves DELTA untouched, but
/// learn_signal still writes LJ = 0·FB + λ(rate − r_target) — the firing
/// rate of the SAME step is real (integrate ran), so the rate term moves
/// hidden W on masked steps exactly as it does unmasked (verified T17 (v)
/// comment); the bias rides the SAME legitimate path (IBIAS floats like
/// hidden W on masked steps — see the T19 masked-window contract).
///
/// One lane per (j, b) as in update_input/update_eprop: the flat lane decodes
/// BATCH-MAJOR, g = b*n_hidden_total + j — the same batch-major layout LJ,
/// NEUR and DELBIAS all use — and writes
///     DELBIAS[b * n_hidden_total + j] = LJ[b * n_hidden_total + j] * ψ_j.
/// Fixed layout bug: the historical decode `j = g / P.batch` was j-MAJOR, so
/// the LJ/ψ pairing was scrambled at B > 1 (identity at B = 1).
@compute @workgroup_size(64)
fn update_ibias(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n = P.n_hidden_total * P.batch;
    if (g >= n) {
        return;
    }
    // Batch-major decode (mirrors LJ/NEUR/DELBIAS): g = b*n_hidden_total + j.
    let b = g / P.n_hidden_total;
    let j = g % P.n_hidden_total;
    let psi = NEUR[state(j, b)].psi;
    DELBIAS[b * P.n_hidden_total + j] = LJ[b * P.n_hidden_total + j] * psi;
}

// ------------------------------------------------------------ P7: spike traces

/// NEUR.x1 ← alpha(layer membrane) * x1 + z (per hidden layer via gid.z).
/// Also seeds EPSAP's input-block slot 0 (see update_input) so the persistent
/// adaptive state starts at 0 exactly once per run_window (reset_state zeroes
/// it, but frozen windows must not inherit a previous learn window's value).
@compute @workgroup_size(64)
fn traces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layer = gid.z;
    if (layer >= P.layer_count) {
        return;
    }
    let info = HTBL[layer];
    let j = gid.x;
    if (j >= info.y) {
        return;
    }
    let b = gid.y;
    let idx = state(info.x + j, b);
    let neu = NEUR[idx];
    let alpha = LAYPAR[layer].x;
    NEUR[idx] = Neur(neu.v, neu.a, alpha * neu.x1 + neu.z, neu.z, neu.psi, neu.rate, neu.refr, neu.pad);
    // A.2.2 seed: the word covers synapses 0 and 1 — both inside the Input
    // block (block 0's packed span [0, layer0·n_in), which starts at 0), so
    // the whole-word zero is safe. Input-block slots NEVER carry eps_a state
    // in this engine (update_input has no eps term), so nothing else seeds.
    if (layer == 0u && j == 0u && b == 0u) {
        EPSAP[b * eps_pairs()] = 0u;
    }
}

// ----------------------------------------------------------- P8: reduce/apply

/// A.2.1: the batch MEAN of the packed-weight gradient is read from the
/// SHARED fixed-point accumulator and the slot is reset — "reset by reduce":
///   sum   = atomicLoad(DELW[g])  — the completed batch SUM (the pass
///           boundary above guarantees every P5 atomicAdd of THIS step is
///           visible before this pass begins);
///   mean  = f32(sum) / (DEW_SCALE · f32(P.batch)) — numerically identical
///           to the old ascending-b f32 accumulation up to ≤ 1 ulp (2^-24
///           absolute for |d| ≤ 8; the batch-mean contract test T15 carries
///           the matching tolerance), and the divide keeps the effective
///           learning rate independent of --batch (η normalized by window
///           length only, per gpu.rs params_of);
///   apply the unchanged clamped update to W, then
///   atomicStore(DELW[g], 0) — the accumulator is zero for the next step.
/// Deterministic: per-address single readers on W, the integer load/store is
/// order-independent, and the command stream is fixed.
@compute @workgroup_size(64)
fn reduce_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let syn = syn_total();
    if (g >= syn) {
        return;
    }
    // The accumulated (already batch-summed) fixed-point total of this step.
    let sum = atomicLoad(&DELW[g]);
    let mean = f32(sum) / (DEW_SCALE * f32(P.batch));
    if (P.adam == 1u) {
        // 3.2: per-STEP bias corrections from the slot grid (t = this
        // step's dynamic-offset slot; c1 = 1−β1^t, c2 = 1−β2^t including
        // the current step — uploaded host-side by the engine, see gpu.rs).
        let c1 = ADAMC[t_slot()];
        let c2 = ADAMC[t_slot() + 1u];
        let mm = P.adam_beta1 * M_W[g] + (1.0 - P.adam_beta1) * mean;
        let vv = P.adam_beta2 * V_W[g] + (1.0 - P.adam_beta2) * mean * mean;
        M_W[g] = mm;
        V_W[g] = vv;
        let step = P.eta * (mm / c1) / (sqrt(vv / c2) + P.adam_eps);
        W[g] = clamp(W[g] - clamp(step, -CLAMP_DW, CLAMP_DW), -CLAMP_W, CLAMP_W);
    } else {
        // Legacy path — expression text unchanged (3.2 OFF ⇒ bit-identical).
        let dw = clamp(P.eta * mean, -CLAMP_DW, CLAMP_DW);
        W[g] = clamp(W[g] - dw, -CLAMP_W, CLAMP_W);
    }
    atomicStore(&DELW[g], 0i);
}

@compute @workgroup_size(64)
fn reduce_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let osyn = P.n_out * P.n_hidden_total;
    if (g >= osyn) {
        return;
    }
    var sum = 0.0;
    for (var b = 0u; b < P.batch; b = b + 1u) {
        sum = sum + DELWOUT[b * osyn + g];
    }
    sum = sum / f32(P.batch); // mean over batch: keep effective LR independent of --batch
    // --l2-wout: the DECOUPLED decay factor, evaluated once per lane
    // (clamp(P.eta_out · P.l2_wout, 0, 0.5) — clamped INSIDE the product so
    // the per-step shrink stays sub-linear for every dose; P.eta_out is this
    // window's WOUT rate, NOT the bias rate). The kernel runs ONCE PER
    // LEARN STEP (this pass IS the window's per-step optimizer step;
    // Frozen steps dispatch no P8), so the decay applies per STEP, not per
    // window: k = (eta_out/T)·l2_wout is 1/T-scaled, and the CLI dose's
    // window-independence is the window's compound (1 − k)^T ≈
    // 1 − eta_out·l2_wout. 0.0 folds the factor to 1.0
    // ⇒ the ×1.0 multiplies below are exact — the pre-flag arithmetic,
    // bit-identically. Applied AFTER the update step on every branch; WOUT
    // ONLY (FB, the KP matrix, is NOT decayed). The factor binding avoids
    // the bare `keep` identifier spelling that the NVIDIA-615 drift guard
    // pins out of this file (see gpu_contract's shader_source_drift_guard)
    // — the guard matches a literal spelling, this note is its rationale.
    let decay = clamp(P.eta_out * P.l2_wout, 0.0, 0.5);
    let w_keep = 1.0 - decay;
    if (P.adam == 1u) {
        // 3.2: per-STEP bias corrections from the slot grid (t = this
        // step's dynamic-offset slot).
        let c1 = ADAMC[t_slot()];
        let c2 = ADAMC[t_slot() + 1u];
        let mm = P.adam_beta1 * M_WOUT[g] + (1.0 - P.adam_beta1) * sum;
        let vv = P.adam_beta2 * V_WOUT[g] + (1.0 - P.adam_beta2) * sum * sum;
        M_WOUT[g] = mm;
        V_WOUT[g] = vv;
        let step = P.eta_out * (mm / c1) / (sqrt(vv / c2) + P.adam_eps);
        if (P.kp == 1u) {
            // 3.3: same dw (the Adam-path step) and same decay for BOTH
            // matrices — the exact Kolen–Pollack mirror (FB index space ==
            // WOUT index space, [k][j] row-major both). NOTE the --l2-wout
            // shrink hits ONLY WOUT: FB is the alignment reservoir and
            // must stay in lockstep with the mirror rule (the kp branch's
            // own `a`, not the L2 dose). With BOTH gates on, WOUT carries
            // the compound (kp mirror a THEN the decay) — the mirror rule
            // itself is untouched.
            let a = 1.0 - P.kp_decay;
            let dw = clamp(step, -CLAMP_DW, CLAMP_DW);
            WOUT[g] = clamp((a * WOUT[g] - dw) * w_keep, -CLAMP_W, CLAMP_W);
            FB[g] = clamp(a * FB[g] - dw, -CLAMP_W, CLAMP_W);
        } else {
            WOUT[g] = clamp((WOUT[g] - clamp(step, -CLAMP_DW, CLAMP_DW)) * w_keep, -CLAMP_W, CLAMP_W);
        }
    } else if (P.kp == 1u) {
        // 3.3 on the legacy (SGD) path: exactly the same dw the legacy
        // WOUT update applies (computed once, applied to both matrices);
        // the decay `a = 1 − kp_decay` pulls both toward their common
        // fixed point (the exact weight-mirror rule). The --l2-wout shrink
        // again hits ONLY WOUT (w_keep == 1.0 when the flag is
        // default-off, making the multiply exact and this branch
        // bit-identical).
        let dw = clamp(P.eta_out * sum, -CLAMP_DW, CLAMP_DW);
        let a = 1.0 - P.kp_decay;
        WOUT[g] = clamp((a * WOUT[g] - dw) * w_keep, -CLAMP_W, CLAMP_W);
        FB[g] = clamp(a * FB[g] - dw, -CLAMP_W, CLAMP_W);
    } else {
        // Legacy path — expression text unchanged (3.2/3.3 OFF ⇒
        // bit-identical; the trailing `* w_keep` is ×(1 − 0) = ×1.0, exact
        // for the default-off L2 dose).
        let dw = clamp(P.eta_out * sum, -CLAMP_DW, CLAMP_DW);
        WOUT[g] = clamp((WOUT[g] - dw) * w_keep, -CLAMP_W, CLAMP_W);
    }
}

@compute @workgroup_size(64)
fn reduce_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
    // NOTE for dispatch: decodes only `k = lane0(gid)` — needs n_out lanes,
    // NOT n_out*batch (the batch dimension is folded into the fixed inner
    // loop, so gpu.rs dispatches exactly n_out lanes; a readout*batch-sized
    // dispatch only over-invokes the guard).
    let k = lane0(gid);
    if (k >= P.n_out) {
        return;
    }
    var sum = 0.0;
    for (var b = 0u; b < P.batch; b = b + 1u) {
        sum = sum + BIASBUF[P.n_out + k * P.batch + b];
    }
    sum = sum / f32(P.batch); // mean over batch: keep effective LR independent of --batch
    if (P.adam == 1u) {
        // 3.2: readout-bias moments live packed in M_IBX (binding 29):
        // m at [k], v at [n_out + k] (see the binding-table block above).
        let c1 = ADAMC[t_slot()];
        let c2 = ADAMC[t_slot() + 1u];
        let mm = P.adam_beta1 * M_IBX[k] + (1.0 - P.adam_beta1) * sum;
        let vv = P.adam_beta2 * M_IBX[P.n_out + k] + (1.0 - P.adam_beta2) * sum * sum;
        M_IBX[k] = mm;
        M_IBX[P.n_out + k] = vv;
        // --eta-bias: the readout bias takes its OWN rate (decoupled from
        // the WOUT dose by --eta-bias; params_of fills it with
        // meta.eta_out when the CLI flag is absent — the pre-flag behaviour
        // is bit-identical because the resolved value equals eta_out there).
        let step = P.eta_bias * (mm / c1) / (sqrt(vv / c2) + P.adam_eps);
        BIASBUF[k] = clamp(BIASBUF[k] - clamp(step, -CLAMP_DW, CLAMP_DW), -CLAMP_W, CLAMP_W);
    } else {
        // Legacy path — expression text unchanged (the only substitution is
        // P.eta_out -> P.eta_bias: params_of pins them equal when
        // --eta-bias is absent, so the pre-flag arithmetic is bit-identical).
        let db = clamp(P.eta_bias * sum, -CLAMP_DW, CLAMP_DW);
        BIASBUF[k] = clamp(BIASBUF[k] - db, -CLAMP_W, CLAMP_W);
    }
}

/// P7 B3: apply the bias gradient — mirror of reduce_apply for the hidden
/// bias (the readout's reduce_bias would also do, but reduce_apply is the
/// HIDDEN-side precedent and carries the hidden η = meta.eta / window, the
/// same learning-rate field `--learn-bias` tunes through; the task pins
/// "same learning-rate field the other learned params use / the eta field
/// the hidden params use — mirror exactly"). Delta = mean over streams of
/// DELBIAS[j,b], update ΔI_bias_j = −eta · delta with the same clamps as
/// every other learned parameter (no atomics; fixed ascending batch order
/// ⇒ bit-reproducible; η_window = P.eta is already divided by the window
/// length host-side in params_of, and the divide-by-f32(P.batch) of
/// reduce_apply keeps effective LR independent of --batch).
///
/// Lane contract: ONE lane per hidden neuron j (`j = lane0(gid)`, guard
/// `j >= n_hidden_total`; dispatched via the engine's dispatch_flat_1d with
/// exactly `hidden_total` lanes, like reduce_bias/loss_delta — the batch is
/// folded into the fixed inner loop, so the update applies exactly once per
/// neuron). Over-dispatch bug fixed: the kernel was historically launched
/// ht×batch lanes (the old update_ibias lane shape, decode `j = g/P.batch`),
/// so B lanes per neuron raced the same IBIAS/Adam-moment read-modify-writes
/// and the update applied up to B× nondeterministically at B > 1 (exactly
/// one owner at B = 1).
@compute @workgroup_size(64)
fn reduce_ibias(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lane0(gid);
    if (j >= P.n_hidden_total) {
        return;
    }
    var sum = 0.0;
    for (var b = 0u; b < P.batch; b = b + 1u) {
        sum = sum + DELBIAS[b * P.n_hidden_total + j];
    }
    sum = sum / f32(P.batch); // mean over batch: keep effective LR independent of --batch
    if (P.adam == 1u) {
        // 3.2: hidden-bias moments live packed in M_IBX (binding 29):
        // m at [2·n_out + j], v at [2·n_out + ht + j] (the second family,
        // after the readout-bias family — see the binding-table block).
        let c1 = ADAMC[t_slot()];
        let c2 = ADAMC[t_slot() + 1u];
        let moff = 2u * P.n_out + j;
        let voff = 2u * P.n_out + P.n_hidden_total + j;
        let mm = P.adam_beta1 * M_IBX[moff] + (1.0 - P.adam_beta1) * sum;
        let vv = P.adam_beta2 * M_IBX[voff] + (1.0 - P.adam_beta2) * sum * sum;
        M_IBX[moff] = mm;
        M_IBX[voff] = vv;
        let step = P.eta * (mm / c1) / (sqrt(vv / c2) + P.adam_eps);
        IBIAS[j] = clamp(IBIAS[j] - clamp(step, -CLAMP_DW, CLAMP_DW), -CLAMP_W, CLAMP_W);
    } else {
        // Legacy path — expression text unchanged.
        let db = clamp(P.eta * sum, -CLAMP_DW, CLAMP_DW);
        IBIAS[j] = clamp(IBIAS[j] - db, -CLAMP_W, CLAMP_W);
    }
}

// ============================ Part 2 (2.1): TEST-ONLY dense reference entries
//
// `deliver_dense` / `readout_dense` are VERBATIM copies of the pre-2.1
// UN-guarded accumulation loops of `deliver` / `readout` (same expression
// text, same ascending order, no z skip, no new bools). They exist solely
// for the T23 bit-identity pin: the test rig compiles THIS module and binds
// the skip kernels AND these dense references into its own pipelines, then
// requires raw-buffer-bit equality between the two paths on mixed-z,
// all-silent and all-firing fixtures (part2_design.md §B.5).
//
// They are deliberately NOT wired into gpu.rs::Pipelines — production keeps
// the single guarded path; these entries only ever run from test rigs (zero
// production dispatches, zero new buffers, zero dispatch changes). The
// dense bodies must NEVER carry the `if (zc` skip guard (drift-guarded by
// the shader_source_drift_guard test) and they must stay byte-identical to
// the guarded kernels' inner expressions so any future FMA-contraction
// change affects both paths identically (T23's pin then still compares
// like-for-like).

/// TEST-ONLY dense copy of `deliver` (pre-2.1 loop, no spike-skip guard).
@compute @workgroup_size(64)
fn deliver_dense(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layer = gid.z;
    if (layer >= P.layer_count) {
        return;
    }
    let info = HTBL[layer];
    let i = gid.x;
    if (i >= info.y) {
        return;
    }
    let b = gid.y;
    var acc = 0.0;
    for (var k = 0u; k < P.n_blocks; k = k + 1u) {
        let bt0 = BLOCKTBL[k * 2u];
        let bt1 = BLOCKTBL[k * 2u + 1u];
        let kind = bt0.x;
        if (kind < 1u || kind > 3u) {
            continue;
        }
        if (bt0.z != layer) {
            continue;
        }
        if (i >= bt1.x) {
            continue;
        }
        if (bt0.y >= P.layer_count) {
            continue;
        }
        let src_off = HTBL[bt0.y].x;
        let cols = bt0.w;
        let wo = bt1.y;
        for (var c = 0u; c < cols; c = c + 1u) {
            acc = acc + W[wo + i * cols + c] * NEUR[state(src_off + c, b)].z;
        }
    }
    let dst = state(info.x + i, b);
    CUR[dst] = CUR[dst] + acc;
}

/// TEST-ONLY dense copy of `readout` (pre-2.1 loop, no spike-skip guard).
@compute @workgroup_size(64)
fn readout_dense(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let n = P.n_out * P.batch;
    if (g >= n) {
        return;
    }
    let k = g / P.batch;
    let b = g % P.batch;
    var acc = 0.0;
    for (var j = 0u; j < P.n_hidden_total; j = j + 1u) {
        acc = acc + WOUT[k * P.n_hidden_total + j] * NEUR[state(j, b)].z;
    }
    acc = acc + BIASBUF[k];
    let yidx = b * P.n_out + k;
    Y[yidx] = P.kappa * Y[yidx] + acc;
}
// ============================ end TEST-ONLY dense reference entries ============================
