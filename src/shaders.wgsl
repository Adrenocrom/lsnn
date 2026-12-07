// lsnn — P2 GPU kernels (WGSL, single file, include_str!-ed by src/gpu.rs).
//
// Bind group 0 (compute only; dynamic-offset entries 2 and 3, per-step offset
// = t * 256 B, slot stride 256 B):
//   0  uniform ParamsStatic (64 B)
//   2  LOSS     rw f32, slot = [batch] loss values
//   3  STEPDATA rw u32, slot = [batch cur_byte][batch target] (no target = 0xFFFF)
//   4  BETA     ro f32 per hidden neuron (alpha mask: beta_j or 0)
//   5  W        rw f32 packed block order (row-major rows×cols inside each block)
//   6  DELW     rw f32 per batch × synapse (W-packed)
//   7  EPSA     rw f32 per batch × synapse (persistent adaptive state)
//   8  LJ       rw f32 per hidden neuron × batch (learning signal C_j)
//   9  DELTA    rw f32 n_out × batch
//   10 Y        rw f32 n_out × batch (persistent readout integrator)
//   11 WOUT     rw f32 n_out × hidden_total ([k][j]; presyn in packed hidden order)
//   12 DELWOUT  rw f32 per batch × out-syn
//   13 BIASBUF  rw f32 [n_out bias][n_out × batch delbias]
//   14 BLOCKTBL ro vec4u ×2 per block ([kind, src, dst, cols],[rows, w_off, 0,0])
//   15 LAYPAR   ro vec4f per hidden layer [alpha, rho, v_th(=1), gamma_pd]
//   16 CUR      rw f32 per hidden neuron × batch (per-step accumulator)
//   17 FB       ro f32 [n_out × hidden_total] ([k][j] feedback, row-major)
//   18 X1IN     rw f32 n_in × batch (persistent input traces)
//   19 NEUR     rw array<Neur> (32 B: v,a,x1,z,psi,rate,refr,pad) per unit × batch
//   20 HTBL     ro vec4u per hidden layer [neuron_off, size, 0, 0]
//
// Per-unit/per-batch buffers are batch-major: index = b * n + unit;
// DELW/EPSA/DELWOUT are b * syn + s. One owner per address per pass, no
// atomics, fixed iteration order everywhere, so identical command streams are
// bitwise reproducible.
//
// Step t pass order: zero_current → deliver_input → deliver → integrate →
// readout → loss_delta → [learn_signal → trace_input → update_input →
// update_eprop → update_out] → traces → [reduce_apply → reduce_out →
// reduce_bias]. Each entry point gets its own compute pass (ordering).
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

const CLAMP_DW: f32 = 0.05;
const CLAMP_W: f32 = 8.0;
// Flat-dispatch chunk: 65535 workgroups × 64 lanes; stride used to decode
// gid.y chunks in kernels driven over large linear ranges.
const CHUNK: u32 = 4194240u;

struct ParamsStatic {
    n_in: u32,
    n_out: u32,
    batch: u32,
    n_blocks: u32,
    n_hidden_total: u32,
    layer_count: u32,
    refrac_steps: u32,
    // Membrane leak kappa_m = alpha (exp(-dt/tau_m)); the readout eligibilities
    // must decay with the presyn membrane trace, not the (separate) readout
    // integrator leak `kappa` (v2 review fix; see update_out docs).
    kappa_m: f32,
    eta: f32,
    eta_out: f32,
    lambda_reg: f32,
    r_target: f32,
    alpha_r: f32,
    c_r: f32,
    dt_ms: f32,
    kappa: f32,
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
@group(0) @binding(6) var<storage, read_write> DELW: array<f32>;
@group(0) @binding(7) var<storage, read_write> EPSA: array<f32>;
@group(0) @binding(8) var<storage, read_write> LJ: array<f32>;
@group(0) @binding(9) var<storage, read_write> DELTA: array<f32>;
@group(0) @binding(10) var<storage, read_write> Y: array<f32>;
@group(0) @binding(11) var<storage, read_write> WOUT: array<f32>;
@group(0) @binding(12) var<storage, read_write> DELWOUT: array<f32>;
@group(0) @binding(13) var<storage, read_write> BIASBUF: array<f32>;
@group(0) @binding(14) var<storage, read> BLOCKTBL: array<vec4u>;
@group(0) @binding(15) var<storage, read> LAYPAR: array<vec4f>;
@group(0) @binding(16) var<storage, read_write> CUR: array<f32>;
@group(0) @binding(17) var<storage, read> FB: array<f32>;
@group(0) @binding(18) var<storage, read_write> X1IN: array<f32>;
@group(0) @binding(19) var<storage, read_write> NEUR: array<Neur>;
@group(0) @binding(20) var<storage, read> HTBL: array<vec4u>;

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

fn cur_of(b: u32) -> u32 {
    return STEPDATA[b];
}

fn tgt_of(b: u32) -> u32 {
    return STEPDATA[P.batch + b];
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
            acc = acc + W[wo + i * cols + c] * NEUR[state(src_off + c, b)].z;
        }
    }
    let dst = state(info.x + i, b);
    CUR[dst] = CUR[dst] + acc;
}

// ------------------------------------------------------------ P1: integrate

/// LIF/ALIF integration including subtractive reset, tentative pseudo-
/// derivative (respecting the PRE-step refractory state) and rate EMA.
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
    let par = LAYPAR[layer];
    let alpha = par.x;
    let rho = par.y;
    let vth = par.z;
    let gamma = par.w;
    let idx = state(info.x + j, b);
    let neu = NEUR[idx];
    let beta = BETA[info.x + j];
    let a_old = neu.a;
    let v0 = alpha * neu.v + CUR[idx];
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

/// Leaky readout integrator over ALL hidden presyn (the dense WOUT matrix
/// covers ReadoutMain + ReadoutSkip columns jointly).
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
        acc = acc + WOUT[k * P.n_hidden_total + j] * NEUR[state(j, b)].z;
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

/// Kind-0 three-factor rule: DELW[b][s] = LJ_j * psi_j * X1IN[i] (post-update
/// trace; delay 0 ⇒ no eps_a term; postsyn layer-0 rows).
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
    DELW[b * syn_total() + bt1.y + s] = lj * psi * x1;
}

// -------------------------------------- P5: hidden-block eligibilities (e-prop)

/// e-prop for Recurrent/FeedForward/Feedback (kinds 1..3), delay-1 indexing:
///   e  = psi_j * (x1_pre(i) − beta_j * eps_a_prev)   (β=0 ⇒ psi*x1)
///   eps_a ← (rho_j − psi_j*beta_j) * eps_a_prev + psi_j * x1_pre(i)
/// with postsyn rho_j/beta_j; DELW[b][s] = LJ_j * e. The synapse range is the
/// contiguous W span from block 1 up to the ReadoutMain block; the matching
/// block is found by scanning BLOCKTBL in canonical order (fixed order ⇒
/// deterministic). Runs BEFORE `traces` so NEUR.x1 is still x1^{t-1}.
@compute @workgroup_size(64)
fn update_eprop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let mstart = BLOCKTBL[3].y;
    let mend = BLOCKTBL[(P.n_blocks - 2u) * 2u + 1u].y;
    let n = (mend - mstart) * P.batch;
    if (g >= n) {
        return;
    }
    let s = mstart + g / P.batch;
    let b = g % P.batch;
    var sel0 = vec4u(0u);
    var sel1 = vec4u(0u);
    var hit = 0u;
    for (var k = 0u; k < P.n_blocks; k = k + 1u) {
        let bt0 = BLOCKTBL[k * 2u];
        let bt1 = BLOCKTBL[k * 2u + 1u];
        if (bt0.x >= 1u && bt0.x <= 3u) {
            let lo = bt1.y;
            let hi = lo + bt0.w * bt1.x;
            if (s >= lo && s < hi) {
                sel0 = bt0;
                sel1 = bt1;
                hit = 1u;
            }
        }
    }
    if (hit == 0u || sel0.z >= P.layer_count || sel0.y >= P.layer_count) {
        return;
    }
    let cols = sel0.w;
    let within = s - sel1.y;
    let j = within / cols;
    let i = within % cols;
    let post = HTBL[sel0.z].x + j;
    let pre = HTBL[sel0.y].x + i;
    let nb = NEUR[state(post, b)];
    // P4 fix: eligibility is the PRESYN trace (Eq. 22–25: e = ψ_j(x̄_i − β_j·ε_a));
    // a earlier revision read the postsyn NEUR.x1 here, which made every
    // synapse onto a neuron share one eligibility and destroyed the e-prop
    // gradient for hidden blocks.
    let pre_n = NEUR[state(pre, b)];
    let beta_j = BETA[post];
    let rho_j = LAYPAR[sel0.z].y;
    let sn = syn_total();
    let eps_prev = EPSA[b * sn + s];
    let e = nb.psi * (pre_n.x1 - beta_j * eps_prev);
    EPSA[b * sn + s] = (rho_j - nb.psi * beta_j) * eps_prev + nb.psi * pre_n.x1;
    DELW[b * sn + s] = LJ[b * P.n_hidden_total + post] * e;
}

// --------------------------------------------------- P6: readout eligibilities

/// DELWOUT[b][k*ht+j] = δ_k * e_out_j and delbias[k,b] = δ_k. The readout
/// eligibility is the κ_M-leaky presyn trace INCLUDING the current spike:
///   e_out^t = κ_m·e_out^{t-1} + z^t   (exact e-prop readout form z̄ = exp-leaky EMA of z)
/// Since gpu.rs feeds κ_m ≡ α = exp(-dt/τ_m) (membrane leak, ParamsStatic
/// kappa_m — NOT the readout integrator's κ; v2 review fix) and this kernel
/// runs BEFORE `traces` (x1 still x1^{t-1}), κ_m·x1^{t-1} + z^t equals the
/// post-update presyn trace x1^t EXACTLY for ANY τ_m — not just the τ_m =
/// τ_out = 20 ms coincidence the previous shared-P.kappa version relied on.
/// (That version's κ·x1^{t-1} + z^t omitted the correct leak and taught a
/// shifted mapping whenever τ_m ≠ τ_out.) Runs BEFORE `traces` (x1 still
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

// ------------------------------------------------------------ P7: spike traces

/// NEUR.x1 ← alpha(layer membrane) * x1 + z (per hidden layer via gid.z).
/// Also seeds EPSA's input-block slot 0 (see update_input) so the persistent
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
    if (layer == 0u && j == 0u && b == 0u) {
        EPSA[b * syn_total()] = 0.0;
    }
}

// ----------------------------------------------------------- P8: reduce/apply

/// Deterministic per-batch reduction (fixed ascending batch order) applied to
/// the packed weights: W −= clamp(eta * mean_b DELW, ±0.05), |W| clamped to 8
/// (the mean keeps the effective learning rate independent of --batch; the
/// window-mean eta is normalized by window length only, per-gpu.rs-params_of).
@compute @workgroup_size(64)
fn reduce_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = lane0(gid);
    let syn = syn_total();
    if (g >= syn) {
        return;
    }
    var sum = 0.0;
    for (var b = 0u; b < P.batch; b = b + 1u) {
        sum = sum + DELW[b * syn + g];
    }
    sum = sum / f32(P.batch); // mean over batch: keep effective LR independent of --batch
    let dw = clamp(P.eta * sum, -CLAMP_DW, CLAMP_DW);
    W[g] = clamp(W[g] - dw, -CLAMP_W, CLAMP_W);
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
    let dw = clamp(P.eta_out * sum, -CLAMP_DW, CLAMP_DW);
    WOUT[g] = clamp(WOUT[g] - dw, -CLAMP_W, CLAMP_W);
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
    let db = clamp(P.eta_out * sum, -CLAMP_DW, CLAMP_DW);
    BIASBUF[k] = clamp(BIASBUF[k] - db, -CLAMP_W, CLAMP_W);
}
