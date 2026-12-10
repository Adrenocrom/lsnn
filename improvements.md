Here are the highest-impact upgrades that would break through the current VRAM and throughput bottlenecks:

1. Memory & VRAM Optimizations (Scaling Model Size)

Before A.2 (fixed 2026-12-09, see the DONE note below), memory exploded because DELW (accumulated weight gradients) and EPSA (adaptive eligibility traces) were stored as dense f32 buffers per batch stream (batch × synapses × 8 bytes).

> **DONE (A.2.1 + A.2.2, implemented 2026-12-09):** DELW is fused into one
> SHARED fixed-point integer-atomic buffer (4 B/synapse total, scale 2^23)
> and EPSA is stored as packed f16 pairs (2 B/synapse per stream) — the
> per-stream eligibility memory drops from synapses×8 B to synapses×2 B,
> and the DELW term no longer scales with the batch at all (≈75% cut on
> the per-stream term, as projected). Section 1's remaining bullets
> (low-rank factorization, sparsity) are still open.
• Fuse or Drop DELW Per Stream: Right now, every batch stream maintains its own DELW buffer, which is reduced across streams at the end of a window. Instead, streams can atomically accumulate directly into a single shared DELW buffer (or use f16 / bf16 precision for DELW and EPSA). Cutting DELW out of the per-stream allocation and switching EPSA to f16 reduces per-stream memory by 75%, letting you fit 4× wider layers or 4× larger batches in the same VRAM.
• Low-Rank / Rank-1 Eligibility Factorization: Standard e-prop eligibility traces are outer products of presynaptic spike traces (\(\={x}_{i}\)) and postsynaptic pseudo-derivatives (\(\psi _{j}\)). Instead of maintaining dense N × N synapse matrices per stream for EPSA, you can approximate the adaptive trace using neuron-level vectors (O(N) instead of O(N²)), completely eliminating the quadratic VRAM bottleneck.
• Sparse Connectivity (Block-Sparse or Top-K): Dense all-to-all recurrence (2048 × 2048) wastes massive compute and VRAM. Introducing 80–90% fixed structural sparsity (e.g., CSR or block-sparse matrices, which also mirrors biological brains) cuts both memory and shader FLOPs by 5–10× while allowing layer widths of 8,192+ neurons.

2. Compute & Shader Throughput (Increasing Bytes/Sec)

At ~13 windows/s (window = 32), the GPU is likely bottlenecked by memory bandwidth and shader dispatch overhead rather than raw arithmetic.

> **DONE (2.1 + 2.3, implemented & adversarially reviewed 2026-12-09; 2.2 declined by evidence):** the
> `deliver` and `readout` kernels skip zero-spike contributions (`if (zc != 0.0)` guard; bit-exact
> because z is exactly 0.0/1.0 and accumulation order is untouched, pinned bit-for-bit against
> test-only `deliver_dense`/`readout_dense` references by T23/T24) — learn throughput 0.562 → 0.635–0.639
> windows/s (+13–13.7%, [1024,2048] B=32 debug rig). Active-spike lists were REJECTED: deterministic
> compaction needs a host sync that breaks the no-in-window-sync contract for <5% extra win.
> Subgroup / shared-memory tiling (2.2) was DECLINED on evidence: one-lane-one-row matvecs have no
> cross-lane weight reuse, reductions are order-pinned (T14/T15), and subgroup reductions would change
> float accumulation order. `--steps-per-byte K` (2.3; K ∈ 1..=16 and ≤ window, default 1 = bit-identical
> legacy) holds each input byte for K simulation steps: intermediate steps are FROZEN (never learn —
> stale-DELTA hazard), learning is scored only at group boundaries on next-byte targets. K=3 costs
> ~10% throughput at 3× the simulation depth (0.569 windows/s; ⅔ of steps skip update_eprop).
> The adversarial review (part2_review.md) BLOCKed one critical caller bug — run/chat learn feeds
> trained on the fed byte (self-prediction) instead of the next byte, including default K=1 — fixed and
> pinned (T27, with a negative detectability pin), plus a train.rs burn-in mask leak found by the
> demanded new coverage (fixed, pinned T28); engine validation guards pinned by T29.
> Tests: 225 green twice (T23–T29 new). Details: part2_design.md, part2_review.md.
• Event-Driven (Spike-Sparse) MatMul: Spiking neurons are mostly silent (target rate is 10 Hz, meaning at dt = 1 ms, only ~1% of neurons fire per step). Currently, the shader likely performs dense matrix-vector multiplications every step. Implementing an active-spike list so the shader only accumulates columns for neurons where \(z_i = 1\) yields a 10×–50× speedup on the forward pass.
• Subgroup / Shared-Memory Tiling: Optimizing the wgpu compute shaders to use workgroup shared memory (var<workgroup>) and subgroup reductions (enable subgroups; in WGSL) prevents redundant global VRAM reads during recurrent and readout matrix multiplications.
• Multi-Step Simulation per Byte (K steps per token): Feeding 1 byte per 1 ms step gives the recurrent network almost no time to settle or route information between layers. Repeating each input byte for 3–5 simulation steps (or using faster membrane time constants) improves representation quality without needing massively wider layers.

3. Architectural & Data Upgrades (Learning Natural Language)

Even with a faster engine, raw UTF-8 bytes and fixed random feedback struggle on complex text.

> **DONE (3.2 + 3.3, implemented 2026-12-10; 3.1 explicitly skipped by owner
> decision, 2026-12-10):** `--adam` (with `--adam-beta1/beta2/eps`,
> defaults 0.9/0.999/1e-8, default OFF) folds a bias-corrected Adam update
> into the four P8 reduce kernels (packed hidden W, readout WOUT, readout
> bias, hidden bias) over weights-proportional moment buffers only
> (bindings 25/26/27/28/29; NO batch-stream memory). The per-step bias
> corrections c1 = 1−β1^t / c2 = 1−β2^t are host-computed (no pow() in
> WGSL) and uploaded per learn step into a dynamic-offset constant-slot
> grid (binding 24, the LOSS/STEPDATA pattern); the engine counts learn
> steps host-side (`adam_t`: MaskedLearn steps count, Frozen never), so
> the first learn step uses t = 1 ⇒ c = 1 − β (the standard Adam form).
> Both the ±0.05 step clamp and the ±8.0 weight clamp are kept on BOTH
> optimizer paths. Adam moments are engine runtime state — the v4 savefile
> is NOT bumped; every load warm-restarts m = v = 0, t = 0 (documented in
> savefile.rs + README). `--kp` (`--kp-decay`, default 0.001, default OFF)
> turns FB (binding 17, `read` → `read_write`) into a Kolen–Pollack mirror
> of WOUT: reduce_out applies the SAME decay a = 1 − d and the SAME dw to
> both matrices (`WOUT = a·WOUT − dw`, `FB = a·FB − dw`) — both integrate
> the same gradient stream to a common fixed point; cadence = reduce_out's;
> the one-step staleness of learn_signal's LJ (P4 reads the FB written by
> P8 of the previous step) is documented on the kernel and in README. With
> both flags OFF every reduce kernel keeps its legacy expression text —
> bit-identical trajectories (pinned: T30 legacy bit-compat, T33 FB
> bitwise-unchanged-while-off, with the whole pre-existing suite green
> unchanged: T14/T15 batch-mean, T23/T24 spike-skip, T25–T29 K-steps).
> New coverage: T30–T35 (engine/rig contract tests), CLI e2e
> (r_optimizer_flags_e2e_smoke: governance + banner + REPL), parser unit
> tests (p33_*), and the empirical three-arm validation harness
> tests/adam_kp_e2e.rs (sgd vs --adam vs --adam --kp on the abcabc
> fixture, batch_control_e2e protocol — trajectories dumped to
> /tmp/lsnn_adam_kp_data.txt + ./target/adam_kp_mirrors). Fix wave
> (2026-12-10, per part3_review.md ACCEPT-WITH-FIXES): the 4 GiB
> pre-flight guard now counts the six ALWAYS-allocated optimizer buffers
> (T26 re-pinned on its guard fixture — true batch breakeven moved from
> B = 23 to B = 18, the Adam constant is 675,400,704 B there); the
> `--adam*`/`--kp*` help rows say "(train, run, chat)"; `adam_t`
> saturates at u32::MAX (the bias corrections → 1.0 exactly at the
> plateau, no wrap garbage); the 256 B dynamic-offset alignment is
> construction-asserted; T36 pins that Frozen steps never consume an
> Adam ordinal; suite = 240 green twice (the implementation wave's
> claimed "239/239" was off by one: the observable pre-fix-wave count
> was 238). 3.1 BPE
> tokenizer: NOT implemented, the user explicitly declined it (2026-12-10);
> the 256-byte input/readout width is untouched.

• Subword Tokenization (BPE / Unigram): Replacing the 256-byte input/readout with a compact subword vocabulary (e.g., 4,096 or 8,192 tokens) compresses text length by ~3.5×. This immediately triples your effective training throughput and shortens the temporal horizon the ALIF adaptation (τ_a = 2000 ms) needs to remember across sentences.
• Adaptive Optimizers (Adam / RMSProp): The engine currently uses plain SGD with hard clamping (|ΔW| ≤ 0.05). Adding Adam or signSGD/Lion on the CPU/GPU reduction pass (which only adds memory proportional to model weights, not batch streams) dramatically accelerates convergence on noisy natural language gradients.
• Symmetric or Learned Feedback Alignment (Kolen-Pollack): Fixed random feedback matrices (FB) hit a ceiling in deeper networks. Periodically mirroring WOUT updates into FB (weight mirror / Kolen-Pollack alignment) requires almost zero extra compute and brings e-prop gradient quality much closer to true Backpropagation Through Time (BPTT).

Recommended Upgrade Path

If you plan to fork and modify this repo, start with these three changes in order:
1. Switch EPSA to f16 and fuse DELW across batch streams (immediate 4× VRAM reduction).
2. Skip zero-spike rows in the recurrent shader (biggest immediate speedup for sparse 10 Hz firing).
3. Replace byte I/O with a 4k BPE tokenizer (makes natural language learnable within a realistic context window).
Would you like to dive into the WGSL shader modifications needed for spike-sparse updates and f16 eligibility traces, or explore how to integrate a BPE tokenizer into the Rust pipeline?
