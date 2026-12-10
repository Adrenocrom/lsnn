# Wave Review (3.2 Adam + 3.3 Kolen–Pollack; 3.1 skipped) — ADVERSARIAL REVIEW

Reviewer: hostile-but-fair senior GPU/systems reviewer. Date: 2026-12-10.
Scope: wave #3.2 (`--adam` bias-corrected Adam in the four P8 reduce kernels) + #3.3 (`--kp` Kolen–Pollack mirror), per the implementing agent's verbatim claims and the supervisor checklist. I am READ-ONLY on source/tests; everything below was re-derived from the current source, the committed diff (`lastdiff.patch`), and one full suite run. Test suite executed exactly once via TestTool(Rust): **238/238 green** — 73 unit + 55 cpu_contract + 90 gpu_contract + 15 cli_e2e + 3 chat_e2e + 1 adam_kp_e2e + 1 batch_control_e2e; both comment-only tmp targets ran 0 tests (batch harness alone 401.98 s, adam_kp 33.6 s). The claimed **"239/239 TWICE" is off by one** against my observable count *and* against the repo's own README (238) — see m4.

---

## VERDICT: **ACCEPT-WITH-FIXES**

The optimizer core is genuinely correct and honestly fenced: I transcribed and verified all four Adam branches (bias-correction timing t-inclusive from a host counter that counts exactly the steps whose learn passes run), the exact same-dw/same-decay KP mirror on both optimizer paths, the 96 B uniform layout field-for-field against WGSL, the ADAMC slot-address/ordinal correspondence, the warm-restart zeroing, and the legacy branch texts (byte-identical per the diff) with unchanged dispatch shapes — empirically corroborated by a 238/238 run including every pre-existing pin (T14/T15/T23/T24/T25–T29). The blockers from the previous wave are all cleared. What keeps this from ACCEPT: (M4) the wave added six always-allocated GPU buffers and ignored its own repo contract (T26's explicit "any new buffer MUST extend the 4 GiB guard formula and this pin"), so the guard now under-reports real allocation by ~0.63 GiB on guard-scale fixtures; (m4) the headline count claim is wrong by one; (m5) `tests/gpu_contract.rs` was not strictly append-only at the shared-rig level and this was not disclosed against the claim; (m6) the help/USAGE mode annotations are factually wrong for chat. All are small, mechanical fixes.

---

## FINDINGS (severity-ranked)

### MAJOR

**M4 — Six new always-allocated GPU buffers (bindings 24–29) were added without extending the 4 GiB memory guard or the T26 pin, violating the repo's own pinned contract.**
`src/gpu.rs:933-986` (Buffers::new allocates `adamc`, `adam_m_w`, `adam_v_w`, `adam_m_wout`, `adam_v_wout`, `adam_bias` **unconditionally** — `Buffers::new` takes no optimizer config, so even all-off legacy runs pay the memory), `src/gpu.rs:1390-1411` (the guard formula remains `DELW + ε·EPSA + DELWOUT` only), `tests/gpu_contract.rs:5057-5060` (T26's "CONTRACT FOR FUTURE WORK: any new buffer MUST (a) extend the 4 GiB guard formula above, and (b) extend THIS test with a pin" — untouched). What I re-derived: on the T26 guard fixture ([2048×7], syn = 80,740,352, osyn = 3,670,016) the Adam planes cost `2·syn·4 + 2·osyn·4 + (2·n_out + 2·ht)·4 + window·256` = 645,922,816 + 29,360,128 + 116,736 + 1,024 = **675,400,704 B ≈ 0.63 GiB, always**. Consequently the T26 breakeven moves: `guard(22) = 4,198,498,304 B` (documented "just under" 2^32) plus the Adam constant = 4,873,899,008 B ≈ **4.54 GiB actual**, and the true batch breakeven with the constant included drops from B=23 to **B≈19**. Consequence: a legal run that the guard certifies as under-budget now allocates past 4 GiB; if device allocation then fails, the user gets `GpuError::Request` (driver-level, at `GpuCtx::new`/pipeline time) instead of the guard's clean pre-device `GpuError::Memory`, and any allocation-failure attribution the guard exists for is gone. Not a correctness bug on sane nets (a real 5060 Ti-class card absorbs it), but it is a contract violation of the repo's own pinned text with a concrete budget consequence. **Test that would catch:** extend T26 (i) with the Adam constant — `guard(b) = syn·4 + b·(ceil(syn/2)·4 + osyn·4) + 2·syn·4 + 2·osyn·4 + (2·n_out + 2·ht)·4 + window·256`, re-derive the breakeven, and pin the new guard message/set; or extend the guard in `gpu.rs` and make T26's hand-derivation fail loudly (its `guard(22)` equality assert is the tripwire).

### MINOR

**m4 — The claimed suite count "239/239 green TWICE" is off by one; the observable count is 238, matching the repo's own README.**
Claim vs code/run: my single full run reports 73 + 55 + 90 + 15 + 3 + 1 + 1 = **238** (per-binary counts in §(g)); `README.md:638` itself states "238 dev-binary tests after 3.2/3.3" and decomposes to exactly the same numbers (73 + 3 + 15 + 55 + 90 + 1 + 1). No test exists that the claim counted but the binary doesn't run (I enumerated `#[test]` per file: src/tests.rs 20 + savefile.rs 38 + topology.rs 10 + rng.rs 5 + cpu_contract 2 + gpu_contract 37 file-level + cli_e2e 15 + chat_e2e 3 + adam_kp_e2e 1 + batch_control_e2e 1). Consequence: a supervisor reconciling claims against `cargo test` output hits an unexplained −1 in the very first check. **Test that would catch:** any claim/README cross-check (the repo's own honesty convention — the README even replaced earlier non-decomposable headline numbers with observable ones; the wave claim regressed that standard).

**m5 — `tests/gpu_contract.rs` is not strictly append-only: the shared T14/T23 rig infrastructure was edited in place, undisclosed against the "append-only" claim.**
Diff hunks (lastdiff.patch:2042-2339): `T14ParamsStatic` extended in place (adam/kp fields + pads), `T14Rig` gained six buffers + `params_buf`/`params_mirror`, the rig bind-group layout/bind-group grew entries 17-type-flip and 24–29, and `run_read`'s `set_bind_group` offsets went `[0,0] → [0,0,0]` (also the T23 rig twin). The existing test *asserts* (T14's formulas, T15's tolerances, T23's bit pins) are untouched — verified by reading the hunks and by all legacy pins staying green — and the edits are functionally FORCED (the reduce kernels now lexically reference bindings 24/25–29; naga requires every resource an entry point references to be present in the pipeline's layout, so the rigs could not compile unchanged). Judged faithful-equivalent in the part2-review n2 sense, but larger in scope, and the wave's own claim ("T30–T35 at EOF", append-only framing) did not disclose it. **Test that would catch:** none possible (hygiene); the remedy is disclosure — the next reviewer diffs only "EOF + T14 rig" in good faith and misses a hostile edit elsewhere in the file.

**m6 — Help/USAGE mode annotations for `--adam*`/`--kp*` say "(train, run)" but chat accepts the whole plane.**
`src/main.rs:118-140` (every new row ends "train, run"), vs `src/main.rs:215-222` (`RUN_FLAGS` contains all six; `const CHAT_FLAGS = RUN_FLAGS` is an alias), `src/main.rs:506-512` (chat dispatch threads `optim` into `ChatCfg`), `src/chat.rs:355/385-401` (chat constructs the engine with it and prints the optimizer banner), and `src/tests.rs:878-893` (p33 asserts chat parses `--adam`). The house convention names chat when the flag is chat-legal (`--steps-per-byte K ... (train, run, chat, generate)`, main.rs:108-114), so the new rows are wrong *and* inconsistent with their own style. `README.md:75/352-357/390` documents the truth. Consequence: a chat user reading `--help` will wrongly conclude the flags exit-2 (or a tester will write a negative assertion that fails). **Test that would catch:** a p2_steps_per_byte-style help-content pin (e.g. `run_help_contains_table` arm asserting the optimizer rows carry "chat", or a `chat --kp on` e2e happy-path beside it).

### NIT

**n4 — `adam_t` is a bare u32 learn-step counter; the CLI caps admit a theoretical wrap, after which `adam_c_pair` would silently misbehave.**
`src/gpu.rs:2566-2587` (`counter += 1` per learn gate; `self.adam_t = counter`), `src/gpu.rs:1849-1852` (`adam_beta1.powi(t as i32)`). Caps: `steps ≤ 10_000_000` × `window ≤ 4096` ⇒ 40.96e9 learn steps > u32::MAX (4.29e9) is representable in the caps; a wrap makes `t as i32` negative ⇒ `powi` returns β^(−|t|) ⇒ c1/c2 ≈ correct-ish to garbage with **no error**. Wall-time-infeasible in practice (≈4e10 simulated steps), so NIT; a saturating counter or a one-line `debug_assert!` / u64 would close it. **Test that would catch:** none realistic (out-of-caps fixture); a unit test on `adam_c_pair(t = u32::MAX)` documenting saturation semantics would pin intent.

**n5 — The 256 B dynamic-offset alignment guarantee is the wgpu default-limits constant, documented but never asserted against the live device.**
`src/gpu.rs:331-334` (the STEP_STRIDE comment cites the alignment), `src/gpu.rs:2035-2043` (offsets `t * STEP_STRIDE`), `src/gpu.rs:536` (`required_limits: adapter.limits()` — adapter limits ⊇ wgpu `Limits::default()` whose `min_storage_buffer_offset_alignment`/`min_uniform_buffer_offset_alignment` are 256, so 256-multiples are always valid). No `debug_assert!(STEP_STRIDE >= device.limits().min_…alignment)` exists. Safe today by spec, unasserted by code. **Test that would catch:** a construction-time debug_assert in `assemble` (or a T14-rig assert) — cheap insurance against a future `Limits` tightening.

**n6 — T30's panic message carries a typo: `"T30 (ii-b): --adm on must move …"` (should be `--adam`).**
`tests/gpu_contract.rs:7654`. Cosmetic; message-only. **Test that would catch:** n/a (grep-pinning messages for spelling is not worth a test; fix in passing).

---

## INVARIANTS RE-DERIVED FROM CODE

### (a) Adam formula & bias-correction timing incl. counter mechanics — VERIFIED

**Transcribed update block (representative kernel `reduce_out`, src/shaders.wgsl:1060-1079):**
```wgsl
    if (P.adam == 1u) {                                    // 1060
        let c1 = ADAMC[t_slot()];                          // 1063
        let c2 = ADAMC[t_slot() + 1u];                     // 1064
        let mm = P.adam_beta1 * M_WOUT[g] + (1.0 - P.adam_beta1) * sum;   // 1065
        let vv = P.adam_beta2 * V_WOUT[g] + (1.0 - P.adam_beta2) * sum * sum; // 1066
        M_WOUT[g] = mm;  V_WOUT[g] = vv;                   // 1067-1068
        let step = P.eta_out * (mm / c1) / (sqrt(vv / c2) + P.adam_eps);  // 1069
        if (P.kp == 1u) { ... } else {
            WOUT[g] = clamp(WOUT[g] - clamp(step, -CLAMP_DW, CLAMP_DW), -CLAMP_W, CLAMP_W); // 1079
```
The four kernels are expression-identical modulo the η field (η vs η_out; 1038/1069/1122/1166) and the buffer decodes: hidden W over `M_W/V_W[g]` (packed-synapse order), readout WOUT over `M_WOUT/V_WOUT[g]`, both bias families packed in `M_IBX` — readout m at `[k]`, v at `[n_out+k]` (1116-1121), hidden m at `[2·n_out+j]`, v at `[2·n_out+ht+j]` (1160-1165), matching the binding-29 layout doc (shaders.wgsl:56-63) and the `adam_bias_len = 2·n_out + 2·ht` allocation (gpu.rs:948-953, 980-985).

**Bias-correction timing.** Host: `adam_c_pair(t) = (1 − β1^t, 1 − β2^t)` with `powi` in f32 (gpu.rs:1849-1852) — NO `pow()` in WGSL (grep confirms: the only exponentials are `exp2` in state math; c1/c2 travel through ADAMC). `encode_window` computes the per-step ordinal as `adam_t + (# learning gates among steps 0..=t)` — the counter INCLUDING the current step: upload loop is `if learn_gates[t] { counter += 1; let (c1,c2) = self.adam_c_pair(counter); slot[0]=c1; slot[1]=c2; slot[2]=0.0; slot[3]=1.0; }` (gpu.rs:2566-2583), then `self.adam_t = counter` (2587). First learn step: `adam_t` starts 0 at construction (gpu.rs:1757-1760) ⇒ counter becomes 1 ⇒ c = 1 − β. Standard Adam (no no-bias-correction shortcut) — re-derived from the text, not the comments.

**(v) demanded check — adam_t increments on MaskedLearn, never on Frozen (exact code):** the gate is `learn_gates[t] = learn && k[t] != StepKind::Frozen` (gpu.rs:2459-2468); the upload increments exactly `if learn_gates[t]` (2569-2571) — MaskedLearn is `!= Frozen` ⇒ counts, Frozen ⇒ never. The DISPATCH is gated by the same vector: `self.encode_step(&mut pass, t, learn_gates[t])` (2602-2607) and `encode_step` runs the reduce block only under its `learn` arg (2130-2157), so a step counts iff its kernels actually run — the counter and the GPU work cannot desynchronize by construction. T32 pins the whole-window case (`e.adam_t() == 2·T` for 8 learn steps, gpu_contract.rs:7928-7934); Frozen non-counting is pinned indirectly by T35's `adam_t` arithmetic (asserts `> 0` after 3 learn windows) and T25's kinded semantics, but see NOT FULLY RE-DERIVABLE: no test drives a Frozen-containing window and asserts adam_t stops exactly at the boundary count.

**Clamps (ix):** BOTH clamps on BOTH paths, in WGSL text: Adam branches use `clamp(W - clamp(step, ±CLAMP_DW), ±CLAMP_W)` at 1039 (W), 1079 (WOUT), 1123 (BIASBUF), 1167 (IBIAS); the KP sub-branches clamp `dw = clamp(step, -CLAMP_DW, CLAMP_DW)` once and apply the weight clamp inside both matrix updates (1075-1077, 1085-1088); `CLAMP_DW = 0.05`, `CLAMP_W = 8.0` (166-167).

### (b) KP mirror — VERIFIED

**(i) Exact WGSL transcription, Adam+KP branch (src/shaders.wgsl:1070-1078):**
```wgsl
        if (P.kp == 1u) {
            // 3.3: same dw (the Adam-path step) and same decay for BOTH
            // matrices — the exact Kolen–Pollack mirror (FB index space ==
            // WOUT index space, [k][j] row-major both).
            let a = 1.0 - P.kp_decay;
            let dw = clamp(step, -CLAMP_DW, CLAMP_DW);
            WOUT[g] = clamp(a * WOUT[g] - dw, -CLAMP_W, CLAMP_W);
            FB[g] = clamp(a * FB[g] - dw, -CLAMP_W, CLAMP_W);
        } else {
            WOUT[g] = clamp(WOUT[g] - clamp(step, -CLAMP_DW, CLAMP_DW), -CLAMP_W, CLAMP_W);
        }
```
**(viii) KP-on-SGD branch (1081-1090):** `} else if (P.kp == 1u) { let dw = clamp(P.eta_out * sum, -CLAMP_DW, CLAMP_DW); let a = 1.0 - P.kp_decay; WOUT[g] = clamp(a * WOUT[g] - dw, -CLAMP_W, CLAMP_W); FB[g] = clamp(a * FB[g] - dw, -CLAMP_W, CLAMP_W); }` — `dw` is computed ONCE and applied to both; the decay `a = 1 − d` applies to both. **`--kp` without `--adam` works:** no CLI or engine coupling anywhere (parse arms independent, main.rs:788-812; `OptimCfg::validate` checks them separately, gpu.rs:1183-1204; dispatch passes both independently, main.rs:436-443/506-512), and T34 drives exactly this branch on the rig with `params.adam = 0; params.kp = 1` (gpu_contract.rs:8000-8003) plus an a=1.0 bit-exact same-dw arm (8044-8077). **Same-dw claim:** true in both branches (single `dw`/`step` applied to both slots, identical clamp wrapper). FB index space == WOUT index space (`[k][j]` row-major, `readout × hidden_total` — savefile section 3 shape, savefile.rs:22/108; FB writes exist ONLY in these two branches, grep: lines 727 (read, P4), 1077, 1089). **Staleness:** P4 `learn_signal` reads `FB[k·ht+j]·δ` (717-729) BEFORE P8 reduce_out writes FB (pass order doc 97-101 + `encode_step`'s P4-then-reduce structure, gpu.rs:2105/2136-2157) ⇒ step t's LJ sees learn step t−1's FB — documented on the kernel (shaders.wgsl:121-124) and README (296-298, 761-762). **Cadence:** exactly reduce_out's (inside its branches; MaskedLearn/burn-in steps included, which README 292-293 honestly flags as "the rate-regularizer dw is legitimate").

### (c) Uniform struct layout — VERIFIED (byte-offset table)

Legacy prefix (both declarations identical order): `n_in`0, `n_out`4, `batch`8, `n_blocks`12, `n_hidden_total`16, `layer_count`20, `refrac_steps`24, `kappa_m`28, `eta`32, `eta_out`36, `lambda_reg`40, `r_target`44, `alpha_r`48, `c_r`52, `dt_ms`56, `kappa`60.

| field | WGSL offset (src/shaders.wgsl:310-345) | Rust offset (`#[repr(C)]`, src/gpu.rs:398-447) | type |
|---|---|---|---|
| adam | 64 | 64 | u32 |
| adam_beta1 | 68 | 68 | f32 |
| adam_beta2 | 72 | 72 | f32 |
| adam_eps | 76 | 76 | f32 |
| kp | 80 | 80 | u32 |
| kp_decay | 84 | 84 | f32 |
| adam_pad0 | 88 | 88 | u32 (never read; uploaded 0) |
| adam_pad1 | 92 | 92 | u32 (never read; uploaded 0) |
| **total** | **96** | **96** | — |

Padding correctness: all members are 4-aligned scalars ⇒ uniform address space adds no interior padding; WGSL rounds the struct to a 16-multiple ⇒ 96 ✓ (the two pad words make the last member end exactly at 96 — no waste, no shortfall). `BGL::uniform(0, false, 96)` (min_binding_size, gpu.rs:1560-1563) == buffer size == `bytes_of(&params)` (1522-1527) == WGSL roundUp(16) ⇒ binding-valid. Field order Rust↔WGSL verified token-for-token (including adam_* placement after `kappa`); behavioral field-order pins: T31 (adam=1/beta1=0.9/beta2=0.999/eps=1e-8 with distinct-β one-step formula + β=0 bit-exact arm, gpu_contract.rs:7714-7831) and T34 (kp=1/kp_decay=0.0125, a=0.9875 arm + a=1.0 bit arm, 7999-8077) — every plausible swap of the six fields produces non-1 values where 1/0 are required and fails one of those arms. The T14 rig mirror carries the same 8 fields in the same order (gpu_contract.rs:455-467).

Dynamic-offset mechanics: `STEP_STRIDE = 256` (gpu.rs:331-334, with the alignment rationale), ADAMC bound via `dyn_buf(24, &bufs.adamc)` with a fixed 256 B window (696-709, 1706-1712); `encode_step` supplies `offsets = [t·256, t·256, t·256]` in BINDING-ORDER (2 LOSS, 3 STEPDATA, 24 ADAMC; 2035-2043). **(vi) demanded answer — the alignment guarantee source is the 256 constant**, i.e. STEP_STRIDE == 256 == wgpu `Limits::default()` minimum dynamic-offset alignments; it is *not* re-checked against `device.limits()` at runtime (see n5) but `required_limits: adapter.limits()` (536) can only widen limits, so 256-multiples are valid on every conformant backend. ADAMC is `window·256` B (950-958) ⇒ per-call uploads of `steps·256 ≤ window·256` stay in bounds.

**(x) demanded check — slot index vs offset:** the upload writes chunk `t` (position in the call) = address slot t; the reduce dispatch reads dynamic offset `t·256` = the same address slot; the ordinal travels as CONTENT (`counter`, incremented per learn gate), never as address. Verified end-to-end: T32 reads `adamc[tt·slot_words]` == `1 − 0.9^(tt+1)` per slot of a full 4-step learn window (7873-7890); T31 pins the rig's slot-0 content [c1, c2, 0, 1] (7712-7726) against the kernel reading elements 0/1 of the bound 256 B view.

### (d) Bit-compat when OFF — VERIFIED

Per-kernel legacy text: the diff (lastdiff.patch:1555-1690) shows each legacy branch preserved **verbatim** inside a new `else` (`let dw = clamp(P.eta * mean, …); W[g] = clamp(W[g] - dw, …)` etc., shaders.wgsl 1041-1043, 1093-1094, 1125-1127, 1169-1171); the legacy expressions were not re-associated, extended, or reordered — the surrounding if/else cannot change the legacy branch's own arithmetic. Dispatch shapes: no reduce dispatch changed (gpu.rs:2130-2157 — `reduce_out` still `flat(n_out·ht)`, `reduce_bias` still `dispatch_flat_1d(readout)`, `reduce_ibias` still `flat(ht)`; T26 (iii) still counts 19 `@workgroup_size(64)` entries and passes). When OFF: no kernel reads/writes bindings 24–29 (legacy branches reference none), no ADAMC upload occurs (`if self.adam`, gpu.rs:2559), the moments stay at their construction zeros, and adam_t stays 0 (nothing observable mutates). Empirical: T30 (i) two OFF engines bit-identical across all learned families + (ii-a) OFF-run FB == init FB bitwise (non-vacuity via (ii-b)/(ii-c): Adam-ON and KP-ON twins diverge); T33 FB unchanged across learn+frozen+reset with WOUT-moved non-vacuity; and the *whole legacy suite* (T14/T15 batch-mean, T23/T24 spike-skip, T25–T29) green in my run with its formulas unedited. T30/T33 non-vacuity: real (they contain divergent-twin asserts and a WOUT-moved assert). Honest caveat: "bit-identical to the **pre-3.2 engine**" is established by textual identity + unchanged dispatch + the pre-existing pins, not by a direct pre/post binary bit-pin (see NOT FULLY RE-DERIVABLE).

### (e) Counter/zeroing lifecycle — VERIFIED

Construction: `mk` zero-fills all six buffers (gpu.rs:933-986) and `adam_t: 0` (1756-1760) ⇒ cold state. Per-call: `encode_window` uploads slots and advances adam_t (2566-2587), before the submit (queue ordering, same guarantee STEPDATA/NOISE rely on). `upload_model`: re-uploads the fresh params uniform and queues zeros over all four moment buffers + `adam_bias`, sets `self.adam_t = 0` (2943-2957, 2976-3007) — even when OFF (harmless; never read). Save/load: the v4 file carries no Adam state (no section added; VERSION stays 4) ⇒ a load is construction-with-loaded-model ⇒ m=v=0, t=0 **(vii)**: T35 precondition-checks M_W/M_WOUT nonzero and adam_t>0 before the save (8145-8156), does a REAL `Model::save`/`Model::load` file round-trip (8157-8174), then asserts **all five** moment families read back all-zero AND `adam_t == 0` on the loaded engine (8188-8211) — behavioral state assertions, not file-byte checks. The round-trip of the KP pair itself is pinned (mid.wout/mid.fb bits == loaded, 8185-8188). `reset_state` deliberately does not touch the Adam state (parameter-vs-scratch policy consistent with IBIAS).

### (f) CLI governance — VERIFIED

All five sets extended and cross-pinned: TRAIN_FLAGS (main.rs:207-213), RUN_FLAGS (215-219), `const CHAT_FLAGS = RUN_FLAGS` alias (222, ptr::eq-pinned in src/tests.rs:313-321), GEN_FLAGS untouched (223-226 — generate rejects all six, pinned p33 + r smoke (i) exit-2 with the accepted-list message), KNOWN_FLAGS (228-236). Parse arms: `--adam`/`--kp` boolean on|off with the `--learn-bias` message shape (788-812), hyperparameters via `num_f32` (798-800, 812). Single-pass validation: β ∈ [0,1), eps finite > 0, decay ∈ [0,1) in `validate_flags` (main.rs:944-971) with the exact house messages (pinned verbatim by p33 parse tests, src/tests.rs:832-850, and by r smoke exit-2 arms); engine-side defense-in-depth mirror `OptimCfg::validate` (gpu.rs:1183-1204) with distinct wording. Banner: train (`optimizer: adam(β1 …, β2 …, eps …) kp(…) (adam warm-restarts m=v=0 on load/save/load)`, train.rs:305-322), run (run.rs:319-337), chat (chat.rs:385-401); `sgd` printed when off — pinned per-arm by the three-arm harness. Help/USAGE rows added (main.rs:115-140) — but the mode annotations are wrong for chat (m6). Defaults OFF everywhere: Flags::default (685-690), OptimCfg::default (1167-1176), 6-arg `from_model` → default (1342-1357), gen.rs:85 rides the legacy constructor. Verified end-to-end by r_optimizer_flags_e2e_smoke (governance exit-2s, banner naming, train+run happy paths, /save presence).

### (g) Harness + test-count reconciliation — VERIFIED (m4 stands)

Counts per file, re-enumerated from `#[test]`/`#[tokio::test]` greps and confirmed by the actual run output:

| target | file-level tests | textual #[path] modules | run total |
|---|---|---|---|
| unit (src/main.rs → `mod tests`) | src/tests.rs 20 + savefile.rs 38 + topology.rs 10 + rng.rs 5 | — | **73** |
| cpu_contract.rs | 2 | rng+savefile+topology (53) | **55** |
| gpu_contract.rs | 37 (incl. T30–T35 at 7595–8125) | rng+savefile+topology+gpu (53) | **90** |
| cli_e2e.rs | 15 (incl. r at 727, q at 1224) | — | **15** |
| chat_e2e.rs | 3 | — | **3** |
| adam_kp_e2e.rs | 1 | — | **1** |
| batch_control_e2e.rs | 1 | — | **1** |
| tmp_bench_part2.rs / baseline_probe_tmp.rs | 0 (comment-only) | — | **0** |
| **total** | | | **238** |

Claim "239/239 TWICE": the 238 total matches the repo's own README decomposition (README.md:658) — the claim is +1 (m4). The claims that DO reconcile exactly: T30–T35 exist at EOF (7493-8213, appended after T29's block; the only edits above 7493 are the forced rig hunks — m5); `r_optimizer_flags_e2e_smoke` exists and is green; p33_* = exactly 2 parser tests; adam_kp_e2e = 1 harness, three strictly-sequential arms (`sgd`/`adam`/`adam-kp`, identical arg vectors except the optimizer flags, adam_kp_e2e.rs:233-241), banner-honesty asserts, machine-readable dump verified via its ./target mirror (`target/adam_kp_mirrors/data.txt` exists and contains all 3 arms' full 400-window checkpoints + the verdict block: `final_acc_diff +0.0000` both arms ≥ −0.02; first_cross_0.9 = 75 / 200 / 75, matching README's measured narrative verbatim); batch_control protocol honestly reused (log parser, `/tmp` canonical artifacts, `./target` mirrors because of the sandbox); the loose "final_acc ≥ sgd − 0.02 AND tail_mean ≥ sgd − 0.02" contract is exactly what's asserted (373-391) — the harness statefully discloses that adam's LOSS at 400 windows is visibly worse (0.934 vs sgd 0.455 final, adam-kp plateau ~1.05 at acc 1.0) while the pinned metric (accuracy) saturates — honest reporting, no overclaim.

### (h) Contract safety — VERIFIED with two exceptions recorded

`src/savefile.rs`: the ONLY hunk (lastdiff.patch:1401-1424) is 13 added `//!` documentation lines; VERSION stays 4, sections/Meta/loader logic untouched (grep: no functional change; savefile's 38 own unit tests + v4 roundtrip pins green). Warm restart documented there (savefile.rs:53-64) and in README (253-276, 539-550, 759-762) ✓. Comment-only tmp targets: verified by inspection (36-line EOF marker in tmp_bench_part2.rs; baseline_probe_tmp.rs all comments) and by the run ("running 0 tests" twice) ✓. `tests/gpu_contract.rs` append-only: **letter-violated at the rig level** (m5), assert-level clean; the appended region 7493-EOF contains only T30–T35 + their fixtures ✓ (diff confirms no existing assert touched). No new entry points / workgroup buffers: no `var<workgroup>` (T26 (ii) pin green), 19 `@compute @workgroup_size(64)` entries unchanged (T26 (iii) green). 4 GiB guard: formula untouched (as claimed) — **but not extended** for the new buffers (M4). Cargo.lock: not in the diff at all this time ✓ (previous wave's n3 does not recur). The previous wave's BLOCK fixes remain in place: T27/T28/T29 and `q_run_k3_empty_line_does_not_error` all green in my run.

---

## REGRESSION FENCE

| invariant | protecting tests |
|---|---|
| Adam first-step formula (t=1, m=v=0 cold) | T31 (β=0 bit-exact arm + ≤2 ulp default-β arm + "not-collapsed-to-SGD" assert) |
| Adam moments accumulate / per-step ordinals in ADAMC | T32 (ADAMC readback per slot vs host powi; d1≠d2; all four family readbacks nonzero; adam_t==2T) |
| adam_t counts exactly the steps whose reduce passes run | T32 (engine-level) — **no Frozen-containing negative arm exists (residual gap; see NOT FULLY RE-DERIVABLE)** |
| Warm restart on load (m=v=0, t=0) + KP pair file round-trip | T35 (save→load→fresh engine, all five moment families + t) |
| KP mirror same-dw/same-decay (SGD path and a=1 exactness) | T34 rig (+ a=1.0 bit arm) + T34 (ii) convergence |
| KP ON writes FB / OFF never writes FB (incl. frozen+reset) | T30 (ii-a/c), T33 (WOUT-moved non-vacuity) |
| All-off legacy bit-compat (expression text, dispatch, determinism) | T30 (i) + entire pre-existing suite green (T5/T6/T14/T15/T17–T19/T23–T25/T27–T29) |
| Uniform struct layout / binding shapes | BGL::uniform(0,false,96) min_binding_size (construction-time wgpu validation), T14 mirror struct, T15 + T31/T34 behavioral field pins |
| 4 GiB guard pre-device + message + breakeven | T26 (i) — **STALE: excludes the six Adam buffers (M4)** |
| zero new workgroup buffers / kernel-count pin | T26 (ii)+(iii) |
| CLI parse/governance/validation messages | p33_optimizer_flags_parse_defaults_and_values, p33_optimizer_flags_governance, defaults_match_contract, r_optimizer_flags_e2e_smoke (i) |
| Banner honesty per mode/arm | r smoke (ii)/(iii), adam_kp_e2e §4 banner asserts |
| K-steps × optimizer interplay (Frozen gate vs counter, masked reduce cadence) | T25/T28/T29 (kinded machinery, unchanged) — optimizer-axis negative arm absent |
| Empirical three-arm plausibility gate | adam_kp_sgd_adam_adam_kp (loose 0.02 contract + banner + plumbing; auditable dumps) |
| v4 savefile immutability (no version bump/section) | no-diff + savefile unit suite + T6/T16/T22/T35 green |

---

## SUMMARY OF FINDINGS BY SEVERITY

- CRITICAL: 0
- MAJOR: 1 (M4 — 4 GiB guard + T26 pin not extended for the six always-allocated Adam buffers; ~0.63 GiB unaccounted on guard-scale fixtures, true breakeven drops to B≈19)
- MINOR: 3 (m4 — claimed 239 vs observable 238, contradicting the repo's own README; m5 — gpu_contract.rs rig edited in place, undisclosed against the append-only claim, judged functionally forced; m6 — help/USAGE "train, run" rows factually wrong for chat-accepted --adam*/*--kp*)
- NIT: 3 (n4 — theoretical u32 adam_t wrap ⇒ silent powi misbehavior, wall-time-infeasible; n5 — 256 B dynamic-offset alignment is the wgpu default constant, never runtime-asserted; n6 — T30 message typo "--adm")

**Bottom line:** The 3.2/3.3 wave is mathematically and mechanically sound — every supervisor checkpoint (bias-correction timing, counter mechanics incl. MaskedLearn/Frozen gating with exact code, KP mirror transcription with same-dw and SGD-path support, legacy text and dispatch preservation, uniform layout table, ADAMC slot/offset correspondence, warm-restart assertions, CLI governance, savefile v4 immutability, tmp-target purity) re-derived clean from source, and the single full-suite run confirmed 238 green with every named pre-existing pin intact. Fix the one real engineering debt (M4: extend the guard formula and its T26 pin for the Adam planes), correct the count claim to 238, disclose the rig edits, and repair the two help rows; none of these touches kernel or trajectory behavior, so a re-run of the affected tests suffices — no full re-validation required.

---

## NOT FULLY RE-DERIVABLE

1. **Bit-identity to the actual pre-3.2 engine.** The pre-wave code exists only as `lastdiff.patch`; no in-repo test can replay the parent-commit engine. The claim "bit-identical trajectories when OFF" rests on: legacy expression text byte-preserved (verified in the diff), zero dispatch-shape change (verified), the entire pre-existing pin suite staying green (verified in my run), and T30's double-engine determinism — a strong argument, but not the same as a direct pre/post trajectory bit-pin.
2. **"239/239 green TWICE."** I ran the suite once (238 green); whether the agent's two runs ever showed 239 is unverifiable from this workspace, and the claimed number conflicts with the repo's own README decomposition.
3. **Frozen-step adam_t negative arm.** That Frozen steps never count is proven structurally (gate and dispatch share `learn_gates[t]`) and pinned for all-Scored windows (T32), but no test drives a Frozen-containing kinded window under `--adam` asserting the ordinal stops at the boundary count. Cheap follow-up: one T32-style arm with a K=3 learn feed + `adam_t` mid-steps readback.
4. **Adam-under-K>1 end-to-end trajectories.** All Adam pins run at K=1 (or unkinded). The K→Frozen/MaskedLearn × Adam composition is structurally safe (gates verified) but has no dedicated trajectory pin.
5. **GPU floating-point contraction / driver determinism.** T31/T34 document and pin the 2-ulp/bit-exact strategy; the actual fma behavior is driver-specific (my run exercised the RTX 5060 Ti Vulkan path only, as did the empirical harness's data file).
6. **The `/tmp/lsnn_adam_kp_data.txt` artifact.** My tools cannot read `/tmp`; I verified the harness's own `./target/adam_kp_mirrors/data.txt` mirror byte-for-byte instead (same writer, §5/§7 of the harness).
7. **Empirical convergence claims.** The three-arm result (final acc 1.000 everywhere; first-cross 75/200/75) reproduced exactly as README narrates, on one GPU, one seed, one fixture — the harness itself honestly scopes this as a loose 0.02 plausibility gate, not a general Adam-beats/doesn't-beat-SGD verdict.

---

# FIX WAVE (3.2/3.3) — SUPERVISOR SIGN-OFF (2026-12-10)

Fix wave executed over this report by a delegated fix agent; the supervisor then
structurally verified every edit (grep at the reported file:line) and ran one
INDEPENDENT full-suite pass. Suite executed twice by the fix agent (TestTool Rust),
once independently by the supervisor — **240/240 green in all three runs**: 73 unit
+ 55 cpu_contract + 91 gpu_contract (90 + new T36) + 16 cli_e2e (15 + new
s_optimizer_help_rows_say_chat) + 3 chat_e2e + 1 adam_kp_e2e + 1 batch_control_e2e +
3 comment-only tmp targets running 0 tests. No WGSL/kernel-math/counter-order/KP
mirror/uniform-layout/savefile change; part3_review.md and src/shaders.wgsl untouched
by the fix wave.

## FINDING STATUS

| finding | status |
|---|---|
| M4 guard + T26 pin not extended for the six optimizer buffers | FIXED + PINNED. Guard formula extended in src/gpu.rs:1403-1434 with the always-allocated optimizer constant (exact `window` — in scope at the call site; cap-bound variant probe-verified to give the same breakeven), pre-device property kept, message extended (gpu.rs:1440). Fix agent re-derived the reviewer's numbers independently and they agree: optimizer constant = 675,400,704 B on the T26 fixture; guard(22) = 4,873,899,008 B ≈ 4.54 GiB (> 2^32 — legacy "just-under" batch now breaches); new first-breaching batch **B = 19**, last-legal **B = 18** (reviewer's "≈19" confirmed; breakeven moved 23 → 19/18). T26 (i) extended IN PLACE per T26's own embedded contract ("any new buffer MUST extend the guard formula and this pin"), with the legacy-only closure re-pinned (guard_legacy_only(23)/(22) unchanged) proving the breakeven moved because buffers joined the budget, not because legacy terms changed; breach arm moved 23 → 20 (smallest breaching batch ≤ 32); README guard/breakeven text updated. |
| m4 "239/239" count claim off by one | RESOLVED (disclosure). Repo-wide grep: no shipped document carried "239" (only this review + a Cargo.lock checksum substring); true pre-fix observable = **238** (README's old decomposition), post-fix = **240** (T36 + s_ pin added, both runs). README/improvements.md honesty notes now record the 239-claim discrepancy verbatim. |
| m5 gpu_contract.rs rig edited in place, undisclosed | DISCLOSED (cannot be retro-fixed — the remedy demanded was disclosure, which this review itself provided in §(h)/m5 above; the fix wave then followed append-only + full disclosure, touching only the sanctioned T26 (i) region and the n6 message string). |
| m6 help/USAGE "(train, run)" wrong for chat | FIXED + PINNED. All six optimizer rows in src/main.rs now say "train, run, chat" (house convention per the --steps-per-byte row); NEW cli_e2e test `s_optimizer_help_rows_say_chat` asserts each of the six rows' annotation block contains "train, run, chat" (row-span parse — stricter than a bare contains("chat"), so reversion fails). GENERATE still rejects the plane (no flag-set change; r smoke (i) green). |
| n4 u32 adam_t theoretical wrap | FIXED with a disclosed two-part change: `counter = counter.saturating_add(1)` (gpu.rs:2644) PLUS an exponent clamp `let e = t.min(i32::MAX as u32) as i32` in `adam_c_pair` (gpu.rs:1915-1917) — the clamp was empirically necessary: the agent's retired probe showed Rust f32 `powi` computes the algebraic reciprocal on negative exponents (0.9^(-1) = 1.1111112), so bare saturation would have plateaued into β^(−1)-scale garbage; at saturation `powi(i32::MAX)` underflows to +0.0 exactly ⇒ c1 = c2 = 1.0 exactly, documented on `adam_c_pair`. Bit-identical for every reachable t below the plateau. |
| n5 256 B dynamic-offset alignment unasserted | FIXED. Construction-time `debug_assert!` in `Engine::assemble` (gpu.rs:1526-1546) that STEP_STRIDE is a multiple of `min_uniform_buffer_offset_alignment` AND `min_storage_buffer_offset_alignment` (real wgpu 30 limit names); covers LOSS/STEPDATA/ADAMC; debug-only, no release error path. |
| n6 T30 message typo "--adm" | FIXED (one-string edit, gpu_contract.rs:7710 → "--adam on must move…"). |
| optional T36 (Frozen-containing adam_t negative arm) | DONE: `t36_frozen_kinded_learn_counts_only_scored_steps` (gpu_contract.rs:8291+, append-only) — kinds [F,S,F,S] ⇒ adam_t == 2 with gap-free ADAMC ordinals 1,2 and all-zero Frozen slots; all-Frozen call moves nothing; second [F,S,F,S] call → t == 4 / ordinals 3,4 (wrong by construction if Frozen counted). Closes review NOT-FULLY-RE-DERIVABLE item 3. |

## VERIFICATION (supervisor, independent)

- Greps confirmed every reported edit at its exact location: guard constant/message
  (gpu.rs:1396/1440), align debug_assert (1535-1541), saturating_add (2644),
  powi-exponent clamp (1915), six "train, run, chat)" help rows (main.rs 124-142),
  `s_optimizer_help_rows_say_chat` (cli_e2e.rs:857), T26 extended literals incl.
  `guard(22) == 4_873_899_008` (gpu_contract.rs:5128), T30 corrected message (7710),
  `t36_…` (8291).
- Independent full-suite run (supervisor, TestTool Rust): **240 passed, 0 failed**
  across all five binaries + adam_kp/batch harnesses; tmp targets 0 tests; matches
  the fix agent's two runs exactly (240 × 3).
- Bit-compat: the fix-wave re-runs double as the regression check — T30–T35,
  T14/T15/T23–T25, T26 (ii)+(iii), T27–T29 and all legacy pins green with every fix
  in place. The guard/doc/assert/saturation changes touch no GPU trajectory.

**Verdict: all findings from this review (1 MAJOR, 3 MINOR, 3 NIT) are resolved or
formally dispositioned, with the demanded pins in place and the suite triple-green
(240/240 × 3). ACCEPT. Residuals consciously carried, per the review's own scoping:
bit-identity to the literal pre-3.2 binary remains an argument-from-textual-identity
plus unchanged legacy pins (item 1), Adam-under-K>1 end-to-end trajectories still have
no dedicated pin (item 4), Adam's 400-window LOSS-vs-SGD remains worse while accuracy
saturates (adam_kp_e2e's ≥ −0.02 contract unchanged and green). 3.1 BPE tokenizer
remains deliberately NOT implemented per owner decision.**

## FINAL STATE OF THE 3.2/3.3 WAVE

- `--adam`: bias-corrected Adam folded into the four P8 reduce kernels, host-computed
  c1/c2 via the ADAMC per-step slot grid, adam_t counting MaskedLearn+Scored (never
  Frozen — now directly pinned by T36), warm restart m=v=0/t=0 on load (T35).
- `--kp`: Kolen–Pollack mirror (same dw + same decay to WOUT and FB), both optimizer
  paths, one-step LJ staleness documented, --kp-without--adam supported (T34).
- Both clamps (±0.05 / ±8.0) on both paths; both flags OFF ⇒ legacy expression text
  and dispatch shapes preserved (T30/T33 + full legacy suite green).
- Memory: six weights-proportional moment buffers + ADAMC slot grid always allocated,
  now counted by the pre-device 4 GiB guard (breakeven 23 → 19/18 on the guard
  fixture) and pinned by the extended T26.
- Governance: all five flag sets, parse arms, validation, banner, help/USAGE correct
  incl. chat; generate rejects; pinned by p33_*, r smoke, s_ pin.
- Suite: 240/240 green twice (fix agent) + once (supervisor).
