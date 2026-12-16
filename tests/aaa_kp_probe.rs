// tests/aaa_kp_probe.rs was a TEMPORARY fix-wave diagnostic probe (never a
// contract test): it drove the t3-class kp-off attribution experiment
// end-to-end and produced target/kp_probe_out.txt. Its arm table:
//
//   small-shape kp-OFF [32,16] fb_scale 0: loss 5.20 → ≈1.0 by win 3–4
//     (readout δ-path works; saturated-CE floor ≈ 1.0–1.7);
//   small-shape [32,16] fb_scale 1 on corpus.txt eta_out 0.008: loss
//     9.51 → 3.0–3.2 by win ~50–300, BIAS l1 → 17.3, LJ live (max ≈ 2.5),
//     FB init row-major [k][j] (distinct-in-row0 == 48 == ht);
//   BIG-shape [1024,1024] (t3c exact flags, kp off, 300 windows):
//     win 1 6.359/0.125, win 25 4.586/0.047, win 300 4.714 — BYTE-IDENTICAL
//     to runs/t3c.log; mean|delta| ≈ 0.0078 max|delta| 1.0; mean|Y| 12.6 →
//     31.3 (softmax saturation); BIAS l1 pinned ≈ 0.77 (t3c's 0.974);
//   BIG-shape kp-ON (t1 flags): win 1 6.206, win 300 3.093/0.172 —
//     byte-identical to runs/t1.log; WOUT l1 2313 → 152 (KP annihilates);
//     mean|Y| stays 12–21; BIAS l1 → 46 (config-A trajectory).
//
// Conclusions (the same facts live in the 3.4 header of gpu_contract.rs,
// T37/T38/T39): H1/H2/H3 all KILLED (kp-off update exact/formula-pinned;
// readout path never consumes LJ/FB; Adam moments proven live across
// windows); the t3-class stall is the saturated-softmax noise-floor regime
// of a scale-free Adam plane on a frozen random WOUT — reached ONLY when
// kp decay is OFF... the regime explanation, not a per-step-math bug.
// DELETE-before-ship pattern of tmp_powi_guard_probe.rs.
// EOF (retired 2026-12-16 after both claims were probe-verified).
