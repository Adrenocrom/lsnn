//
// tests/tmp_powi_guard_probe.rs was a TEMPORARY fix-wave instrument (never a
// contract test): it verified f32::powi's huge-exponent semantics on this
// platform (powi does NOT follow IEEE pow's clamp: negative exponents are
// algebraic reciprocals, powi(i32::MAX) underflows beta^n to exactly +0.0
// for 0 <= beta < 1) and host-recomputed the FIX-M4 guard arithmetic for
// the T26 [2048x7] fixture (optimizer constant 675,400,704 B; newg(22) =
// 4,873,899,008 ~= 4.54 GiB; new guard breakeven B = 19 breaches / B = 18
// passes; identical boundary with the 4096-window-cap bound variant).
// Its conclusions live in src/gpu.rs (adam_c_pair doc, FIX-n4) and
// tests/gpu_contract.rs (T26 (i) FIX-wave extension). DELETE-before-ship
// pattern of tmp_bench_part2.rs.
// EOF (deleted 2026-12-10 after both claims were probe-verified).
