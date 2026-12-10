// baseline probe retired — metrics captured 2026-12-09
//
// tests/baseline_probe_tmp.rs was a TEMPORARY measurement instrument (never
// a contract test): it ran W_warmup = 20 + W_meas = 60 online e-prop learn
// windows on the Part-2 reference rig (topology [1024, 2048], batch B = 32,
// window T = 32, Model::new_random seed 0x_BEEF with Meta eta 0.005 /
// eta_out 0.001 / lambda_reg 0.001 / batch 32 / window 32,
// Engine::from_model(m, 32, 32, 0.0 noise, 0x_F00D, learn_bias=false), a
// deterministic SplitMix64 1 MiB ring corpus filled train.rs-style
// batch-major [t*B+b] with pos0 advancing by T*B per window) and measured
// wall time with std::time::Instant around the 60 learn windows. It
// surfaced the metrics by a deliberate panic (TestTool shows failing-test
// output) — the established project pattern:
//
//   Run 1: BASELINE-METRICS windows_per_s=0.562 byte_steps_per_s=575.0
//          warmup=20 measured=60 topology=[1024,2048] batch=32
//          steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576
//          build=debug elapsed_s=106.852        (adapter: RTX 5060 Ti Vulkan)
//   Run 2: BASELINE-METRICS windows_per_s=0.564 byte_steps_per_s=577.2
//          warmup=20 measured=60 topology=[1024,2048] batch=32
//          steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576
//          build=debug elapsed_s=106.452        (adapter: RTX 5060 Ti Vulkan)
//
// Metric definitions pinned for the reuse protocol (identical rig/counts
// for the later optimization wave, so the A/B stays comparable):
//   windows/s     = W_meas / elapsed_measured (60 learn windows)
//   steps/window  = T = window = 32 simulated steps (1 byte per stream per
//                   step; run_window == run_window_steps(steps = window))
//   byte-steps/s  = windows/s * T * B = windows/s * 1024 = corpus bytes/s
//
// Caveat recorded with the numbers: debug build, GPU shader work dominates
// the wall time; CPU-side overhead is debug-grade. The SAME protocol,
// build and window counts are reused identically for the optimization
// wave, so relative comparison stays valid (absolute values are
// debug-biased — see part2_design.md §F.8 for the release-binary
// cross-check protocol).
//
// Construction idiom was copied verbatim from tests/gpu_contract.rs
// (textual #[path] module includes; Engine::from_model + run_window) and
// the protocol from part2_design.md §F (rig, data, warmup/measured
// counts, metric semantics) — see that file for the full benchmark
// protocol this probe implemented.
//
// NO source files, shaders or existing tests were modified by the probe;
// this file is the only artifact (comment-only, i.e. an empty test target:
// cargo test compiles it as a target with 0 tests and stays green).
