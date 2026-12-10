//! TEMPORARY Part-2 §F bench rig — NEUTRALIZED (comment-only as of
//! 2026-12-09, 2.3 wave). The working rig (SplitMix64 ring corpus, 20
//! warmup + 60 measured learn windows on the [1024,2048] B=32 reference
//! fixture, in-process gpu::Engine, debug build, metric panic line) was
//! rebuilt wholesale from this neutralized state for the 2.3 K-steps wave,
//! run TWICE at the pinned default steps_per_byte=1 (the pinned protocol,
//! UNCHANGED from the wave-1 bench) plus ONCE with the rig's
//! steps_per_byte set to 3 (same everything else) purely as the §F.7
//! insight sample, and its three recorded metric lines are preserved
//! verbatim below for the A/B against the wave-1 (2.1 spike-skip) lines:
//!
//! BASELINE-METRICS windows_per_s=0.562 byte_steps_per_s=575.0 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576 build=debug
//! PART2-SKIP-METRICS windows_per_s=0.635 byte_steps_per_s=649.9 frozen_windows_per_s=10.013 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576 build=debug
//! PART2-SKIP-METRICS windows_per_s=0.639 byte_steps_per_s=654.6 frozen_windows_per_s=10.866 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576 build=debug
//! PART2-KSTEPS-METRICS windows_per_s=0.634 byte_steps_per_s=649.0 steps_per_byte=1 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576 build=debug
//! PART2-KSTEPS-METRICS windows_per_s=0.628 byte_steps_per_s=643.0 steps_per_byte=1 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=32 slots_per_window=1024 corpus_bytes=1048576 build=debug
//! PART2-KSTEPS-METRICS windows_per_s=0.569 byte_steps_per_s=582.3 steps_per_byte=3 warmup=20 measured=60 topology=[1024,2048] batch=32 steps_per_window=96 slots_per_window=1024 corpus_bytes=1048576 build=debug
//!
//! Reading of the three 2.3 lines (honest, per part2_design.md §F.7): the
//! two K=1 runs (0.634 / 0.628 windows/s, byte_steps 649.0 / 643.0) sit
//! inside the wave-1 band 0.635–0.639 to within run-to-run noise
//! (-0.9 % / -1.7 % on the band endpoints) — no K=1 regression beyond
//! noise, as the bit-identical-by-construction plumbing predicts. The K=3
//! sample is NOT a contract: its windows/s drops to 0.569 because every
//! window runs steps_per_window=96 (3×) simulation steps instead of 32 —
//! the 2.3 trade, exactly as the design predicts (K−1 of every group's 3
//! steps are FROZEN reduced-pass steps, which is also why the drop is
//! ~10 % and not the naive ~66 % of a 3×-learn-world). byte_steps_per_s
//! = windows/s × T·B (scored corpus slots/s; the slots-per-window figure
//! 1024 is unchanged) drops by the same ~10 % wall-time factor to 582.3;
//! the implied simulation-steps/s figure is 582.3 × 3 ≈ 1747 sim steps/s
//! at K=3 vs 649.9/654.6 at K=1 (derived from the recorded lines; the rig
//! carried no separate field). To re-measure, restore this
//! file's [test] rig (see part2_design.md §F for the exact protocol).
//
// (End of file — no #[test] items: this file compiles to an empty harness.)
