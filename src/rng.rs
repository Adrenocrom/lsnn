//! Deterministic PRNG for lsnn (no external crates).
//!
//! [`SplitMix64`] (Steele, Lea & McIlroy 2014) seeds all random streams:
//! weight init (`new_random`), generation sampling (--seed in gen.rs) and
//! tests. There is no global state: *same seed ⇒ identical sequence*, which
//! makes initialisation, frozen runs and CPU tests bit-reproducible on a
//! given binary/platform. `gauss` uses the f64 libm functions (`ln`, `cos`,
//! `sqrt`) from the local std build, so Box–Muller output is deterministic
//! per platform build as well.

/// Derive an independent per-buffer stream seed: the salt is multiplied by
/// the golden-ratio constant before XOR, so the weights/wout/bias/fb streams
/// (salts 0x5EED_0001..0004) diverge even for small, related seeds.
///
/// Salt registry (one owner per value, each documented at its site):
/// 0x5EED_0001..0004 = savefile.rs (weights/wout/bias/fb init), 0x5EED_0005 =
/// train.rs (P7 reset-schedule jitter), 0x5EED_0006 = [`SALT_NOISE`] (P7 B2
/// state-noise stream, below; consumed by gpu.rs's `build_noise_buffer`).
pub fn salt(seed: u64, salt: u64) -> u64 {
    seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Per-buffer salt for the P7 B2 state-noise stream (`--noise-std`): every
/// training window derives its OWN noise substream
/// `SplitMix64::new(salt(salt(seed, SALT_NOISE), window_index))` (see
/// gpu.rs `build_noise_buffer`), so any window's Gaussian payload is
/// reproducible in isolation from (seed, window_index). Next unused value
/// after train.rs's SALT_RESET.
#[allow(dead_code)] // contract target note: referenced by gpu.rs (binary +
// gpu-contract); the cpu-contract target includes rng.rs but not gpu.rs
pub const SALT_NOISE: u64 = 0x5EED_0006;

/// SplitMix64: 64-bit state, one `wrapping_add` of the golden-ratio constant
/// per output, followed by two strong finalizers.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Seed the stream deterministically (`SplitMix64::new(s)` always yields
    /// the same sequence for the same `s`).
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    /// Next raw 64-bit word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 24-bit resolution (grid k/2^24 for k < 2^24).
    /// Consumes exactly one `next_u64` draw.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Standard normal N(0, 1) via Box–Muller (cosine branch).
    ///
    /// Consumes exactly two `next_u64` draws: u1 in (0, 1] (53-bit uniform
    /// shifted so `ln(u1)` is finite) and u2 in [0, 1). Determinism: fixed
    /// seed ⇒ fixed sequence; no platform entropy involved.
    pub fn gauss(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) * (1.0 / 9_007_199_254_740_993.0);
        let u2 = (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        let r = (-2.0 * u1.ln()).sqrt();
        (r * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_yields_identical_sequences() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..256 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.next_f32().to_bits(), b.next_f32().to_bits());
            assert_eq!(a.gauss().to_bits(), b.gauss().to_bits());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = SplitMix64::new(1);
        let mut b = SplitMix64::new(2);
        let x: Vec<u64> = (0..64).map(|_| a.next_u64()).collect();
        let y: Vec<u64> = (0..64).map(|_| b.next_u64()).collect();
        assert_ne!(x, y);
    }

    #[test]
    fn next_f32_stays_in_unit_interval() {
        let mut r = SplitMix64::new(7);
        for _ in 0..10_000 {
            let v = r.next_f32();
            assert!((0.0..1.0).contains(&v), "next_f32 out of [0,1): {v}");
        }
    }

    #[test]
    fn gauss_is_standard_normal() {
        let mut r = SplitMix64::new(0x5EED_CAFE);
        let n = 100_000f64;
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        for _ in 0..(n as u64) {
            let g = r.gauss() as f64;
            sum += g;
            sum2 += g * g;
        }
        let mean = sum / n;
        let var = sum2 / n - mean * mean;
        assert!(mean.abs() < 0.01, "gauss mean {mean} outside ±0.01");
        assert!(
            (var.sqrt() - 1.0).abs() < 0.02,
            "gauss stddev {} outside ±0.02",
            var.sqrt()
        );
    }

    #[test]
    fn salt_separates_streams() {
        assert_ne!(salt(1, 1), salt(1, 2));
        assert_ne!(salt(1, 2), salt(2, 1));
        assert_eq!(salt(5, 9), salt(5, 9));
    }
}
