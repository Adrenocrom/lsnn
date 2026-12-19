//! Savefile (`*.lsnn`) for lsnn models + hand-rolled JSON header (P1).
//!
//! Binary layout (VERSION = 4; version-2 files — parameters only — still
//! LOAD, they simply carry no state, so a v2 reload stays a cold boot;
//! version-3 files load with the hidden bias at zeros (see section 8 below);
//! version-1 files are rejected: their section 3 was a square hidden_total²
//! feedback matrix, which the engine cannot consume, and their header
//! lacked the now-required `topology.r_target` key. NOTE (skip-block
//! removal): v4 files written before the readout-skip removal carry a
//! header block whose kind no longer parses — they are rejected at header
//! parse (retrain or regenerate); the VERSION stays 4 because the section
//! layout is unchanged):
//! ```text
//! MAGIC "LSNNMODL" (8 bytes)
//! u32le VERSION (=4)
//! u32le json_len
//! json_len bytes: UTF-8 JSON header (schema below)
//! sections, each: u32le id | u32le count | count × f32le
//!   0 = weights (packed in block order, len = topology.synapse_count())
//!   1 = wout    (dense [k out][j presyn], len = out_syn_count = readout*hidden_total)
//!   2 = bias    (len = readout)
//!   3 = fb      (row-major [k post][j presyn], len = readout*hidden_total)
//!   8 = hbias   (P7 B3, len = topology.hidden_total() — the learnable hidden
//!                bias current I_bias; the writer ALWAYS writes it in v4
//!                files, all-zeros when never learned)
//!   9 = checksum (u32 WORDS, exactly 2 — lo/hi halves of the FNV-1a 64-bit
//!                digest over the byte range from the first section header
//!                byte through the end of the last payload section; the
//!                writer ALWAYS emits it, v4 files written before the
//!                checksum existed simply lack it and load with no
//!                integrity verdict)
//! ```
//! v3 adds the FULL NETWORK STATE sections — the recurrent/adaptive buffers
//! that carry the network's context across steps. Without them a reload is
//! a COLD BOOT (membrane, adaptation, spike trace, refractory counter,
//! readout integrator and the slow adaptive eligibility are dropped) and
//! training regresses; with them a reload is a WARM start.
//! ```text
//!   4 = neur    (u32 WORDS, len = batch*hidden_total*8 — the WGSL
//!                `struct Neur` record: v,a,x1,z,psi,rate as f32 bits,
//!                then refr (u32) and pad (u32))
//!   5 = y       (f32, len = batch*readout — the readout integrator)
//!   6 = x1in    (f32, len = batch*input — the input trace)
//!   7 = epsa    (f32, len = batch*synapse_count — the slow adaptive
//!                eligibility)
//! ```
//! Section 4 keeps the two u32 lanes (refr, pad) as raw words — a float
//! round-trip would corrupt the refractory counter.
//!
//! Section 8 vs the all-four-state-sections rule: section 8 is a PARAMETER
//! section (like 0..3), not a state section. It therefore does NOT join the
//! SEC_NEUR..=SEC_EPSA present/absent consistency rule (section 8 is
//! legitimately absent in v2/v3 files — the loader fills the hidden bias
//! with zeros then); conversely a v4 file MUST carry it (strict, like the
//! four parameter sections). Old readers reading section ids ≥ 8 would
//! reject them the same way this loader rejects section id ≥ 4 in a
//! version < 4 file ("section id {id} is not valid in version {version}").
//!
//! 3.2/3.3 optimizer plane — DELIBERATELY NOT PERSISTED (no version bump,
//! no new sections): the Adam moment buffers (m/v over hidden W, readout
//! WOUT and the two bias families) are ENGINE RUNTIME STATE of the
//! optimizer, not model knowledge — the standard Adam warm-restart
//! convention. A reloaded/trained continuation starts at m = v = 0 and
//! t = 0 (the next learn step is t = 1 ⇒ c = 1 − β; see
//! `gpu::Engine::upload_model`'s zeroing). The KP feedback mirror needs no
//! extra persistence either: FB already travels in parameter section 3,
//! and under `--kp` it is kept exactly in sync with WOUT (section 1) by
//! the reduce_out mirroring, so a saved-then-loaded model continues the
//! aligned pair from the file (the Adam moments of WOUT restart at zero
//! like every other family — documented in README "Caveats").
//!
//! Header JSON schema (exactly, unknown/duplicate keys rejected):
//! `{"topology":{"input","hidden":[u32..],"readout","dt_ms","alif_fraction",
//!  "refrac_steps","tau_m_ms","tau_a_ms","beta","gamma_pd","fb_scale",
//!  "r_target","blocks":[{"kind","rows","cols"}..]},
//!  "meta":{"steps_trained","eta","eta_out","eta_bias","l2_wout","lambda_reg",
//!  "batch","window","created"},
//!  "state":{"batch","cursor","corpus_len"}}`
//! The `"state"` object is OPTIONAL: it is present iff the file carries the
//! state sections 4..7 (all four present or all four absent).
//! The meta `"eta_bias"` and `"l2_wout"` keys are also OPTIONAL on READ
//! (old headers legitimately lack them and load as 0.0 = the unset
//! sentinel, see `Meta`); the current writer ALWAYS emits both.
//!
//! The checksum section 9 rides the same version-free optional-on-read
//! shape (the eta_bias/l2_wout optionality precedent, but as a SECTION
//! instead of a header key): the current writer ALWAYS emits it; a v4
//! file written before the checksum existed carries no section 9 and
//! still loads — with NO integrity verdict (the t7 l2_wout pattern:
//! always-on writes, optional reads, per-version section-id gate widened
//! in the same no-version-bump style). Present ⇒ the loader recomputes
//! FNV-1a-64 over the re-read section bytes (first section header through
//! the last payload section, EXCLUDING the checksum section's own frame —
//! the reader hashes on-disk bytes, not the in-memory image it just
//! built, so a corrupted frame or a corrupted/shortened payload both
//! poison the digest) and hard-errors on mismatch naming the file and
//! the section; absent ⇒ legacy verdict-free load (see
//! `load_checksum`'s WHY comments). Older binaries reading a NEW file hit
//! "unknown section id 9" — a forward-reader break accepted because only
//! this new binary writes new files (v4 files are version-compatible
//! section-wise; the section list is extended in place, VERSION stays 4).
//!
//! Float roundtrip: numbers are written with `{:e}` (shortest roundtrip
//! digits); the writer verifies the string parses back bit-exactly as f32 and
//! falls back to a `"f32bits:xxxxxxxx"` string marker otherwise. Non-finite
//! values always use the marker form and are rejected by the loader.

use crate::rng::{salt, SplitMix64};
use crate::topology::{BlockKind, NeuronParams, Topology};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"LSNNMODL";
/// v4: adds the learnable hidden bias (section 8, `SEC_HBIAS`). v3 files
/// (parameters + state, no hidden bias) still LOAD — the loader fills
/// `hbias` with zeros (the pre-B3 identity). v2 files (parameters only, no
/// state) still LOAD — they simply carry no state, so a v2 reload stays a
/// cold boot. v1 files are REJECTED (square feedback matrix + no
/// `r_target` key). v4 files written before the readout-skip removal are
/// REJECTED too (their header lists a block kind that no longer parses;
/// no version bump — the section layout is unchanged). The integrity
/// checksum (section 9) rides the same no-bump extension style with a
/// deliberate ASYMMETRY: this reader accepts v4 files with AND without
/// section 9 (old-run artifacts keep loading), while any OTHER binary
/// reading a section-9 file without knowing id 9 hits its own
/// "unknown section id" path — see the module doc's forward-reader note.
/// The l2_wout META key's t7 precedent never had this problem because a
/// key splice keeps the byte shape for old keys — but the eta_bias
/// doc's framing ("old readers reject ids ≥ N the same way this loader
/// rejects unknown ids in older versions") is exactly the accepted
/// situation here, mirrored to the new N = 10 boundary of this reader.
pub const VERSION: u32 = 4;
/// Oldest file version this loader still accepts (v2 = parameters only).
pub const MIN_VERSION: u32 = 2;
/// First file version that carries the full-network-state sections (4..7).
/// Files older than this may not contain them.
pub const STATE_VERSION: u32 = 3;
/// First file version that carries the learnable hidden bias (section 8).
/// Files older than this may not contain it (extended per-version id check).
pub const HBIAS_VERSION: u32 = 4;

/// Section ids in the `.lsnn` file.
pub const SEC_WEIGHTS: u32 = 0;
pub const SEC_WOUT: u32 = 1;
pub const SEC_BIAS: u32 = 2;
pub const SEC_FB: u32 = 3;
/// Full network state: NEUR records (u32 words).
pub const SEC_NEUR: u32 = 4;
/// Full network state: readout integrator Y (f32).
pub const SEC_Y: u32 = 5;
/// Full network state: input trace X1IN (f32).
pub const SEC_X1IN: u32 = 6;
/// Full network state: adaptive eligibility EPSA (f32).
///
/// A.2.2 storage note: the engine stores EPSA on the GPU as packed f16
/// pairs, but the on-disk format is UNCHANGED f32 (f16→f32 is exact; this
/// engine's writer only ever produces f16-representable finite values —
/// values outside the f16 range are rejected at upload, not at load).
pub const SEC_EPSA: u32 = 7;
/// P7 B3: learnable hidden bias I_bias (f32, len = hidden_total). A v4
/// writer ALWAYS writes it (all-zeros when never learned); a v2/v3 file
/// legitimately lacks it and the loader fills zeros.
pub const SEC_HBIAS: u32 = 8;
/// Integrity checksum (the documented sweep-3 gap): 2 words — the lo/hi
/// 32-bit halves of an FNV-1a 64-bit digest with the standard offset basis
/// `0xcbf29ce484222325` and prime `0x100000001b3`, computed over the byte
/// range `[first_section_header_byte, end_of_last_payload_section)`
/// (byte-exact specification in `load_checksum` and the module doc).
/// WHY FNV-1a 64: a 64-bit digest over an f32-quantised payload catches
/// every realistic single-bit flip and every truncation that leaves a
/// parseable frame (collision odds vs a random flip ≈ 2⁻⁶⁴), costs one
/// pass and ZERO crate dependencies (checked Cargo.toml first; no new
/// dependency is permitted for this fix). A v4 writer ALWAYS appends it;
/// pre-checksum v4 files legitimately lack it and load with NO verdict.
pub const SEC_CHECKSUM: u32 = 9;
/// Number of section ids the v4 format defines.
pub const SEC_COUNT: usize = 10;

/// Per-buffer PRNG salts (see `rng::salt`). Each buffer gets its own stream
/// `SplitMix64::new(salt(seed, SALT_*))` so buffers are independent for a
/// given seed. SALT_BIAS is reserved: bias is deterministic zeros (no draws
/// are consumed from it).
pub const SALT_WEIGHTS: u64 = 0x5EED_0001;
pub const SALT_WOUT: u64 = 0x5EED_0002;
// CONTRACT: reserved salt (module doc above); bias is deterministic zeros and
// consumes no draws — referenced only by contract tests, not the pipeline.
#[allow(dead_code)]
pub const SALT_BIAS: u64 = 0x5EED_0003;
pub const SALT_FB: u64 = 0x5EED_0004;

/// Fraction of presyn columns marked inhibitory (one mask draw per column,
/// inhibited columns scaled x(-4.0)); Recurrent/FeedForward/Feedback only.
const INHIB_FRACTION: f32 = 0.2;
/// Inhibition scale factor applied to whole inhibited presyn columns.
const INHIB_SCALE: f32 = -4.0;
/// P4 fix input-block init scale: plan init (1/sqrt(256) ≈ 0.0625) delivers
/// one-hot byte kicks ~20× below v_th, so hidden activity is essentially
/// input-blind and e-prop can only learn the marginal byte distribution
/// (measured: acc stuck at 0.31 vs baseline 0.333 on the abcabc fixture).
/// ×8 (std 0.5): byte kicks reach half of v_th so the tent pseudo-derivative
/// is fully active for the current byte (psi ≈ 0.3·0.5 = 0.15) and hidden
/// neurons become input-selective, while e-prop magnitudes stay below the
/// per-step ±0.05 clamp (measured ×16 saturated W at its ±8 clamp and
/// diverged; ×1 stayed input-blind and stalled at the byte marginal).
const INPUT_STD_SCALE: f32 = 8.0;

/// `--init-wout` (train): fresh-model READOUT WOUT init mode. `gauss` = the
/// legacy per-synapse draw (`gauss(0, 1/sqrt(hidden_total))`, the exact
/// pre-flag behaviour — the bit-identity default), `zero` = all zeros (the
/// saturated-softmax on-ramp: the readout starts UNsaturated by
/// construction, so the softmax dead zone is never reached), `small` = the
/// same seed-deterministic gauss draws scaled by [`WOUT_SMALL_SCALE`].
/// Fresh-init only: a loaded model keeps its file's WOUT and the mode is
/// never persisted (schedule-flag class, like `--noise-std`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WoutInit {
    Gauss,
    Zero,
    Small,
}

impl WoutInit {
    /// Banner name (`init-wout: <name>` line in the train banner).
    pub fn as_str(self) -> &'static str {
        match self {
            WoutInit::Gauss => "gauss",
            WoutInit::Zero => "zero",
            WoutInit::Small => "small",
        }
    }
}

/// `--init-wout small` scale: the pre-flag gauss values keep their exact
/// seed-deterministic bits, scaled by 0.01 elementwise AFTER the
/// 1/sqrt(hidden_total) std (same stream, same draw order).
pub const WOUT_SMALL_SCALE: f32 = 0.01;

#[derive(Debug, Clone, PartialEq)]
pub struct Meta {
    pub steps_trained: u64,
    pub eta: f32,
    pub eta_out: f32,
    /// `--eta-bias` (train): the readout-bias learning rate as RESOLVED at
    /// model build/load time (the effective value, not the raw CLI flag —
    /// a fresh build without the CLI flag stamps `eta_out` here, keeping
    /// the pre-flag behaviour bit-identical). SENTINEL RULE: `0.0` means
    /// UNSET (every file written before this field: the loader parses the
    /// header key as OPTIONAL and old files load with 0.0; the
    /// rate-injection in train.rs's `load_or_build_model` then fills it
    /// from the CLI). A fresh-build `--eta-bias 0` legitimately DISABLES
    /// readout-bias learning and is preserved on save (0.0 carries no
    /// ambiguity in the fresh-build direction because the injection only
    /// fills UNSET loaded metas, never rewrites an effective 0).
    pub eta_bias: f32,
    /// `--l2-wout` (train): the DECOUPLED WOUT weight-decay rate as RESOLVED
    /// at model build/load time (the effective value, not the raw CLI flag —
    /// a fresh build without the CLI flag stamps 0.0 here, keeping the
    /// pre-flag behaviour bit-identical: the kernel's k = clamp(eta_out · 0)
    /// folds to 1.0 exactly). SENTINEL RULE (mirrors eta_bias's): `0.0`
    /// means UNSET (every file written before this field: the loader parses
    /// the header key as OPTIONAL and old files load with 0.0; train.rs's
    /// rate injection then fills it from the CLI `--l2-wout`). A stored
    /// `l2_wout > 0` is AUTHORITATIVE for the decay rate. Note the fresh
    /// `--l2-wout 0` arm: 0.0 = the OFF default (unlike eta_bias, whose
    /// fresh 0 actively disables a rate that would otherwise default to
    /// eta_out, l2_wout's default IS off — the fresh-build and sentinel
    /// directions coincide harmlessly).
    pub l2_wout: f32,
    pub lambda_reg: f32,
    pub batch: u32,
    pub window: u32,
    pub created: String,
}

impl Default for Meta {
    fn default() -> Meta {
        Meta {
            steps_trained: 0,
            eta: 0.0,
            eta_out: 0.0,
            eta_bias: 0.0,
            l2_wout: 0.0,
            lambda_reg: 0.0,
            batch: 1,
            window: 32,
            created: "1970-01-01T00:00:00Z".to_string(),
        }
    }
}

impl Meta {
    /// Meta stamped with the current UTC wall clock (`created_now`).
    pub fn now() -> Meta {
        Meta {
            created: created_now(),
            ..Meta::default()
        }
    }
}

/// Full persistent network state — the recurrent/adaptive buffers that
/// carry the network's context across steps. Persisting them turns a
/// reload into a WARM start (the network continues exactly where it left
/// off) instead of a cold boot.
///
/// All buffers are BATCH-major (`idx = b * n + i`), so a blob is only
/// meaningful for the batch it was captured with; [`StateBlob::validate`]
/// checks the shapes against a topology.
#[derive(Debug, Clone, PartialEq)]
pub struct StateBlob {
    /// Batch the state was captured with (the state layout is batch-major).
    pub batch: u32,
    /// Training cursor: how many corpus bytes had been fed to the network
    /// when the state was captured. 0 = unset (run/generate modes).
    ///
    /// RING SEMANTICS (the GAP-2 bound-check's WHY): this is a CUMULATIVE
    /// RING BYTE COUNTER, not an in-corpus offset — it counts every byte
    /// the ring advanced, so it is EXPECTED to exceed `corpus_len` on any
    /// long run (the runs/t8.lsnn artifact stores cursor 192000 over a
    /// 1357-byte corpus; train.rs ring-wraps `(pos0 % corpus_len)` per
    /// window). Do NOT "fix" an out-of-range cursor here — in-coherence
    /// lives only in the pairs rejected at the load-side bound-check.
    pub cursor: u64,
    /// Length of the corpus the cursor refers to; 0 = unset. A resume only
    /// trusts the cursor when the corpus length still matches.
    pub corpus_len: u64,
    /// NEUR records: [`StateBlob::NEUR_WORDS`] u32 words per
    /// (neuron, batch) element, batch-major. Word layout (the WGSL
    /// `struct Neur`): 0=v(f32 bits), 1=a(f32 bits), 2=x1(f32 bits),
    /// 3=z(f32 bits), 4=psi(f32 bits), 5=rate(f32 bits), 6=refr(u32),
    /// 7=pad(u32). The two u32 lanes are why NEUR is stored as raw u32
    /// words and not as f32 (a float round-trip would corrupt the
    /// refractory counter).
    pub neur: Vec<u32>,
    /// Readout integrator Y: batch × readout f32, batch-major.
    pub y: Vec<f32>,
    /// Input trace X1IN: batch × input f32, batch-major.
    pub x1in: Vec<f32>,
    /// Adaptive eligibility EPSA: batch × synapse_count f32, batch-major.
    pub epsa: Vec<f32>,
}

impl StateBlob {
    /// u32 words per NEUR record (the WGSL `struct Neur` is 32 B).
    pub const NEUR_WORDS: usize = 8;
    /// Number of NEUR float lanes (the last two words are u32: refr, pad).
    pub const NEUR_F32_LANES: usize = 6;

    /// Expected element counts `(neur_words, y, x1in, epsa)` for a topology
    /// and batch size.
    pub fn expected_len(topo: &Topology, batch: u32) -> (usize, usize, usize, usize) {
        let b = batch as usize;
        let ht = topo.hidden_total() as usize;
        (
            b * ht * Self::NEUR_WORDS,
            b * topo.readout as usize,
            b * topo.input as usize,
            b * topo.synapse_count() as usize,
        )
    }

    /// Validate the blob's shapes against a topology. Returns a clear
    /// message naming the offending buffer and the expected count.
    pub fn validate(&self, topo: &Topology) -> Result<(), String> {
        if self.batch == 0 {
            return Err("state: batch must be >= 1".to_string());
        }
        let (n_neur, n_y, n_x1in, n_epsa) = Self::expected_len(topo, self.batch);
        for (what, got, want) in [
            ("neur", self.neur.len(), n_neur),
            ("y", self.y.len(), n_y),
            ("x1in", self.x1in.len(), n_x1in),
            ("epsa", self.epsa.len(), n_epsa),
        ] {
            if got != want {
                return Err(format!(
                    "state: {what} length {got} != expected {want} for batch {} \
                     and this topology",
                    self.batch
                ));
            }
        }
        Ok(())
    }

    /// f32 view of NEUR lane `lane` (0..NEUR_F32_LANES) of element `idx`.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn neur_lane(&self, idx: usize, lane: usize) -> f32 {
        f32::from_bits(self.neur[idx * Self::NEUR_WORDS + lane])
    }

    /// Refractory counter (steps remaining) of NEUR element `idx`.
    #[allow(dead_code)] // contract API: exercised only by the test targets
    pub fn neur_refr(&self, idx: usize) -> u32 {
        self.neur[idx * Self::NEUR_WORDS + 6]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub topology: Topology,
    /// Packed weights, block order (all blocks incl. the readout-main block).
    pub weights: Vec<f32>,
    /// Dense readout weights `[k out][j presyn]` over all hidden neurons.
    pub wout: Vec<f32>,
    /// Readout bias (readout entries).
    pub bias: Vec<f32>,
    /// Fixed random feedback `[k post][j presyn]`, readout × hidden_total.
    pub fb: Vec<f32>,
    /// P7 B3: learnable hidden bias current I_bias, one entry per hidden
    /// neuron (ALWAYS applied by the engine; zeros = the pre-B3 identity).
    /// Persisted in v4 files (section 8); a legacy (v2/v3) load yields
    /// zeros. A fresh model starts at zeros (`--learn-bias on` grows it).
    pub hbias: Vec<f32>,
    pub meta: Meta,
    /// Full network state (recurrent + adaptive buffers). `None` = the
    /// model carries no state (a fresh model, or a v2 file): loading it
    /// yields a COLD start.
    pub state: Option<StateBlob>,
}

impl Model {
    /// Deterministic random init (plan.md "Weight init"). Documented draw
    /// order, per stream (`SplitMix64::new(salt(seed, SALT_..))`):
    /// * weights stream: per block in `topology.blocks` order —
    ///   for Recurrent/FeedForward/Feedback first ONE `next_f32` draw per
    ///   presyn column (inhibited iff `< {INHIB_FRACTION}`), then row-major
    ///   entries `gauss(0, 1/sqrt(cols))`, entries of inhibited presyn
    ///   columns scaled x(-4.0). Input/Readout blocks: no mask draws, no
    ///   inhibition, entries `gauss(0, 1/sqrt(cols))`.
    /// * wout stream: `out_syn_count` draws `gauss(0, 1/sqrt(hidden_total))`
    ///   for `wout_mode = Gauss`/`Small` (identical draw sequence — Small
    ///   only scales the SAME draws by [`WOUT_SMALL_SCALE`] after the std);
    ///   `Zero` draws NOTHING (all zeros, the stream stays unused).
    /// * bias: zeros (no draws).
    /// * fb stream: `readout * hidden_total` draws `gauss(0, 1) * fb_scale`.
    ///
    /// BIASES (readout bias, hidden bias I_bias) are NEVER affected by the
    /// mode — they stay at their all-zero fresh init on every path.
    pub fn new_random(topology: Topology, seed: u64, meta: Meta) -> Model {
        Model::new_random_wout_mode(topology, seed, meta, WoutInit::Gauss)
    }

    /// `--init-wout` variant of [`Model::new_random`]: the READOUT (WOUT)
    /// init mode only. `Gauss` (the default) IS `new_random` — it returns
    /// BIT-IDENTICAL weights/wout/bias/fb for every seed (same salted
    /// streams, same draw order, no scaling pass). `Zero` writes all-zero
    /// WOUT and consumes no wout-stream draws (so every other family's
    /// stream and order is untouched). `Small` scales the exact gauss
    /// draws by 0.01. The biases (BIAS/HBIAS) are zeros on every path.
    pub fn new_random_wout_mode(
        topology: Topology,
        seed: u64,
        meta: Meta,
        wout_mode: WoutInit,
    ) -> Model {
        let mut wr = SplitMix64::new(salt(seed, SALT_WEIGHTS));
        let mut weights = Vec::with_capacity(topology.synapse_count() as usize);
        for block in &topology.blocks {
            let mut std = 1.0 / (block.cols as f32).sqrt();
            if block.kind == BlockKind::Input {
                // P4 fix: see INPUT_STD_SCALE — threshold-scale byte kicks.
                std *= INPUT_STD_SCALE;
            }
            let inhibitory = matches!(
                block.kind,
                BlockKind::Recurrent | BlockKind::FeedForward | BlockKind::Feedback
            );
            let inhibited: Vec<bool> = if inhibitory {
                (0..block.cols).map(|_| wr.next_f32() < INHIB_FRACTION).collect()
            } else {
                vec![false; block.cols as usize]
            };
            for _row in 0..block.rows {
                for col in 0..block.cols as usize {
                    let mut w = wr.gauss() * std;
                    if inhibited[col] {
                        w *= INHIB_SCALE;
                    }
                    weights.push(w);
                }
            }
        }
        let total = topology.hidden_total() as usize;
        let std_out = 1.0 / (total as f32).sqrt();
        let mut or = SplitMix64::new(salt(seed, SALT_WOUT));
        // `--init-wout` per-mode WOUT init (see the fn doc): gauss keeps the
        // exact pre-flag expression (bit-identity), small rescales the same
        // draws, zero skips the stream entirely.
        let wout: Vec<f32> = match wout_mode {
            WoutInit::Gauss => (0..topology.out_syn_count() as usize)
                .map(|_| or.gauss() * std_out)
                .collect(),
            WoutInit::Small => (0..topology.out_syn_count() as usize)
                .map(|_| or.gauss() * std_out * WOUT_SMALL_SCALE)
                .collect(),
            WoutInit::Zero => vec![0.0f32; topology.out_syn_count() as usize],
        };
        let bias = vec![0.0f32; topology.readout as usize];
        // P7 B3: the hidden bias starts at zeros (bit-exact identity with
        // the pre-B3 engine); `--learn-bias on` grows it during training.
        // No rng draws consumed for it (deterministic zeros, like bias).
        let hbias = vec![0.0f32; topology.hidden_total() as usize];
        let mut fr = SplitMix64::new(salt(seed, SALT_FB));
        // v2: fb draws = readout * hidden_total (the shape readout rows draw
        // stream differs from v1's hidden_total² only in COUNT, not order,
        // for equal row counts).
        let fb: Vec<f32> = (0..topology.readout as usize * total)
            .map(|_| fr.gauss() * topology.neuron.fb_scale)
            .collect();
        // v2 review fix (lambda_reg↔Meta): Meta is the persistence point of
        // lambda_reg, and the loader stamps meta.lambda_reg into the rebuilt
        // topology. Mirror that HERE so a freshly built model already
        // satisfies `model.topology == Model::load(save(model)).topology`
        // for non-default meta.lambda_reg (structural default otherwise).
        let mut topology = topology;
        topology.neuron.lambda_reg = meta.lambda_reg;
        Model {
            topology,
            weights,
            wout,
            bias,
            fb,
            hbias,
            meta,
            // A freshly built model carries NO engine state: the engine
            // zeroes NEUR/Y/X1IN/EPSA at construction, so persisting an
            // empty blob here would only bloat the file.
            state: None,
        }
    }

    /// Serialize to `path` (see module docs for the byte layout). The write
    /// is ATOMIC (v2 review fix): the whole image goes to a `.tmp` sibling
    /// first, then a single POSIX `rename` — an interrupted save can no
    /// longer leave a truncated `.lsnn` at `path`. On rename failure the
    /// `.tmp` is removed and the error returned; `load` is unchanged.
    ///
    /// v3: when the model carries a [`StateBlob`], the full-network-state
    /// sections (4..7) are appended after the parameter sections and the
    /// header gains the `"state"` object; a state-less model omits them
    /// (the header keeps the v2-shaped two keys).
    /// v4 (P7 B3): the hidden-bias section 8 is ALWAYS appended last (even
    /// all-zeros), after the optional state sections.
    /// v4 checksum: the trailing integrity-checksum section 9 is ALWAYS
    /// appended after section 8 (its FNV-1a 64 digest covers the exact
    /// serialized byte range `[first section header, end of section 8)`;
    /// the loader treats a MISSING section 9 as the legacy no-verdict
    /// shape — see `load`'s checksum paragraph).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.topology.validate()?;
        let sc = self.topology.synapse_count();
        let osc = self.topology.out_syn_count();
        // v2: fb = readout × hidden_total (was square hidden_total² in v1).
        let ft = u64::from(self.topology.readout)
            * u64::from(self.topology.hidden_total());
        if self.weights.len() as u64 != sc {
            return Err(format!(
                "save: weights length {} != synapse_count {sc}",
                self.weights.len()
            ));
        }
        if self.wout.len() as u64 != osc {
            return Err(format!("save: wout length {} != out_syn_count {osc}", self.wout.len()));
        }
        if self.bias.len() as u64 != self.topology.readout as u64 {
            return Err(format!(
                "save: bias length {} != readout {}",
                self.bias.len(),
                self.topology.readout
            ));
        }
        if self.fb.len() as u64 != ft {
            return Err(format!(
                "save: fb length {} != readout*hidden_total {ft}",
                self.fb.len()
            ));
        }
        // P7 B3: the hidden bias is a full parameter section in v4 files.
        let ht = u64::from(self.topology.hidden_total());
        if self.hbias.len() as u64 != ht {
            return Err(format!(
                "save: hbias length {} != hidden_total {ht}",
                self.hbias.len()
            ));
        }
        if self.meta.batch == 0 || self.meta.window == 0 {
            return Err("save: meta batch and window must be >= 1".to_string());
        }
        // v2 review fix: non-finite floats must never reach the file — the
        // loader rejects them, so a NaN that slipped through a hostile model
        // would produce an unloadable file; fail HERE with a clear message.
        for (id, data, what) in [
            (SEC_WEIGHTS, &self.weights, "weights"),
            (SEC_WOUT, &self.wout, "wout"),
            (SEC_BIAS, &self.bias, "bias"),
            (SEC_FB, &self.fb, "fb"),
            (SEC_HBIAS, &self.hbias, "hbias"),
        ] {
            if let Some(i) = data.iter().position(|f| !f.is_finite()) {
                return Err(format!(
                    "save: non-finite float in section {id} ({what}) at index {i}"
                ));
            }
        }
        // v3: the full-network-state sections are written ONLY when the
        // model carries a blob — a state-less model keeps the v2-shaped
        // file (two header keys, four parameter sections) so old readers
        // and old fixtures keep working.
        if let Some(st) = &self.state {
            st.validate(&self.topology)
                .map_err(|e| format!("save: {e}"))?;
            for (id, data, what) in [
                (SEC_Y, &st.y, "y"),
                (SEC_X1IN, &st.x1in, "x1in"),
                (SEC_EPSA, &st.epsa, "epsa"),
            ] {
                if let Some(i) = data.iter().position(|f| !f.is_finite()) {
                    return Err(format!(
                        "save: non-finite float in section {id} ({what}) at index {i}"
                    ));
                }
            }
            // NEUR holds six f32 lanes per record; the last two words are
            // u32 (refr, pad) and must NOT be float-checked (a refractory
            // counter of 3 is a perfectly legal u32).
            for r in 0..st.neur.len() / StateBlob::NEUR_WORDS {
                for lane in 0..StateBlob::NEUR_F32_LANES {
                    let word = st.neur[r * StateBlob::NEUR_WORDS + lane];
                    if !f32::from_bits(word).is_finite() {
                        return Err(format!(
                            "save: non-finite float in section {SEC_NEUR} (neur) at \
                             index {r} (lane {lane})"
                        ));
                    }
                }
            }
        }
        let json = self.header_json();
        if json.len() > u32::MAX as usize {
            return Err("save: JSON header exceeds u32 length".to_string());
        }
        let mut buf = Vec::with_capacity(16 + json.len());
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(json.len() as u32).to_le_bytes());
        buf.extend_from_slice(json.as_bytes());
        // The checksum's protected range STARTS here (byte offset 16 +
        // json_len = the first section-header byte): everything before it —
        // magic, version word, json_len, header JSON — is intentionally
        // OUTSIDE the digest. Rationale: the header is re-parsed and
        // re-validated STRUCTURALLY on load (strict JSON schema + the
        // versioned section-id gate + every count bound), so a header
        // corruption already fails loudly without any checksum; covering
        // the payload sections' exact serialized bytes (frames included)
        // is where the checksum adds the load-silently protection. (A
        // header-vs-payload length mismatch can equally not hide: the
        // section stream is byte-fenced by the per-section count bound.)
        let header_end = buf.len();
        write_section(&mut buf, SEC_WEIGHTS, &self.weights)?;
        write_section(&mut buf, SEC_WOUT, &self.wout)?;
        write_section(&mut buf, SEC_BIAS, &self.bias)?;
        write_section(&mut buf, SEC_FB, &self.fb)?;
        // v3: state sections follow the parameter sections in id order
        // (ids 4..7).
        if let Some(st) = &self.state {
            write_section_u32(&mut buf, SEC_NEUR, &st.neur)?;
            write_section(&mut buf, SEC_Y, &st.y)?;
            write_section(&mut buf, SEC_X1IN, &st.x1in)?;
            write_section(&mut buf, SEC_EPSA, &st.epsa)?;
        }
        // v4 (P7 B3): the hidden-bias parameter section closes the PAYLOAD
        // in strictly ascending id order (0..3 < 4..7 < 8). The writer ALWAYS
        // writes it (even all-zeros) so a v4 file is strictly
        // self-describing — the loader treats a missing section 8 in a v4
        // file as corruption, mirroring the four parameter sections.
        write_section(&mut buf, SEC_HBIAS, &self.hbias)?;
        // v4 integrity checksum (the documented sweep-3 gap): ALWAYS append
        // the trailing checksum section 9. The digest covers the already-
        // serialized range `[first section header, end of section 8)` —
        // computed over the exact BYTES this writer emits (section frames
        // included), so a reader that re-hashes the same re-read range
        // verifies the file's integrity bit for bit; the checksum's own
        // frame is necessarily outside the range. A checksum is the ONLY
        // payload section with an OPTIONAL-on-read loader contract (see
        // load_checksum) — but the writer is strictly ALWAYS-emit (even for
        // a checksum-never-changed all-fresh model), the t7 l2_wout
        // always-emit / optional-read symmetry.
        //
        // Forward-reader note (honest): an OLDER lsnn binary reading this
        // file hits its own "unknown section id 9" (its max-id gate is
        // section 8) and refuses the load. Accepted: only new binaries
        // write new files; every existing runs/*.lsnn artifact predates
        // this section and stays checksum-less (and loadable both ways).
        let payload_end = buf.len();
        let digest = fnv1a64(&buf[header_end..payload_end]);
        write_checksum_section(&mut buf, digest)?;
        // Atomic publish: write the .tmp sibling, then rename over `path`.
        let tmp = {
            let mut name = path.as_os_str().to_os_string();
            name.push(".tmp");
            std::path::PathBuf::from(name)
        };
        let write_res = std::fs::write(&tmp, &buf)
            .map_err(|e| format!("save {}: {e}", tmp.display()));
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(format!("save {}: {e}", path.display()))
            }
        }
    }

    /// Load + full validation: magic, version, json_len bounds, strict JSON
    /// schema, topology rebuilt + `validate()`d, section counts vs expected
    /// lengths, missing/extra/duplicate sections, trailing bytes, non-finite
    /// floats, bad UTF-8 JSON.
    ///
    /// v3: version-2 files (parameters only) still load and yield
    /// `state == None` (a cold boot); a v3 file carries the state sections
    /// 4..7 and the optional `"state"` header object, and the two must
    /// agree (all four sections present or all four absent).
    /// v4 (P7 B3): the hidden-bias section 8 is required in v4 files
    /// (missing = error) and defaults to zeros in v2/v3 files; a section id
    /// 8 in a version < 4 file is rejected like v2 rejects ids 4..7
    /// ("section id {id} is not valid in version {version}").
    ///
    /// v4 checksum (section 9): OPTIONAL on read (the t7 l2_wout optional
    /// key precedent, as a section — see the module doc). Present ⇒ the
    /// FNV-1a 64 digest over the re-read `[first section header, last
    /// payload section end)` byte range is hard-compared against the
    /// stored one and a mismatch is a load ERROR naming the file + both
    /// digests ("truncation or corruption"); absent ⇒ NO verdict, the
    /// legacy checksum-less v4 artifacts (runs/*.lsnn) keep loading.
    /// Strict frame shape even when only the checksum was spliced/broken:
    /// count must be exactly 2 words and the section must be the file's
    /// LAST one.
    ///
    /// v4 cursor bound-check (the other documented sweep-3 gap): the state
    /// header is rejected when `cursor > 0 && corpus_len == 0` (no writer
    /// produces that pair). The cursor is a CUMULATIVE RING BYTE COUNTER,
    /// NOT an in-corpus offset — `cursor > corpus_len` is the healthy ring
    /// shape (the t8 artifact documents cursor 192000 over a 1357-byte
    /// corpus; train.rs ring-wraps per window) and is deliberately NOT
    /// rejected — see the WHY comment at the check site in `load`.
    pub fn load(path: &Path) -> Result<Model, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        if bytes.len() < 16 {
            return Err("load: file too short for header".to_string());
        }
        if &bytes[0..8] != MAGIC {
            return Err("load: bad magic (expected LSNNMODL)".to_string());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version < MIN_VERSION || version > VERSION {
            if version == 1 {
                // v2 format bump: version-1 files carry the old square
                // hidden_total² feedback matrix AND a header without the
                // now-required r_target key — both are unsupported.
                return Err(format!(
                    "load: unsupported version 1 (the old square-FB format is \
                     unsupported); retrain or regenerate the model to write \
                     version {VERSION}"
                ));
            }
            return Err(format!("load: unsupported version {version} (expected {VERSION})"));
        }
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if json_len < 2 || json_len > bytes.len() - 16 {
            return Err(format!("load: json_len {json_len} out of bounds"));
        }
        let json_str = std::str::from_utf8(&bytes[16..16 + json_len])
            .map_err(|_| "load: header JSON is not valid UTF-8".to_string())?;
        let j = json::Json::parse(json_str).map_err(|e| format!("load: header JSON: {e}"))?;
        let fields = j
            .as_obj()
            .map_err(|e| format!("load: header JSON: {e}"))?;
        // v3: "state" is optional (present iff the file carries the state
        // sections); "topology" and "meta" stay mandatory.
        check_keys_opt(fields, &["topology", "meta"], &["state"], "header")?;
        let (input, readout, hidden, dt_ms, neuron, raw_blocks) = parse_topology_header(&j)?;
        let meta = parse_meta_header(&j)?;
        let state_header = parse_state_header(&j)?;
        let topology =
            Topology::rebuild(input, readout, hidden, dt_ms, neuron, raw_blocks)?;
        // Sections are read as RAW u32 words: the f32 sections are decoded
        // afterwards, and section 4 (NEUR) keeps its words verbatim (its
        // refractory counter is a u32, not a float).
        let mut sections: [Option<Vec<u32>>; SEC_COUNT] = std::array::from_fn(|_| None);
        let mut pos = 16 + json_len;
        // End offset of the LAST PAYLOAD section (id < SEC_CHECKSUM), i.e.
        // exactly where the checksum's protected byte range ends: the
        // payload sections are written strictly ascending with the checksum
        // last, so the final non-checksum section's end IS the protected
        // end (0 = the file carries no payload sections — impossible for a
        // valid save, but the guard keeps the hash of a corrupted-into-
        // nothing file harmless).
        let mut last_payload_end: usize = 0;
        while pos < bytes.len() {
            if bytes.len() - pos < 8 {
                return Err("load: truncated section header".to_string());
            }
            let id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let count = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            // Per-version section-id gate: a section id the file's version
            // does not define is a format error, not a silently ignored
            // extension. v2 rejects ids >= 4 (SEC_NEUR), v3 rejects id >= 8
            // (SEC_HBIAS), v4 rejects ids >= 10 (SEC_CHECKSUM is the v4-era
            // last id — see the max_id comment below for the asymmetry).
            let max_id = if version < STATE_VERSION {
                SEC_NEUR - 1
            } else if version < HBIAS_VERSION {
                SEC_EPSA
            } else {
                SEC_CHECKSUM
            };
            if id > max_id {
                return Err(format!(
                    "load: section id {id} is not valid in version {version}"
                ));
            }
            if id as usize >= SEC_COUNT {
                return Err(format!("load: unknown section id {id}"));
            }
            if sections[id as usize].is_some() {
                return Err(format!("load: duplicate section id {id}"));
            }
            let need = (count as usize)
                .checked_mul(4)
                .ok_or_else(|| "load: section size overflow".to_string())?;
            if bytes.len() - pos < need {
                let unit = if id == SEC_NEUR { "words" } else { "floats" };
                return Err(format!(
                    "load: truncated section {id} payload ({count} {unit})"
                ));
            }
            // The checksum section must be EXACTLY one u64 (2 words): a
            // hand-spliced 0-word/1-word/3+-word "checksum" is corruption,
            // not a digest (it would otherwise load as a bogus-but-parseable
            // verdict or shift the whole interpretation of the file).
            if id == SEC_CHECKSUM && count != 2 {
                return Err(format!(
                    "load: section {SEC_CHECKSUM} count {count} != expected 2 (u64 digest)"
                ));
            }
            let mut data = Vec::with_capacity(count as usize);
            for k in 0..count {
                let word = u32::from_le_bytes(
                    bytes[pos..pos + 4].try_into().expect("section word"),
                );
                pos += 4;
                // NEUR and CHECKSUM payloads are RAW u32 words (refractory
                // counters, digest halves): they are decoded VERBATIM and
                // must NOT go through the float finiteness gate (a digest
                // half-word is legal non-finite f32 bits).
                if id != SEC_NEUR && id != SEC_CHECKSUM {
                    let f = f32::from_bits(word);
                    if !f.is_finite() {
                        return Err(format!(
                            "load: non-finite float in section {id} at index {k}"
                        ));
                    }
                }
                data.push(word);
            }
            // The checksum is strictly the LAST section of the frame order
            // (the writer appends it after every payload section). A
            // checksum followed by any other section means re-spliced bytes
            // the writer never produced — refuse rather than trust a digest
            // whose protected range has already been tampered with by the
            // splice itself.
            if id == SEC_CHECKSUM && pos < bytes.len() {
                return Err(format!(
                    "load: {SEC_CHECKSUM} (checksum) must be the last section"
                ));
            }
            if id < SEC_CHECKSUM {
                last_payload_end = pos;
            }
            sections[id as usize] = Some(data);
        }
        // NEUR: the six float lanes of every record must be finite (the
        // u32 lanes refr/pad are integers and are NOT float-checked).
        if let Some(words) = &sections[SEC_NEUR as usize] {
            for r in 0..words.len() / StateBlob::NEUR_WORDS {
                for lane in 0..StateBlob::NEUR_F32_LANES {
                    let w = words[r * StateBlob::NEUR_WORDS + lane];
                    if !f32::from_bits(w).is_finite() {
                        return Err(format!(
                            "load: non-finite float in section {SEC_NEUR} (neur) \
                             at record {r} lane {lane}"
                        ));
                    }
                }
            }
        }
        // v3: the optional header "state" object and the state sections must
        // agree — all four sections present or all four absent.
        for id in SEC_NEUR..=SEC_EPSA {
            let present = sections[id as usize].is_some();
            match state_header {
                Some(_) if !present => {
                    return Err(format!(
                        "load: state header present but section {id} is missing"
                    ));
                }
                None if present => {
                    return Err(format!(
                        "load: state section {id} present but the header has no \
                         state object"
                    ));
                }
                _ => {}
            }
        }
        let expected = [
            topology.synapse_count(),
            topology.out_syn_count(),
            topology.readout as u64,
            // v2: fb = readout × hidden_total (u64 math; was hidden_total²).
            topology.readout as u64 * topology.hidden_total() as u64,
        ];
        let mut out: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for id in 0..4usize {
            let data = sections[id]
                .take()
                .ok_or_else(|| format!("load: missing section {id}"))?;
            if data.len() as u64 != expected[id] {
                return Err(format!(
                    "load: section {id} count {} != expected {}",
                    data.len(),
                    expected[id]
                ));
            }
            out[id] = data.iter().map(|w| f32::from_bits(*w)).collect();
        }
        let [weights, wout, bias, fb] = out;
        // P7 B3 (v4): the learnable hidden bias. A v4 file MUST carry
        // section 8 (strict, like the four parameter sections — its writer
        // always writes it, even all-zeros); a v2/v3 file legitimately
        // lacks it and the loader fills ZEROS (the pre-B3 identity; no
        // error). Section 8 is a PARAMETER section: it deliberately does
        // NOT join the SEC_NEUR..=SEC_EPSA all-four-state-sections rule
        // (see the module-doc distinction) — a v3 file with a state and
        // no section 8 is the normal legacy shape, not an inconsistency.
        let hbias = match sections[SEC_HBIAS as usize].take() {
            Some(data) => {
                let want_ht = u64::from(topology.hidden_total());
                if data.len() as u64 != want_ht {
                    return Err(format!(
                        "load: section {SEC_HBIAS} count {} != expected {want_ht}",
                        data.len(),
                    ));
                }
                data.iter().map(|w| f32::from_bits(*w)).collect()
            }
            None if version >= HBIAS_VERSION => {
                return Err(format!(
                    "load: missing section {SEC_HBIAS} (hbias is required in \
                     version {version} files; zeros-shaped legacy models come \
                     from versions < {HBIAS_VERSION})"
                ));
            }
            None => vec![0.0f32; topology.hidden_total() as usize],
        };
        // ── Integrity checksum verdict (the documented sweep-3 gap) ──────
        //
        // OPTIONAL on read, exactly the t7 l2_wout META-KEY precedent
        // (writer ALWAYS emits; reader: present ⇒ authoritative, absent ⇒
        // sentinel), but as a SECTION. Present ⇒ hard-verify; absent ⇒ load
        // with NO verdict (a v4 file written before the checksum existed —
        // every runs/*.lsnn artifact, e.g. the planned warm-start target
        // runs/t8.lsnn — still loads untouched).
        //
        // WHY this protected byte range: the digest is recomputed over the
        // SAME range the writer hashed — the freshly RE-READ section bytes
        // `[first section header, last payload section end)`, framing words
        // included, checksum frame excluded (`checksum_protected_range`). A
        // reader-side hash over the in-memory image the loader just BUILT
        // would only verify the loader against itself (it would re-hash the
        // section values it already decoded — bit flips would already have
        // been laundered into "legitimate" values long before any verdict);
        // hashing the on-disk bytes they were decoded FROM is what makes a
        // storage flip or a truncated append detectable. Payload values NOT
        // covered: any corruption the header JSON carries (rejected by the
        // strict schema + bound parsing) or the v-word/magic carry
        // (rejected outright) — see the save-side range-seam comment.
        if let Some(words) = sections[SEC_CHECKSUM as usize].take() {
            // Pathological corner first: a file with the checksum section
            // but NO payload sections (last_payload_end still 0) has no
            // range to hash — refuse it before slicing (a
            // `bytes[start..0]` slice would panic; the writer can never
            // produce this shape).
            if last_payload_end == 0 {
                return Err(
                    "load: section 9 (checksum) present but the file carries no \
                     payload sections (truncated or corrupted file)"
                        .to_string(),
                );
            }
            let protected = checksum_protected_range(&bytes, json_len, last_payload_end);
            // words[0] = lo half, words[1] = hi half (little-endian u64).
            let stored = u64::from(words[0]) | (u64::from(words[1]) << 32);
            let h = fnv1a64(protected);
            if h != stored {
                // Silent acceptance of a mismatching digest is exactly the
                // defect this closes: name the file, the section/frame,
                // and both digests.
                return Err(format!(
                    "load {}: section {SEC_CHECKSUM} checksum mismatch \
                     (truncation or corruption): expected digest {h:016x}, \
                     stored {stored:016x}",
                    path.display()
                ));
            }
            // Verdict PASSED — continue (no marker needed: every later
            // section/frame error path rejects independently).
        }
        // ── GAP 2: the resume cursor rides the header unvalidated ────────
        //
        // The state header's cursor/corpus_len are now bound-checked for
        // INTERNAL coherence. Deliberately NOT checked: `cursor <=
        // corpus_len` — the cursor is a CUMULATIVE RING BYTE COUNTER, not
        // an in-corpus offset (src/train.rs:511-531: `pos0 = cursor`
        // verbatim, ring-wrapped per window at `(pos0 % corpus_len)`,
        // train.rs:625; savefile.rs:266-270's own field doc already says
        // "0 = unset"). run_experiments.sh:528 / task.md:563 document the
        // runs/t8.lsnn artifact legitimately storing cursor 192000 over a
        // 1357-byte corpus, and the pre-registered t11w warm start resumes
        // exactly that (task.md:563 "(5)"); a savefile-side `cursor >
        // corpus_len` reject would hard-break that artifact's load (and
        // every future ≥10k-step save — the overflow needs no corruption).
        // An out-of-range-but-same-length cursor is equally harmless at
        // the ring: every window reads `(base + i) % corpus_len`, and
        // train.rs's `cursor > 0 && clen == corpus_len` arm resumes it
        // exactly like any other phase (the saved NEXT-window position is
        // what the ring continues from — no in-validity exists).
        //
        // What IS incoherent (and rejected here): `cursor > 0` with
        // `corpus_len == 0` — no writer can produce that pair (train mode
        // saves stamp corpus_len > 0 — an empty corpus is refused at
        // train.rs:269 before any window; run/chat saves stamp cursor 0
        // with corpus_len 0, src/run.rs:725, src/gpu.rs:3526-3527
        // `cursor: 0, corpus_len: 0`), so the file was truncated,
        // hand-edited or corrupted past the checksum. The mirror
        // `corpus_len > 0` with `cursor == 0` stays legal (a warm-captured
        // but never-advanced state; train.rs's `cursor > 0` arms ignore it
        // without needing a reject — the "no training cursor" notice
        // fires, train.rs:532-534).
        if let Some((_, cursor, corpus_len)) = state_header {
            if cursor > 0 && corpus_len == 0 {
                return Err(format!(
                    "state: cursor {cursor} > 0 but corpus_len is 0 (truncated \
                     or corrupted file)"
                ));
            }
        }
        // v3: rebuild the state blob (all four sections are present here —
        // the consistency check above guaranteed it).
        let state = match state_header {
            Some((batch, cursor, corpus_len)) => {
                let (n_neur, n_y, n_x1in, n_epsa) =
                    StateBlob::expected_len(&topology, batch);
                let neur = sections[SEC_NEUR as usize]
                    .take()
                    .ok_or_else(|| format!("load: missing section {SEC_NEUR}"))?;
                let y = sections[SEC_Y as usize]
                    .take()
                    .ok_or_else(|| format!("load: missing section {SEC_Y}"))?;
                let x1in = sections[SEC_X1IN as usize]
                    .take()
                    .ok_or_else(|| format!("load: missing section {SEC_X1IN}"))?;
                let epsa = sections[SEC_EPSA as usize]
                    .take()
                    .ok_or_else(|| format!("load: missing section {SEC_EPSA}"))?;
                if neur.len() != n_neur {
                    return Err(format!(
                        "load: section {SEC_NEUR} count {} != expected {n_neur}",
                        neur.len()
                    ));
                }
                if y.len() != n_y {
                    return Err(format!(
                        "load: section {SEC_Y} count {} != expected {n_y}",
                        y.len()
                    ));
                }
                if x1in.len() != n_x1in {
                    return Err(format!(
                        "load: section {SEC_X1IN} count {} != expected {n_x1in}",
                        x1in.len()
                    ));
                }
                if epsa.len() != n_epsa {
                    return Err(format!(
                        "load: section {SEC_EPSA} count {} != expected {n_epsa}",
                        epsa.len()
                    ));
                }
                Some(StateBlob {
                    batch,
                    cursor,
                    corpus_len,
                    neur,
                    y: y.iter().map(|w| f32::from_bits(*w)).collect(),
                    x1in: x1in.iter().map(|w| f32::from_bits(*w)).collect(),
                    epsa: epsa.iter().map(|w| f32::from_bits(*w)).collect(),
                })
            }
            None => None,
        };
        // v2 review fix: lambda_reg stays persisted in Meta (train schedule),
        // but NeuronParams.lambda_reg (learn_signal's rate-regulariser
        // weight) must MATCH it or a re-annotated meta.lambda_reg would be
        // silently ignored by the engine. The structural parse default above
        // is replaced here, after meta is available.
        let mut topology = topology;
        topology.neuron.lambda_reg = meta.lambda_reg;
        Ok(Model {
            topology,
            weights,
            wout,
            bias,
            fb,
            hbias,
            meta,
            state,
        })
    }

    /// One-liner: topology summary + meta + buffer sizes (P1/P3 contract
    /// API; consumed by tests and future mode banners).
    #[allow(dead_code)]
    pub fn summary_line(&self) -> String {
        // fb element count is readout × hidden_total (v2 shape).
        let fb_elems = self.topology.readout as u64 * u64::from(self.topology.hidden_total());
        format!(
            "lsnn model: {} | steps {} eta {} eta_out {} eta_bias {} l2_wout {} lambda_reg {} batch {} window {} \
             wout {} fb {} created {}",
            self.topology.summary_line(),
            self.meta.steps_trained,
            self.meta.eta,
            self.meta.eta_out,
            self.meta.eta_bias,
            self.meta.l2_wout,
            self.meta.lambda_reg,
            self.meta.batch,
            self.meta.window,
            self.wout.len(),
            fb_elems,
            self.meta.created
        )
    }

    /// Hand-rolled header JSON — exactly the schema in the module docs.
    /// The optional `"state"` object is emitted only when the model carries
    /// a state blob (it must agree with the state sections in the file).
    fn header_json(&self) -> String {
        let t = &self.topology;
        let n = &t.neuron;
        let m = &self.meta;
        let hidden: Vec<String> = t.hidden.iter().map(|s| s.to_string()).collect();
        let mut s = String::with_capacity(512);
        s.push_str("{\"topology\":{");
        s.push_str(&format!(
            "\"input\":{},\"hidden\":[{}],\"readout\":{},\"dt_ms\":{},",
            t.input,
            hidden.join(","),
            t.readout,
            json_f32(t.dt_ms)
        ));
        s.push_str(&format!(
            "\"alif_fraction\":{},\"refrac_steps\":{},\"tau_m_ms\":{},\"tau_a_ms\":{},\
             \"beta\":{},\"gamma_pd\":{},\"fb_scale\":{},\"r_target\":{},",
            json_f32(n.alif_fraction),
            n.refrac_steps,
            json_f32(n.tau_m_ms),
            json_f32(n.tau_a_ms),
            json_f32(n.beta),
            json_f32(n.gamma_pd),
            json_f32(n.fb_scale),
            json_f32(n.r_target)
        ));
        s.push_str("\"blocks\":[");
        for (i, b) in t.blocks.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"kind\":\"{}\",\"rows\":{},\"cols\":{}}}",
                b.kind, b.rows, b.cols
            ));
        }
        s.push_str("]},");
        // The meta object is assembled on its own so the optional state
        // object can be appended as a THIRD top-level key without
        // disturbing the v2-shaped two-key header. "eta_bias" and
        // "l2_wout" are ALWAYS written (even 0.0 = the unset sentinel /
        // a fresh off value): the loader reads them as OPTIONAL so old
        // headers keep loading.
        let mut meta_part = String::with_capacity(256);
        meta_part.push_str(&format!(
            "\"meta\":{{\"steps_trained\":{},\"eta\":{},\"eta_out\":{},\"eta_bias\":{},\
             \"l2_wout\":{},\"lambda_reg\":{},\"batch\":{},\"window\":{},\"created\":\"{}\"}}",
            m.steps_trained,
            json_f32(m.eta),
            json_f32(m.eta_out),
            json_f32(m.eta_bias),
            json_f32(m.l2_wout),
            json_f32(m.lambda_reg),
            m.batch,
            m.window,
            json_escape(&m.created)
        ));
        s.push_str(&meta_part);
        // v3: the optional "state" object — present iff the file carries the
        // state sections 4..7.
        if let Some(st) = &self.state {
            s.push_str(&format!(
                ",\"state\":{{\"batch\":{},\"cursor\":{},\"corpus_len\":{}}}",
                st.batch, st.cursor, st.corpus_len
            ));
        }
        s.push('}');
        s
    }
}

fn write_section(buf: &mut Vec<u8>, id: u32, data: &[f32]) -> Result<(), String> {
    if data.len() > u32::MAX as usize {
        return Err(format!("save: section {id} exceeds u32 count"));
    }
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for f in data {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    Ok(())
}

/// Raw u32 section payload — the same `[u32 id][u32 count][count × u32le]`
/// layout as [`write_section`], but with the words stored verbatim. Needed
/// for the NEUR section, whose refractory counter is a u32 (a float
/// round-trip would mangle it).
fn write_section_u32(buf: &mut Vec<u8>, id: u32, data: &[u32]) -> Result<(), String> {
    if data.len() > u32::MAX as usize {
        return Err(format!("save: section {id} exceeds u32 count"));
    }
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for w in data {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    Ok(())
}

/// FNV-1a 64-bit (the 32→64 variant of the Fowler–Noll–Vo hash): offset
/// basis `0xcbf29ce484222325`, prime `0x00000100000001b3`, per byte
/// `h = (h ^ byte) * prime`. Dependency-free (checked Cargo.toml first:
/// pollster/bytemuck/wgpu only — no hash crate may be ADDED for this fix),
/// one pass, deterministic across platforms, and trivially re-implementable
/// by an external verifier pinning the format. Documented constants match
/// the canonical FNV-1a 64 specification (and its known test vectors).
pub const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64 over a byte slice (the checksum's whole algorithm; public for
/// the contract tests that pin the digest against the canonical vectors).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A64_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A64_PRIME);
    }
    h
}

/// Frame of the trailing integrity-checksum section the v4 writer appends
/// AFTER every payload section: `[u32 id 9][u32 count 2][u64le digest]`.
/// `digest` is the ALREADY-COMPUTED FNV-1a 64 over the serialized byte
/// range the section protects — from the first section header byte to the
/// end of the last payload section (see the module doc + the `save` call
/// site for the WHY of the range). 2 words = one u64: the checksum rides
/// the same every-section `[id][count][count × u32le]` framing the loader
/// parses, so no special reader arm is needed beyond accepting/
/// optionally-demanding id 9.
fn write_checksum_section(buf: &mut Vec<u8>, digest: u64) -> Result<(), String> {
    write_section_u32(buf, SEC_CHECKSUM, &[digest as u32, (digest >> 32) as u32])
}

/// Recompute the writer's protected byte range from the ON-DISK section
/// bytes the loader just parsed: `[8-byte magic+version+json_len prefix |
/// json_len-byte header][section frames...]` — the range STARTS at the
/// first section header (16 + json_len) and ENDS at the last payload
/// section's last payload byte (the checksum section's own frame +
/// payload are EXCLUDED: the digest cannot include itself; excluding only
/// the framing while hashing the payload words would also be defensible,
/// but hashing the whole range INCLUDING all framing bytes gives the
/// verifier strictly more covered mutations — a tampered or duplicated
/// frame header of any payload section flips the digest too).
///
/// Returns the byte range as a slice of `bytes` — the caller hashes this
/// SAME slice both for the verdict computation and (after the section
/// loop) for the expected-digest comparison, so a mid-loop truncation or
/// a re-spliced file always invalidates cleanly (see the call-site WHY).
fn checksum_protected_range<'a>(
    bytes: &'a [u8],
    json_len: usize,
    last_payload_end: usize,
) -> &'a [u8] {
    &bytes[16 + json_len..last_payload_end]
}

/// f32 → JSON number token, bit-exactly: `{:e}` shortest roundtrip digits,
/// verified at write time, with the `f32bits:` string-marker fallback for
/// pathological/non-finite values.
pub fn json_f32(v: f32) -> String {
    if v.is_finite() {
        let s = format!("{:e}", v);
        if s.parse::<f32>()
            .map(|p| p.to_bits() == v.to_bits())
            .unwrap_or(false)
        {
            return s;
        }
    }
    format!("f32bits:{:08x}", v.to_bits())
}

/// JSON string escaping (quotes, backslash, control chars as \\u00XX).
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Current UTC wall clock as `YYYY-MM-DDTHH:MM:SSZ` via the hand-rolled
/// days-from-civil inverse (Hinnant's civil_from_days).
pub fn created_now() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400) as u32;
    format_timestamp(days, sod)
}

fn format_timestamp(days: i64, sec_of_day: u32) -> String {
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        sec_of_day / 3600,
        (sec_of_day % 3600) / 60,
        sec_of_day % 60
    )
}

/// Days since 1970-01-01 → (year, month, day), Howard Hinnant's algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (y + i64::from(m <= 2), m, d)
}

const TOPOLOGY_KEYS: &[&str] = &[
    "input",
    "hidden",
    "readout",
    "dt_ms",
    "alif_fraction",
    "refrac_steps",
    "tau_m_ms",
    "tau_a_ms",
    "beta",
    "gamma_pd",
    "fb_scale",
    // v2 review fix: r_target is a LIVE training parameter (--r-target, fed
    // into params_of's rate regulariser) — persisting it here stops save→load
    // from silently resetting it to the structural default.
    "r_target",
    "blocks",
];
const META_KEYS: &[&str] = &[
    "steps_trained",
    "eta",
    "eta_out",
    // "eta_bias" (the --eta-bias feature) is the meta's OTHER optional key:
    // the current writer always emits it, but old headers legitimately lack
    // it and must keep loading (the loader fills Meta::default's 0.0 = the
    // unset sentinel, see the Meta field doc).
    // "l2_wout" (the --l2-wout feature) rides the SAME optional-key
    // precedent, byte-shape identical: absent in pre-l2-wout headers ⇒
    // 0.0 = the unset sentinel on read.
    "lambda_reg",
    "batch",
    "window",
    "created",
];
/// The meta schema keys that may be ABSENT in old (pre-eta-bias) headers and
/// are then filled with the `Meta::default` sentinel (0.0). "l2_wout" joins
/// with the exact same read/absence semantics as "eta_bias" (the freshest
/// test-pinned precedent in this codebase).
const META_KEYS_OPTIONAL: &[&str] = &["eta_bias", "l2_wout"];

/// Strict object schema: every schema key exactly once, no unknown keys.
fn check_keys(obj: &[(String, json::Json)], schema: &[&str], what: &str) -> Result<(), String> {
    check_keys_opt(obj, schema, &[], what)
}

/// Strict object schema with OPTIONAL keys: every `required` key exactly
/// once, every `optional` key at most once, no unknown keys. The optional
/// set exists because the v3 header's `"state"` object is present only in
/// files that carry the state sections.
fn check_keys_opt(
    obj: &[(String, json::Json)],
    required: &[&str],
    optional: &[&str],
    what: &str,
) -> Result<(), String> {
    for (k, _) in obj {
        if !required.contains(&k.as_str()) && !optional.contains(&k.as_str()) {
            return Err(format!("{what}: unknown key '{k}'"));
        }
    }
    for req in required {
        if obj.iter().filter(|(k, _)| k == req).count() != 1 {
            return Err(format!("{what}: key '{req}' missing or duplicated"));
        }
    }
    for opt in optional {
        if obj.iter().filter(|(k, _)| k == opt).count() > 1 {
            return Err(format!("{what}: key '{opt}' duplicated"));
        }
    }
    Ok(())
}

fn kind_from_name(s: &str) -> Result<BlockKind, String> {
    match s {
        "input" => Ok(BlockKind::Input),
        "recurrent" => Ok(BlockKind::Recurrent),
        "feedforward" => Ok(BlockKind::FeedForward),
        "feedback" => Ok(BlockKind::Feedback),
        "readout-main" => Ok(BlockKind::ReadoutMain),
        // The ReadoutSkip block was removed from the engine; models written
        // before the removal still carry that block kind, which no longer
        // parses — refuse them with a targeted message (the savefile
        // load-rejection test exercises exactly this arm).
        "readout-skip" => Err(format!(
            "topology.blocks: kind 'readout-skip' was removed (models written \
             before the skip-block removal are unsupported); retrain or \
             regenerate the model to write version {VERSION}"
        )),
        other => Err(format!("topology.blocks: unknown kind '{other}'")),
    }
}

fn parse_topology_header(
    j: &json::Json,
) -> Result<
    (
        u32,
        u32,
        Vec<u32>,
        f32,
        NeuronParams,
        Vec<(BlockKind, u32, u32)>,
    ),
    String,
> {
    let top = j
        .get("topology")
        .ok_or("header: missing 'topology'")?
        .as_obj()
        .map_err(|e| format!("header topology: {e}"))?;
    check_keys(top, TOPOLOGY_KEYS, "topology")?;
    let g = |k: &str| -> Result<&json::Json, String> {
        j.get("topology")
            .and_then(|t| t.get(k))
            .ok_or_else(|| format!("topology: missing '{k}'"))
    };
    let input = g("input")?.as_u32()?;
    if input == 0 {
        return Err("topology: input must be > 0".to_string());
    }
    let readout = g("readout")?.as_u32()?;
    if readout == 0 {
        return Err("topology: readout must be > 0".to_string());
    }
    let hidden_arr = g("hidden")?
        .as_arr()
        .map_err(|e| format!("topology.hidden: {e}"))?;
    if hidden_arr.len() < 2 {
        return Err(format!(
            "topology: need >= 2 hidden layers, got {}",
            hidden_arr.len()
        ));
    }
    let mut hidden = Vec::with_capacity(hidden_arr.len());
    for (i, h) in hidden_arr.iter().enumerate() {
        let s = h
            .as_u32()
            .map_err(|e| format!("topology.hidden[{i}]: {e}"))?;
        if s == 0 {
            return Err(format!("topology.hidden[{i}] must be > 0"));
        }
        hidden.push(s);
    }
    let dt_ms = g("dt_ms")?.as_f32()?;
    let alif_fraction = g("alif_fraction")?.as_f32()?;
    let refrac_steps = g("refrac_steps")?.as_u32()?;
    let tau_m_ms = g("tau_m_ms")?.as_f32()?;
    let tau_a_ms = g("tau_a_ms")?.as_f32()?;
    let beta = g("beta")?.as_f32()?;
    let gamma_pd = g("gamma_pd")?.as_f32()?;
    let fb_scale = g("fb_scale")?.as_f32()?;
    // v2 review fix: r_target is REQUIRED now (it is a live training param
    // fed to the rate regulariser; v1 files never carried it, and the old
    // hardcoded 10.0 made save→load silently reset the CLI flag). Same
    // finite >= 0 discipline as the other schedule floats.
    let r_target = g("r_target")?.as_f32()?;
    if !r_target.is_finite() || r_target < 0.0 {
        return Err(format!(
            "topology: r_target must be finite >= 0, got {r_target}"
        ));
    }
    let neuron = NeuronParams {
        tau_m_ms,
        tau_a_ms,
        beta,
        gamma_pd,
        alif_fraction,
        refrac_steps,
        r_target,
        lambda_reg: 0.001, // replaced with meta.lambda_reg in Model::load
        fb_scale,
    };
    let blocks_arr = g("blocks")?
        .as_arr()
        .map_err(|e| format!("topology.blocks: {e}"))?;
    let mut raw_blocks = Vec::with_capacity(blocks_arr.len());
    for (i, b) in blocks_arr.iter().enumerate() {
        let fields = b
            .as_obj()
            .map_err(|e| format!("topology.blocks[{i}]: {e}"))?;
        check_keys(fields, &["kind", "rows", "cols"], "topology.blocks")?;
        let kind = kind_from_name(b.get("kind").and_then(|k| k.as_str().ok()).unwrap_or(""))?;
        let rows = b
            .get("rows")
            .ok_or("topology.blocks: missing 'rows'")?
            .as_u32()?;
        let cols = b
            .get("cols")
            .ok_or("topology.blocks: missing 'cols'")?
            .as_u32()?;
        if rows == 0 || cols == 0 {
            return Err(format!("topology.blocks[{i}]: rows/cols must be > 0"));
        }
        raw_blocks.push((kind, rows, cols));
    }
    Ok((input, readout, hidden, dt_ms, neuron, raw_blocks))
}

fn parse_meta_header(j: &json::Json) -> Result<Meta, String> {
    let fields = j
        .get("meta")
        .ok_or("header: missing 'meta'")?
        .as_obj()
        .map_err(|e| format!("header meta: {e}"))?;
    // "eta_bias" and "l2_wout" are OPTIONAL (old pre-eta-bias headers
    // legitimately lack them; the loader fills the Meta::default 0.0 = the
    // unset sentinel, see the Meta field docs + META_KEYS_OPTIONAL). No
    // other legacy key may be absent, and unknown keys stay strict-error.
    check_keys_opt(fields, META_KEYS, META_KEYS_OPTIONAL, "meta")?;
    let g = |k: &str| -> Result<&json::Json, String> {
        j.get("meta")
            .and_then(|m| m.get(k))
            .ok_or_else(|| format!("meta: missing '{k}'"))
    };
    let steps_trained = g("steps_trained")?.as_u64()?;
    let eta = g("eta")?.as_f32()?;
    let eta_out = g("eta_out")?.as_f32()?;
    // Optional on READ (old files): absent keys load as 0.0 (the unset
    // sentinel — train.rs's rate injection then fills it from the CLI).
    let eta_bias = fields
        .iter()
        .find(|(k, _)| k == "eta_bias")
        .map(|(_, v)| v.as_f32())
        .transpose()?
        .unwrap_or(0.0);
    // "l2_wout": the identical optional-key shape (the eta_bias precedent,
    // byte-for-byte) — absent in old headers ⇒ 0.0 = the unset sentinel.
    let l2_wout = fields
        .iter()
        .find(|(k, _)| k == "l2_wout")
        .map(|(_, v)| v.as_f32())
        .transpose()?
        .unwrap_or(0.0);
    let lambda_reg = g("lambda_reg")?.as_f32()?;
    let batch = g("batch")?.as_u32()?;
    let window = g("window")?.as_u32()?;
    let created = g("created")?.as_str()?.to_string();
    if created.is_empty() {
        return Err("meta: created must be a non-empty string".to_string());
    }
    if batch == 0 || window == 0 {
        return Err("meta: batch and window must be >= 1".to_string());
    }
    Ok(Meta {
        steps_trained,
        eta,
        eta_out,
        eta_bias,
        l2_wout,
        lambda_reg,
        batch,
        window,
        created,
    })
}

/// Optional v3 header object `"state"`: `{"batch":N,"cursor":U,"corpus_len":U}`.
/// Returns `None` when the key is absent (a v2-shaped header, i.e. a file
/// without state sections), else the `(batch, cursor, corpus_len)` triple.
fn parse_state_header(j: &json::Json) -> Result<Option<(u32, u64, u64)>, String> {
    let Some(obj) = j.get("state") else {
        return Ok(None);
    };
    let fields = obj
        .as_obj()
        .map_err(|e| format!("header state: {e}"))?;
    check_keys(fields, &["batch", "cursor", "corpus_len"], "state")?;
    let g = |k: &str| -> Result<&json::Json, String> {
        j.get("state")
            .and_then(|s| s.get(k))
            .ok_or_else(|| format!("state: missing '{k}'"))
    };
    let batch = g("batch")?.as_u32()?;
    if batch == 0 {
        return Err("state: batch must be >= 1".to_string());
    }
    let cursor = g("cursor")?.as_u64()?;
    let corpus_len = g("corpus_len")?.as_u64()?;
    Ok(Some((batch, cursor, corpus_len)))
}

/// Minimal strict JSON (RFC 8259 subset) recursive-descent parser used for
/// the savefile header. Supports null/bool/numbers (via f64)/strings with
/// `\uXXXX` (BMP + surrogate pairs)/nested arrays and objects; rejects
/// trailing content and nesting deeper than 128.
pub mod json {
    #[derive(Debug, Clone, PartialEq)]
    pub enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        /// Parse a complete JSON document; trailing content is an error.
        pub fn parse(s: &str) -> Result<Json, String> {
            let mut p = P { b: s.as_bytes(), i: 0 };
            p.ws();
            let v = p.value(0)?;
            p.ws();
            if p.i != p.b.len() {
                return Err(format!("trailing content at byte {}", p.i));
            }
            Ok(v)
        }

        /// First value for `key` if this is an object.
        pub fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }

        pub fn as_obj(&self) -> Result<&[(String, Json)], String> {
            match self {
                Json::Obj(v) => Ok(v),
                other => Err(format!("expected object, got {}", other.tn())),
            }
        }

        pub fn as_arr(&self) -> Result<&[Json], String> {
            match self {
                Json::Arr(v) => Ok(v),
                other => Err(format!("expected array, got {}", other.tn())),
            }
        }

        pub fn as_str(&self) -> Result<&str, String> {
            match self {
                Json::Str(s) => Ok(s),
                other => Err(format!("expected string, got {}", other.tn())),
            }
        }

        pub fn as_u64(&self) -> Result<u64, String> {
            match self {
                // `v <= u64::MAX as f64` admits values between 2^63 and 2^64
                // that f64 rounds UP to exactly 2^64 — `as u64` would then
                // silently saturate; require the f64 to round-trip
                // (`v as u64 as f64 == v`) so only exactly-representable
                // integers are accepted, everything else is a loud error.
                Json::Num(v) if v.is_finite() && *v >= 0.0 && v.fract() == 0.0
                    && *v <= u64::MAX as f64 && *v as u64 as f64 == *v =>
                {
                    Ok(*v as u64)
                }
                other => Err(format!("expected non-negative integer, got {}", other.tn())),
            }
        }

        pub fn as_u32(&self) -> Result<u32, String> {
            let u = self.as_u64()?;
            if u <= u32::MAX as u64 {
                Ok(u as u32)
            } else {
                Err(format!("integer {u} exceeds u32"))
            }
        }

        pub fn as_f32(&self) -> Result<f32, String> {
            match self {
                Json::Num(v) => {
                    let f = *v as f32;
                    if v.is_finite() && f.is_finite() {
                        Ok(f)
                    } else {
                        Err(format!("float {v} out of f32 range"))
                    }
                }
                Json::Str(s)
                    if s.len() == 16
                        && s.starts_with("f32bits:")
                        // Strict decode (v2 review fix): exactly eight
                        // LOWERCASE hex digits, no sign — a `+`/`-` prefix
                        // (or uppercase/short digits) used to fail
                        // from_str_radix on `+` only, while `-ff…` never
                        // appeared because json_f32 never emits signs; the
                        // explicit check keeps the marker canonical and
                        // rejects hand-edited junk loudly.
                        && {
                            let d = s[8..].as_bytes();
                            d.len() == 8 && d.iter().all(|&c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
                        } =>
                {
                    let bits =
                        u32::from_str_radix(&s[8..], 16)
                            .map_err(|_| format!("bad f32bits marker '{s}'"))?;
                    let f = f32::from_bits(bits);
                    if f.is_finite() {
                        Ok(f)
                    } else {
                        Err(format!("f32bits marker '{s}' is non-finite"))
                    }
                }
                other => Err(format!("expected number, got {}", other.tn())),
            }
        }

        fn tn(&self) -> &'static str {
            match self {
                Json::Null => "null",
                Json::Bool(_) => "bool",
                Json::Num(_) => "number",
                Json::Str(_) => "string",
                Json::Arr(_) => "array",
                Json::Obj(_) => "object",
            }
        }
    }

    const MAX_DEPTH: usize = 128;

    /// Free-function alias so call sites can write `json::parse(s)` as well
    /// as `json::Json::parse(s)` (test ergonomics alias; see tests above).
    #[allow(dead_code)]
    pub fn parse(s: &str) -> Result<Json, String> {
        Json::parse(s)
    }

    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }

    impl<'a> P<'a> {
        fn ws(&mut self) {
            while matches!(
                self.b.get(self.i),
                Some(b' ' | b'\t' | b'\n' | b'\r')
            ) {
                self.i += 1;
            }
        }

        fn value(&mut self, depth: usize) -> Result<Json, String> {
            if depth > MAX_DEPTH {
                return Err("nesting too deep".to_string());
            }
            match self.b.get(self.i) {
                Some(b'{') => self.object(depth),
                Some(b'[') => self.array(depth),
                Some(b'"') => Ok(Json::Str(self.string()?)),
                Some(b't') => self.lit("true", Json::Bool(true)),
                Some(b'f') => self.lit("false", Json::Bool(false)),
                Some(b'n') => self.lit("null", Json::Null),
                Some(&c) if c == b'-' || c.is_ascii_digit() => self.number(),
                Some(&c) => Err(format!("unexpected byte 0x{c:02x} at {}", self.i)),
                None => Err("unexpected end of input".to_string()),
            }
        }

        fn lit(&mut self, word: &str, v: Json) -> Result<Json, String> {
            if self.b[self.i..].starts_with(word.as_bytes()) {
                self.i += word.len();
                Ok(v)
            } else {
                Err(format!("bad literal at byte {}", self.i))
            }
        }

        fn number(&mut self) -> Result<Json, String> {
            let start = self.i;
            if self.b.get(self.i) == Some(&b'-') {
                self.i += 1;
            }
            // RFC 8259: one `0` alone is legal, but a multi-digit integer
            // must not START with `0` (`01`/`-01` were previously accepted
            // and silently parsed as their numeric value — now a syntax
            // error so malformed headers fail at the parser).
            if self.b.get(self.i) == Some(&b'0') {
                self.i += 1;
            } else {
                let mut int_digits = 0;
                while matches!(self.b.get(self.i), Some(&c) if c.is_ascii_digit()) {
                    self.i += 1;
                    int_digits += 1;
                }
                if int_digits == 0 {
                    return Err(format!("bad number at byte {start}"));
                }
            }
            if self.b.get(self.i) == Some(&b'.') {
                self.i += 1;
                let mut frac = 0;
                while matches!(self.b.get(self.i), Some(&c) if c.is_ascii_digit()) {
                    self.i += 1;
                    frac += 1;
                }
                if frac == 0 {
                    return Err(format!("bad number at byte {start}"));
                }
            }
            if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                let mut exp = 0;
                while matches!(self.b.get(self.i), Some(&c) if c.is_ascii_digit()) {
                    self.i += 1;
                    exp += 1;
                }
                if exp == 0 {
                    return Err(format!("bad number at byte {start}"));
                }
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).expect("number is ASCII");
            let v: f64 = s
                .parse()
                .map_err(|_| format!("bad number '{s}' at byte {start}"))?;
            Ok(Json::Num(v))
        }

        fn string(&mut self) -> Result<String, String> {
            self.i += 1; // opening quote
            let mut out = String::new();
            loop {
                match self.b.get(self.i) {
                    None => return Err("unterminated string".to_string()),
                    Some(b'"') => {
                        self.i += 1;
                        return Ok(out);
                    }
                    Some(b'\\') => {
                        self.i += 1;
                        match self.b.get(self.i) {
                            Some(b'"') => out.push('"'),
                            Some(b'\\') => out.push('\\'),
                            Some(b'/') => out.push('/'),
                            Some(b'b') => out.push('\u{8}'),
                            Some(b'f') => out.push('\u{c}'),
                            Some(b'n') => out.push('\n'),
                            Some(b'r') => out.push('\r'),
                            Some(b't') => out.push('\t'),
                            Some(b'u') => {
                                self.i += 1;
                                let cp = self.hex4()?;
                                out.push(self.unicode(cp)?);
                                continue;
                            }
                            _ => return Err(format!("bad escape at byte {}", self.i)),
                        }
                        self.i += 1;
                    }
                    Some(&c) if c < 0x20 => {
                        return Err(format!(
                            "raw control byte 0x{c:02x} in string at {}",
                            self.i
                        ));
                    }
                    Some(&lead) => {
                        let len = utf8_len(lead);
                        let chunk = std::str::from_utf8(
                            self.b.get(self.i..self.i + len)
                                .ok_or_else(|| "unterminated string".to_string())?,
                        )
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                        out.push_str(chunk);
                        self.i += len;
                    }
                }
            }
        }

        fn hex4(&mut self) -> Result<u32, String> {
            if self.i + 4 > self.b.len() {
                return Err("truncated \\u escape".to_string());
            }
            let s = std::str::from_utf8(&self.b[self.i..self.i + 4])
                .map_err(|_| "bad \\u escape".to_string())?;
            let v = u32::from_str_radix(s, 16).map_err(|_| format!("bad \\u escape '{s}'"))?;
            self.i += 4;
            Ok(v)
        }

        fn unicode(&mut self, cp: u32) -> Result<char, String> {
            if !(0xD800..0xE000).contains(&cp) {
                return char::from_u32(cp)
                    .ok_or_else(|| format!("bad \\u codepoint U+{cp:04X}"));
            }
            if !(0xD800..0xDC00).contains(&cp) {
                return Err(format!("lone low surrogate U+{cp:04X}"));
            }
            if self.b.get(self.i) != Some(&b'\\') || self.b.get(self.i + 1) != Some(&b'u') {
                return Err("lone high surrogate".to_string());
            }
            self.i += 2;
            let lo = self.hex4()?;
            if !(0xDC00..0xE000).contains(&lo) {
                return Err(format!("bad low surrogate U+{lo:04X}"));
            }
            let c = 0x1_0000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            char::from_u32(c).ok_or_else(|| "bad astral codepoint".to_string())
        }

        fn object(&mut self, depth: usize) -> Result<Json, String> {
            self.i += 1; // '{'
            self.ws();
            let mut m: Vec<(String, Json)> = Vec::new();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(Json::Obj(m));
            }
            loop {
                self.ws();
                if self.b.get(self.i) != Some(&b'"') {
                    return Err(format!("expected string key at byte {}", self.i));
                }
                let k = self.string()?;
                self.ws();
                if self.b.get(self.i) != Some(&b':') {
                    return Err(format!("expected ':' at byte {}", self.i));
                }
                self.i += 1;
                self.ws();
                let v = self.value(depth + 1)?;
                m.push((k, v));
                self.ws();
                match self.b.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return Ok(Json::Obj(m));
                    }
                    _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
                }
            }
        }

        fn array(&mut self, depth: usize) -> Result<Json, String> {
            self.i += 1; // '['
            self.ws();
            let mut a: Vec<Json> = Vec::new();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(Json::Arr(a));
            }
            loop {
                self.ws();
                let v = self.value(depth + 1)?;
                a.push(v);
                self.ws();
                match self.b.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(Json::Arr(a));
                    }
                    _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
                }
            }
        }
    }

    fn utf8_len(lead: u8) -> usize {
        match lead {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            _ => 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::BlockKind;

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "lsnn_{}_{}_{}.lsnn",
            std::process::id(),
            nanos,
            tag
        ))
    }

    fn small_topo() -> Topology {
        Topology::from_hidden(&[4, 4], NeuronParams::default()).unwrap()
    }

    fn assert_bits_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "float index {i}");
        }
    }

    // ---------- json parser ----------

    #[test]
    fn json_nested_values() {
        let j = json::parse(
            r#"{"a":1,"b":[true,null,-2.5,{"c":"x\ny\u00e9"}],"d":"a\\b"}"#,
        )
        .unwrap();
        assert_eq!(j.get("a").unwrap().as_u32().unwrap(), 1);
        let b = j.get("b").unwrap().as_arr().unwrap();
        assert_eq!(b.len(), 4);
        assert!(matches!(b[0], json::Json::Bool(true)));
        assert!(matches!(b[1], json::Json::Null));
        assert_eq!(b[2].as_f32().unwrap(), -2.5);
        assert_eq!(b[3].get("c").unwrap().as_str().unwrap(), "x\nyé");
        assert_eq!(j.get("d").unwrap().as_str().unwrap(), "a\\b");
        assert!(j.get("zzz").is_none());
        assert!(matches!(j, json::Json::Obj(_)));
    }

    #[test]
    fn json_escapes_and_unicode() {
        let j = json::Json::parse("\"\\uD83D\\uDE00\\u0041\\u00e9\\b\\f\\/\"").unwrap();
        assert_eq!(j.as_str().unwrap(), "\u{1F600}Aé\u{8}\u{c}/");
        assert!(json::parse("\"\\uD800\"").is_err(), "lone high surrogate");
        assert!(json::parse("\"\\uDC00\"").is_err(), "lone low surrogate");
        assert!(json::parse("\"\\uD83Dxx\"").is_err());
    }

    #[test]
    fn json_numbers() {
        assert_eq!(json::parse("-0").unwrap().as_u64().unwrap(), 0);
        assert_eq!(json::parse("1E+2").unwrap().as_u64().unwrap(), 100);
        assert_eq!(json::parse("0.5e-2").unwrap().as_f32().unwrap(), 0.005);
        assert_eq!(json::parse("42").unwrap().as_u32().unwrap(), 42);
        assert!(json::parse("1.5").unwrap().as_u64().is_err());
        assert!(json::parse("-1").unwrap().as_u32().is_err());
        assert!(json::parse("1e999").unwrap().as_f32().is_err(), "inf out of f32");
        assert!(json::parse("\"f32bits:7fc00000\"").unwrap().as_f32().is_err(), "NaN rejected");
        assert_eq!(
            json::parse("\"f32bits:3f800000\"").unwrap().as_f32().unwrap(),
            1.0f32
        );
    }

    #[test]
    fn json_syntax_errors() {
        let bad = [
            "{",
            "}",
            "[1,]",
            "\"abc",
            "\"a\\x\"",
            "--1",
            "1e",
            "1.2.3",
            "{\"a\":}",
            "{\"a\" 1}",
            "tru",
            "nul",
            "{\"a\":1}x",
            "1 2",
            "[1 2]",
            "{\"a\":1,}",
            "",
        ];
        for s in bad {
            assert!(json::parse(s).is_err(), "expected error for {s:?}");
        }
        assert!(json::parse("{}").is_ok());
        assert!(json::parse("[]").is_ok());
        assert!(json::parse("{\"a\":1}").is_ok());
    }

    #[test]
    fn json_depth_limit() {
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(json::parse(&deep).is_err());
        let ok = format!("{}{}", "[".repeat(100), "]".repeat(100));
        assert!(json::parse(&ok).is_ok());
    }

    // ---------- f32 <-> JSON roundtrip ----------

    #[test]
    fn f32_json_roundtrip_bit_exact() {
        let mut vals = vec![
            f32::MIN,
            f32::MAX,
            f32::MIN_POSITIVE,
            -0.0,
            0.0,
            1.0,
            -1.0,
            f32::EPSILON,
            f32::MIN_POSITIVE / 2.0,
            f32::MIN_POSITIVE * 3.0,
            1.5,
            0.07,
            -0.001,
        ];
        let mut rng = SplitMix64::new(0xF0A7_BEEF);
        while vals.len() < 113 {
            let bits = rng.next_u64() as u32;
            if bits & 0x7F80_0000 == 0x7F80_0000 {
                continue; // inf/nan pattern
            }
            vals.push(f32::from_bits(bits));
        }
        for &v in &vals {
            assert!(v.is_finite());
            let s = json_f32(v);
            let j = json::Json::parse(&s).unwrap();
            let back = j.as_f32().unwrap();
            assert_eq!(back.to_bits(), v.to_bits(), "f32 {v:e} -> '{s}' -> {back:e}");
        }
        // -0.0 must keep its sign bit
        assert_eq!(json_f32(-0.0), "-0e0");
    }

    // ---------- created timestamp ----------

    #[test]
    fn meta_default_created_is_epoch() {
        let m = Meta::default();
        assert_eq!(m.created, "1970-01-01T00:00:00Z");
        assert_eq!(m.steps_trained, 0);
        assert_eq!(m.batch, 1);
        assert_eq!(m.window, 32);
        assert!(Model::new_random(small_topo(), 1, m).summary_line().contains("lsnn model:"));
    }

    #[test]
    fn civil_from_days_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(31), (1970, 2, 1));
        assert_eq!(civil_from_days(365), (1971, 1, 1));
        assert_eq!(civil_from_days(789), (1972, 2, 29));
        assert_eq!(civil_from_days(11016), (2000, 2, 29));
        assert_eq!(
            format_timestamp(789, 45_296),
            "1972-02-29T12:34:56Z"
        );
    }

    #[test]
    fn created_now_format() {
        let s = created_now();
        assert_eq!(s.len(), 20, "got '{s}'");
        assert_eq!(&s[4..5], "-");
        assert_eq!(&s[7..8], "-");
        assert_eq!(&s[10..11], "T");
        assert_eq!(&s[13..14], ":");
        assert_eq!(&s[16..17], ":");
        assert!(s.ends_with('Z'));
        let month: u32 = s[5..7].parse().unwrap();
        assert!((1..=12).contains(&month), "month {month} in '{s}'");
        let day: u32 = s[8..10].parse().unwrap();
        assert!((1..=31).contains(&day), "day {day} in '{s}'");
        assert!(Meta::now().created.len() == 20);
    }

    // ---------- new_random determinism / inhibition ----------

    #[test]
    fn new_random_determinism_and_shapes() {
        let topo = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        let a = Model::new_random(topo.clone(), 7, Meta::default());
        let b = Model::new_random(topo.clone(), 7, Meta::default());
        assert_eq!(a.weights.len() as u64, topo.synapse_count());
        assert_eq!(a.wout.len() as u64, topo.out_syn_count());
        // v2 shape: fb is [readout × hidden_total].
        assert_eq!(a.fb.len(), topo.readout as usize * topo.hidden_total() as usize);
        assert_eq!(a.bias.len(), topo.readout as usize);
        assert!(a.bias.iter().all(|&x| x == 0.0));
        assert!(a.weights.iter().all(|x| x.is_finite()));
        assert_bits_eq(&a.weights, &b.weights);
        assert_bits_eq(&a.wout, &b.wout);
        assert_bits_eq(&a.fb, &b.fb);
            let c = Model::new_random(topo, 8, Meta::default());
        assert!(a
            .weights
            .iter()
            .zip(&c.weights)
            .any(|(x, y)| x.to_bits() != y.to_bits()));
    }

    // ---------- --init-wout: fresh-readout init modes ----------

    #[test]
    fn init_wout_modes_gauss_pin_bounds_and_biases_untouched() {
        let topo = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        let seed = 42u64;
        let gauss = Model::new_random_wout_mode(topo.clone(), seed, Meta::default(), WoutInit::Gauss);
        let zero = Model::new_random_wout_mode(topo.clone(), seed, Meta::default(), WoutInit::Zero);
        let small = Model::new_random_wout_mode(topo.clone(), seed, Meta::default(), WoutInit::Small);

        // Pre-flag regression pin: the Gauss arm must reproduce the EXACT
        // legacy expression — the `SALT_WOUT` salted stream, one
        // `gauss()` draw per out-synapse, scaled by 1/sqrt(hidden_total)
        // (bit-identical, replayed independently of the constructor).
        let total = topo.hidden_total() as usize;
        let std_out = 1.0 / (total as f32).sqrt();
        let mut r = SplitMix64::new(salt(seed, SALT_WOUT));
        for (i, w) in gauss.wout.iter().enumerate() {
            let expected = r.gauss() * std_out;
            assert_eq!(
                w.to_bits(), expected.to_bits(),
                "gauss wout[{i}] drifted off the pre-flag expression"
            );
        }

        // zero: every WOUT element is the exact +0.0 (all-zero bits).
        assert_eq!(zero.wout.len() as u64, topo.out_syn_count());
        assert!(
            zero.wout.iter().all(|&x| x.to_bits() == 0.0f32.to_bits()),
            "zero mode must be bit-zero everywhere"
        );
        // small: bit-exactly the SAME draws scaled by 0.01 (one f32
        // multiply after the gauss*std product), so every |value| stays
        // within the gauss bound x 0.01 (+ an epsilon for the multiply's
        // own rounding).
        let gauss_max = gauss.wout.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        for (i, w) in small.wout.iter().enumerate() {
            assert_eq!(
                w.to_bits(),
                (gauss.wout[i] * WOUT_SMALL_SCALE).to_bits(),
                "small wout[{i}] is not the gauss draw x 0.01"
            );
            assert!(
                w.abs() <= gauss_max * WOUT_SMALL_SCALE + 1e-9,
                "small wout[{i}] {w} exceeds gauss bound {gauss_max} x 0.01"
            );
        }

        // BIASES are NEVER affected: readout bias and hidden HBIAS stay at
        // their all-zero fresh init on every path (bit-zero).
        for (label, m) in [("gauss", &gauss), ("zero", &zero), ("small", &small)] {
            assert!(
                m.bias.iter().all(|&x| x.to_bits() == 0.0f32.to_bits()),
                "{label}: readout bias must stay zero"
            );
            assert!(
                m.hbias.iter().all(|&x| x.to_bits() == 0.0f32.to_bits()),
                "{label}: hidden bias must stay zero"
            );
        }
        // Only WOUT differs: the packed weights and FB buffers are
        // bit-identical across the three modes (the zero mode consumes no
        // wout-stream draws, so no other family's stream can shift).
        assert_bits_eq(&gauss.weights, &zero.weights);
        assert_bits_eq(&gauss.fb, &zero.fb);
        assert_bits_eq(&zero.weights, &small.weights);
        assert_bits_eq(&zero.fb, &small.fb);
    }

    #[test]
    fn inhibition_columns_recurrent_block() {
        // Pick a seed whose recurrent-block mask has BOTH inhibited and plain
        // columns, replaying the documented draw order (Input block consumes
        // rows*cols = 4*256 gauss draws first, then 4 column mask draws).
        let mut seed = 0u64;
        let mut mask: Vec<bool> = Vec::new();
        for s in 1..=2000u64 {
            let mut r = SplitMix64::new(salt(s, SALT_WEIGHTS));
            for _ in 0..(4 * 256) {
                r.gauss(); // Input block entries
            }
            let m: Vec<bool> = (0..4).map(|_| r.next_f32() < INHIB_FRACTION).collect();
            let n_inh = m.iter().filter(|&&x| x).count();
            if n_inh >= 1 && n_inh <= 3 {
                seed = s;
                mask = m;
                break;
            }
        }
        assert!(seed != 0, "no usable seed found");

        let topo = small_topo();
        let model = Model::new_random(topo.clone(), seed, Meta::default());

        // Replay the documented draw order and reconstruct the whole
        // recurrent block; it must match the stored weights bit-for-bit.
        let rec = &topo.blocks[1];
        assert_eq!(rec.kind, BlockKind::Recurrent);
        assert_eq!((rec.rows, rec.cols), (4, 4));
        let got = &model.weights
            [rec.w_off as usize..rec.w_off as usize + (rec.rows * rec.cols) as usize];
        let mut r2 = SplitMix64::new(salt(seed, SALT_WEIGHTS));
        for _ in 0..(4 * 256) {
            r2.gauss(); // Input block entries
        }
        let mask2: Vec<bool> = (0..4).map(|_| r2.next_f32() < INHIB_FRACTION).collect();
        assert_eq!(mask2, mask);
        let std = 1.0f32 / (rec.cols as f32).sqrt();
        let mut expect = Vec::with_capacity(16);
        for _row in 0..rec.rows {
            for col in 0..rec.cols as usize {
                let mut w = r2.gauss() * std;
                if mask2[col] {
                    w *= INHIB_SCALE;
                }
                expect.push(w);
            }
        }
        assert_bits_eq(&expect, got);
        // The found mask must exercise both inhibition branches.
        assert!(mask.iter().any(|&b| b), "expected >= 1 inhibited column");
        assert!(mask.iter().any(|&b| !b));
        // Plain (uninhibited) columns are untouched gauss*std values.
        for col in 0..4usize {
            if !mask[col] {
                for row in 0..rec.rows as usize {
                    let idx = row * 4 + col;
                    assert!(got[idx].is_sign_negative() == expect[idx].is_sign_negative());
                }
            }
        }
    }

    #[test]
    fn inhibition_rate_about_twenty_percent() {
        let mut masked = 0u32;
        for seed in 1..=200u64 {
            let mut r = SplitMix64::new(salt(seed, SALT_WEIGHTS));
            for _ in 0..(4 * 256) {
                r.gauss(); // Input block
            }
            for _ in 0..4 {
                if r.next_f32() < INHIB_FRACTION {
                    masked += 1;
                }
            }
        }
        let frac = masked as f64 / 800.0;
        assert!(
            (0.15..=0.25).contains(&frac),
            "inhibited column fraction {frac} out of range"
        );
    }

    // ---------- save/load roundtrip ----------

    #[test]
    fn save_load_roundtrip_asymmetric() {
        let topo = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        let mut meta = Meta::default();
        meta.steps_trained = 17;
        meta.eta = 0.003;
        meta.eta_out = 0.01;
        meta.eta_bias = 0.05;
        meta.lambda_reg = 0.002;
        meta.batch = 3;
        meta.window = 64;
        meta.created = "2026-12-06T13:49:43Z".to_string();
        let model = Model::new_random(topo, 0xC0FF_EE00, meta);
        let path = tmp_path("rt");
        model.save(&path).unwrap();
        let back = Model::load(&path).unwrap();
        assert_eq!(back.topology, model.topology);
        assert_bits_eq(&model.weights, &back.weights);
        assert_bits_eq(&model.wout, &back.wout);
        assert_bits_eq(&model.bias, &back.bias);
        assert_bits_eq(&model.fb, &back.fb);
        assert_eq!(model.meta, back.meta);
        let s = back.summary_line();
        assert!(s.contains("steps 17") && s.contains("10.6M"), "{s}");
        // --eta-bias: the resolved bias rate rides meta through save/load
        // (writer always emits it; the roundtrip is bit-exact).
        assert!(s.contains("eta_bias 0.05"), "{s}");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn eta_bias_roundtrip_bit_exact_and_old_files_load_unsent() {
        // (a) A chosen resolved eta_bias survives save→load BIT-EXACTLY (the
        // header value rides json_f32's shortest-roundtrip form).
        let topo = small_topo();
        let mut meta = Meta::default();
        meta.eta = 0.008;
        meta.eta_out = 0.008;
        meta.eta_bias = 0.05;
        let model = Model::new_random(topo.clone(), 7, meta);
        let p = tmp_path("etabias_rt");
        model.save(&p).unwrap();
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        assert_eq!(back.meta.eta_bias.to_bits(), 0.05f32.to_bits());

        // (b) An OLD-style header WITHOUT "eta_bias" still loads, with
        // meta.eta_bias == 0.0 (the unset sentinel: train.rs's rate
        // injection fills it from the CLI). Build the fixture by taking a
        // saved header and splicing the eta_bias key out (the current
        // writer always emits it).
        let model_old = Model::new_random(topo, 8, Meta::default());
        let p2 = tmp_path("etabias_old");
        model_old.save(&p2).unwrap();
        let bytes = std::fs::read(&p2).unwrap();
        std::fs::remove_file(&p2).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&bytes[16..16 + json_len])
            .expect("header JSON is valid UTF-8")
            .to_string();
        let needle = {
            // The writer emits `eta_bias` between eta_out and lambda_reg.
            let start = header
                .find("\"eta_bias\":")
                .expect("fixture premise: the writer emits eta_bias");
            let end = header[start..]
                .find(",\"lambda_reg\"")
                .expect("lambda_reg follows eta_bias");
            (start, start + end + 1) // +1 keeps the leading comma
        };
        let old_header = format!(
            "{}{}",
            &header[..needle.0],
            &header[needle.1..]
        );
        assert!(
            !old_header.contains("eta_bias"),
            "fixture premise: eta_bias spliced out"
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(old_header.len() as u32).to_le_bytes());
        buf.extend_from_slice(old_header.as_bytes());
        buf.extend_from_slice(&bytes[16 + json_len..]);
        let p3 = tmp_path("etabias_old_spliced");
        std::fs::write(&p3, &buf).unwrap();
        let r = Model::load(&p3);
        let _ = std::fs::remove_file(&p3);
        let old = r.unwrap_or_else(|e| panic!("an old header without eta_bias must load: {e}"));
        assert_eq!(old.meta.eta_bias, 0.0, "absent key = the unset sentinel");
        // ...and the strict schema still rejects an UNKNOWN key (old
        // discipline preserved for everything but the new optional key).
        let bad_header = old_header.replace("\"eta\":", "\"eta_nope\":");
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(MAGIC);
        buf2.extend_from_slice(&VERSION.to_le_bytes());
        buf2.extend_from_slice(&(bad_header.len() as u32).to_le_bytes());
        buf2.extend_from_slice(bad_header.as_bytes());
        buf2.extend_from_slice(&bytes[16 + json_len..]);
        let p4 = tmp_path("etabias_unknown");
        std::fs::write(&p4, &buf2).unwrap();
        let r2 = Model::load(&p4);
        let _ = std::fs::remove_file(&p4);
        assert!(r2.is_err(), "an unknown meta key must stay a load error");
    }

    #[test]
    fn l2_wout_roundtrip_bit_exact_and_old_files_load_unsent() {
        // --l2-wout persistence: the exact eta_bias roundtrip shape (the
        // freshest test-pinned precedent), with the spliced-fixture point
        // moved to the NEW key.
        // (a) A chosen resolved l2_wout survives save→load BIT-EXACTLY (the
        // header value rides json_f32's shortest-roundtrip form) and rides
        // BETWEEN eta_bias and lambda_reg (the writer's key order, which
        // the summary line and the old-header splices rely on).
        let topo = small_topo();
        let mut meta = Meta::default();
        meta.eta = 0.008;
        meta.eta_out = 0.008;
        meta.eta_bias = 0.05;
        meta.l2_wout = 0.08;
        let model = Model::new_random(topo.clone(), 7, meta);
        let p = tmp_path("l2wout_rt");
        model.save(&p).unwrap();
        let header = {
            let bytes = std::fs::read(&p).unwrap();
            let json_len =
                u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            std::str::from_utf8(&bytes[16..16 + json_len])
                .expect("header JSON is valid UTF-8")
                .to_string()
        };
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        assert_eq!(back.meta.l2_wout.to_bits(), 0.08f32.to_bits());
        let eb = header.find("\"eta_bias\":").expect("writer emits eta_bias");
        let l2 = header.find("\"l2_wout\":").expect("writer emits l2_wout");
        let lr = header.find(",\"lambda_reg\"").expect("lambda_reg follows");
        assert!(
            eb < l2 && l2 < lr,
            "the writer emits l2_wout between eta_bias and lambda_reg \
             (eta_bias at {eb}, l2_wout at {l2}, lambda_reg at {lr})"
        );
        assert!(header.contains("\"l2_wout\":8e-2") || header.contains("\"l2_wout\":0.08"),
            "the dose rides the shortest-roundtrip float form: {header}");

        // (b) An OLD-style header WITHOUT "l2_wout" still loads, with
        // meta.l2_wout == 0.0 (the unset sentinel: train.rs's rate
        // injection fills it from the CLI). Build the fixture by taking
        // a saved header and splicing the l2_wout key out (the current
        // writer always emits it; every OTHER key stays intact, so an
        // old pre-l2-wout file is exactly this shape).
        let model_old = Model::new_random(topo, 8, Meta::default());
        let p2 = tmp_path("l2wout_old");
        model_old.save(&p2).unwrap();
        let bytes = std::fs::read(&p2).unwrap();
        std::fs::remove_file(&p2).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header2 = std::str::from_utf8(&bytes[16..16 + json_len])
            .expect("header JSON is valid UTF-8")
            .to_string();
        let needle = {
            // The writer emits `l2_wout` between eta_bias and lambda_reg.
            // The eta_bias splice shape: cut [start, start + end + 1) where
            // end finds `,"lambda_reg"` — the removed range covers the key,
            // the value AND the following key's leading comma, keeping the
            // comma BEFORE l2_wout intact so eta_bias and lambda_reg become
            // neighbours in valid JSON.
            let start = header2
                .find("\"l2_wout\":")
                .expect("fixture premise: the writer emits l2_wout");
            let end = header2[start..]
                .find(",\"lambda_reg\"")
                .expect("lambda_reg follows l2_wout");
            (start, start + end + 1) // +1 keeps the following key's comma
        };
        let old_header = format!("{}{}", &header2[..needle.0], &header2[needle.1..]);
        assert!(
            !old_header.contains("l2_wout"),
            "fixture premise: l2_wout spliced out"
        );
        assert!(
            old_header.contains("\"eta_bias\""),
            "fixture premise: eta_bias stays intact (only the new key is spliced)"
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(old_header.len() as u32).to_le_bytes());
        buf.extend_from_slice(old_header.as_bytes());
        buf.extend_from_slice(&bytes[16 + json_len..]);
        let p3 = tmp_path("l2wout_old_spliced");
        std::fs::write(&p3, &buf).unwrap();
        let r = Model::load(&p3);
        let _ = std::fs::remove_file(&p3);
        let old = r.unwrap_or_else(|e| panic!("an old header without l2_wout must load: {e}"));
        assert_eq!(old.meta.l2_wout, 0.0, "absent key = the unset sentinel");
        // ...and the strict schema still rejects an UNKNOWN key (old
        // discipline preserved for everything but the two optional keys).
        let bad_header = old_header.replace("\"eta\":", "\"eta_nope\":");
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(MAGIC);
        buf2.extend_from_slice(&VERSION.to_le_bytes());
        buf2.extend_from_slice(&(bad_header.len() as u32).to_le_bytes());
        buf2.extend_from_slice(bad_header.as_bytes());
        buf2.extend_from_slice(&bytes[16 + json_len..]);
        let p5 = tmp_path("l2wout_unknown");
        std::fs::write(&p5, &buf2).unwrap();
        let r3 = Model::load(&p5);
        let _ = std::fs::remove_file(&p5);
        assert!(r3.is_err(), "an unknown meta key must stay a load error");
        // A DUPLICATE l2_wout is rejected like every other duplicated key
        // (planted on the FULL header — the spliced one has no key left).
        let dup_key = header2.replacen(
            "\"l2_wout\":", "\"l2_wout\":0,\"l2_wout\":", 1,
        );
        assert_ne!(dup_key, header2, "fixture premise: the duplicate planted");
        let mut buf3 = Vec::new();
        buf3.extend_from_slice(MAGIC);
        buf3.extend_from_slice(&VERSION.to_le_bytes());
        buf3.extend_from_slice(&(dup_key.len() as u32).to_le_bytes());
        buf3.extend_from_slice(dup_key.as_bytes());
        buf3.extend_from_slice(&bytes[16 + json_len..]);
        let p6 = tmp_path("l2wout_dup");
        std::fs::write(&p6, &buf3).unwrap();
        let r4 = Model::load(&p6);
        let _ = std::fs::remove_file(&p6);
        let dup_msg = r4.err().expect("a duplicated l2_wout must be rejected");
        assert!(
            dup_msg.contains("duplicated"),
            "the duplicate message names the discipline: {dup_msg}"
        );
        // The summary line carries the dose (mirrors the eta_bias pin in
        // save_load_roundtrip_asymmetric).
        let s = old.summary_line();
        assert!(s.contains("l2_wout 0"), "{s}");
    }

    #[test]
    fn load_rejects_corrupt_files() {
        let topo = small_topo();
        let model = Model::new_random(topo, 99, Meta::default());
        let good = tmp_path("good");
        model.save(&good).unwrap();
        let bytes = std::fs::read(&good).unwrap();
        std::fs::remove_file(&good).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let sec0 = 16 + json_len;
        // section starts
        let s1 = sec0 + 8 + model.weights.len() * 4;
        let s3 = s1 + 8 + model.wout.len() * 4 + 8 + model.bias.len() * 4;

        let expect_err = |b: &[u8], tag: &str| {
            let p = tmp_path(tag);
            std::fs::write(&p, b).unwrap();
            let r = Model::load(&p);
            let _ = std::fs::remove_file(&p);
            assert!(r.is_err(), "{tag}: expected load error");
        };

        // truncation
        expect_err(&bytes[..bytes.len() - 5], "trunc");
        // bad magic
        let mut b = bytes.clone();
        b[3] ^= 0xFF;
        expect_err(&b, "magic");
        // version 999
        let mut b = bytes.clone();
        b[8..12].copy_from_slice(&999u32.to_le_bytes());
        expect_err(&b, "version");
        // section 0 count mismatch
        let mut b = bytes.clone();
        let c0 = u32::from_le_bytes(b[sec0 + 4..sec0 + 8].try_into().unwrap());
        assert!(c0 > 1);
        b[sec0 + 4..sec0 + 8].copy_from_slice(&(c0 - 1).to_le_bytes());
        expect_err(&b, "count0");
        // injected NaN in section 0 payload
        let mut b = bytes.clone();
        b[sec0 + 8..sec0 + 12].copy_from_slice(&f32::NAN.to_le_bytes());
        expect_err(&b, "nan");
        // missing last section (truncate at its header)
        let mut b = bytes.clone();
        b.truncate(s3);
        expect_err(&b, "missing3");
        // duplicate section id (last section id := 2)
        let mut b = bytes.clone();
        b[s3..s3 + 4].copy_from_slice(&2u32.to_le_bytes());
        expect_err(&b, "dup");
        // trailing garbage
        let mut b = bytes.clone();
        b.extend_from_slice(&[0xAB; 9]);
        expect_err(&b, "trailing");
        // bad UTF-8 in JSON header
        let mut b = bytes.clone();
        b[16] = 0xFF;
        expect_err(&b, "utf8");
        // json_len bigger than file
        let mut b = bytes.clone();
        b[12..16].copy_from_slice(&(json_len as u32 + 1000).to_le_bytes());
        expect_err(&b, "jsonlen");
    }

    // ---------- v2 review additions ----------

    #[test]
    fn json_rejects_leading_zero_numbers() {
        // RFC 8259: only `0` itself may start a multi-digit-free integer;
        // `01`/`-01`/`00` are syntax errors, bare `0`/`0.5`/`1e2` fine.
        assert!(json::parse("01").is_err());
        assert!(json::parse("-01").is_err());
        assert!(json::parse("00").is_err());
        assert!(json::parse("[01,2]").is_err());
        assert!(json::parse("{\"a\":01b}").is_err(), "leading zero then junk");
        assert_eq!(json::parse("0").unwrap().as_u64().unwrap(), 0);
        assert_eq!(json::parse("-0").unwrap().as_u64().unwrap(), 0);
        assert_eq!(json::parse("0.5").unwrap().as_f32().unwrap(), 0.5);
        assert_eq!(json::parse("10").unwrap().as_u32().unwrap(), 10);
        assert_eq!(json::parse("10e1").unwrap().as_u64().unwrap(), 100);
        assert_eq!(json::parse("0e0").unwrap().as_u64().unwrap(), 0);
    }

    #[test]
    fn f32bits_marker_rejects_sign_and_malformed() {
        // +fffffff (7 digits + sign = length ok, but sign not hex, malformed)
        assert!(json::parse("\"f32bits:+fffffff\"").unwrap().as_f32().is_err());
        assert!(json::parse("\"f32bits:-fffffff\"").unwrap().as_f32().is_err());
        assert!(json::parse("\"f32bits:FFFFFFFF\"").unwrap().as_f32().is_err(), "uppercase");
        assert!(json::parse("\"f32bits:ffffff\"").unwrap().as_f32().is_err(), "7 digits");
        // canonical writer form still decodes
        assert_eq!(
            json::parse("\"f32bits:3f800000\"").unwrap().as_f32().unwrap(),
            1.0f32
        );
        // and json_f32 never emits a sign in the marker
        for v in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -1.5e-30, 7.25] {
            let s = json_f32(v);
            if s.starts_with("f32bits:") {
                let hex = &s[8..];
                assert_eq!(hex.len(), 8);
                assert!(hex.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
            }
        }
    }

    #[test]
    fn save_rejects_non_finite_floats() {
        let topo = small_topo();
        for sec in 0..4usize {
            let mut model = Model::new_random(topo.clone(), 5, Meta::default());
            match sec {
                0 => model.weights[0] = f32::NAN,
                1 => model.wout[0] = f32::INFINITY,
                2 => model.bias[0] = f32::NEG_INFINITY,
                3 => model.fb[0] = f32::NAN,
                _ => unreachable!(),
            }
            let p = tmp_path("nonfinite");
            let r = model.save(&p);
            assert!(r.is_err(), "section {sec}: expected save error");
            let msg = r.err().unwrap();
            assert!(msg.contains("non-finite"), "section {sec}: {msg}");
            assert!(msg.contains(&sec.to_string()), "section tag missing: {msg}");
            // nothing left behind at the target path
            assert!(!p.exists(), "section {sec}: target must not be written");
        }
    }

    #[test]
    fn r_target_roundtrip_and_persistence() {
        let topo = Topology::from_hidden(&[4, 4], NeuronParams {
            r_target: 3.7,
            ..NeuronParams::default()
        })
        .unwrap();
        let model = Model::new_random(topo, 42, Meta::default());
        assert_eq!(model.topology.neuron.r_target, 3.7);
        let p = tmp_path("rtgt");
        model.save(&p).unwrap();
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        // v2 review fix: r_target is persisted in the header (the old loader
        // hardcoded 10.0 and silently reset it).
        assert_eq!(back.topology.neuron.r_target, 3.7);
        assert_eq!(back.topology, model.topology);
    }

    #[test]
    fn lambda_reg_follows_meta_on_load() {
        let topo = small_topo();
        let mut meta = Meta::default();
        meta.lambda_reg = 0.042;
        meta.eta = 0.01; // meta is otherwise the schedule carrier
        let model = Model::new_random(topo, 42, meta);
        let p = tmp_path("lreg");
        model.save(&p).unwrap();
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        // v2 review fix: NeuronParams.lambda_reg must match Meta's persisted
        // value after a load (structural default 0.001 replaced post-parse).
        assert_eq!(back.meta.lambda_reg, 0.042);
        assert_eq!(back.topology.neuron.lambda_reg, 0.042);
    }

    #[test]
    fn load_rejects_version1_square_fb_files() {
        // Hand-build a version-1 file header (square-FB-era schema): the
        // loader must reject it with the explicit v1 message.
        let topo = small_topo();
        let model = Model::new_random(topo, 7, Meta::default());
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&40u32.to_le_bytes());
        buf.extend_from_slice(br#"{"topology":{},"meta":{}}"#);
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let p = tmp_path("v1");
        std::fs::write(&p, &buf).unwrap();
        let r = Model::load(&p);
        let _ = std::fs::remove_file(&p);
        let msg = r.err().expect("version-1 file must be rejected");
        assert!(msg.contains("unsupported version 1"), "{msg}");
        assert!(msg.contains("square-FB"), "{msg}");
        assert!(msg.contains("retrain or regenerate"), "{msg}");
        assert!(
            !model.fb.is_empty(),
            "sanity: v2 model has fb rows (unused here)"
        );
    }

    #[test]
    fn load_rejects_legacy_readout_skip_files() {
        // Hand-build a legacy-v4 file (pre-skip-removal shape): a fully
        // valid v4 header whose last block entry carries kind
        // "readout-skip" — exactly what a pre-removal writer produced. The
        // loader must refuse it with the targeted removal message (no
        // migration; no version bump, the section layout is unchanged).
        let topo = small_topo();
        let model = Model::new_random(topo, 3, Meta::default());
        let src = tmp_path("v4skip-src");
        model.save(&src).unwrap();
        let bytes = std::fs::read(&src).unwrap();
        std::fs::remove_file(&src).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut header = String::from_utf8(bytes[16..16 + json_len].to_vec())
            .expect("v4 header JSON is valid UTF-8");
        assert_eq!(
            header.matches("\"readout-main\"").count(),
            1,
            "fixture premise: the kind token readout-main appears exactly once"
        );
        assert!(
            !header.contains("readout-skip"),
            "fixture premise: current writers emit no readout-skip kind"
        );
        header = header.replace("\"readout-main\"", "\"readout-skip\"");
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        let p = tmp_path("v4skip");
        std::fs::write(&p, &buf).unwrap();
        let r = Model::load(&p);
        let _ = std::fs::remove_file(&p);
        let msg = r.err().expect("legacy readout-skip file must be rejected");
        assert!(msg.contains("readout-skip"), "{msg}");
        assert!(msg.contains("was removed"), "{msg}");
        assert!(msg.contains("retrain or regenerate"), "{msg}");
        assert!(
            !model.weights.is_empty(),
            "sanity: the fixture model has packed weights (unused here)"
        );
    }

    #[test]
    fn save_is_atomic_and_cleans_tmp() {
        let topo = small_topo();
        let model = Model::new_random(topo, 11, Meta::default());
        let p = tmp_path("atomic");
        model.save(&p).unwrap();
        // Success path: no .tmp sibling left, target exists and loads. The
        // failure path (rename fails) also removes the sibling, which this
        // test pins indirectly via save's early-error cases above.
        let sibling = std::path::PathBuf::from(format!("{}.tmp", p.display()));
        assert!(!sibling.exists(), "tmp must be renamed away");
        Model::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
    }

    // ---------- v3: full network state ----------

    /// A recognisable state blob for `topo` at `batch`: the NEUR records
    /// carry distinct float bits per lane plus a refractory counter of 2 and
    /// a zero pad word, the float buffers carry recognisable values.
    fn state_blob(topo: &Topology, batch: u32) -> StateBlob {
        let (n_neur, n_y, n_x1in, n_epsa) = StateBlob::expected_len(topo, batch);
        let mut neur = Vec::with_capacity(n_neur);
        for r in 0..n_neur / StateBlob::NEUR_WORDS {
            for lane in 0..StateBlob::NEUR_F32_LANES {
                // Distinct, finite, non-zero values per (record, lane).
                let v = (r as f32) * 0.5 + (lane as f32) * 0.125 + 0.25;
                neur.push(v.to_bits());
            }
            neur.push(2); // refr (u32 lane)
            neur.push(0); // pad (u32 lane)
        }
        let y: Vec<f32> = (0..n_y).map(|i| i as f32 * 0.25 - 1.0).collect();
        let x1in: Vec<f32> = (0..n_x1in).map(|i| -(i as f32) * 0.5).collect();
        let epsa: Vec<f32> = (0..n_epsa).map(|i| i as f32 * 1e-3).collect();
        StateBlob {
            batch,
            cursor: 1234,
            corpus_len: 5678,
            neur,
            y,
            x1in,
            epsa,
        }
    }

    #[test]
    fn state_blob_roundtrip_bit_exact() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 21, Meta::default());
        let st = state_blob(&topo, 2);
        model.state = Some(st.clone());
        let p = tmp_path("state_rt");
        model.save(&p).unwrap();
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();

        // The parameters still round-trip unchanged.
        assert_eq!(back.topology, model.topology);
        assert_eq!(back.meta, model.meta);
        assert_bits_eq(&model.weights, &back.weights);
        assert_bits_eq(&model.wout, &back.wout);
        assert_bits_eq(&model.bias, &back.bias);
        assert_bits_eq(&model.fb, &back.fb);

        // The state round-trips BIT-EXACTLY: the NEUR words are compared as
        // raw u32 (the refractory counter is not a float!), the float
        // buffers by their bit patterns.
        let got = back.state.expect("state must survive the roundtrip");
        assert_eq!(got.batch, st.batch);
        assert_eq!(got.cursor, st.cursor);
        assert_eq!(got.corpus_len, st.corpus_len);
        assert_eq!(got.neur.len(), st.neur.len());
        for (i, (a, b)) in st.neur.iter().zip(got.neur.iter()).enumerate() {
            assert_eq!(a, b, "neur word {i}");
        }
        assert_bits_eq(&st.y, &got.y);
        assert_bits_eq(&st.x1in, &got.x1in);
        assert_bits_eq(&st.epsa, &got.epsa);
    }

    #[test]
    fn state_blob_rejects_wrong_shapes() {
        let topo = small_topo();
        // (buffer name, which buffer to mangle)
        let cases: [(&str, u8); 4] = [("neur", 0), ("y", 1), ("x1in", 2), ("epsa", 3)];
        for (what, which) in cases {
            let mut model = Model::new_random(topo.clone(), 22, Meta::default());
            let mut st = state_blob(&topo, 1);
            match which {
                0 => {
                    st.neur.pop();
                }
                1 => {
                    st.y.pop();
                }
                2 => {
                    st.x1in.pop();
                }
                _ => {
                    st.epsa.pop();
                }
            }
            model.state = Some(st);
            let p = tmp_path("state_shape");
            let r = model.save(&p);
            assert!(r.is_err(), "{what}: expected save error");
            let msg = r.err().unwrap();
            assert!(msg.contains(what), "{what}: message must name the buffer: {msg}");
            assert!(!p.exists(), "{what}: nothing must be written");
        }
    }

    #[test]
    fn state_header_absent_when_no_state() {
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 23, Meta::default());
        assert!(model.state.is_none(), "a fresh model carries no state");
        let p = tmp_path("state_none");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&bytes[16..16 + json_len]).unwrap();
        let j = json::Json::parse(header).unwrap();
        let fields = j.as_obj().unwrap();
        let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["topology", "meta"], "header keys: {keys:?}");
        assert!(j.get("state").is_none(), "no state key expected");
        let back = Model::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert!(back.state.is_none(), "a state-less file loads without state");
    }

    /// Byte offsets + element counts of the section headers in a saved file
    /// (the layout is documented at the top of the module).
    fn section_offsets(bytes: &[u8]) -> Vec<(u32, usize, u32)> {
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut pos = 16 + json_len;
        let mut out = Vec::new();
        while pos < bytes.len() {
            let id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let count = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            out.push((id, pos, count));
            pos += 8 + count as usize * 4;
        }
        out
    }

    #[test]
    fn state_sections_require_all_four() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 24, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("state_drop");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let offs = section_offsets(&bytes);
        assert_eq!(
            offs.len(),
            10,
            "four parameter + four state + hbias + checksum (v4)"
        );
        // Splice section 5 (y) out of the file: the remaining sections 4, 6
        // and 7 are still there, so the loader must notice that the state
        // set is incomplete. (The spliced file drops the checksum's
        // protected bytes with section 5; the loader's state-set error
        // fires BEFORE any checksum verdict — the section 5 splice never
        // reaches the id-9 arm.)
        let (_, off5, cnt5) = *offs
            .iter()
            .find(|(id, _, _)| *id == SEC_Y)
            .expect("section 5 present");
        let end5 = off5 + 8 + cnt5 as usize * 4;
        let mut corrupt = bytes[..off5].to_vec();
        corrupt.extend_from_slice(&bytes[end5..]);
        let cp = tmp_path("state_drop_corrupt");
        std::fs::write(&cp, &corrupt).unwrap();
        let r = Model::load(&cp);
        let _ = std::fs::remove_file(&cp);
        let msg = r.err().expect("a missing state section must be rejected");
        assert!(msg.contains("state header present"), "{msg}");
        assert!(msg.contains("section 5"), "{msg}");
    }

    #[test]
    fn state_sections_without_header_are_rejected() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 29, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("state_nohdr");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        // Rewrite the header WITHOUT the "state" object but keep the four
        // state sections: the file must be rejected.
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(&bytes[16..16 + json_len]).unwrap().to_string();
        let state_key = ",\"state\":{\"batch\":1,\"cursor\":1234,\"corpus_len\":5678}";
        let stripped = header.replace(state_key, "");
        assert!(stripped.len() < header.len(), "the state object must be present");
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(MAGIC);
        corrupt.extend_from_slice(&VERSION.to_le_bytes());
        corrupt.extend_from_slice(&(stripped.len() as u32).to_le_bytes());
        corrupt.extend_from_slice(stripped.as_bytes());
        corrupt.extend_from_slice(&bytes[16 + json_len..]);
        let cp = tmp_path("state_nohdr_corrupt");
        std::fs::write(&cp, &corrupt).unwrap();
        let r = Model::load(&cp);
        let _ = std::fs::remove_file(&cp);
        let msg = r.err().expect("state sections without a state header must be rejected");
        assert!(msg.contains("no state object"), "{msg}");
        assert!(msg.contains("section 4"), "{msg}");
    }

    #[test]
    fn state_header_without_sections_is_rejected() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 25, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("state_hdr");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        // Keep the header (it carries the "state" object) but strip the four
        // state sections: the file must be rejected.
        let offs = section_offsets(&bytes);
        let first_state = offs
            .iter()
            .find(|(id, _, _)| *id == SEC_NEUR)
            .expect("section 4 present")
            .1;
        let corrupt = &bytes[..first_state];
        let cp = tmp_path("state_hdr_corrupt");
        std::fs::write(&cp, corrupt).unwrap();
        let r = Model::load(&cp);
        let _ = std::fs::remove_file(&cp);
        let msg = r.err().expect("a state header without sections must be rejected");
        assert!(msg.contains("state header present"), "{msg}");
        assert!(msg.contains("section 4"), "{msg}");
    }

    #[test]
    fn v2_file_still_loads_without_state() {
        // Hand-build a v2 file (parameters only, no "state" header key) and
        // assert it loads with state == None. The header is the model's own
        // v2-shaped header (a state-less model emits exactly the two
        // top-level keys "topology" and "meta").
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 26, Meta::default());
        let header = model.header_json();
        assert!(!header.contains("\"state\""), "no state key expected");
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        write_section(&mut buf, SEC_WEIGHTS, &model.weights).unwrap();
        write_section(&mut buf, SEC_WOUT, &model.wout).unwrap();
        write_section(&mut buf, SEC_BIAS, &model.bias).unwrap();
        write_section(&mut buf, SEC_FB, &model.fb).unwrap();
        let p = tmp_path("v2");
        std::fs::write(&p, &buf).unwrap();
        let back = Model::load(&p);
        let _ = std::fs::remove_file(&p);
        let back = back.unwrap_or_else(|e| panic!("a v2 file must still load: {e}"));
        assert!(back.state.is_none(), "a v2 file carries no state");
        assert_eq!(back.topology, model.topology);
        assert_bits_eq(&model.weights, &back.weights);
        assert_bits_eq(&model.wout, &back.wout);
        assert_bits_eq(&model.bias, &back.bias);
        assert_bits_eq(&model.fb, &back.fb);
    }

    #[test]
    fn v2_file_rejects_state_sections() {
        // A v2 file may not carry the v3 state sections.
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 27, Meta::default());
        let header = model.header_json();
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&SEC_NEUR.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let p = tmp_path("v2_state");
        std::fs::write(&p, &buf).unwrap();
        let r = Model::load(&p);
        let _ = std::fs::remove_file(&p);
        let msg = r.err().expect("a v2 file with a state section must be rejected");
        assert!(msg.contains("not valid in version 2"), "{msg}");
    }

    #[test]
    fn neur_u32_lanes_survive_roundtrip() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 28, Meta::default());
        let mut st = state_blob(&topo, 1);
        // Refractory counter 3 must NOT be mangled into a float denormal.
        st.neur[6] = 3;
        model.state = Some(st);
        let p = tmp_path("neur_u32");
        model.save(&p).unwrap();
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        let got = back.state.expect("state present");
        assert_eq!(got.neur_refr(0), 3, "refr must survive as a u32");
        assert_eq!(got.neur[7], 0, "pad must survive as a u32");
        // The float lanes are still readable as floats.
        assert_eq!(got.neur_lane(0, 0).to_bits(), 0.25f32.to_bits());
        assert_eq!(got.neur_lane(0, 1).to_bits(), 0.375f32.to_bits());
    }

    // ---------- v4 (P7 B3): learnable hidden bias section 8 ----------

    #[test]
    fn v4_hbias_roundtrip_bit_exact() {
        // A nonzero hbias round-trips bit-exactly through section 8, both
        // with and without state sections (section 8 is independent of the
        // all-four-state rule).
        for with_state in [false, true] {
            let topo = small_topo();
            let mut model = Model::new_random(topo.clone(), 31, Meta::default());
            model.hbias = (0..topo.hidden_total() as usize)
                .map(|i| (i as f32) * 0.125 - 0.5)
                .collect();
            if with_state {
                model.state = Some(state_blob(&topo, 1));
            }
            let p = tmp_path("hbias_rt");
            model.save(&p).unwrap();
            let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
            std::fs::remove_file(&p).unwrap();
            assert_eq!(back.topology, model.topology);
            assert!(back.state.is_some() == with_state);
            assert_eq!(back.hbias.len(), model.hbias.len(), "hbias length");
            for (a, b) in model.hbias.iter().zip(&back.hbias) {
                assert_eq!(a.to_bits(), b.to_bits(), "hbias bit mismatch");
            }
        }
    }

    #[test]
    fn v4_hbias_written_even_when_all_zeros_and_fresh_starts_zero() {
        // A fresh model carries zeros and a saved v4 file ALWAYS contains
        // section 8 (even all-zeros) — the loader rejects its absence.
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 32, Meta::default());
        assert!(
            model.hbias.iter().all(|&x| x == 0.0),
            "a fresh model's hbias must start at all zeros"
        );
        let p = tmp_path("hbias_zero");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        let offs = section_offsets(&bytes);
        let ids: Vec<u32> = offs.iter().map(|(id, _, _)| *id).collect();
        assert_eq!(
            ids,
            vec![SEC_WEIGHTS, SEC_WOUT, SEC_BIAS, SEC_FB, SEC_HBIAS, SEC_CHECKSUM],
            "a state-less v4 file must carry exactly the parameter sections + 8 + the checksum 9"
        );
        let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p).unwrap();
        assert!(back.hbias.iter().all(|&x| x == 0.0), "zeros must round-trip");
        // Same with a state carried: ids 4..7 in between, 8 still last.
        let mut model = Model::new_random(topo.clone(), 33, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p2 = tmp_path("hbias_zero_state");
        model.save(&p2).unwrap();
        let bytes2 = std::fs::read(&p2).unwrap();
        let ids2: Vec<u32> = section_offsets(&bytes2)
            .iter()
            .map(|(id, _, _)| *id)
            .collect();
        assert_eq!(
            ids2,
            vec![SEC_WEIGHTS, SEC_WOUT, SEC_BIAS, SEC_FB, SEC_NEUR, SEC_Y, SEC_X1IN, SEC_EPSA, SEC_HBIAS, SEC_CHECKSUM],
            "ids must be strictly ascending with the payload closing at 8 and the checksum 9 last"
        );
        let back2 = Model::load(&p2).unwrap_or_else(|e| panic!("load: {e}"));
        std::fs::remove_file(&p2).unwrap();
        assert!(back2.hbias.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn v3_file_loads_with_zero_hbias() {
        // Hand-build a v3 file (the pre-B3 shape: VERSION 3, sections 0..7
        // by the v3 writer's order, no section 8): it must load with
        // hbias = ALL ZEROS and no error. Built by saving a state-carrying
        // model and REWRITING the version word to 3 (the byte layout of the
        // parameter + state sections is identical across v3/v4 apart from
        // the section 8 tail, which is spliced off).
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 34, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("v3_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        // Splice off BOTH trailing non-v3 sections (the v4 file's tail is
        // [section 8][checksum section 9]): a legacy v3 file carried
        // NEITHER section 8 NOR the checksum. Drop the whole tail after
        // section 7 and rewrite the version word to 3 — the loader must
        // fill hbias with zeros (legacy shape, no error) with NO checksum
        // verdict (the pre-checksum artifact contract).
        let offs = section_offsets(&bytes);
        let (_, off8, _) = *offs
            .iter()
            .find(|(id, _, _)| *id == SEC_HBIAS)
            .expect("section 8 present");
        // The checksum (if present) starts right after section 8's frame.
        let tail_is_checksum = offs
            .last()
            .map(|(id, _, _)| *id == SEC_CHECKSUM)
            .unwrap_or(false);
        assert!(
            tail_is_checksum,
            "fixture premise: the current writer ALWAYS appends the checksum section"
        );
        let v3_bytes = bytes[..off8].to_vec();
        let mut v3 = v3_bytes.clone();
        v3[8..12].copy_from_slice(&3u32.to_le_bytes());
        let p3 = tmp_path("v3");
        std::fs::write(&p3, &v3).unwrap();
        let back = Model::load(&p3).unwrap_or_else(|e| panic!("a v3 file must load: {e}"));
        let _ = std::fs::remove_file(&p3);
        assert_eq!(back.hbias.len(), topo.hidden_total() as usize);
        assert!(
            back.hbias.iter().all(|&x| x == 0.0),
            "a v3 file must load with an all-zero hbias"
        );
        // ... while its state and parameters still round-trip exactly.
        assert!(back.state.is_some(), "the v3 state must survive");
        assert_bits_eq(&model.weights, &back.weights);
        assert_bits_eq(&model.hbias, &back.hbias);
    }

    #[test]
    fn v4_file_missing_section8_is_rejected() {
        // Strict v4: a v4 file without section 8 is corruption (the v4
        // writer always writes it) — the splice of a v3-shaped body into a
        // v4 version word must be rejected with the missing-section error.
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 35, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("v4_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let offs = section_offsets(&bytes);
        // The splice point is SECTION 8's start — NOT the file's last
        // section (the checksum 9 now trails it; splicing at the file tail
        // would produce a "must be the last section" rejection instead of
        // the targeted missing-8 error).
        let (_, off8, _) = *offs
            .iter()
            .find(|(id, _, _)| *id == SEC_HBIAS)
            .expect("section 8 present");
        let v4_no8 = bytes[..off8].to_vec();
        // keep VERSION = 4 (the source file's own version word)
        let p4 = tmp_path("v4_no8");
        std::fs::write(&p4, &v4_no8).unwrap();
        let r = Model::load(&p4);
        let _ = std::fs::remove_file(&p4);
        let msg = r.err().expect("a v4 file without section 8 must be rejected");
        assert!(msg.contains("missing section 8"), "{msg}");
        // (the variable keeps v4_no8 alive for the message above)
        assert!(!v4_no8.is_empty());
    }

    #[test]
    fn section8_rejected_in_older_versions() {
        // A section id beyond the file's own version's id set is a format
        // error, not a silently ignored extension: id 8 in a v2 file
        // (allowed ids 0..3) and in a v3 file (allowed ids 0..7) are both
        // rejected with the same canonical message shape v2 used for ids
        // 4.., extended by the B3 bump.
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 36, Meta::default());
        for version in [2u32, 3u32] {
            let header = model.header_json();
            let mut buf = Vec::new();
            buf.extend_from_slice(MAGIC);
            buf.extend_from_slice(&version.to_le_bytes());
            buf.extend_from_slice(&(header.len() as u32).to_le_bytes());
            buf.extend_from_slice(header.as_bytes());
            write_section(&mut buf, SEC_WEIGHTS, &model.weights).unwrap();
            write_section(&mut buf, SEC_WOUT, &model.wout).unwrap();
            write_section(&mut buf, SEC_BIAS, &model.bias).unwrap();
            write_section(&mut buf, SEC_FB, &model.fb).unwrap();
            // The state sections are v3-only; v2 keeps its four sections.
            if version == 3 {
                write_section_u32(&mut buf, SEC_NEUR, &state_blob(&topo, 1).neur).unwrap();
                write_section(&mut buf, SEC_Y, &state_blob(&topo, 1).y).unwrap();
                write_section(&mut buf, SEC_X1IN, &state_blob(&topo, 1).x1in).unwrap();
                write_section(&mut buf, SEC_EPSA, &state_blob(&topo, 1).epsa).unwrap();
            }
            write_section(&mut buf, SEC_HBIAS, &vec![0.0f32; topo.hidden_total() as usize]).unwrap();
            let p = tmp_path("oldver_sec8");
            std::fs::write(&p, &buf).unwrap();
            let r = Model::load(&p);
            let _ = std::fs::remove_file(&p);
            let msg = r.err().unwrap_or_else(|| {
                panic!("a section-8 payload in version {version} must be rejected")
            });
            assert!(
                msg.contains(&format!("section id {SEC_HBIAS} is not valid in version {version}")),
                "version {version}: {msg}"
            );
        }
    }

    #[test]
    fn duplicate_section8_is_rejected() {
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 37, Meta::default());
        model.hbias = vec![0.25f32; topo.hidden_total() as usize];
        let p = tmp_path("dup8_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        // INSET a SECOND section 8 (same payload as the first) between the
        // last payload section (8) and the trailing checksum: the loader
        // must reject the duplicate id. (Appending the second 8 after the
        // checksum would take the "checksum must be the last section"
        // frame error instead — the duplicate arm is what this test pins.)
        let section8 = {
            let mut s = Vec::new();
            s.extend_from_slice(&SEC_HBIAS.to_le_bytes());
            s.extend_from_slice(&(topo.hidden_total() as u32).to_le_bytes());
            for i in 0..topo.hidden_total() as usize {
                s.extend_from_slice(&model.hbias[i].to_le_bytes());
            }
            s
        };
        // The checksum section is the file's last frame (the writer's
        // contract); its start offset is where the duplicate is inserted.
        let offs = section_offsets(&bytes);
        let (last_id, off_c, _) = *offs.last().expect("sections present");
        assert_eq!(last_id, SEC_CHECKSUM, "fixture premise: the checksum trails");
        let mut b = Vec::new();
        b.extend_from_slice(&bytes[..off_c]);
        b.extend_from_slice(&section8);
        b.extend_from_slice(&bytes[off_c..]);
        let p2 = tmp_path("dup8");
        std::fs::write(&p2, &b).unwrap();
        let r = Model::load(&p2);
        let _ = std::fs::remove_file(&p2);
        let msg = r.err().expect("a duplicate section 8 must be rejected");
        assert!(
            msg.contains(&format!("duplicate section id {SEC_HBIAS}")),
            "{msg}"
        );
    }

    #[test]
    fn non_finite_section8_rejected_by_save_and_load() {
        // The writer refuses to emit a non-finite hbias (nothing written at
        // the target), and a hand-crafted section 8 NaN is rejected by the
        // loader like every other non-finite section payload.
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 38, Meta::default());
        model.hbias[0] = f32::NAN;
        let p = tmp_path("hbias_nan");
        let r = model.save(&p);
        assert!(r.is_err(), "expected save error for NaN hbias");
        let msg = r.err().unwrap();
        assert!(msg.contains("non-finite"), "{msg}");
        assert!(msg.contains("hbias"), "{msg}");
        assert!(!p.exists(), "the target must not be written");
        // Loader side: take a valid saved v4 body, drop its (all-zero)
        // trailing section 8 (NOT the checksum that follows it) and INSET
        // a rewritten one whose FIRST payload word is NaN — the same
        // non-finite rejection the other sections get, exercised for
        // section 8 at the raw-bytes level.
        let p2 = tmp_path("hbias_body_src");
        let clean = Model::new_random(topo.clone(), 39, Meta::default());
        clean.save(&p2).unwrap();
        let bytes_full = std::fs::read(&p2).unwrap();
        std::fs::remove_file(&p2).unwrap();
        let offs_full = section_offsets(&bytes_full);
        let (_, off8_full, _) = *offs_full
            .iter()
            .find(|(id, _, _)| *id == SEC_HBIAS)
            .expect("section 8 present");
        let (_, offc_full, _) = *offs_full.last().expect("the checksum trails");
        assert_eq!(offc_full, off8_full + 8 + topo.hidden_total() as usize * 4, "fixture premise: the checksum directly follows section 8");
        let mut b = bytes_full[..off8_full].to_vec();
        b.extend_from_slice(&SEC_HBIAS.to_le_bytes());
        b.extend_from_slice(&(topo.hidden_total() as u32).to_le_bytes());
        b.extend_from_slice(&f32::NAN.to_le_bytes()); // first entry NaN
        for _ in 1..topo.hidden_total() as usize {
            b.extend_from_slice(&0.0f32.to_le_bytes());
        }
        // The untouched checksum section rides after the spliced NaN body
        // (its digest no longer matches the tampered payload — the
        // non-finite check fires FIRST, at section-parse time, which is
        // the point of this fixture).
        b.extend_from_slice(&bytes_full[offc_full..]);
        let p3 = tmp_path("hbias_nan_load");
        std::fs::write(&p3, &b).unwrap();
        let r = Model::load(&p3);
        let _ = std::fs::remove_file(&p3);
        let msg = r.err().expect("a NaN in section 8 must be rejected");
        assert!(
            msg.contains(&format!("non-finite float in section {SEC_HBIAS}")),
            "{msg}"
        );
    }

    // ---------- v4 integrity checksum (section 9) + cursor bound-check ----

    #[test]
    fn fnv1a64_canonical_vectors() {
        // The checksum algorithm is pinned against the canonical FNV-1a 64
        // test vectors (the published draft-eastlake-fnv vectors; "" must
        // return the offset basis itself) — an external verifier can
        // reproduce every file digest from this constant pair alone.
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn checksum_roundtrip_always_emitted_and_bit_exact() {
        // (a) The writer ALWAYS appends the checksum section (the t7
        // l2_wout always-emit/optional-read shape): for state-less AND
        // state-carrying files the section id list ends [.., 8, 9], the
        // frame is exactly [u32 9][u32 2][u64le], the file ends with it,
        // and the STORED digest equals fnv1a64 over the exact protected
        // byte range the loader re-hashes (`checksum_protected_range`).
        let topo = small_topo();
        for with_state in [false, true] {
            let mut model = Model::new_random(topo.clone(), 45, Meta::default());
            if with_state {
                model.state = Some(state_blob(&topo, 1));
            }
            let p = tmp_path("cksum_rt");
            model.save(&p).unwrap();
            let back = Model::load(&p).unwrap_or_else(|e| panic!("load: {e}"));
            // The roundtrip stays bit-exact (checksum presence adds bytes,
            // never changes values).
            assert_eq!(back.topology, model.topology);
            assert_eq!(back.meta, model.meta);
            assert_bits_eq(&model.weights, &back.weights);
            assert_bits_eq(&model.wout, &back.wout);
            assert_bits_eq(&model.bias, &back.bias);
            assert_bits_eq(&model.fb, &back.fb);
            assert_bits_eq(&model.hbias, &back.hbias);
            if with_state {
                let st = model.state.as_ref().unwrap();
                let got = back.state.as_ref().expect("state survives");
                assert_eq!(got.batch, st.batch);
                assert_eq!(got.cursor, st.cursor);
                assert_eq!(got.corpus_len, st.corpus_len);
                assert_eq!(got.neur, st.neur, "neur words bit-exact");
                assert_bits_eq(&st.y, &got.y);
                assert_bits_eq(&st.x1in, &got.x1in);
                assert_bits_eq(&st.epsa, &got.epsa);
            }

            let bytes = std::fs::read(&p).unwrap();
            std::fs::remove_file(&p).unwrap();
            let offs = section_offsets(&bytes);
            let (last_id, off_c, last_cnt) = *offs.last().expect("sections present");
            assert_eq!(last_id, SEC_CHECKSUM, "the checksum section must be last");
            assert_eq!(last_cnt, 2, "the checksum payload is exactly one u64");
            assert_eq!(
                off_c + 8 + last_cnt as usize * 4,
                bytes.len(),
                "the checksum frame closes the file"
            );
            // Stored digest == recomputed digest over the protected range.
            let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let payload_start = 16 + json_len;
            let digest = fnv1a64(&bytes[payload_start..off_c]);
            let stored = u64::from_le_bytes(bytes[off_c + 8..off_c + 16].try_into().unwrap());
            assert_eq!(digest, stored, "stored digest == range digest");
            // The loader's helper picks the SAME range for its verdict.
            assert_eq!(
                checksum_protected_range(&bytes, json_len, off_c),
                &bytes[payload_start..off_c],
                "the reader hashes the same byte range the writer hashed"
            );
        }
    }

    #[test]
    fn checksum_detects_payload_bit_flip_and_digest_flip() {
        // (b) ONE flipped bit in a payload byte region (mantissa bit of the
        // first weights word — the flipped f32 stays finite, so the load
        // reaches the CHECKSUM verdict, not a non-finite rejection) is a
        // hard error naming the file, the section and both digests; a
        // flipped bit inside the checksum's own u64 storage takes the SAME
        // verdict path (stored no longer equals the recomputed digest).
        let topo = small_topo();
        let model = Model::new_random(topo, 46, Meta::default());
        let p = tmp_path("cksum_flip_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let first_weights_byte = 16 + json_len + 8;

        let mut flip = bytes.clone();
        flip[first_weights_byte] ^= 0x01;
        let fp = tmp_path("cksum_flip");
        std::fs::write(&fp, &flip).unwrap();
        let r = Model::load(&fp);
        let _ = std::fs::remove_file(&fp);
        let msg = r.err().expect("a flipped payload bit must be rejected");
        assert!(msg.contains("checksum mismatch"), "{msg}");
        assert!(msg.contains("(truncation or corruption)"), "{msg}");
        assert!(
            msg.contains(&format!("section {SEC_CHECKSUM}")),
            "the message names the checksum section: {msg}"
        );
        assert!(msg.contains("expected digest"), "{msg}");
        assert!(msg.contains("stored"), "{msg}");
        assert!(
            msg.contains(&fp.display().to_string()),
            "the message names the file: {msg}"
        );

        let offs = section_offsets(&bytes);
        let (last_id, _, _) = *offs.last().expect("sections present");
        assert_eq!(last_id, SEC_CHECKSUM);
        let mut flip2 = bytes.clone();
        let digest_hi_byte = flip2.len() - 1; // the u64's top byte
        flip2[digest_hi_byte] ^= 0x01;
        let fp2 = tmp_path("cksum_flip_self");
        std::fs::write(&fp2, &flip2).unwrap();
        let r2 = Model::load(&fp2);
        let _ = std::fs::remove_file(&fp2);
        let msg2 = r2.err().expect("a flipped digest bit must be rejected");
        assert!(msg2.contains("checksum mismatch"), "{msg2}");
    }

    #[test]
    fn checksum_truncation_single_byte_rejected_whole_section_is_legacy() {
        // (b, truncation) A single-byte truncation of the file's last bytes
        // is the classic interrupted-append / trimmed-tail shape: the
        // checksum frame loses bytes → the section loop's truncated-payload
        // error fires. Truncating EXACTLY ONE SECTION (the whole checksum
        // frame, 16 bytes) takes the other enumerated path: the remaining
        // bytes are byte-identical to a pre-checksum v4 file, so the
        // OPTIONAL-on-read contract loads with NO verdict (the legacy
        // absence path, not an error and not a mismatch — pinned honestly).
        let topo = small_topo();
        let model = Model::new_random(topo.clone(), 47, Meta::default());
        let p = tmp_path("cksum_trunc_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let offs = section_offsets(&bytes);
        let (last_id, off_c, last_cnt) = *offs.last().expect("sections present");
        assert_eq!(last_id, SEC_CHECKSUM);
        assert_eq!(off_c + 8 + last_cnt as usize * 4, bytes.len());

        let trunc1 = &bytes[..bytes.len() - 1];
        let tp = tmp_path("cksum_trunc1");
        std::fs::write(&tp, trunc1).unwrap();
        let r = Model::load(&tp);
        let _ = std::fs::remove_file(&tp);
        let msg = r.err().expect("a single-byte truncation must be rejected");
        assert!(
            msg.contains(&format!("truncated section {SEC_CHECKSUM} payload")),
            "{msg}"
        );

        let whole = &bytes[..off_c];
        let tp2 = tmp_path("cksum_trunc_whole");
        std::fs::write(&tp2, whole).unwrap();
        let back = Model::load(&tp2);
        let _ = std::fs::remove_file(&tp2);
        let back = back
            .unwrap_or_else(|e| panic!("the legacy (checksum-less) shape must load: {e}"));
        assert_bits_eq(&model.weights, &back.weights);
    }

    #[test]
    fn legacy_file_without_checksum_section_still_loads() {
        // (c) The runs/*.lsnn artifact contract: a v4 file the PRE-checksum
        // writer produced carries NO section 9 — byte-identical to save's
        // output minus the trailing checksum frame — and MUST still load
        // (optional on read, the t7 l2_wout old-headers-load precedent;
        // this is the shape every runs/t1..t10.lsnn artifact has).
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 48, Meta::default());
        model.state = Some(state_blob(&topo, 1));
        let p = tmp_path("legacy_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let offs = section_offsets(&bytes);
        let (last_id, off_c, _) = *offs.last().expect("sections present");
        assert_eq!(
            last_id, SEC_CHECKSUM,
            "fixture premise: the current writer emits the checksum"
        );
        let legacy = bytes[..off_c].to_vec();
        let legacy_offs = section_offsets(&legacy);
        assert!(
            legacy_offs.iter().all(|(id, _, _)| *id != SEC_CHECKSUM),
            "fixture premise: no checksum section in the legacy shape"
        );
        assert_eq!(
            legacy_offs.last().map(|(id, _, _)| *id),
            Some(SEC_HBIAS),
            "the legacy shape ends at section 8"
        );
        let lp = tmp_path("legacy");
        std::fs::write(&lp, &legacy).unwrap();
        let back = Model::load(&lp);
        let _ = std::fs::remove_file(&lp);
        let back =
            back.unwrap_or_else(|e| panic!("a pre-checksum v4 file must load: {e}"));
        assert_eq!(back.topology, model.topology);
        assert_bits_eq(&model.weights, &back.weights);
        assert_bits_eq(&model.wout, &back.wout);
        assert_bits_eq(&model.bias, &back.bias);
        assert_bits_eq(&model.fb, &back.fb);
        assert_bits_eq(&model.hbias, &back.hbias);
        let st = model.state.as_ref().unwrap();
        let got = back.state.as_ref().expect("the legacy state survives");
        assert_eq!(got.batch, st.batch);
        assert_eq!(got.cursor, st.cursor);
        assert_eq!(got.corpus_len, st.corpus_len);
    }

    #[test]
    fn state_cursor_bound_checks() {
        // (d) Cursor bound-checks: (1) `cursor > 0` with `corpus_len == 0`
        // is REJECTED (no writer produces that pair — train saves stamp
        // corpus_len > 0, run/chat saves stamp 0/0 — so it is a truncated
        // or edited file); (2) `cursor == corpus_len` loads; (3) the RING
        // shape loads — the cursor is a CUMULATIVE RING BYTE COUNTER, not
        // an in-corpus offset (train.rs:518 takes `pos0 = cursor` raw and
        // ring-wraps per window), so `cursor > corpus_len` is the healthy
        // long-run shape: the runs/t8.lsnn artifact documents cursor
        // 192000 over a 1357-byte corpus (run_experiments.sh:528,
        // task.md:563) and is pinned here with those exact numbers.
        let topo = small_topo();
        let mut model = Model::new_random(topo.clone(), 49, Meta::default());
        model.state = Some(state_blob(&topo, 1)); // cursor 1234, corpus_len 5678
        let p = tmp_path("curbnd_src");
        model.save(&p).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        // The section bytes are IDENTICAL under a header splice, so the
        // checksum still verifies (the header is outside the protected
        // range BY DESIGN — structural errors fire, digest errors don't).
        let splice_header =
            |needle: &str, value: &str, tag: &'static str| -> std::path::PathBuf {
                let header = std::str::from_utf8(&bytes[16..16 + json_len])
                    .unwrap()
                    .to_string();
                let replaced = header.replacen(needle, value, 1);
                assert_ne!(
                    replaced, header,
                    "fixture premise ({tag}): needle '{needle}' must be present"
                );
                let mut buf = Vec::new();
                buf.extend_from_slice(MAGIC);
                buf.extend_from_slice(&VERSION.to_le_bytes());
                buf.extend_from_slice(&(replaced.len() as u32).to_le_bytes());
                buf.extend_from_slice(replaced.as_bytes());
                buf.extend_from_slice(&bytes[16 + json_len..]);
                let path = tmp_path(tag);
                std::fs::write(&path, &buf).unwrap();
                path
            };

        // (1) corpus_len 0 + cursor 1234: the incoherent pair → rejected
        // with the canonical message shape.
        let p0 = splice_header("\"corpus_len\":5678", "\"corpus_len\":0", "cur_zero");
        let r0 = Model::load(&p0);
        let _ = std::fs::remove_file(&p0);
        let msg = r0
            .err()
            .expect("cursor > 0 with corpus_len == 0 must be rejected");
        assert!(
            msg.contains("state: cursor 1234 > 0 but corpus_len is 0"),
            "{msg}"
        );
        assert!(msg.contains("truncated"), "{msg}");

        // (2) cursor == corpus_len: a consistent pair → loads, values ride.
        let p1 = splice_header("\"corpus_len\":5678", "\"corpus_len\":1234", "cur_eq");
        let r1 = Model::load(&p1);
        let _ = std::fs::remove_file(&p1);
        let ok = r1.unwrap_or_else(|e| panic!("cursor == corpus_len must load: {e}"));
        let st = ok.state.as_ref().expect("state present");
        assert_eq!(st.cursor, 1234);
        assert_eq!(st.corpus_len, 1234);

        // (3) the t8 ring shape verbatim: cursor 192000 > corpus_len 1357
        // (the planned t11w warm-start fixture) → loads.
        let p2 = splice_header("\"cursor\":1234,", "\"cursor\":192000,", "cur_t8");
        let r2 = Model::load(&p2);
        let _ = std::fs::remove_file(&p2);
        let ok2 =
            r2.unwrap_or_else(|e| panic!("cursor 192000 over corpus_len 5678 must load: {e}"));
        let st2 = ok2.state.as_ref().expect("state present");
        assert_eq!(st2.cursor, 192000);
        assert_eq!(st2.corpus_len, 5678);
        assert!(st2.cursor > st2.corpus_len, "the pinned shape IS cursor > corpus_len");
    }
}
