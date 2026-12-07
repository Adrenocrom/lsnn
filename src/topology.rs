//! Topology / block packing for lsnn (P1 CPU contract).
//!
//! Conventions (plan.md "Neuron model"):
//! * Voltages are dimensionless; the spike threshold is `v_th = 1.0` (the
//!   per-layer table fixes column 2 of every hidden layer to 1.0).
//! * All leak factors are `exp(-dt/tau)`: [`alpha_of`] (membrane, tau_m),
//!   [`rho_of`] (adaptation state `a`, tau_a) and [`kappa_of`] (readout
//!   integrator, tau 20 ms) all take `(tau_ms, dt_ms)`.
//! * ALIF mask: hidden neuron `i` of a layer with `n` neurons is ALIF iff
//!   `(i as f32) / (n as f32) < alif_fraction`, evaluated in packed order.
//!
//! Blocks / packing. `Topology::blocks` is the canonical order produced by
//! [`Topology::from_hidden`]; `w_off` packs tightly in that order, row-major
//! inside each block (`idx = row * cols + col`, row = postsynaptic size,
//! col = presynaptic size):
//!   1. `Input`        rows=hidden[0], cols=input           (src = `EXT_LAYER`)
//!   2. per hidden layer L (0-based):
//!        if L > 0: `FeedForward` rows=hidden[L], cols=hidden[L-1] (src=L-1, dst=L)
//!                  `Feedback`    rows=hidden[L-1], cols=hidden[L] (src=L, dst=L-1)
//!        `Recurrent` rows=cols=hidden[L]                                  (src = dst = L)
//!   3. `ReadoutMain`  rows=readout, cols=hidden[last]      (dst = `EXT_LAYER`)
//!   4. `ReadoutSkip`  rows=readout, cols=hidden[0]         (dst = `EXT_LAYER`)
//!
//! Note: BLOCKTBL (`block_table_bytes`) carries *layer indices* plus
//! `EXT_LAYER` markers (not neuron offsets); P2's gpu.rs resolves a layer to
//! its neuron/base offsets via [`HiddenInfo`].

use std::fmt;

/// `src_layer`/`dst_layer` value for block sides that connect to the external
/// fixed 256-channel byte input or the 256-way readout (not a hidden layer).
pub const EXT_LAYER: u32 = 0xFFFF_FFFF;

pub const DEFAULT_INPUT: u32 = 256;
pub const DEFAULT_READOUT: u32 = 256;
pub const DEFAULT_MAX_LAYER: u32 = 2048;
pub const DT_MS: f32 = 1.0;

/// Membrane leak `exp(-dt/tau_m)`.
#[inline]
pub fn alpha_of(tau_ms: f32, dt_ms: f32) -> f32 {
    (-dt_ms / tau_ms).exp()
}

/// Adaptation-state leak `exp(-dt/tau_a)` (identical form, separate name for
/// readable kernel/table code).
#[inline]
pub fn rho_of(tau_ms: f32, dt_ms: f32) -> f32 {
    (-dt_ms / tau_ms).exp()
}

/// Readout integrator leak `exp(-dt/20 ms)` (same form as the others).
#[inline]
pub fn kappa_of(tau_ms: f32, dt_ms: f32) -> f32 {
    (-dt_ms / tau_ms).exp()
}

/// Kind of a weight block. Discriminants are the BLOCKTBL vec4u encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BlockKind {
    Input = 0,
    Recurrent = 1,
    FeedForward = 2,
    Feedback = 3,
    ReadoutMain = 4,
    ReadoutSkip = 5,
}

impl BlockKind {
    pub fn as_u32(self) -> u32 {
        self as u32
    }

    /// CONTRACT: BLOCKTBL discriminator decode (used by the loader roundtrip
    /// in tests/topology consumers).
    #[allow(dead_code)]
    pub fn try_from_u32(v: u32) -> Option<BlockKind> {
        match v {
            0 => Some(BlockKind::Input),
            1 => Some(BlockKind::Recurrent),
            2 => Some(BlockKind::FeedForward),
            3 => Some(BlockKind::Feedback),
            4 => Some(BlockKind::ReadoutMain),
            5 => Some(BlockKind::ReadoutSkip),
            _ => None,
        }
    }
}

impl fmt::Display for BlockKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            BlockKind::Input => "input",
            BlockKind::Recurrent => "recurrent",
            BlockKind::FeedForward => "feedforward",
            BlockKind::Feedback => "feedback",
            BlockKind::ReadoutMain => "readout-main",
            BlockKind::ReadoutSkip => "readout-skip",
        })
    }
}

/// Neuron hyperparameters (paper defaults; see plan.md "Neuron model").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuronParams {
    pub tau_m_ms: f32,
    pub tau_a_ms: f32,
    pub beta: f32,
    pub gamma_pd: f32,
    pub alif_fraction: f32,
    pub refrac_steps: u32,
    pub r_target: f32,
    pub lambda_reg: f32,
    pub fb_scale: f32,
}

impl Default for NeuronParams {
    fn default() -> NeuronParams {
        NeuronParams {
            tau_m_ms: 20.0,
            tau_a_ms: 2000.0,
            beta: 0.07,
            gamma_pd: 0.3,
            alif_fraction: 0.25,
            refrac_steps: 2,
            r_target: 10.0,
            lambda_reg: 0.001,
            fb_scale: 1.0,
        }
    }
}

/// One dense weight block. `rows` = postsynaptic (destination) size, `cols` =
/// presynaptic (source) size; for `Feedback` from hidden layer L to L-1:
/// rows=size(L-1), cols=size(L), src_layer=L, dst_layer=L-1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    pub kind: BlockKind,
    pub src_layer: u32,
    pub dst_layer: u32,
    pub rows: u32,
    pub cols: u32,
    /// Offset into the packed weight buffer (`weights[w_off .. w_off + rows*cols]`).
    pub w_off: u32,
}

impl Block {
    pub fn synapses(&self) -> u64 {
        self.rows as u64 * self.cols as u64
    }
}

/// Per-hidden-layer derived offsets (recomputed and checked by `validate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiddenInfo {
    /// Neurons in this hidden layer.
    pub size: u32,
    /// Offset of neuron 0 in packed per-hidden-neuron buffers (NEUR/BETA).
    pub neuron_off: u32,
    /// Index of this layer in per-layer tables (LAYPAR slot).
    pub layer_off: u32,
}

/// Static network shape: block list + derived per-layer offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct Topology {
    pub input: u32,
    pub readout: u32,
    pub hidden: Vec<u32>,
    pub dt_ms: f32,
    pub neuron: NeuronParams,
    /// Canonical packed block order; see the module docs.
    pub blocks: Vec<Block>,
    /// Derived per-layer offsets; recomputed + validated (treat as read-only).
    pub hidden_info: Vec<HiddenInfo>,
}

/// Canonical block list for a topology (module-doc order); w_off packed
/// sequentially with u32 range checking.
fn build_blocks(input: u32, readout: u32, hidden: &[u32]) -> Result<Vec<Block>, String> {
    let n = hidden.len();
    if n == 0 {
        return Err("build_blocks: no hidden layers".to_string());
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(3 * n + 1);
    let mut off: u64 = 0;
    let mut push = |kind: BlockKind,
                    src_layer: u32,
                    dst_layer: u32,
                    rows: u64,
                    cols: u64|
     -> Result<(), String> {
        let syn = rows
            .checked_mul(cols)
            .ok_or_else(|| "build_blocks: block synapse count overflow".to_string())?;
        if off + syn > u32::MAX as u64 {
            return Err(format!(
                "build_blocks: packed weight offsets exceed u32 ({off} + {syn} synapses)"
            ));
        }
        blocks.push(Block {
            kind,
            src_layer,
            dst_layer,
            rows: rows as u32,
            cols: cols as u32,
            w_off: off as u32,
        });
        off += syn;
        Ok(())
    };
    push(BlockKind::Input, EXT_LAYER, 0, hidden[0] as u64, input as u64)?;
    for l in 0..n {
        if l > 0 {
            let s = hidden[l] as u64;
            let sp = hidden[l - 1] as u64;
            push(BlockKind::FeedForward, (l - 1) as u32, l as u32, s, sp)?;
            push(BlockKind::Feedback, l as u32, (l - 1) as u32, sp, s)?;
        }
        let s = hidden[l] as u64;
        push(BlockKind::Recurrent, l as u32, l as u32, s, s)?;
    }
    push(
        BlockKind::ReadoutMain,
        (n - 1) as u32,
        EXT_LAYER,
        readout as u64,
        hidden[n - 1] as u64,
    )?;
    push(
        BlockKind::ReadoutSkip,
        0,
        EXT_LAYER,
        readout as u64,
        hidden[0] as u64,
    )?;
    Ok(blocks)
}

impl Topology {
    /// Build with default input/readout sizes and `dt_ms = DT_MS`; enforces
    /// >=2 hidden layers, each >=1 and <= [`DEFAULT_MAX_LAYER`] neurons.
    pub fn from_hidden(sizes: &[usize], neuron: NeuronParams) -> Result<Topology, String> {
        if sizes.len() < 2 {
            return Err(format!(
                "from_hidden: need >= 2 hidden layers, got {}",
                sizes.len()
            ));
        }
        for (i, &s) in sizes.iter().enumerate() {
            if s == 0 {
                return Err(format!("from_hidden: hidden layer {i} has size 0"));
            }
            if s as u64 > DEFAULT_MAX_LAYER as u64 {
                return Err(format!(
                    "from_hidden: hidden layer {i} size {s} exceeds DEFAULT_MAX_LAYER \
                     {DEFAULT_MAX_LAYER} (--allow-big path uses from_hidden_unchecked)"
                ));
            }
        }
        Topology::from_hidden_unchecked(sizes, neuron)
    }

    /// Same as [`Topology::from_hidden`] but skips the per-layer
    /// `> DEFAULT_MAX_LAYER` check (CLI `--allow-big`); still validates >=2
    /// hidden layers and every size >= 1, and that sizes fit u32.
    pub fn from_hidden_unchecked(sizes: &[usize], neuron: NeuronParams) -> Result<Topology, String> {
        if sizes.len() < 2 {
            return Err(format!(
                "from_hidden_unchecked: need >= 2 hidden layers, got {}",
                sizes.len()
            ));
        }
        let mut hidden = Vec::with_capacity(sizes.len());
        for (i, &s) in sizes.iter().enumerate() {
            if s == 0 {
                return Err(format!("from_hidden_unchecked: hidden layer {i} has size 0"));
            }
            if s > u32::MAX as usize {
                return Err(format!(
                    "from_hidden_unchecked: hidden layer {i} size {s} exceeds u32"
                ));
            }
            hidden.push(s as u32);
        }
        let blocks = build_blocks(DEFAULT_INPUT, DEFAULT_READOUT, &hidden)?;
        let mut hidden_info = Vec::with_capacity(hidden.len());
        let mut off: u64 = 0;
        for (i, &size) in hidden.iter().enumerate() {
            hidden_info.push(HiddenInfo {
                size,
                neuron_off: off as u32,
                layer_off: i as u32,
            });
            off += size as u64;
        }
        Ok(Topology {
            input: DEFAULT_INPUT,
            readout: DEFAULT_READOUT,
            hidden,
            dt_ms: DT_MS,
            neuron,
            blocks,
            hidden_info,
        })
    }

    /// Rebuild from savefile header parts: `blocks` are the parsed
    /// (kind, rows, cols) list in file order. The canonical layout (source of
    /// truth for w_off AND the src_layer/dst_layer wiring incl. external
    /// markers) is recomputed from (input, readout, hidden); the parsed block
    /// list must match it exactly, or this returns Err. `validate()` runs on
    /// the result as belt-and-braces.
    pub fn rebuild(
        input: u32,
        readout: u32,
        hidden: Vec<u32>,
        dt_ms: f32,
        neuron: NeuronParams,
        blocks: Vec<(BlockKind, u32, u32)>,
    ) -> Result<Topology, String> {
        if hidden.is_empty() {
            return Err("rebuild: no hidden layers".to_string());
        }
        let canonical = build_blocks(input, readout, &hidden)?;
        if canonical.len() != blocks.len() {
            return Err(format!(
                "rebuild: {} blocks in header, but topology requires {}",
                blocks.len(),
                canonical.len()
            ));
        }
        for (i, ((kind, rows, cols), c)) in blocks.iter().zip(&canonical).enumerate() {
            if (*kind, *rows, *cols) != (c.kind, c.rows, c.cols) {
                return Err(format!(
                    "rebuild: blocks[{i}] ({kind:?},{rows},{cols}) does not match the \
                     canonical layout for this topology ({:?},{},{})",
                    c.kind, c.rows, c.cols
                ));
            }
        }
        let mut hidden_info = Vec::with_capacity(hidden.len());
        let mut noff: u64 = 0;
        for (i, &size) in hidden.iter().enumerate() {
            if noff > u32::MAX as u64 {
                return Err("rebuild: hidden neuron count exceeds u32".to_string());
            }
            hidden_info.push(HiddenInfo {
                size,
                neuron_off: noff as u32,
                layer_off: i as u32,
            });
            noff += size as u64;
        }
        let t = Topology {
            input,
            readout,
            hidden,
            dt_ms,
            neuron,
            blocks: canonical,
            hidden_info,
        };
        t.validate()?;
        Ok(t)
    }

    /// Structural validation: field sanity, derived-offset consistency, block
    /// arity (exactly one input/readout-main/readout-skip, one recurrent per
    /// layer, one feedforward + one feedback per adjacent pair) and bit-exact
    /// match against the canonical packed layout (order, shapes, w_off).
    pub fn validate(&self) -> Result<(), String> {
        // Byte-level contract (plan.md Hard decisions): 256 input channels and
        // a 256-way readout are FIXED by the network shape — input blocks are
        // indexed by raw bytes and DELTA/LOSS slots assume readout = byte
        // count, so any other size silently breaks the byte-level pipeline
        // (v2 review fix: validate previously accepted any non-zero size).
        if self.input != DEFAULT_INPUT {
            return Err(format!(
                "validate: byte-level network requires input == {DEFAULT_INPUT}, got {}",
                self.input
            ));
        }
        if self.readout != DEFAULT_READOUT {
            return Err(format!(
                "validate: byte-level network requires readout == {DEFAULT_READOUT}, got {}",
                self.readout
            ));
        }
        if self.hidden.is_empty() {
            return Err("validate: topology needs hidden layers".to_string());
        }
        for (i, &s) in self.hidden.iter().enumerate() {
            if s == 0 {
                return Err(format!("validate: hidden layer {i} has size 0"));
            }
        }
        if !self.dt_ms.is_finite() || self.dt_ms <= 0.0 {
            return Err("validate: dt_ms must be finite > 0".to_string());
        }
        let n = &self.neuron;
        if !n.tau_m_ms.is_finite() || n.tau_m_ms <= 0.0 {
            return Err("validate: tau_m_ms must be finite > 0".to_string());
        }
        if !n.tau_a_ms.is_finite() || n.tau_a_ms <= 0.0 {
            return Err("validate: tau_a_ms must be finite > 0".to_string());
        }
        if !n.beta.is_finite() || n.beta < 0.0 {
            return Err("validate: beta must be finite >= 0".to_string());
        }
        if !n.gamma_pd.is_finite() || n.gamma_pd < 0.0 {
            return Err("validate: gamma_pd must be finite >= 0".to_string());
        }
        if !n.alif_fraction.is_finite() || !(0.0..=1.0).contains(&n.alif_fraction) {
            return Err("validate: alif_fraction must be finite in [0, 1]".to_string());
        }
        if !n.r_target.is_finite() || n.r_target < 0.0 {
            return Err("validate: r_target must be finite >= 0".to_string());
        }
        if !n.lambda_reg.is_finite() || n.lambda_reg < 0.0 {
            return Err("validate: lambda_reg must be finite >= 0".to_string());
        }
        if !n.fb_scale.is_finite() || n.fb_scale < 0.0 {
            return Err("validate: fb_scale must be finite >= 0".to_string());
        }
        if self.hidden_info.len() != self.hidden.len() {
            return Err("validate: hidden_info length mismatch".to_string());
        }
        let mut noff: u64 = 0;
        for (i, info) in self.hidden_info.iter().enumerate() {
            if info.size != self.hidden[i] {
                return Err(format!(
                    "validate: hidden_info[{i}].size {} != hidden[i] {}",
                    info.size, self.hidden[i]
                ));
            }
            if info.neuron_off as u64 != noff {
                return Err(format!(
                    "validate: hidden_info[{i}].neuron_off mismatch (expected {noff})"
                ));
            }
            if info.layer_off != i as u32 {
                return Err(format!("validate: hidden_info[{i}].layer_off mismatch"));
            }
            noff += self.hidden[i] as u64;
        }
        let mut counts = [0u32; 6];
        for b in &self.blocks {
            counts[b.kind.as_u32() as usize] += 1;
        }
        if counts[BlockKind::Input.as_u32() as usize] != 1 {
            return Err("validate: exactly one input block required".to_string());
        }
        if counts[BlockKind::ReadoutMain.as_u32() as usize] != 1 {
            return Err("validate: exactly one readout-main block required".to_string());
        }
        if counts[BlockKind::ReadoutSkip.as_u32() as usize] != 1 {
            return Err("validate: exactly one readout-skip block required".to_string());
        }
        if counts[BlockKind::Recurrent.as_u32() as usize] as usize != self.hidden.len() {
            return Err("validate: one recurrent block per hidden layer required".to_string());
        }
        if counts[BlockKind::FeedForward.as_u32() as usize] as usize
            != self.hidden.len().saturating_sub(1)
        {
            return Err("validate: one feedforward block per adjacent pair required".to_string());
        }
        if counts[BlockKind::Feedback.as_u32() as usize] as usize
            != self.hidden.len().saturating_sub(1)
        {
            return Err("validate: one feedback block per adjacent pair required".to_string());
        }
        let canonical = build_blocks(self.input, self.readout, &self.hidden)?;
        if self.blocks != canonical {
            return Err(
                "validate: blocks do not match canonical packed layout (order/shapes/offsets)"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Total synapses over all packed blocks.
    pub fn synapse_count(&self) -> u64 {
        self.blocks.iter().map(|b| b.synapses()).sum()
    }

    /// Readout synapses: `readout * hidden_total` (dense wout matrix).
    pub fn out_syn_count(&self) -> u64 {
        self.readout as u64 * self.hidden_total() as u64
    }

    /// Sum of all hidden layer sizes.
    pub fn hidden_total(&self) -> u32 {
        self.hidden.iter().sum()
    }

    /// Packed neuron offset of each hidden layer's neuron 0 (contract API;
    /// HTBL rows are built in gpu.rs via `hidden_info` directly).
    #[allow(dead_code)]
    pub fn hidden_offsets(&self) -> Vec<u32> {
        self.hidden_info.iter().map(|h| h.neuron_off).collect()
    }

    /// Size of a hidden layer by layer index (0..n_hidden).
    #[allow(dead_code)]
    pub fn layer_size(&self, layer: u32) -> Result<u32, String> {
        if (layer as usize) < self.hidden.len() {
            Ok(self.hidden[layer as usize])
        } else {
            Err(format!(
                "layer_size: layer {layer} out of range (0..{})",
                self.hidden.len()
            ))
        }
    }

    /// Per-hidden-neuron beta values in packed order: neuron i of a layer of
    /// size n is ALIF iff `(i as f32)/(n as f32) < alif_fraction` (=> beta,
    /// else 0.0 = plain LIF).
    pub fn beta_mask(&self) -> Vec<f32> {
        let mut mask = Vec::with_capacity(self.hidden_total() as usize);
        for &size in &self.hidden {
            for i in 0..size {
                let alif = (i as f32) / (size as f32) < self.neuron.alif_fraction;
                mask.push(if alif { self.neuron.beta } else { 0.0 });
            }
        }
        mask
    }

    /// Per-hidden-layer vec4 `[alpha, rho, v_th(=1.0), gamma_pd]`.
    pub fn layer_table(&self) -> Vec<[f32; 4]> {
        let alpha = alpha_of(self.neuron.tau_m_ms, self.dt_ms);
        let rho = rho_of(self.neuron.tau_a_ms, self.dt_ms);
        self.hidden
            .iter()
            .map(|_| [alpha, rho, 1.0, self.neuron.gamma_pd])
            .collect()
    }

    /// BLOCKTBL: per block 2×vec4u —
    /// `[kind, src_layer, dst_layer, cols]`, `[rows, w_off, 0, 0]`;
    /// src/dst use layer indices with `EXT_LAYER` (0xFFFFFFFF) for the
    /// external input/readout side.
    pub fn block_table_bytes(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(self.blocks.len() * 8);
        for b in &self.blocks {
            v.extend_from_slice(&[b.kind.as_u32(), b.src_layer, b.dst_layer, b.cols]);
            v.extend_from_slice(&[b.rows, b.w_off, 0, 0]);
        }
        v
    }

    /// Feedback matrix shape: row-major `[k post][j presyn]` —
    /// `[readout, hidden_total]` (v2 review fix: the shape was square in the
    /// hidden neurons, a v1 savefile relic that went out of bounds for k ≥
    /// hidden_total whenever readout > hidden_total; shader `learn_signal`
    /// indexes FB[k * n_hidden_total + j] for k < n_out, so readout rows is
    /// the only correct shape) (contract API; fb length checks use
    /// readout * hidden_total directly).
    #[allow(dead_code)]
    pub fn fb_shape(&self) -> (u32, u32) {
        (self.readout, self.hidden_total())
    }

    /// Humanized one-liner, contains the layer sizes, e.g.
    /// `lsnn topology: in 256 → 1024 ⟷ 2048 → out 256 (synapses 10.5M, blocks 7)`.
    pub fn summary_line(&self) -> String {
        let sizes: Vec<String> = self.hidden.iter().map(|s| s.to_string()).collect();
        format!(
            "lsnn topology: in {} → {} → out {} (synapses {}, blocks {})",
            self.input,
            sizes.join(" ⟷ "),
            self.readout,
            human_synapses(self.synapse_count()),
            self.blocks.len()
        )
    }
}

/// Humanized synapse count: `10.5M`, `42.0K` or plain integer.
fn human_synapses(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1.0e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1.0e3)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_math_two_layers() {
        let t = Topology::from_hidden(&[1024, 2048], NeuronParams::default()).unwrap();
        let kinds: Vec<u32> = t.blocks.iter().map(|b| b.kind.as_u32()).collect();
        assert_eq!(kinds, vec![0, 1, 2, 3, 1, 4, 5]);
        let syn: Vec<u64> = t.blocks.iter().map(|b| b.synapses()).collect();
        assert_eq!(
            syn,
            vec![262_144, 1_048_576, 2_097_152, 2_097_152, 4_194_304, 524_288, 262_144]
        );
        let offs: Vec<u32> = t.blocks.iter().map(|b| b.w_off).collect();
        assert_eq!(
            offs,
            vec![0, 262_144, 1_310_720, 3_407_872, 5_505_024, 9_699_328, 10_223_616]
        );
        assert_eq!(t.synapse_count(), 10_485_760);
        assert_eq!(t.hidden_total(), 3072);
        assert_eq!(t.out_syn_count(), 256 * 3072);
        assert_eq!(t.hidden_offsets(), vec![0, 1024]);
        // v2: FB is [readout × hidden_total] (was square hidden_total² in v1)
        assert_eq!(t.fb_shape(), (256, 3072));
        // src/dst layers incl. external markers
        let b = &t.blocks;
        assert_eq!((b[0].src_layer, b[0].dst_layer), (EXT_LAYER, 0));
        assert_eq!((b[2].src_layer, b[2].dst_layer), (0, 1)); // FF
        assert_eq!((b[3].src_layer, b[3].dst_layer), (1, 0)); // FB
        assert_eq!((b[4].src_layer, b[4].dst_layer), (1, 1)); // Rec of layer 1
        assert_eq!(b[5].dst_layer, EXT_LAYER);
        assert_eq!(b[6].dst_layer, EXT_LAYER);
        assert_eq!(t.validate(), Ok(()));
    }

    #[test]
    fn three_layer_asymmetric_ten_blocks() {
        let t = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        assert_eq!(t.blocks.len(), 10);
        assert_eq!(t.validate(), Ok(()));
        assert_eq!(t.synapse_count(), 10_747_904);
        assert_eq!(t.out_syn_count(), 851_968);
        // v2: FB is [readout × hidden_total] (was square hidden_total² in v1)
        assert_eq!(t.fb_shape(), (256, 3328));
        let kinds: Vec<u32> = t.blocks.iter().map(|b| b.kind.as_u32()).collect();
        // canonical order: Input, per layer (Recurrent; FF+FB before layer L>0
        // appear first) ... i.e. Input, Rec(L0), FF(L0→L1), FB(L1→L0), Rec(L1),
        // FF(L1→L2), FB(L2→L1), Rec(L2), ReadMain, ReadSkip
        assert_eq!(kinds, vec![0, 1, 2, 3, 1, 2, 3, 1, 4, 5]);
        // pair wiring for (1,2): canonical order is Input, Rec0, FF(0→1),
        // FB(1→0), Rec1, FF(1→2), FB(2→1), Rec2, ReadMain, ReadSkip
        assert_eq!((t.blocks[5].src_layer, t.blocks[5].dst_layer), (1, 2));
        assert_eq!((t.blocks[6].src_layer, t.blocks[6].dst_layer), (2, 1));
        assert_eq!(t.blocks[4].kind, BlockKind::Recurrent);
        assert_eq!((t.blocks[4].src_layer, t.blocks[4].dst_layer), (1, 1));
        assert_eq!(t.blocks[7].kind, BlockKind::Recurrent);
        assert_eq!((t.blocks[7].src_layer, t.blocks[7].dst_layer), (2, 2));
        assert_eq!(t.layer_size(0).unwrap(), 512);
        assert_eq!(t.layer_size(2).unwrap(), 768);
        assert!(t.layer_size(3).is_err());
    }

    #[test]
    fn from_hidden_rejects_bad_inputs() {
        assert!(Topology::from_hidden(&[1024], NeuronParams::default()).is_err());
        assert!(Topology::from_hidden(&[0, 4], NeuronParams::default()).is_err());
        let e = Topology::from_hidden(&[4096, 64], NeuronParams::default()).unwrap_err();
        assert!(e.contains("2048"), "unexpected error: {e}");
        // unchecked skips the >2048 check but keeps the rest
        let t = Topology::from_hidden_unchecked(&[4096, 64], NeuronParams::default()).unwrap();
        assert_eq!(t.validate(), Ok(()));
        assert!(Topology::from_hidden_unchecked(&[7], NeuronParams::default()).is_err());
        assert!(Topology::from_hidden_unchecked(&[0, 7], NeuronParams::default()).is_err());
    }

    #[test]
    fn beta_mask_first_fraction_is_alif() {
        let t = Topology::from_hidden(&[1024, 4], NeuronParams::default()).unwrap();
        let m = t.beta_mask();
        assert_eq!(m.len(), 1028);
        for (i, &v) in m.iter().enumerate().take(256) {
            assert_eq!(v, 0.07, "neuron {i} should be ALIF");
        }
        for &v in &m[256..1024] {
            assert_eq!(v, 0.0);
        }
        // second layer has 4 neurons, 0.25 * 4 = 1 ALIF
        assert_eq!(m[1024], 0.07);
        for &v in &m[1025..] {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn layer_table_values() {
        let t = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        let lt = t.layer_table();
        assert_eq!(lt.len(), 3);
        for row in &lt {
            assert!((row[0] - 0.9512).abs() < 1e-3, "alpha {}", row[0]);
            assert!((row[1] - 0.9995).abs() < 1e-3, "rho {}", row[1]);
            assert_eq!(row[2], 1.0, "v_th must be 1.0");
            assert_eq!(row[3], 0.3);
        }
        assert_eq!(alpha_of(20.0, 1.0), (-1.0f32 / 20.0).exp());
        assert_eq!(rho_of(2000.0, 1.0), (-1.0f32 / 2000.0).exp());
        assert_eq!(kappa_of(20.0, 1.0), alpha_of(20.0, 1.0));
    }

    #[test]
    fn block_table_len_and_markers() {
        let t = Topology::from_hidden(&[1024, 2048], NeuronParams::default()).unwrap();
        let bt = t.block_table_bytes();
        assert_eq!(bt.len(), 8 * t.blocks.len());
        assert_eq!(&bt[0..8], &[0, EXT_LAYER, 0, 256, 1024, 0, 0, 0]);
        assert_eq!(&bt[16..24], &[2, 0, 1, 1024, 2048, 1_310_720, 0, 0]);
        assert_eq!(&bt[24..32], &[3, 1, 0, 2048, 1024, 3_407_872, 0, 0]);
        assert_eq!(&bt[40..48], &[4, 1, EXT_LAYER, 2048, 256, 9_699_328, 0, 0]);
        assert_eq!(&bt[48..56], &[5, 0, EXT_LAYER, 1024, 256, 10_223_616, 0, 0]);
    }

    #[test]
    fn summary_contains_sizes() {
        let t = Topology::from_hidden(&[1024, 2048], NeuronParams::default()).unwrap();
        let s = t.summary_line();
        assert!(s.contains("lsnn topology:"), "{s}");
        assert!(s.contains("256") && s.contains("1024") && s.contains("2048"), "{s}");
        assert!(s.contains("10.5M") && s.contains("blocks 7"), "{s}");
        let small = Topology::from_hidden(&[4, 4], NeuronParams::default()).unwrap();
        // input 1024 + 4 blocks of 16 + 2×1024 readout = 3136
        assert_eq!(small.synapse_count(), 3136);
        assert!(small.summary_line().contains("synapses 3.1K"), "{}", small.summary_line());
    }

    #[test]
    fn validate_detects_tampering() {
        let t = Topology::from_hidden(&[512, 512], NeuronParams::default()).unwrap();
        let mut bad = t.clone();
        bad.blocks[2].w_off += 1;
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        bad.blocks[0].kind = BlockKind::Recurrent;
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        bad.hidden_info[1].neuron_off += 7;
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        bad.hidden_info.pop();
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        bad.neuron.alif_fraction = 1.5;
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        bad.blocks.insert(3, bad.blocks[3]);
        assert!(bad.validate().is_err());
        let mut bad = t.clone();
        let (a, b) = bad.blocks.split_at_mut(2);
        std::mem::swap(&mut a[1], &mut b[0]);
        assert!(bad.validate().is_err());
    }

    #[test]
    fn block_kind_encoding_roundtrip() {
        for v in 0u32..6 {
            let k = BlockKind::try_from_u32(v).unwrap();
            assert_eq!(k.as_u32(), v);
        }
        assert!(BlockKind::try_from_u32(6).is_none());
        let names = ["input", "recurrent", "feedforward", "feedback", "readout-main", "readout-skip"];
        for (v, name) in (0u32..6).zip(names) {
            assert_eq!(BlockKind::try_from_u32(v).unwrap().to_string(), name);
        }
    }

    #[test]
    fn rebuild_matches_from_hidden() {
        let t = Topology::from_hidden(&[512, 2048, 768], NeuronParams::default()).unwrap();
        let parts: Vec<(BlockKind, u32, u32)> = t
            .blocks
            .iter()
            .map(|b| (b.kind, b.rows, b.cols))
            .collect();
        let re = Topology::rebuild(t.input, t.readout, t.hidden.clone(), t.dt_ms, t.neuron, parts)
            .unwrap();
        assert_eq!(re, t);
        // rejected: reordered blocks
        let mut parts: Vec<(BlockKind, u32, u32)> = t
            .blocks
            .iter()
            .map(|b| (b.kind, b.rows, b.cols))
            .collect();
        parts.swap(1, 2);
        assert!(Topology::rebuild(t.input, t.readout, t.hidden.clone(), t.dt_ms, t.neuron, parts).is_err());
        // rejected: wrong shape
        let mut parts: Vec<(BlockKind, u32, u32)> = t
            .blocks
            .iter()
            .map(|b| (b.kind, b.rows, b.cols))
            .collect();
        parts[0] = (BlockKind::Input, 999, 256);
        assert!(Topology::rebuild(t.input, t.readout, t.hidden.clone(), t.dt_ms, t.neuron, parts).is_err());
    }
}
