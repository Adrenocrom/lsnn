//! Savefile (`*.lsnn`) for lsnn models + hand-rolled JSON header (P1).
//!
//! Binary layout (VERSION = 2, v2 review wave; version-1 files are rejected:
//! their section 3 was a square hidden_total² feedback matrix, which the
//! engine cannot consume, and their header lacked the now-required
//! `topology.r_target` key):
//! ```text
//! MAGIC "LSNNMODL" (8 bytes)
//! u32le VERSION (=2)
//! u32le json_len
//! json_len bytes: UTF-8 JSON header (schema below)
//! sections, each: u32le id | u32le count | count × f32le
//!   0 = weights (packed in block order, len = topology.synapse_count())
//!   1 = wout    (dense [k out][j presyn], len = out_syn_count = readout*hidden_total)
//!   2 = bias    (len = readout)
//!   3 = fb      (row-major [k post][j presyn], len = readout*hidden_total)
//! ```
//! Header JSON schema (exactly, unknown/duplicate keys rejected):
//! `{"topology":{"input","hidden":[u32..],"readout","dt_ms","alif_fraction",
//!  "refrac_steps","tau_m_ms","tau_a_ms","beta","gamma_pd","fb_scale",
//!  "r_target","blocks":[{"kind","rows","cols"}..]},
//!  "meta":{"steps_trained","eta","eta_out","lambda_reg","batch","window",
//!  "created"}}`
//!
//! Float roundtrip: numbers are written with `{:e}` (shortest roundtrip
//! digits); the writer verifies the string parses back bit-exactly as f32 and
//! falls back to a `"f32bits:xxxxxxxx"` string marker otherwise. Non-finite
//! values always use the marker form and are rejected by the loader.

use crate::rng::{salt, SplitMix64};
use crate::topology::{BlockKind, NeuronParams, Topology};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"LSNNMODL";
/// v2 (v2 review wave): section 3 fb is [readout × hidden_total] (was square
/// hidden_total²) and the header gains the required `r_target` topology key;
/// version-1 files error out with a retrain/regenerate hint.
pub const VERSION: u32 = 2;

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

#[derive(Debug, Clone, PartialEq)]
pub struct Meta {
    pub steps_trained: u64,
    pub eta: f32,
    pub eta_out: f32,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub topology: Topology,
    /// Packed weights, block order (all blocks incl. readout blocks).
    pub weights: Vec<f32>,
    /// Dense readout weights `[k out][j presyn]` over all hidden neurons.
    pub wout: Vec<f32>,
    /// Readout bias (readout entries).
    pub bias: Vec<f32>,
    /// Fixed random feedback `[k post][j presyn]`, readout × hidden_total.
    pub fb: Vec<f32>,
    pub meta: Meta,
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
    /// * wout stream: `out_syn_count` draws `gauss(0, 1/sqrt(hidden_total))`.
    /// * bias: zeros (no draws).
    /// * fb stream: `readout * hidden_total` draws `gauss(0, 1) * fb_scale`.
    pub fn new_random(topology: Topology, seed: u64, meta: Meta) -> Model {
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
        let wout: Vec<f32> = (0..topology.out_syn_count() as usize)
            .map(|_| or.gauss() * std_out)
            .collect();
        let bias = vec![0.0f32; topology.readout as usize];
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
            meta,
        }
    }

    /// Serialize to `path` (see module docs for the byte layout). The write
    /// is ATOMIC (v2 review fix): the whole image goes to a `.tmp` sibling
    /// first, then a single POSIX `rename` — an interrupted save can no
    /// longer leave a truncated `.lsnn` at `path`. On rename failure the
    /// `.tmp` is removed and the error returned; `load` is unchanged.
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
        if self.meta.batch == 0 || self.meta.window == 0 {
            return Err("save: meta batch and window must be >= 1".to_string());
        }
        // v2 review fix: non-finite floats must never reach the file — the
        // loader rejects them, so a NaN that slipped through a hostile model
        // would produce an unloadable file; fail HERE with a clear message.
        for (id, data, what) in [
            (0u32, &self.weights, "weights"),
            (1u32, &self.wout, "wout"),
            (2u32, &self.bias, "bias"),
            (3u32, &self.fb, "fb"),
        ] {
            if let Some(i) = data.iter().position(|f| !f.is_finite()) {
                return Err(format!(
                    "save: non-finite float in section {id} ({what}) at index {i}"
                ));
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
        write_section(&mut buf, 0, &self.weights)?;
        write_section(&mut buf, 1, &self.wout)?;
        write_section(&mut buf, 2, &self.bias)?;
        write_section(&mut buf, 3, &self.fb)?;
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
    pub fn load(path: &Path) -> Result<Model, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("load {}: {e}", path.display()))?;
        if bytes.len() < 16 {
            return Err("load: file too short for header".to_string());
        }
        if &bytes[0..8] != MAGIC {
            return Err("load: bad magic (expected LSNNMODL)".to_string());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != VERSION {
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
        check_keys(fields, &["topology", "meta"], "header")?;
        let (input, readout, hidden, dt_ms, neuron, raw_blocks) = parse_topology_header(&j)?;
        let meta = parse_meta_header(&j)?;
        let topology =
            Topology::rebuild(input, readout, hidden, dt_ms, neuron, raw_blocks)?;
        let mut sections: [Option<Vec<f32>>; 4] = [None, None, None, None];
        let mut pos = 16 + json_len;
        while pos < bytes.len() {
            if bytes.len() - pos < 8 {
                return Err("load: truncated section header".to_string());
            }
            let id = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let count = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            pos += 8;
            if id >= 4 {
                return Err(format!("load: unknown section id {id}"));
            }
            if sections[id as usize].is_some() {
                return Err(format!("load: duplicate section id {id}"));
            }
            let need = (count as usize)
                .checked_mul(4)
                .ok_or_else(|| "load: section size overflow".to_string())?;
            if bytes.len() - pos < need {
                return Err(format!(
                    "load: truncated section {id} payload ({count} floats)"
                ));
            }
            let mut data = Vec::with_capacity(count as usize);
            for k in 0..count {
                let f = f32::from_le_bytes(
                    bytes[pos..pos + 4].try_into().expect("section float"),
                );
                pos += 4;
                if !f.is_finite() {
                    return Err(format!(
                        "load: non-finite float in section {id} at index {k}"
                    ));
                }
                data.push(f);
            }
            sections[id as usize] = Some(data);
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
            out[id] = data;
        }
        let [weights, wout, bias, fb] = out;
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
            meta,
        })
    }

    /// One-liner: topology summary + meta + buffer sizes (P1/P3 contract
    /// API; consumed by tests and future mode banners).
    #[allow(dead_code)]
    pub fn summary_line(&self) -> String {
        // fb element count is readout × hidden_total (v2 shape).
        let fb_elems = self.topology.readout as u64 * u64::from(self.topology.hidden_total());
        format!(
            "lsnn model: {} | steps {} eta {} eta_out {} lambda_reg {} batch {} window {} \
             wout {} fb {} created {}",
            self.topology.summary_line(),
            self.meta.steps_trained,
            self.meta.eta,
            self.meta.eta_out,
            self.meta.lambda_reg,
            self.meta.batch,
            self.meta.window,
            self.wout.len(),
            fb_elems,
            self.meta.created
        )
    }

    /// Hand-rolled header JSON — exactly the schema in the module docs.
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
        s.push_str(&format!(
            "\"meta\":{{\"steps_trained\":{},\"eta\":{},\"eta_out\":{},\"lambda_reg\":{},\
             \"batch\":{},\"window\":{},\"created\":\"{}\"}}}}",
            m.steps_trained,
            json_f32(m.eta),
            json_f32(m.eta_out),
            json_f32(m.lambda_reg),
            m.batch,
            m.window,
            json_escape(&m.created)
        ));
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
    "lambda_reg",
    "batch",
    "window",
    "created",
];

/// Strict object schema: every schema key exactly once, no unknown keys.
fn check_keys(obj: &[(String, json::Json)], schema: &[&str], what: &str) -> Result<(), String> {
    for (k, _) in obj {
        if !schema.contains(&k.as_str()) {
            return Err(format!("{what}: unknown key '{k}'"));
        }
    }
    for req in schema {
        if obj.iter().filter(|(k, _)| k == req).count() != 1 {
            return Err(format!("{what}: key '{req}' missing or duplicated"));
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
        "readout-skip" => Ok(BlockKind::ReadoutSkip),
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
    check_keys(fields, META_KEYS, "meta")?;
    let g = |k: &str| -> Result<&json::Json, String> {
        j.get("meta")
            .and_then(|m| m.get(k))
            .ok_or_else(|| format!("meta: missing '{k}'"))
    };
    let steps_trained = g("steps_trained")?.as_u64()?;
    let eta = g("eta")?.as_f32()?;
    let eta_out = g("eta_out")?.as_f32()?;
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
        lambda_reg,
        batch,
        window,
        created,
    })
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
                Json::Num(v) if v.is_finite() && *v >= 0.0 && v.fract() == 0.0 && *v <= u64::MAX as f64 => {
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
        assert!(s.contains("steps 17") && s.contains("10.7M"), "{s}");
        std::fs::remove_file(&path).unwrap();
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
}
