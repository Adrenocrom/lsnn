//! Integration-style CPU contract test (P1): save/load roundtrip on a
//! topology DIFFERENT from the unit-test topologies, plus the BLOCKTBL
//! external marker spec. The crate is a binary, so the P1 modules are
//! textually included here via `#[path]`.

#![allow(dead_code)]

#[path = "../src/rng.rs"]
mod rng;
#[path = "../src/savefile.rs"]
mod savefile;
#[path = "../src/topology.rs"]
mod topology;

use savefile::{Meta, Model};
use topology::{BlockKind, NeuronParams, Topology, EXT_LAYER};

fn tmp_path(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "lsnn_int_{}_{}_{}.lsnn",
        std::process::id(),
        nanos,
        tag
    ))
}

#[test]
fn roundtrip_across_different_topology_and_markers() {
    let topo = Topology::from_hidden(&[307, 512], NeuronParams::default()).unwrap();
    assert_eq!(topo.validate(), Ok(()));

    // BLOCKTBL external marker spec: len = 8 * n_blocks; Input block has
    // src_layer = EXT_LAYER; both readout blocks have dst_layer = EXT_LAYER.
    let bt = topo.block_table_bytes();
    assert_eq!(bt.len(), 8 * topo.blocks.len());
    assert_eq!(&bt[0..8], &[BlockKind::Input.as_u32(), EXT_LAYER, 0, 256, 307, 0, 0, 0]);
    let main_idx = topo.blocks.len() - 2;
    let skip_idx = topo.blocks.len() - 1;
    assert_eq!(topo.blocks[main_idx].kind, BlockKind::ReadoutMain);
    assert_eq!(topo.blocks[skip_idx].kind, BlockKind::ReadoutSkip);
    assert_eq!(bt[main_idx * 8 + 2], EXT_LAYER);
    assert_eq!(bt[skip_idx * 8 + 2], EXT_LAYER);

    // Save/load roundtrip on this topology (different shapes than the unit
    // tests use: [307, 512] vs [1024,2048] / [512,2048,768]).
    let mut meta = Meta::default();
    meta.steps_trained = 5;
    meta.batch = 2;
    meta.window = 16;
    meta.eta = 0.0025;
    meta.eta_out = 0.0075;
    meta.lambda_reg = 0.002;
    meta.created = "2026-12-06T13:49:43Z".to_string();
    let model = Model::new_random(topo, 0x1234_5678_9ABC_DEF0, meta);
    let path = tmp_path("contract");
    model.save(&path).expect("save");
    let back = Model::load(&path).expect("load");
    assert_eq!(model.topology, back.topology);
    assert_eq!(model.meta, back.meta);
    for (a, b) in [
        (&model.weights, &back.weights),
        (&model.wout, &back.wout),
        (&model.bias, &back.bias),
        (&model.fb, &back.fb),
    ] {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    assert!(back.summary_line().contains("307"));
    let _ = std::fs::remove_file(&path);
}

// ---- v2 review additions -----------------------------------------------

/// Byte-level contract (v2 review fix): Topology::validate pins input AND
/// readout to 256; tampered sizes must be rejected with the canonical
/// message.
#[test]
fn validate_pins_byte_level_256_sizes() {
    let t = Topology::from_hidden(&[307, 512], NeuronParams::default()).unwrap();
    assert_eq!(t.input, 256);
    assert_eq!(t.readout, 256);
    let mut bad = t.clone();
    bad.input = 128;
    let e = bad.validate().unwrap_err();
    assert!(e.contains("requires input == 256"), "{e}");
    assert!(e.contains("got 128"), "{e}");
    let mut bad = t.clone();
    bad.readout = 1000;
    let e = bad.validate().unwrap_err();
    assert!(e.contains("requires readout == 256"), "{e}");
    assert!(e.contains("got 1000"), "{e}");
    // r_target persistence header roundtrip on this (different) topology.
    let topo = Topology::from_hidden(&[97, 65], NeuronParams {
        r_target: 3.7,
        ..NeuronParams::default()
    })
    .unwrap();
    let model = Model::new_random(topo, 9, Meta::default());
    let p = tmp_path("rtarget");
    model.save(&p).expect("save");
    let back = Model::load(&p).expect("load");
    let _ = std::fs::remove_file(&p);
    assert_eq!(back.topology.neuron.r_target, 3.7);
    assert_eq!(back.topology, model.topology);
}
