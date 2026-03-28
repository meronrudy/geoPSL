use gce_harness::{
    normalize_text_nfc, CanonicalValue, ConstraintDef, RunConfig, RunMode, Scenario, TetMeshDto,
    Vec3, SCHEMA_VERSION,
};
use std::collections::BTreeMap;

fn sample_scenario() -> Scenario {
    Scenario {
        schema_version: SCHEMA_VERSION,
        id: "e\u{301}_scenario".to_string(),
        version: "v1_e\u{301}".to_string(),
        mesh: TetMeshDto {
            vertices: vec![
                Vec3([0.0, 0.0, 0.0]),
                Vec3([1.0, 0.0, 0.0]),
                Vec3([0.0, 1.0, 0.0]),
                Vec3([0.0, 0.0, 1.0]),
            ],
            indices: vec![[0, 1, 2, 3]],
        },
        initial_state: None,
        targets: BTreeMap::from([("targ_e\u{301}".to_string(), 1.0)]),
        constraints: vec![ConstraintDef {
            name: "c_e\u{301}".to_string(),
            weight: -0.0,
            params: CanonicalValue::Object(BTreeMap::from([(
                "key_e\u{301}".to_string(),
                CanonicalValue::String("val_e\u{301}".to_string()),
            )])),
        }],
        seed_root: 7,
        topology_metadata: Some(CanonicalValue::Object(BTreeMap::from([(
            "meta_e\u{301}".to_string(),
            CanonicalValue::Number(2.0),
        )]))),
        move_candidates: Some(vec![CanonicalValue::String("move_e\u{301}".to_string())]),
        train_split_tag: Some("split_e\u{301}".to_string()),
    }
}

#[test]
fn scenario_canonicalizes_strings_and_values() {
    let scenario = sample_scenario();
    let canonical = scenario.canonicalized().unwrap();

    assert_eq!(canonical.id, normalize_text_nfc(&scenario.id));
    assert_eq!(canonical.version, normalize_text_nfc(&scenario.version));
    assert_eq!(
        canonical.constraints[0].name,
        normalize_text_nfc(&scenario.constraints[0].name)
    );

    let target_key = canonical.targets.keys().next().unwrap();
    assert_eq!(target_key, &normalize_text_nfc("targ_e\u{301}"));

    let meta = canonical.topology_metadata.unwrap();
    if let CanonicalValue::Object(map) = meta {
        let key = map.keys().next().unwrap();
        assert_eq!(key, &normalize_text_nfc("meta_e\u{301}"));
    } else {
        panic!("expected object metadata");
    }

    let param_key = if let CanonicalValue::Object(map) = &canonical.constraints[0].params {
        map.keys().next().unwrap().clone()
    } else {
        panic!("expected object params");
    };
    assert_eq!(param_key, normalize_text_nfc("key_e\u{301}"));

    assert_eq!(canonical.constraints[0].weight.to_bits(), 0.0f64.to_bits());
}

#[test]
fn canonical_value_rejects_duplicate_keys_after_nfc() {
    let mut map = BTreeMap::new();
    map.insert("e\u{301}".to_string(), CanonicalValue::Null);
    map.insert("\u{00e9}".to_string(), CanonicalValue::Null);

    let err = CanonicalValue::Object(map).canonicalized().unwrap_err();
    assert!(err.to_string().contains("duplicate object key"));
}

#[test]
fn run_config_canonicalizes_solver_and_split_hash() {
    let cfg = RunConfig {
        solver: "g\u{0064}_e\u{301}".to_string(),
        iterations: 3,
        dt: 0.01,
        solver_params: CanonicalValue::Object(BTreeMap::from([(
            "step_size".to_string(),
            CanonicalValue::Number(0.01),
        )])),
        mode: RunMode::Canonical,
        bench_threads: None,
        split_manifest_hash: Some("split_e\u{301}".to_string()),
    };

    let canonical = cfg.canonicalized().unwrap();
    assert_eq!(canonical.solver, normalize_text_nfc(&cfg.solver));
    assert_eq!(
        canonical.split_manifest_hash.unwrap(),
        normalize_text_nfc("split_e\u{301}")
    );
}
