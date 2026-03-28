use gce_harness::{CanonicalValue, ConstraintDef, Scenario, TetMeshDto, Vec3, SCHEMA_VERSION};
use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use tempfile::tempdir;

#[test]
fn cli_run_export_validate() {
    let dir = tempdir().unwrap();
    let scenario_path = dir.path().join("s.json");
    let config_path = dir.path().join("c.yaml");
    let out_bin = dir.path().join("r.gcebin");
    let out_json = dir.path().join("r.json");

    let scenario = Scenario {
        schema_version: SCHEMA_VERSION,
        id: "simple_tet_v1".to_string(),
        version: "1.0".to_string(),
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
        targets: BTreeMap::new(),
        constraints: vec![ConstraintDef {
            name: "positive_volume".to_string(),
            weight: 1000.0,
            params: CanonicalValue::Object(BTreeMap::new()),
        }],
        seed_root: 123,
        topology_metadata: None,
        move_candidates: None,
        train_split_tag: None,
    };
    fs::write(
        &scenario_path,
        serde_json::to_vec_pretty(&scenario).unwrap(),
    )
    .unwrap();

    let cfg_yaml = r#"
solver: "gd"
iterations: 10
dt: 0.01
solver_params:
  step_size: 0.05
"#;
    fs::write(&config_path, cfg_yaml).unwrap();

    let exe = env!("CARGO_BIN_EXE_gce-harness");

    let status = Command::new(exe)
        .args([
            "run",
            "--scenario",
            scenario_path.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--output",
            out_bin.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let status = Command::new(exe)
        .args(["validate", "--input", out_bin.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(status.success());

    let status = Command::new(exe)
        .args([
            "export-json",
            "--input",
            out_bin.to_str().unwrap(),
            "--output",
            out_json.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(out_json.exists());
}

#[test]
fn cli_train_eval_and_inspect_train() {
    let dir = tempdir().unwrap();
    let scenario_path = dir.path().join("s.json");
    let config_path = dir.path().join("c.yaml");
    let train_config_path = dir.path().join("train.yaml");
    let train_out = dir.path().join("train_out");
    let eval_out = dir.path().join("eval_run.gcebin");
    let train_index = train_out.join("train_artifact_index.json");
    let last_ckpt = train_out.join("last_checkpoint.json");

    let scenario = Scenario {
        schema_version: SCHEMA_VERSION,
        id: "simple_tet_v1".to_string(),
        version: "1.0".to_string(),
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
        targets: BTreeMap::new(),
        constraints: vec![ConstraintDef {
            name: "positive_volume".to_string(),
            weight: 1000.0,
            params: CanonicalValue::Object(BTreeMap::new()),
        }],
        seed_root: 123,
        topology_metadata: None,
        move_candidates: None,
        train_split_tag: None,
    };
    fs::write(
        &scenario_path,
        serde_json::to_vec_pretty(&scenario).unwrap(),
    )
    .unwrap();

    let cfg_yaml = r#"
solver: "gd"
iterations: 8
dt: 0.01
solver_params:
  step_size: 0.05
"#;
    fs::write(&config_path, cfg_yaml).unwrap();

    let train_yaml = r#"
updates: 3
batch_size: 1
lr: 0.05
temperature: 1.0
finite_diff_eps: 0.001
min_step_size: 0.000001
max_step_size: 1.0
initial_step_size: 0.05
objective_weights:
  w_e: 1.0
  w_c: 0.2
  w_l: 0.5
  w_r: 0.2
  w_m: 0.1
move_rate_band:
  min: 0.0
  max: 0.0
mode: canonical
scheduler_gamma: 0.99
"#;
    fs::write(&train_config_path, train_yaml).unwrap();

    let exe = env!("CARGO_BIN_EXE_gce-harness");

    let status = Command::new(exe)
        .args([
            "train",
            "--scenario",
            scenario_path.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--train-config",
            train_config_path.to_str().unwrap(),
            "--split-manifest-hash",
            "split_v1",
            "--output-dir",
            train_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(train_index.exists());
    assert!(last_ckpt.exists());

    let status = Command::new(exe)
        .args(["inspect-train", "--input", train_index.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(status.success());

    let status = Command::new(exe)
        .args([
            "eval-train",
            "--scenario",
            scenario_path.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--checkpoint",
            last_ckpt.to_str().unwrap(),
            "--split-manifest-hash",
            "split_v1",
            "--output",
            eval_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(eval_out.exists());
}

#[test]
fn cli_run_gates_writes_report() {
    let dir = tempdir().unwrap();
    let gate_out = dir.path().join("gates.json");
    let exe = env!("CARGO_BIN_EXE_gce-harness");

    let status = Command::new(exe)
        .args([
            "run-gates",
            "--output",
            gate_out.to_str().unwrap(),
            "--sample-runs",
            "3",
            "--warm-runs",
            "1",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(gate_out.exists());
}
