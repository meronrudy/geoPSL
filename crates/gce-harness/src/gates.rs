use crate::deterministic::{detect_toolchain_tuple, host_fingerprint, toolchain_tuple_hash};
use crate::{
    CanonicalValue, Harness, RunConfig, RunMode, Scenario, TetMeshDto, Vec3, SCHEMA_VERSION,
};
use anyhow::Result;
use gce_core::{GradientDescentSolver, PhysicsState, Solver, TetMesh};
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GateClass {
    Micro,
    Meso,
    Macro,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedTuple {
    pub host_fingerprint: String,
    pub toolchain_tuple_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GateConfig {
    pub warm_runs: usize,
    pub sample_runs: usize,
    pub micro_threshold_ns: u128,
    pub meso_threshold_ns: u128,
    pub macro_threshold_ns: u128,
    pub pinned: Option<PinnedTuple>,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            warm_runs: 3,
            sample_runs: 9,
            micro_threshold_ns: 2_000_000,
            meso_threshold_ns: 20_000_000,
            macro_threshold_ns: 200_000_000,
            pinned: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GateResult {
    pub name: String,
    pub class: GateClass,
    pub median_ns: u128,
    pub mad_ns: u128,
    pub threshold_ns: u128,
    pub passed: bool,
    pub warm_runs: usize,
    pub sample_runs: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GateReport {
    pub schema_version: u32,
    pub hard_gates_enforced: bool,
    pub current_host_fingerprint: String,
    pub current_toolchain_tuple_hash: String,
    pub pinned_host_fingerprint: Option<String>,
    pub pinned_toolchain_tuple_hash: Option<String>,
    pub overall_passed: bool,
    pub results: Vec<GateResult>,
}

pub fn run_default_gates(
    harness: &Harness,
    scenario: Option<&Scenario>,
    config: Option<&RunConfig>,
    gate_cfg: &GateConfig,
) -> Result<GateReport> {
    let tuple = detect_toolchain_tuple();
    let current_toolchain_hash = toolchain_tuple_hash(&tuple);
    let current_host = host_fingerprint();

    let hard_enforced = should_enforce_hard_gates(
        &current_host,
        &current_toolchain_hash,
        gate_cfg.pinned.as_ref(),
    );

    let micro = run_benchmark(
        "micro/gd_step_4verts",
        GateClass::Micro,
        gate_cfg.micro_threshold_ns,
        gate_cfg.warm_runs,
        gate_cfg.sample_runs,
        bench_micro_solver_step,
    );

    let scenario = scenario.cloned().unwrap_or_else(sample_scenario);
    let base_config = config.cloned().unwrap_or_else(sample_run_config);

    let meso = run_benchmark(
        "meso/harness_run_small",
        GateClass::Meso,
        gate_cfg.meso_threshold_ns,
        gate_cfg.warm_runs,
        gate_cfg.sample_runs,
        || bench_meso_harness_run(harness, &scenario, &base_config),
    );

    let macro_cfg = RunConfig {
        iterations: base_config.iterations.max(100),
        mode: RunMode::Bench,
        ..base_config.clone()
    };

    let mac = run_benchmark(
        "macro/scenario_rollout",
        GateClass::Macro,
        gate_cfg.macro_threshold_ns,
        gate_cfg.warm_runs,
        gate_cfg.sample_runs,
        || bench_meso_harness_run(harness, &scenario, &macro_cfg),
    );

    let results = vec![micro, meso, mac];
    let overall_passed = if hard_enforced {
        results.iter().all(|r| r.passed)
    } else {
        true
    };

    Ok(GateReport {
        schema_version: SCHEMA_VERSION,
        hard_gates_enforced: hard_enforced,
        current_host_fingerprint: current_host,
        current_toolchain_tuple_hash: current_toolchain_hash,
        pinned_host_fingerprint: gate_cfg.pinned.as_ref().map(|x| x.host_fingerprint.clone()),
        pinned_toolchain_tuple_hash: gate_cfg
            .pinned
            .as_ref()
            .map(|x| x.toolchain_tuple_hash.clone()),
        overall_passed,
        results,
    })
}

pub fn should_enforce_hard_gates(
    current_host_fingerprint: &str,
    current_toolchain_tuple_hash: &str,
    pinned: Option<&PinnedTuple>,
) -> bool {
    match pinned {
        None => false,
        Some(p) => {
            p.host_fingerprint == current_host_fingerprint
                && p.toolchain_tuple_hash == current_toolchain_tuple_hash
        }
    }
}

fn run_benchmark<F>(
    name: &str,
    class: GateClass,
    threshold_ns: u128,
    warm_runs: usize,
    sample_runs: usize,
    mut f: F,
) -> GateResult
where
    F: FnMut() -> u128,
{
    for _ in 0..warm_runs {
        let _ = f();
    }

    let mut samples = Vec::with_capacity(sample_runs.max(1));
    for _ in 0..sample_runs.max(1) {
        samples.push(f());
    }

    let median = median(&samples);
    let mad = median_absolute_deviation(&samples, median);

    GateResult {
        name: name.to_string(),
        class,
        median_ns: median,
        mad_ns: mad,
        threshold_ns,
        passed: median <= threshold_ns,
        warm_runs,
        sample_runs,
    }
}

fn bench_micro_solver_step() -> u128 {
    let vertices = vec![
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
        Vector3::new(0.0, 0.0, 1.0),
    ];
    let mesh = TetMesh {
        vertices: vertices.clone(),
        indices: vec![[0, 1, 2, 3]],
    };
    let mut state = PhysicsState {
        positions: vertices,
        velocities: vec![Vector3::zeros(); 4],
    };

    let mut solver = GradientDescentSolver::default();
    solver
        .init(&mesh, &state, &serde_json::json!({"step_size": 0.01}))
        .expect("solver init should succeed");

    let iters = 256u128;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = solver.step(&mut state, 0.01);
    }
    start.elapsed().as_nanos() / iters
}

fn bench_meso_harness_run(harness: &Harness, scenario: &Scenario, cfg: &RunConfig) -> u128 {
    let start = Instant::now();
    let _ = harness
        .run(scenario, cfg)
        .expect("harness run should succeed during gate bench");
    start.elapsed().as_nanos()
}

fn median(samples: &[u128]) -> u128 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn median_absolute_deviation(samples: &[u128], median: u128) -> u128 {
    let mut deviations: Vec<u128> = samples
        .iter()
        .map(|v| {
            if *v >= median {
                *v - median
            } else {
                median - *v
            }
        })
        .collect();
    deviations.sort_unstable();
    deviations[deviations.len() / 2]
}

fn sample_scenario() -> Scenario {
    Scenario {
        schema_version: SCHEMA_VERSION,
        id: "gate_simple_tet_v1".to_string(),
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
        constraints: Vec::new(),
        seed_root: 42,
        topology_metadata: None,
        move_candidates: None,
        train_split_tag: None,
    }
}

fn sample_run_config() -> RunConfig {
    RunConfig {
        solver: "gd".to_string(),
        iterations: 20,
        dt: 0.01,
        solver_params: CanonicalValue::Object(BTreeMap::from([(
            "step_size".to_string(),
            CanonicalValue::Number(0.01),
        )])),
        mode: RunMode::Bench,
        bench_threads: Some(1),
        split_manifest_hash: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_gates_enforced_only_when_tuple_matches() {
        let pinned = PinnedTuple {
            host_fingerprint: "h1".to_string(),
            toolchain_tuple_hash: "t1".to_string(),
        };
        assert!(should_enforce_hard_gates("h1", "t1", Some(&pinned)));
        assert!(!should_enforce_hard_gates("h2", "t1", Some(&pinned)));
        assert!(!should_enforce_hard_gates("h1", "t2", Some(&pinned)));
        assert!(!should_enforce_hard_gates("h1", "t1", None));
    }

    #[test]
    fn gate_report_runs() {
        let harness = Harness::new();
        let report = run_default_gates(&harness, None, None, &GateConfig::default()).unwrap();
        assert_eq!(report.results.len(), 3);
        assert!(!report.hard_gates_enforced);
    }
}
