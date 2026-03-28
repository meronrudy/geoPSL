//! PyO3 bindings for the GCE harness.
//!
//! Exposes `Scenario`, `RunConfig`, and helpers to run and serialize harness
//! artifacts from Python.

use gce_harness::{
    inspect_train_index, load_run_record, load_scenario, load_train_artifact_index, save_json,
    save_run_record_binary, save_scenario_binary, validate_resume_determinism, CanonicalValue,
    CheckpointManifest, ConstraintDef, Harness, PhysicsStateDto, RunConfig, RunMode, RunRecord,
    Scenario, TetMeshDto, Vec3, SCHEMA_VERSION,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn to_py_err<E: std::fmt::Display>(err: E) -> PyErr {
    PyRuntimeError::new_err(err.to_string())
}

#[pyclass(name = "Scenario")]
#[derive(Clone)]
pub struct PyScenario {
    #[pyo3(get, set)]
    pub id: String,
    #[pyo3(get, set)]
    pub version: String,
    #[pyo3(get, set)]
    pub seed_root: u64,
    #[pyo3(get, set)]
    pub vertices: Vec<(f64, f64, f64)>,
    #[pyo3(get, set)]
    pub indices: Vec<(usize, usize, usize, usize)>,
}

#[pymethods]
impl PyScenario {
    #[new]
    fn new(
        id: String,
        version: String,
        seed_root: u64,
        vertices: Vec<(f64, f64, f64)>,
        indices: Vec<(usize, usize, usize, usize)>,
    ) -> Self {
        Self {
            id,
            version,
            seed_root,
            vertices,
            indices,
        }
    }
}

impl PyScenario {
    fn to_rust(&self) -> Scenario {
        Scenario {
            schema_version: SCHEMA_VERSION,
            id: self.id.clone(),
            version: self.version.clone(),
            mesh: TetMeshDto {
                vertices: self
                    .vertices
                    .iter()
                    .map(|v| Vec3([v.0, v.1, v.2]))
                    .collect(),
                indices: self.indices.iter().map(|i| [i.0, i.1, i.2, i.3]).collect(),
            },
            initial_state: None,
            targets: BTreeMap::new(),
            constraints: vec![ConstraintDef {
                name: "positive_volume".to_string(),
                weight: 1000.0,
                params: CanonicalValue::Object(BTreeMap::new()),
            }],
            seed_root: self.seed_root,
            topology_metadata: None,
            move_candidates: None,
            train_split_tag: None,
        }
    }

    fn from_rust(s: &Scenario) -> Self {
        Self {
            id: s.id.clone(),
            version: s.version.clone(),
            seed_root: s.seed_root,
            vertices: s
                .mesh
                .vertices
                .iter()
                .map(|v| (v.0[0], v.0[1], v.0[2]))
                .collect(),
            indices: s
                .mesh
                .indices
                .iter()
                .map(|i| (i[0], i[1], i[2], i[3]))
                .collect(),
        }
    }
}

#[pyclass(name = "RunConfig")]
#[derive(Clone)]
pub struct PyRunConfig {
    #[pyo3(get, set)]
    pub solver: String,
    #[pyo3(get, set)]
    pub iterations: usize,
    #[pyo3(get, set)]
    pub dt: f64,
    #[pyo3(get, set)]
    pub step_size: f64,
}

#[pymethods]
impl PyRunConfig {
    #[new]
    fn new(solver: String, iterations: usize, dt: f64, step_size: f64) -> Self {
        Self {
            solver,
            iterations,
            dt,
            step_size,
        }
    }
}

impl PyRunConfig {
    fn to_rust(&self) -> RunConfig {
        RunConfig {
            solver: self.solver.clone(),
            iterations: self.iterations,
            dt: self.dt,
            solver_params: CanonicalValue::Object(BTreeMap::from([(
                "step_size".to_string(),
                CanonicalValue::Number(self.step_size),
            )])),
            mode: RunMode::Canonical,
            bench_threads: None,
            split_manifest_hash: None,
        }
    }
}

#[pyclass(name = "RunRecord")]
#[derive(Clone)]
pub struct PyRunRecord {
    #[pyo3(get)]
    pub run_id: String,
    #[pyo3(get)]
    pub scenario_id: String,
    #[pyo3(get)]
    pub git_sha: String,
    #[pyo3(get)]
    pub solver_name: String,
    #[pyo3(get)]
    pub final_energy: f64,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iterations_taken: usize,
}

impl PyRunRecord {
    fn from_rust(r: &RunRecord) -> Self {
        Self {
            run_id: r.run_id.clone(),
            scenario_id: r.scenario_id.clone(),
            git_sha: r.git_sha.clone(),
            solver_name: r.solver_name.clone(),
            final_energy: r.metrics.final_energy,
            converged: r.metrics.converged,
            iterations_taken: r.metrics.iterations_taken,
        }
    }
}

#[pyfunction]
fn run_scenario(scenario: PyScenario, config: PyRunConfig) -> PyResult<PyRunRecord> {
    let harness = Harness::new();
    let result = harness
        .run(&scenario.to_rust(), &config.to_rust())
        .map_err(to_py_err)?;
    Ok(PyRunRecord::from_rust(&result))
}

#[pyfunction]
fn load_binary_scenario(path: String) -> PyResult<PyScenario> {
    let s = load_scenario(Path::new(&path)).map_err(to_py_err)?;
    Ok(PyScenario::from_rust(&s))
}

#[pyfunction]
fn save_binary_scenario(path: String, scenario: PyScenario) -> PyResult<()> {
    save_scenario_binary(Path::new(&path), &scenario.to_rust()).map_err(to_py_err)
}

#[pyfunction]
fn load_binary_run_record(path: String) -> PyResult<PyRunRecord> {
    let r = load_run_record(Path::new(&path)).map_err(to_py_err)?;
    Ok(PyRunRecord::from_rust(&r))
}

#[pyfunction]
fn save_binary_run_record(path: String, run_record_json: String) -> PyResult<()> {
    let run_record: RunRecord = serde_json::from_str(&run_record_json).map_err(to_py_err)?;
    save_run_record_binary(Path::new(&path), &run_record).map_err(to_py_err)
}

#[pyfunction]
fn export_run_record_json(input_path: String, output_path: String) -> PyResult<()> {
    let r = load_run_record(Path::new(&input_path)).map_err(to_py_err)?;
    save_json(Path::new(&output_path), &r).map_err(to_py_err)
}

#[pyfunction]
fn inspect_run_record(path: String) -> PyResult<String> {
    let r = load_run_record(Path::new(&path)).map_err(to_py_err)?;
    Ok(format!(
        "run_id={} scenario={} final_energy={:.6} converged={} iterations={}",
        r.run_id,
        r.scenario_id,
        r.metrics.final_energy,
        r.metrics.converged,
        r.metrics.iterations_taken
    ))
}

#[pyfunction]
fn inspect_train_artifact(path: String) -> PyResult<String> {
    let idx = load_train_artifact_index(Path::new(&path)).map_err(to_py_err)?;
    Ok(inspect_train_index(&idx))
}

#[pyfunction]
fn load_checkpoint_manifest_json(path: String) -> PyResult<String> {
    let manifest: CheckpointManifest =
        serde_json::from_slice(&fs::read(Path::new(&path)).map_err(to_py_err)?)
            .map_err(to_py_err)?;
    serde_json::to_string(&manifest).map_err(to_py_err)
}

#[pyfunction]
fn validate_resume_manifest(
    path: String,
    scheduler_required: bool,
) -> PyResult<(bool, Vec<String>)> {
    let manifest: CheckpointManifest =
        serde_json::from_slice(&fs::read(Path::new(&path)).map_err(to_py_err)?)
            .map_err(to_py_err)?;
    let report = validate_resume_determinism(&manifest, scheduler_required);
    Ok((report.is_canonical, report.missing_fields))
}

#[pyfunction]
fn run_scenario_to_binary(
    scenario: PyScenario,
    config: PyRunConfig,
    output_path: String,
) -> PyResult<PyRunRecord> {
    let harness = Harness::new();
    let result = harness
        .run(&scenario.to_rust(), &config.to_rust())
        .map_err(to_py_err)?;
    save_run_record_binary(Path::new(&output_path), &result).map_err(to_py_err)?;
    Ok(PyRunRecord::from_rust(&result))
}

#[pyfunction]
fn make_state(
    positions: Vec<(f64, f64, f64)>,
    velocities: Vec<(f64, f64, f64)>,
) -> PyResult<String> {
    let dto = PhysicsStateDto {
        positions: positions.iter().map(|p| Vec3([p.0, p.1, p.2])).collect(),
        velocities: velocities.iter().map(|v| Vec3([v.0, v.1, v.2])).collect(),
    };
    serde_json::to_string(&dto).map_err(to_py_err)
}

#[pymodule]
fn gce_py(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScenario>()?;
    m.add_class::<PyRunConfig>()?;
    m.add_class::<PyRunRecord>()?;
    m.add_function(wrap_pyfunction!(run_scenario, m)?)?;
    m.add_function(wrap_pyfunction!(run_scenario_to_binary, m)?)?;
    m.add_function(wrap_pyfunction!(load_binary_scenario, m)?)?;
    m.add_function(wrap_pyfunction!(save_binary_scenario, m)?)?;
    m.add_function(wrap_pyfunction!(load_binary_run_record, m)?)?;
    m.add_function(wrap_pyfunction!(save_binary_run_record, m)?)?;
    m.add_function(wrap_pyfunction!(export_run_record_json, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_run_record, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_train_artifact, m)?)?;
    m.add_function(wrap_pyfunction!(load_checkpoint_manifest_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_resume_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(make_state, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn sample_py_scenario() -> PyScenario {
        PyScenario::new(
            "simple_tet_v1".to_string(),
            "1.0".to_string(),
            123,
            vec![
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            ],
            vec![(0, 1, 2, 3)],
        )
    }

    fn sample_py_config() -> PyRunConfig {
        PyRunConfig::new("gd".to_string(), 10, 0.01, 0.05)
    }

    #[test]
    fn run_scenario_smoke() {
        let scenario = sample_py_scenario();
        let config = sample_py_config();
        let result = run_scenario(scenario, config).unwrap();
        assert_eq!(result.scenario_id, "simple_tet_v1");
        assert!(result.iterations_taken > 0);
    }

    #[test]
    fn scenario_roundtrip_rust_conversion() {
        let py = sample_py_scenario();
        let rust = py.to_rust();
        let py_out = PyScenario::from_rust(&rust);

        assert_eq!(py.id, py_out.id);
        assert_eq!(py.version, py_out.version);
        assert_eq!(py.seed_root, py_out.seed_root);
        assert_eq!(py.vertices, py_out.vertices);
        assert_eq!(py.indices, py_out.indices);
    }

    #[test]
    fn binary_scenario_roundtrip() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("scenario.gcebin");
        let scenario = sample_py_scenario();

        save_binary_scenario(path.to_str().unwrap().to_string(), scenario.clone()).unwrap();
        let loaded = load_binary_scenario(path.to_str().unwrap().to_string()).unwrap();

        assert_eq!(scenario.id, loaded.id);
        assert_eq!(scenario.version, loaded.version);
        assert_eq!(scenario.seed_root, loaded.seed_root);
        assert_eq!(scenario.vertices, loaded.vertices);
        assert_eq!(scenario.indices, loaded.indices);
    }
}
