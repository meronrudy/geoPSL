//! Deterministic harness APIs for GCE experiments.
//!
//! This crate defines schemas (scenario, config, run record), canonicalization
//! rules, determinism helpers, training utilities, and performance gates.

pub mod checkpoint;
pub mod deterministic;
pub mod gates;
pub mod topology;
pub mod train;

use anyhow::{anyhow, bail, Context, Result};
use gce_core::{check_state_finite, GradientDescentSolver, PhysicsState, Solver, TetMesh};
use nalgebra::Vector3;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

pub use checkpoint::{validate_resume_determinism, CheckpointManifest, ResumeDeterminismReport};
pub use deterministic::{
    canonical_desc_order_key, canonicalize_f64, canonicalize_score, compute_run_id,
    compute_training_eval_replay_identity, derive_stream_seed, detect_toolchain_tuple, frame_bytes,
    framed_sha256_hex, normalize_text_nfc, sha256_hex, toolchain_tuple_hash, ToolchainTuple,
    DETERMINISM_HASH_ALG,
};
pub use gates::{
    run_default_gates, should_enforce_hard_gates, GateClass, GateConfig, GateReport, GateResult,
    PinnedTuple,
};
pub use topology::{
    select_greedy_k, CandidateExclusion, GreedyKConfig, LegalityPredicateCode, LegalityReport,
    MoveCandidate, SelectionError, SelectionResult, ToleranceConfig,
};
pub use train::{
    eval_checkpoint, inspect_train_index, load_train_artifact_index, load_train_config_yaml,
    train_policy, MoveRateBand, ObjectiveWeights, TrainArtifactIndex, TrainCheckpointState,
    TrainConfig, TrainMetrics, TrainTelemetry,
};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Vec3(pub [f64; 3]);

impl Vec3 {
    pub fn to_na(self) -> Vector3<f64> {
        Vector3::new(self.0[0], self.0[1], self.0[2])
    }

    pub fn from_na(v: &Vector3<f64>) -> Self {
        Self([v.x, v.y, v.z])
    }

    pub fn canonicalized(self) -> Result<Self> {
        Ok(Self([
            canonicalize_f64(self.0[0])?,
            canonicalize_f64(self.0[1])?,
            canonicalize_f64(self.0[2])?,
        ]))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TetMeshDto {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<[usize; 4]>,
}

impl TetMeshDto {
    pub fn to_core(&self) -> TetMesh {
        TetMesh {
            vertices: self.vertices.iter().copied().map(Vec3::to_na).collect(),
            indices: self.indices.clone(),
        }
    }

    pub fn from_core(mesh: &TetMesh) -> Self {
        Self {
            vertices: mesh.vertices.iter().map(Vec3::from_na).collect(),
            indices: mesh.indices.clone(),
        }
    }

    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            vertices: self
                .vertices
                .iter()
                .copied()
                .map(Vec3::canonicalized)
                .collect::<Result<Vec<_>>>()?,
            indices: self.indices.clone(),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PhysicsStateDto {
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
}

impl PhysicsStateDto {
    pub fn to_core(&self) -> PhysicsState {
        PhysicsState {
            positions: self.positions.iter().copied().map(Vec3::to_na).collect(),
            velocities: self.velocities.iter().copied().map(Vec3::to_na).collect(),
        }
    }

    pub fn from_core(state: &PhysicsState) -> Self {
        Self {
            positions: state.positions.iter().map(Vec3::from_na).collect(),
            velocities: state.velocities.iter().map(Vec3::from_na).collect(),
        }
    }

    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            positions: self
                .positions
                .iter()
                .copied()
                .map(Vec3::canonicalized)
                .collect::<Result<Vec<_>>>()?,
            velocities: self
                .velocities
                .iter()
                .copied()
                .map(Vec3::canonicalized)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum CanonicalValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<CanonicalValue>),
    Object(BTreeMap<String, CanonicalValue>),
}

impl CanonicalValue {
    pub fn to_serde_json(&self) -> serde_json::Value {
        match self {
            CanonicalValue::Null => serde_json::Value::Null,
            CanonicalValue::Bool(v) => serde_json::Value::Bool(*v),
            CanonicalValue::Number(v) => serde_json::json!(v),
            CanonicalValue::String(v) => serde_json::Value::String(v.clone()),
            CanonicalValue::Array(vs) => {
                serde_json::Value::Array(vs.iter().map(CanonicalValue::to_serde_json).collect())
            }
            CanonicalValue::Object(map) => {
                let mut out = serde_json::Map::new();
                for (k, v) in map {
                    out.insert(k.clone(), v.to_serde_json());
                }
                serde_json::Value::Object(out)
            }
        }
    }

    pub fn canonicalized(&self) -> Result<Self> {
        Ok(match self {
            CanonicalValue::Null => CanonicalValue::Null,
            CanonicalValue::Bool(v) => CanonicalValue::Bool(*v),
            CanonicalValue::Number(v) => CanonicalValue::Number(canonicalize_f64(*v)?),
            CanonicalValue::String(v) => CanonicalValue::String(normalize_text_nfc(v)),
            CanonicalValue::Array(v) => CanonicalValue::Array(
                v.iter()
                    .map(CanonicalValue::canonicalized)
                    .collect::<Result<Vec<_>>>()?,
            ),
            CanonicalValue::Object(map) => {
                let mut out = BTreeMap::new();
                for (k, v) in map {
                    let nk = normalize_text_nfc(k);
                    if out.insert(nk.clone(), v.canonicalized()?).is_some() {
                        bail!("duplicate object key after NFC normalization: {}", nk);
                    }
                }
                CanonicalValue::Object(out)
            }
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ConstraintDef {
    pub name: String,
    pub weight: f64,
    pub params: CanonicalValue,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Scenario {
    pub schema_version: u32,
    pub id: String,
    pub version: String,
    pub mesh: TetMeshDto,
    pub initial_state: Option<PhysicsStateDto>,
    pub targets: BTreeMap<String, f64>,
    pub constraints: Vec<ConstraintDef>,
    pub seed_root: u64,
    #[serde(default)]
    pub topology_metadata: Option<CanonicalValue>,
    #[serde(default)]
    pub move_candidates: Option<Vec<CanonicalValue>>,
    #[serde(default)]
    pub train_split_tag: Option<String>,
}

impl Scenario {
    pub fn canonicalized(&self) -> Result<Self> {
        let mut targets = BTreeMap::new();
        for (k, v) in &self.targets {
            targets.insert(normalize_text_nfc(k), canonicalize_f64(*v)?);
        }

        let mut constraints = Vec::with_capacity(self.constraints.len());
        for c in &self.constraints {
            constraints.push(ConstraintDef {
                name: normalize_text_nfc(&c.name),
                weight: canonicalize_f64(c.weight)?,
                params: c.params.canonicalized()?,
            });
        }

        let move_candidates = self
            .move_candidates
            .as_ref()
            .map(|values| {
                values
                    .iter()
                    .map(CanonicalValue::canonicalized)
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        Ok(Self {
            schema_version: self.schema_version,
            id: normalize_text_nfc(&self.id),
            version: normalize_text_nfc(&self.version),
            mesh: self.mesh.canonicalized()?,
            initial_state: self
                .initial_state
                .as_ref()
                .map(PhysicsStateDto::canonicalized)
                .transpose()?,
            targets,
            constraints,
            seed_root: self.seed_root,
            topology_metadata: self
                .topology_metadata
                .as_ref()
                .map(CanonicalValue::canonicalized)
                .transpose()?,
            move_candidates,
            train_split_tag: self.train_split_tag.as_ref().map(|x| normalize_text_nfc(x)),
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RunMode {
    Canonical,
    Bench,
}

impl Default for RunMode {
    fn default() -> Self {
        Self::Canonical
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunConfig {
    pub solver: String,
    pub iterations: usize,
    pub dt: f64,
    pub solver_params: CanonicalValue,
    #[serde(default)]
    pub mode: RunMode,
    #[serde(default)]
    pub bench_threads: Option<usize>,
    #[serde(default)]
    pub split_manifest_hash: Option<String>,
}

impl RunConfig {
    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            solver: normalize_text_nfc(&self.solver),
            iterations: self.iterations,
            dt: canonicalize_f64(self.dt)?,
            solver_params: self.solver_params.canonicalized()?,
            mode: self.mode,
            bench_threads: self.bench_threads,
            split_manifest_hash: self
                .split_manifest_hash
                .as_ref()
                .map(|x| normalize_text_nfc(x)),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunRecord {
    pub schema_version: u32,
    pub run_id: String,
    pub scenario_id: String,
    pub seed_root: u64,
    pub git_sha: String,
    pub solver_name: String,
    pub solver_version: String,
    pub determinism_hash_alg: String,
    pub mode: String,
    pub toolchain_tuple_hash: String,
    pub split_manifest_hash: Option<String>,
    pub config_hash: String,
    pub final_state: PhysicsStateDto,
    pub metrics: RunMetrics,
    pub trace: Vec<StepTrace>,
    pub timings: RunTimings,
}

impl RunRecord {
    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            schema_version: self.schema_version,
            run_id: normalize_text_nfc(&self.run_id),
            scenario_id: normalize_text_nfc(&self.scenario_id),
            seed_root: self.seed_root,
            git_sha: normalize_text_nfc(&self.git_sha),
            solver_name: normalize_text_nfc(&self.solver_name),
            solver_version: normalize_text_nfc(&self.solver_version),
            determinism_hash_alg: normalize_text_nfc(&self.determinism_hash_alg),
            mode: normalize_text_nfc(&self.mode),
            toolchain_tuple_hash: normalize_text_nfc(&self.toolchain_tuple_hash),
            split_manifest_hash: self
                .split_manifest_hash
                .as_ref()
                .map(|x| normalize_text_nfc(x)),
            config_hash: normalize_text_nfc(&self.config_hash),
            final_state: self.final_state.canonicalized()?,
            metrics: self.metrics.canonicalized()?,
            trace: self
                .trace
                .iter()
                .map(StepTrace::canonicalized)
                .collect::<Result<Vec<_>>>()?,
            timings: self.timings,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunMetrics {
    pub final_energy: f64,
    pub converged: bool,
    pub iterations_taken: usize,
    pub invariants_passed: bool,
    pub invariant_failures: Vec<String>,
}

impl RunMetrics {
    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            final_energy: canonicalize_f64(self.final_energy)?,
            converged: self.converged,
            iterations_taken: self.iterations_taken,
            invariants_passed: self.invariants_passed,
            invariant_failures: self
                .invariant_failures
                .iter()
                .map(|x| normalize_text_nfc(x))
                .collect(),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StepTrace {
    pub iter: usize,
    pub energy: f64,
    pub violation: f64,
}

impl StepTrace {
    pub fn canonicalized(&self) -> Result<Self> {
        Ok(Self {
            iter: self.iter,
            energy: canonicalize_f64(self.energy)?,
            violation: canonicalize_f64(self.violation)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunTimings {
    pub total_wall_ms: u128,
    pub mean_step_us: u128,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainRunIndex {
    pub run_id: String,
    pub split_manifest_hash: String,
    pub replay_identity_hash: String,
}

pub struct Harness {
    solvers: HashMap<String, Box<dyn Fn() -> Box<dyn Solver>>>,
}

impl Harness {
    pub fn new() -> Self {
        let mut h = Self {
            solvers: HashMap::new(),
        };
        h.register_solver("gd", || Box::new(GradientDescentSolver::default()));
        h
    }

    pub fn register_solver<F>(&mut self, name: &str, constructor: F)
    where
        F: Fn() -> Box<dyn Solver> + 'static,
    {
        self.solvers.insert(name.to_string(), Box::new(constructor));
    }

    pub fn run(&self, scenario: &Scenario, config: &RunConfig) -> Result<RunRecord> {
        let canonical_scenario = scenario.canonicalized()?;
        let canonical_config = config.canonicalized()?;

        ensure_schema_v1(canonical_scenario.schema_version)?;
        validate_mesh(&canonical_scenario.mesh)?;
        apply_run_mode_environment(&canonical_config.mode, canonical_config.bench_threads);

        let scenario_bytes = postcard::to_allocvec(&canonical_scenario)
            .context("serialize scenario for determinism hash")?;
        let config_bytes = postcard::to_allocvec(&canonical_config)
            .context("serialize config for determinism hash")?;

        let mut state = canonical_scenario
            .initial_state
            .clone()
            .unwrap_or_else(|| PhysicsStateDto {
                positions: canonical_scenario.mesh.vertices.clone(),
                velocities: vec![Vec3([0.0, 0.0, 0.0]); canonical_scenario.mesh.vertices.len()],
            })
            .to_core();

        let solver_ctor = self
            .solvers
            .get(&canonical_config.solver)
            .ok_or_else(|| anyhow!("SOLVER_NOT_FOUND:{}", canonical_config.solver))?;
        let mut solver = solver_ctor();
        solver.init(
            &canonical_scenario.mesh.to_core(),
            &state,
            &canonical_config.solver_params.to_serde_json(),
        )?;

        let solver_name = normalize_text_nfc(solver.name());
        let solver_version = normalize_text_nfc(solver.version());

        let run_id = compute_run_id(
            canonical_scenario.schema_version,
            &scenario_bytes,
            &config_bytes,
            &solver_name,
            &solver_version,
            canonical_scenario.seed_root,
        );

        let _rng_policy_noise = ChaCha8Rng::seed_from_u64(derive_stream_seed(
            canonical_scenario.seed_root,
            "rng_policy_noise",
            &run_id,
        ));
        let _rng_action_sample = ChaCha8Rng::seed_from_u64(derive_stream_seed(
            canonical_scenario.seed_root,
            "rng_action_sample",
            &run_id,
        ));
        let _rng_conflict_tiebreak = ChaCha8Rng::seed_from_u64(derive_stream_seed(
            canonical_scenario.seed_root,
            "rng_conflict_tiebreak",
            &run_id,
        ));
        let _rng_data_order = ChaCha8Rng::seed_from_u64(derive_stream_seed(
            canonical_scenario.seed_root,
            "rng_data_order",
            &run_id,
        ));

        let wall_start = Instant::now();
        let mut trace = Vec::with_capacity(canonical_config.iterations);
        let mut converged = false;
        let mut steps_taken = 0usize;
        let mut last_energy = f64::MAX;
        let mut invariant_failures = Vec::new();

        let step_start = Instant::now();
        for i in 0..canonical_config.iterations {
            let stats = solver.step(&mut state, canonical_config.dt);
            trace.push(StepTrace {
                iter: i,
                energy: stats.energy,
                violation: stats.max_violation,
            });

            if let Err(err) = check_state_finite(&state) {
                invariant_failures.push(err.to_string());
                break;
            }

            last_energy = stats.energy;
            steps_taken = i + 1;
            if stats.converged {
                converged = true;
                break;
            }
        }

        if let Err(err) = validate_trace(&trace) {
            invariant_failures.push(err.to_string());
        }

        let toolchain_hash = cached_toolchain_tuple_hash();
        let timings = match canonical_config.mode {
            RunMode::Canonical => RunTimings {
                total_wall_ms: 0,
                mean_step_us: 0,
            },
            RunMode::Bench => RunTimings {
                total_wall_ms: wall_start.elapsed().as_millis(),
                mean_step_us: if steps_taken == 0 {
                    0
                } else {
                    step_start.elapsed().as_micros() / steps_taken as u128
                },
            },
        };

        let record = RunRecord {
            schema_version: SCHEMA_VERSION,
            run_id,
            scenario_id: canonical_scenario.id.clone(),
            seed_root: canonical_scenario.seed_root,
            git_sha: cached_git_sha(),
            solver_name,
            solver_version,
            determinism_hash_alg: DETERMINISM_HASH_ALG.to_string(),
            mode: match canonical_config.mode {
                RunMode::Canonical => "canonical".to_string(),
                RunMode::Bench => "bench".to_string(),
            },
            toolchain_tuple_hash: toolchain_hash,
            split_manifest_hash: canonical_config.split_manifest_hash.clone(),
            config_hash: sha256_hex(&config_bytes),
            final_state: PhysicsStateDto::from_core(&state),
            metrics: RunMetrics {
                final_energy: last_energy,
                converged,
                iterations_taken: steps_taken,
                invariants_passed: invariant_failures.is_empty(),
                invariant_failures,
            },
            trace,
            timings,
        };

        record.canonicalized()
    }
}

impl Default for Harness {
    fn default() -> Self {
        Self::new()
    }
}

pub fn apply_run_mode_environment(mode: &RunMode, bench_threads: Option<usize>) {
    match mode {
        RunMode::Canonical => {
            std::env::set_var("RAYON_NUM_THREADS", "1");
            std::env::set_var("GCE_RUN_MODE", "canonical");
        }
        RunMode::Bench => {
            if let Some(n) = bench_threads {
                std::env::set_var("RAYON_NUM_THREADS", n.to_string());
            } else {
                std::env::remove_var("RAYON_NUM_THREADS");
            }
            std::env::set_var("GCE_RUN_MODE", "bench");
        }
    }
}

pub fn detect_git_sha() -> String {
    match Command::new("git").args(["rev-parse", "HEAD"]).output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        _ => "unknown".to_string(),
    }
}

fn cached_git_sha() -> String {
    static GIT_SHA: OnceLock<String> = OnceLock::new();
    GIT_SHA.get_or_init(detect_git_sha).clone()
}

fn cached_toolchain_tuple_hash() -> String {
    static TUPLE_HASH: OnceLock<String> = OnceLock::new();
    TUPLE_HASH
        .get_or_init(|| toolchain_tuple_hash(&detect_toolchain_tuple()))
        .clone()
}

pub(crate) fn cached_toolchain_tuple_hash_for_training() -> String {
    cached_toolchain_tuple_hash()
}

pub fn ensure_schema_v1(schema_version: u32) -> Result<()> {
    if schema_version != SCHEMA_VERSION {
        bail!(
            "Unsupported schema_version {} (expected {}). Add a migration before loading.",
            schema_version,
            SCHEMA_VERSION
        );
    }
    Ok(())
}

pub fn validate_mesh(mesh: &TetMeshDto) -> Result<()> {
    let n = mesh.vertices.len();
    for (t, idx) in mesh.indices.iter().enumerate() {
        if idx.iter().any(|v| *v >= n) {
            bail!("tet index out of bounds at tet {}", t);
        }
    }
    Ok(())
}

pub fn validate_trace(trace: &[StepTrace]) -> Result<()> {
    for (i, s) in trace.iter().enumerate() {
        if s.iter != i {
            bail!(
                "trace iter discontinuity at position {}: found {}",
                i,
                s.iter
            );
        }
        if !(s.energy.is_finite() && s.violation.is_finite()) {
            bail!("trace non-finite value at iter {}", s.iter);
        }
    }
    Ok(())
}

pub fn load_scenario(path: &Path) -> Result<Scenario> {
    let scenario = if path.extension().and_then(|x| x.to_str()) == Some("json") {
        let raw: RawScenario = serde_json::from_slice(&fs::read(path)?)?;
        raw.to_canonical()?
    } else {
        let loaded: Scenario =
            postcard::from_bytes(&fs::read(path)?).context("decode scenario postcard")?;
        loaded.canonicalized()?
    };

    ensure_schema_v1(scenario.schema_version)?;
    Ok(scenario)
}

pub fn load_run_config_yaml(path: &Path) -> Result<RunConfig> {
    let raw: RawRunConfig = serde_yaml::from_slice(&fs::read(path)?)?;
    raw.to_canonical()
}

pub fn load_run_record(path: &Path) -> Result<RunRecord> {
    let record = if path.extension().and_then(|x| x.to_str()) == Some("json") {
        let value: RunRecord = serde_json::from_slice(&fs::read(path)?)?;
        value.canonicalized()?
    } else {
        let value: RunRecord =
            postcard::from_bytes(&fs::read(path)?).context("decode run record postcard")?;
        value.canonicalized()?
    };

    ensure_schema_v1(record.schema_version)?;
    Ok(record)
}

pub fn save_scenario_binary(path: &Path, scenario: &Scenario) -> Result<()> {
    let canonical = scenario.canonicalized()?;
    ensure_schema_v1(canonical.schema_version)?;
    let bytes = postcard::to_allocvec(&canonical)?;
    fs::write(path, bytes)?;
    Ok(())
}

pub fn save_run_record_binary(path: &Path, record: &RunRecord) -> Result<()> {
    let canonical = record.canonicalized()?;
    ensure_schema_v1(canonical.schema_version)?;
    let bytes = postcard::to_allocvec(&canonical)?;
    fs::write(path, bytes)?;
    Ok(())
}

pub fn save_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}

pub fn inspect_summary(record: &RunRecord) -> String {
    format!(
        "run_id={} scenario={} solver={} v={} mode={} iters={} converged={} final_energy={:.6}",
        record.run_id,
        record.scenario_id,
        record.solver_name,
        record.solver_version,
        record.mode,
        record.metrics.iterations_taken,
        record.metrics.converged,
        record.metrics.final_energy
    )
}

#[derive(Clone, Debug, Deserialize)]
struct RawConstraintDef {
    name: String,
    weight: f64,
    params: serde_json::Value,
}

#[derive(Clone, Debug, Deserialize)]
struct RawScenario {
    schema_version: u32,
    id: String,
    version: String,
    mesh: TetMeshDto,
    initial_state: Option<PhysicsStateDto>,
    targets: BTreeMap<String, f64>,
    constraints: Vec<RawConstraintDef>,
    seed_root: u64,
    #[serde(default)]
    topology_metadata: Option<serde_json::Value>,
    #[serde(default)]
    move_candidates: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    train_split_tag: Option<String>,
}

impl RawScenario {
    fn to_canonical(self) -> Result<Scenario> {
        Ok(Scenario {
            schema_version: self.schema_version,
            id: self.id,
            version: self.version,
            mesh: self.mesh,
            initial_state: self.initial_state,
            targets: self.targets,
            constraints: self
                .constraints
                .into_iter()
                .map(|c| ConstraintDef {
                    name: c.name,
                    weight: c.weight,
                    params: json_to_canonical(&c.params),
                })
                .collect(),
            seed_root: self.seed_root,
            topology_metadata: self.topology_metadata.as_ref().map(json_to_canonical),
            move_candidates: self
                .move_candidates
                .as_ref()
                .map(|vals| vals.iter().map(json_to_canonical).collect()),
            train_split_tag: self.train_split_tag,
        }
        .canonicalized()?)
    }
}

#[derive(Clone, Debug, Deserialize)]
struct RawRunConfig {
    solver: String,
    iterations: usize,
    dt: f64,
    solver_params: serde_yaml::Value,
    #[serde(default)]
    mode: RunMode,
    #[serde(default)]
    bench_threads: Option<usize>,
    #[serde(default)]
    split_manifest_hash: Option<String>,
}

impl RawRunConfig {
    fn to_canonical(self) -> Result<RunConfig> {
        RunConfig {
            solver: self.solver,
            iterations: self.iterations,
            dt: self.dt,
            solver_params: yaml_to_canonical(&self.solver_params)?,
            mode: self.mode,
            bench_threads: self.bench_threads,
            split_manifest_hash: self.split_manifest_hash,
        }
        .canonicalized()
    }
}

fn json_to_canonical(v: &serde_json::Value) -> CanonicalValue {
    match v {
        serde_json::Value::Null => CanonicalValue::Null,
        serde_json::Value::Bool(b) => CanonicalValue::Bool(*b),
        serde_json::Value::Number(n) => CanonicalValue::Number(n.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(s) => CanonicalValue::String(s.clone()),
        serde_json::Value::Array(xs) => {
            CanonicalValue::Array(xs.iter().map(json_to_canonical).collect())
        }
        serde_json::Value::Object(map) => CanonicalValue::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), json_to_canonical(v)))
                .collect(),
        ),
    }
}

fn yaml_to_canonical(v: &serde_yaml::Value) -> Result<CanonicalValue> {
    Ok(match v {
        serde_yaml::Value::Null => CanonicalValue::Null,
        serde_yaml::Value::Bool(b) => CanonicalValue::Bool(*b),
        serde_yaml::Value::Number(n) => CanonicalValue::Number(
            n.as_f64()
                .ok_or_else(|| anyhow!("unsupported yaml number literal: {}", n))?,
        ),
        serde_yaml::Value::String(s) => CanonicalValue::String(s.clone()),
        serde_yaml::Value::Sequence(xs) => CanonicalValue::Array(
            xs.iter()
                .map(yaml_to_canonical)
                .collect::<Result<Vec<_>>>()?,
        ),
        serde_yaml::Value::Mapping(map) => {
            let mut out = BTreeMap::new();
            for (k, v) in map {
                let key = match k {
                    serde_yaml::Value::String(s) => s.clone(),
                    _ => bail!("yaml object key must be a string"),
                };
                out.insert(key, yaml_to_canonical(v)?);
            }
            CanonicalValue::Object(out)
        }
        serde_yaml::Value::Tagged(tagged) => yaml_to_canonical(&tagged.value)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gce_core::StepStats;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn sample_scenario() -> Scenario {
        Scenario {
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
            constraints: vec![],
            seed_root: 42,
            topology_metadata: None,
            move_candidates: None,
            train_split_tag: None,
        }
    }

    fn sample_config() -> RunConfig {
        RunConfig {
            solver: "gd".to_string(),
            iterations: 8,
            dt: 0.01,
            solver_params: CanonicalValue::Object(BTreeMap::from([(
                "step_size".to_string(),
                CanonicalValue::Number(0.05),
            )])),
            mode: RunMode::Canonical,
            bench_threads: None,
            split_manifest_hash: None,
        }
    }

    struct FailingInitSolver;
    impl Solver for FailingInitSolver {
        fn init(
            &mut self,
            _mesh: &TetMesh,
            _initial_state: &PhysicsState,
            _config: &serde_json::Value,
        ) -> Result<()> {
            bail!("INIT_FAILED");
        }

        fn step(&mut self, _state: &mut PhysicsState, _dt: f64) -> StepStats {
            StepStats {
                energy: 0.0,
                max_violation: 0.0,
                converged: true,
            }
        }

        fn name(&self) -> &str {
            "FailingInit"
        }
    }

    #[test]
    fn deterministic_record_bytes() {
        let harness = Harness::new();
        let r1 = harness.run(&sample_scenario(), &sample_config()).unwrap();
        let r2 = harness.run(&sample_scenario(), &sample_config()).unwrap();
        assert_eq!(
            postcard::to_allocvec(&r1).unwrap(),
            postcard::to_allocvec(&r2).unwrap()
        );
    }

    #[test]
    fn binary_roundtrip_with_object_params_and_targets() {
        let mut s = sample_scenario();
        s.targets.insert("target_volume".to_string(), 0.5);
        s.constraints.push(ConstraintDef {
            name: "positive_volume".to_string(),
            weight: 1000.0,
            params: CanonicalValue::Object(BTreeMap::new()),
        });

        let canonical = s.canonicalized().unwrap();
        let b = postcard::to_allocvec(&canonical).unwrap();
        let out: Scenario = postcard::from_bytes(&b).unwrap();
        assert_eq!(canonical, out);
    }

    #[test]
    fn json_roundtrip_lossless() {
        let harness = Harness::new();
        let r = harness.run(&sample_scenario(), &sample_config()).unwrap();
        let j = serde_json::to_vec(&r).unwrap();
        let out: RunRecord = serde_json::from_slice(&j).unwrap();
        assert_eq!(r, out);
    }

    #[test]
    fn unknown_solver_error_shape() {
        let harness = Harness::new();
        let mut c = sample_config();
        c.solver = "missing".to_string();
        let err = harness.run(&sample_scenario(), &c).unwrap_err();
        assert!(err.to_string().contains("SOLVER_NOT_FOUND:missing"));
    }

    #[test]
    fn init_failure_bubbles_up() {
        let mut harness = Harness::new();
        harness.register_solver("failing", || Box::new(FailingInitSolver));
        let mut cfg = sample_config();
        cfg.solver = "failing".to_string();
        let err = harness.run(&sample_scenario(), &cfg).unwrap_err();
        assert!(err.to_string().contains("INIT_FAILED"));
    }

    #[test]
    fn schema_version_rejected() {
        assert!(ensure_schema_v1(999).is_err());
    }

    #[test]
    fn invalid_trace_rejected() {
        let trace = vec![
            StepTrace {
                iter: 0,
                energy: 1.0,
                violation: 0.0,
            },
            StepTrace {
                iter: 2,
                energy: 0.5,
                violation: 0.0,
            },
        ];
        assert!(validate_trace(&trace).is_err());
    }

    #[test]
    fn mesh_bounds_checked() {
        let mesh = TetMeshDto {
            vertices: vec![Vec3([0.0, 0.0, 0.0])],
            indices: vec![[0, 1, 0, 0]],
        };
        assert!(validate_mesh(&mesh).is_err());
    }

    #[test]
    fn bench_mode_does_not_inherit_canonical_thread_policy() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var("RAYON_NUM_THREADS");

        apply_run_mode_environment(&RunMode::Canonical, None);
        assert_eq!(std::env::var("RAYON_NUM_THREADS").unwrap(), "1");

        apply_run_mode_environment(&RunMode::Bench, None);
        assert!(std::env::var("RAYON_NUM_THREADS").is_err());
    }

    #[test]
    fn training_replay_identity_requires_split_manifest_hash() {
        let scenario = sample_scenario().canonicalized().unwrap();
        let config = sample_config().canonicalized().unwrap();
        let scenario_bytes = postcard::to_allocvec(&scenario).unwrap();
        let config_bytes = postcard::to_allocvec(&config).unwrap();

        let err = compute_training_eval_replay_identity(
            scenario.schema_version,
            &scenario_bytes,
            &config_bytes,
            scenario.seed_root,
            "commit",
            "toolchain",
            "",
        )
        .unwrap_err();
        assert!(err.to_string().contains("split_manifest_hash"));
    }
}
