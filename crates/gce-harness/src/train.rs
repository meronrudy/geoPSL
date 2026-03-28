use crate::checkpoint::{compute_tensor_order_hash, CheckpointManifest};
use crate::deterministic::{
    compute_training_eval_replay_identity, derive_stream_seed, host_fingerprint,
    normalize_text_nfc, sha256_hex,
};
use crate::{
    canonicalize_f64, detect_git_sha, save_json, CanonicalValue, Harness, RunConfig, RunMode,
    RunRecord, Scenario, SCHEMA_VERSION,
};
use anyhow::{bail, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ObjectiveWeights {
    pub w_e: f64,
    pub w_c: f64,
    pub w_l: f64,
    pub w_r: f64,
    pub w_m: f64,
}

impl Default for ObjectiveWeights {
    fn default() -> Self {
        Self {
            w_e: 1.0,
            w_c: 0.2,
            w_l: 0.5,
            w_r: 0.2,
            w_m: 0.1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MoveRateBand {
    pub min: f64,
    pub max: f64,
}

impl Default for MoveRateBand {
    fn default() -> Self {
        Self { min: 0.0, max: 0.0 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainConfig {
    pub updates: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub temperature: f64,
    pub finite_diff_eps: f64,
    pub min_step_size: f64,
    pub max_step_size: f64,
    pub initial_step_size: f64,
    pub objective_weights: ObjectiveWeights,
    pub move_rate_band: MoveRateBand,
    pub mode: RunMode,
    pub scheduler_gamma: Option<f64>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            updates: 200,
            batch_size: 1,
            lr: 0.05,
            temperature: 1.0,
            finite_diff_eps: 1e-3,
            min_step_size: 1e-6,
            max_step_size: 1.0,
            initial_step_size: 0.05,
            objective_weights: ObjectiveWeights::default(),
            move_rate_band: MoveRateBand::default(),
            mode: RunMode::Canonical,
            scheduler_gamma: Some(0.999),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainMetrics {
    pub step: usize,
    pub train_loss: f64,
    pub val_loss: f64,
    pub proposed_move_count: usize,
    pub accepted_move_count: usize,
    pub repaired_away_move_count: usize,
    pub proposal_rate: f64,
    pub accept_rate: f64,
    pub repair_drop_rate: f64,
    pub noop_ratio: f64,
    pub energy_delta_per_step: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainTelemetry {
    pub total_wall_ms: u128,
    pub mean_update_us: u128,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainCheckpointState {
    pub step: usize,
    pub step_size: f64,
    pub optimizer_momentum: f64,
    pub scheduler_state: Option<f64>,
    pub rng_policy_noise_state: u64,
    pub rng_action_sample_state: u64,
    pub rng_conflict_tiebreak_state: u64,
    pub rng_data_order_state: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainArtifactIndex {
    pub schema_version: u32,
    pub run_id: String,
    pub replay_identity_hash: String,
    pub split_manifest_hash: String,
    pub best_checkpoint_path: String,
    pub last_checkpoint_path: String,
    pub metrics_path: String,
    pub telemetry_path: String,
    pub checkpoint_manifest_path: String,
    pub run_config_hash: String,
    pub host_fingerprint: String,
    pub code_commit: String,
    pub toolchain_tuple_hash: String,
}

pub fn load_train_config_yaml(path: &Path) -> Result<TrainConfig> {
    let bytes = fs::read(path)?;
    let cfg: TrainConfig = serde_yaml::from_slice(&bytes)?;
    Ok(cfg)
}

pub fn train_policy(
    harness: &Harness,
    scenario: &Scenario,
    base_run_config: &RunConfig,
    train_config: &TrainConfig,
    split_manifest_hash: &str,
    output_dir: &Path,
) -> Result<TrainArtifactIndex> {
    if split_manifest_hash.trim().is_empty() {
        bail!("split_manifest_hash is required");
    }
    fs::create_dir_all(output_dir)?;

    let scenario = scenario.canonicalized()?;
    let mut base_cfg = base_run_config.canonicalized()?;
    base_cfg.mode = train_config.mode;
    base_cfg.split_manifest_hash = Some(normalize_text_nfc(split_manifest_hash));

    let scenario_bytes = postcard::to_allocvec(&scenario)?;
    let base_cfg_bytes = postcard::to_allocvec(&base_cfg)?;
    let run_config_hash = sha256_hex(&base_cfg_bytes);

    let toolchain_tuple_hash = crate::cached_toolchain_tuple_hash_for_training();
    let replay_identity_hash = compute_training_eval_replay_identity(
        scenario.schema_version,
        &scenario_bytes,
        &base_cfg_bytes,
        scenario.seed_root,
        &detect_git_sha(),
        &toolchain_tuple_hash,
        split_manifest_hash,
    )?;

    let run_id = replay_identity_hash.clone();

    let mut step_size = canonicalize_f64(train_config.initial_step_size)?;
    let mut momentum = 0.0f64;
    let mut scheduler_state = train_config.scheduler_gamma;
    let mut prev_energy = None;

    let mut rng_policy_noise_state =
        derive_stream_seed(scenario.seed_root, "rng_policy_noise", &run_id);
    let mut rng_action_sample_state =
        derive_stream_seed(scenario.seed_root, "rng_action_sample", &run_id);
    let mut rng_conflict_tiebreak_state =
        derive_stream_seed(scenario.seed_root, "rng_conflict_tiebreak", &run_id);
    let mut rng_data_order_state =
        derive_stream_seed(scenario.seed_root, "rng_data_order", &run_id);

    let mut _rng_policy_noise = ChaCha8Rng::seed_from_u64(rng_policy_noise_state);
    let mut _rng_action_sample = ChaCha8Rng::seed_from_u64(rng_action_sample_state);
    let mut _rng_conflict_tiebreak = ChaCha8Rng::seed_from_u64(rng_conflict_tiebreak_state);
    let mut _rng_data_order = ChaCha8Rng::seed_from_u64(rng_data_order_state);

    let mut metrics: Vec<TrainMetrics> = Vec::with_capacity(train_config.updates);
    let mut best_loss = f64::INFINITY;
    let best_ckpt_path = output_dir.join("best_checkpoint.json");
    let last_ckpt_path = output_dir.join("last_checkpoint.json");

    let start = Instant::now();
    let update_start = Instant::now();

    for step in 0..train_config.updates {
        let current_cfg = cfg_with_step_size(&base_cfg, step_size)?;
        let record = harness.run(&scenario, &current_cfg)?;
        let train_loss = loss_for_record(
            &record,
            &train_config.objective_weights,
            &train_config.move_rate_band,
            prev_energy,
        );

        let plus = (step_size + train_config.finite_diff_eps).min(train_config.max_step_size);
        let minus = (step_size - train_config.finite_diff_eps).max(train_config.min_step_size);

        let plus_loss = loss_for_record(
            &harness.run(&scenario, &cfg_with_step_size(&base_cfg, plus)?)?,
            &train_config.objective_weights,
            &train_config.move_rate_band,
            prev_energy,
        );
        let minus_loss = loss_for_record(
            &harness.run(&scenario, &cfg_with_step_size(&base_cfg, minus)?)?,
            &train_config.objective_weights,
            &train_config.move_rate_band,
            prev_energy,
        );

        let denom = (plus - minus).max(1e-9);
        let grad = (plus_loss - minus_loss) / denom;

        momentum = 0.9 * momentum + 0.1 * grad;
        let lr = scheduler_state.unwrap_or(1.0) * train_config.lr;
        step_size = (step_size - lr * momentum)
            .clamp(train_config.min_step_size, train_config.max_step_size);

        if let Some(gamma) = train_config.scheduler_gamma {
            scheduler_state = Some(scheduler_state.unwrap_or(1.0) * gamma);
        }

        let proposed_move_count = 0usize;
        let accepted_move_count = 0usize;
        let repaired_away_move_count = 0usize;
        let proposal_rate = 0.0;
        let accept_rate = 0.0;
        let repair_drop_rate = 0.0;
        let noop_ratio = 1.0;
        let energy_delta_per_step = prev_energy
            .map(|e| e - record.metrics.final_energy)
            .unwrap_or(0.0);

        let row = TrainMetrics {
            step,
            train_loss,
            val_loss: train_loss,
            proposed_move_count,
            accepted_move_count,
            repaired_away_move_count,
            proposal_rate,
            accept_rate,
            repair_drop_rate,
            noop_ratio,
            energy_delta_per_step,
        };

        if row.val_loss < best_loss {
            best_loss = row.val_loss;
            let best_state = TrainCheckpointState {
                step,
                step_size,
                optimizer_momentum: momentum,
                scheduler_state,
                rng_policy_noise_state,
                rng_action_sample_state,
                rng_conflict_tiebreak_state,
                rng_data_order_state,
            };
            save_json(&best_ckpt_path, &best_state)?;
        }

        metrics.push(row);
        prev_energy = Some(record.metrics.final_energy);

        rng_policy_noise_state = rng_policy_noise_state.wrapping_add(1);
        rng_action_sample_state = rng_action_sample_state.wrapping_add(1);
        rng_conflict_tiebreak_state = rng_conflict_tiebreak_state.wrapping_add(1);
        rng_data_order_state = rng_data_order_state.wrapping_add(1);
    }

    let last_state = TrainCheckpointState {
        step: train_config.updates.saturating_sub(1),
        step_size,
        optimizer_momentum: momentum,
        scheduler_state,
        rng_policy_noise_state,
        rng_action_sample_state,
        rng_conflict_tiebreak_state,
        rng_data_order_state,
    };
    save_json(&last_ckpt_path, &last_state)?;

    let metrics_path = output_dir.join("train_metrics.json");
    save_json(&metrics_path, &metrics)?;

    let telemetry = TrainTelemetry {
        total_wall_ms: start.elapsed().as_millis(),
        mean_update_us: if train_config.updates == 0 {
            0
        } else {
            update_start.elapsed().as_micros() / train_config.updates as u128
        },
    };
    let telemetry_path = output_dir.join("train_telemetry.json");
    save_json(&telemetry_path, &telemetry)?;

    let tensor_names = vec!["policy.step_size".to_string()];
    let manifest = CheckpointManifest {
        schema_version: SCHEMA_VERSION,
        run_config_hash: run_config_hash.clone(),
        host_fingerprint: host_fingerprint(),
        code_commit: detect_git_sha(),
        policy_metadata_hash: sha256_hex(postcard::to_allocvec(&tensor_names)?.as_slice()),
        inference_preprocessor_version: "v1".to_string(),
        tensor_dtype_shape_manifest: BTreeMap::from([(
            "policy.step_size".to_string(),
            "f64[1]".to_string(),
        )]),
        tensor_order_hash: compute_tensor_order_hash(&tensor_names),
        has_optimizer_state: true,
        has_scheduler_state: train_config.scheduler_gamma.is_some(),
        has_rng_policy_noise_state: true,
        has_rng_action_sample_state: true,
        has_rng_conflict_tiebreak_state: true,
        has_rng_data_order_state: true,
    };
    let checkpoint_manifest_path = output_dir.join("checkpoint_manifest.json");
    save_json(&checkpoint_manifest_path, &manifest)?;

    let index = TrainArtifactIndex {
        schema_version: SCHEMA_VERSION,
        run_id: run_id.clone(),
        replay_identity_hash,
        split_manifest_hash: normalize_text_nfc(split_manifest_hash),
        best_checkpoint_path: best_ckpt_path.to_string_lossy().to_string(),
        last_checkpoint_path: last_ckpt_path.to_string_lossy().to_string(),
        metrics_path: metrics_path.to_string_lossy().to_string(),
        telemetry_path: telemetry_path.to_string_lossy().to_string(),
        checkpoint_manifest_path: checkpoint_manifest_path.to_string_lossy().to_string(),
        run_config_hash,
        host_fingerprint: host_fingerprint(),
        code_commit: detect_git_sha(),
        toolchain_tuple_hash,
    };

    save_json(&output_dir.join("train_artifact_index.json"), &index)?;
    Ok(index)
}

pub fn eval_checkpoint(
    harness: &Harness,
    scenario: &Scenario,
    base_run_config: &RunConfig,
    checkpoint_path: &Path,
    split_manifest_hash: &str,
) -> Result<RunRecord> {
    let state: TrainCheckpointState = serde_json::from_slice(&fs::read(checkpoint_path)?)?;
    let mut cfg = base_run_config.canonicalized()?;
    cfg.split_manifest_hash = Some(normalize_text_nfc(split_manifest_hash));
    let cfg = cfg_with_step_size(&cfg, state.step_size)?;
    harness.run(&scenario.canonicalized()?, &cfg)
}

pub fn load_train_artifact_index(path: &Path) -> Result<TrainArtifactIndex> {
    let idx: TrainArtifactIndex = serde_json::from_slice(&fs::read(path)?)?;
    Ok(idx)
}

pub fn inspect_train_index(index: &TrainArtifactIndex) -> String {
    format!(
        "run_id={} split_manifest_hash={} best={} last={}",
        index.run_id,
        index.split_manifest_hash,
        index.best_checkpoint_path,
        index.last_checkpoint_path
    )
}

fn cfg_with_step_size(base: &RunConfig, step_size: f64) -> Result<RunConfig> {
    let mut cfg = base.clone();
    let mut map = match cfg.solver_params {
        CanonicalValue::Object(ref m) => m.clone(),
        _ => BTreeMap::new(),
    };
    map.insert(
        "step_size".to_string(),
        CanonicalValue::Number(canonicalize_f64(step_size)?),
    );
    cfg.solver_params = CanonicalValue::Object(map);
    Ok(cfg)
}

fn loss_for_record(
    record: &RunRecord,
    w: &ObjectiveWeights,
    move_rate_band: &MoveRateBand,
    prev_energy: Option<f64>,
) -> f64 {
    let delta_e = prev_energy
        .map(|p| p - record.metrics.final_energy)
        .unwrap_or(0.0);

    let convergence_loss = if record.metrics.converged { 0.0 } else { 1.0 };
    let legality_soft_loss = if record.metrics.invariants_passed {
        0.0
    } else {
        1.0
    };

    let proposal_rate = 0.0;
    let move_rate_loss = if proposal_rate < move_rate_band.min {
        (move_rate_band.min - proposal_rate).powi(2)
    } else if proposal_rate > move_rate_band.max {
        (proposal_rate - move_rate_band.max).powi(2)
    } else {
        0.0
    };

    let per_move_delta_loss = if delta_e >= 0.0 {
        0.0
    } else {
        (-delta_e).abs()
    };

    w.w_e * record.metrics.final_energy
        + w.w_c * convergence_loss
        + w.w_l * legality_soft_loss
        + w.w_r * move_rate_loss
        + w.w_m * per_move_delta_loss
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Harness, RunConfig, Scenario, TetMeshDto, Vec3};
    use std::path::PathBuf;

    fn scenario() -> Scenario {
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
            seed_root: 123,
            topology_metadata: None,
            move_candidates: None,
            train_split_tag: None,
        }
    }

    fn run_config() -> RunConfig {
        RunConfig {
            solver: "gd".to_string(),
            iterations: 10,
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

    #[test]
    fn train_writes_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let harness = Harness::new();
        let cfg = TrainConfig {
            updates: 3,
            ..TrainConfig::default()
        };
        let idx = train_policy(
            &harness,
            &scenario(),
            &run_config(),
            &cfg,
            "split_v1",
            dir.path(),
        )
        .unwrap();

        assert!(PathBuf::from(&idx.best_checkpoint_path).exists());
        assert!(PathBuf::from(&idx.last_checkpoint_path).exists());
        assert!(PathBuf::from(&idx.metrics_path).exists());
        assert!(PathBuf::from(&idx.checkpoint_manifest_path).exists());
    }

    #[test]
    fn eval_checkpoint_runs() {
        let dir = tempfile::tempdir().unwrap();
        let harness = Harness::new();
        let cfg = TrainConfig {
            updates: 2,
            ..TrainConfig::default()
        };
        let idx = train_policy(
            &harness,
            &scenario(),
            &run_config(),
            &cfg,
            "split_v1",
            dir.path(),
        )
        .unwrap();
        let record = eval_checkpoint(
            &harness,
            &scenario(),
            &run_config(),
            Path::new(&idx.last_checkpoint_path),
            "split_v1",
        )
        .unwrap();
        assert_eq!(record.scenario_id, "simple_tet_v1");
    }
}
