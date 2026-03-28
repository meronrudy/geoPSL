use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointManifest {
    pub schema_version: u32,
    pub run_config_hash: String,
    pub host_fingerprint: String,
    pub code_commit: String,
    pub policy_metadata_hash: String,
    pub inference_preprocessor_version: String,
    pub tensor_dtype_shape_manifest: BTreeMap<String, String>,
    pub tensor_order_hash: String,
    pub has_optimizer_state: bool,
    pub has_scheduler_state: bool,
    pub has_rng_policy_noise_state: bool,
    pub has_rng_action_sample_state: bool,
    pub has_rng_conflict_tiebreak_state: bool,
    pub has_rng_data_order_state: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResumeDeterminismReport {
    pub is_canonical: bool,
    pub missing_fields: Vec<String>,
}

pub fn validate_resume_determinism(
    manifest: &CheckpointManifest,
    scheduler_required: bool,
) -> ResumeDeterminismReport {
    let mut missing = Vec::new();

    if !manifest.has_optimizer_state {
        missing.push("optimizer_state".to_string());
    }
    if scheduler_required && !manifest.has_scheduler_state {
        missing.push("scheduler_state".to_string());
    }
    if !manifest.has_rng_policy_noise_state {
        missing.push("rng_policy_noise".to_string());
    }
    if !manifest.has_rng_action_sample_state {
        missing.push("rng_action_sample".to_string());
    }
    if !manifest.has_rng_conflict_tiebreak_state {
        missing.push("rng_conflict_tiebreak".to_string());
    }
    if !manifest.has_rng_data_order_state {
        missing.push("rng_data_order".to_string());
    }

    ResumeDeterminismReport {
        is_canonical: missing.is_empty(),
        missing_fields: missing,
    }
}

pub fn compute_tensor_order_hash(parameter_names: &[String]) -> String {
    let mut sorted = parameter_names.to_vec();
    sorted.sort();

    let mut hasher = Sha256::new();
    hasher.update(b"gce::tensor_order/v1");
    for name in sorted {
        hasher.update((name.len() as u32).to_le_bytes());
        hasher.update(name.as_bytes());
    }
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_is_canonical_with_full_state() {
        let manifest = CheckpointManifest {
            schema_version: 1,
            run_config_hash: "a".to_string(),
            host_fingerprint: "h".to_string(),
            code_commit: "c".to_string(),
            policy_metadata_hash: "p".to_string(),
            inference_preprocessor_version: "v1".to_string(),
            tensor_dtype_shape_manifest: BTreeMap::new(),
            tensor_order_hash: "abc".to_string(),
            has_optimizer_state: true,
            has_scheduler_state: true,
            has_rng_policy_noise_state: true,
            has_rng_action_sample_state: true,
            has_rng_conflict_tiebreak_state: true,
            has_rng_data_order_state: true,
        };
        let r = validate_resume_determinism(&manifest, true);
        assert!(r.is_canonical);
        assert!(r.missing_fields.is_empty());
    }

    #[test]
    fn resume_missing_state_is_non_canonical() {
        let manifest = CheckpointManifest {
            schema_version: 1,
            run_config_hash: "a".to_string(),
            host_fingerprint: "h".to_string(),
            code_commit: "c".to_string(),
            policy_metadata_hash: "p".to_string(),
            inference_preprocessor_version: "v1".to_string(),
            tensor_dtype_shape_manifest: BTreeMap::new(),
            tensor_order_hash: "abc".to_string(),
            has_optimizer_state: true,
            has_scheduler_state: false,
            has_rng_policy_noise_state: true,
            has_rng_action_sample_state: false,
            has_rng_conflict_tiebreak_state: true,
            has_rng_data_order_state: true,
        };
        let r = validate_resume_determinism(&manifest, true);
        assert!(!r.is_canonical);
        assert!(r.missing_fields.iter().any(|x| x == "scheduler_state"));
        assert!(r.missing_fields.iter().any(|x| x == "rng_action_sample"));
    }

    #[test]
    fn tensor_order_hash_is_stable_for_same_set() {
        let a = vec!["b".to_string(), "a".to_string()];
        let b = vec!["a".to_string(), "b".to_string()];
        assert_eq!(compute_tensor_order_hash(&a), compute_tensor_order_hash(&b));
    }
}
