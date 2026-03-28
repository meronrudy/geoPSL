use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::process::Command;
use unicode_normalization::UnicodeNormalization;

pub const DETERMINISM_HASH_ALG: &str = "sha256-v1";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolchainTuple {
    pub rustc_version_verbose: String,
    pub target_triple: String,
    pub profile_name: String,
    pub opt_level: String,
    pub lto: String,
    pub codegen_units: String,
    pub panic_strategy: String,
    pub debug_assertions: String,
    pub target_cpu: String,
    pub target_feature: String,
    pub linker_version: String,
    pub dfdx_version: String,
    pub linear_algebra_backend_version: String,
}

pub fn normalize_text_nfc(value: &str) -> String {
    value.nfc().collect::<String>()
}

pub fn canonicalize_f64(value: f64) -> Result<f64> {
    if !value.is_finite() {
        bail!("non-finite float in canonical path")
    }
    if value == 0.0 {
        return Ok(0.0);
    }
    Ok(value)
}

pub fn canonicalize_score(value: f64) -> Result<f64> {
    canonicalize_f64(value)
}

pub fn frame_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut framed = Vec::with_capacity(4 + bytes.len());
    framed.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    framed.extend_from_slice(bytes);
    framed
}

pub fn framed_sha256_hex(chunks: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for chunk in chunks {
        let framed = frame_bytes(chunk);
        hasher.update(&framed);
    }
    format!("{:x}", hasher.finalize())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

pub fn derive_stream_seed(seed_root: u64, stream_name: &str, run_id: &str) -> u64 {
    let stream_name = normalize_text_nfc(stream_name);
    let run_id = normalize_text_nfc(run_id);
    let tag = b"gce::seed/v1";

    let mut hasher = Sha256::new();
    hasher.update(frame_bytes(tag));
    hasher.update(frame_bytes(&seed_root.to_le_bytes()));
    hasher.update(frame_bytes(stream_name.as_bytes()));
    hasher.update(frame_bytes(run_id.as_bytes()));

    let digest = hasher.finalize();
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(out)
}

pub fn canonical_desc_order_key(score: f64) -> Result<u64> {
    let normalized = canonicalize_score(score)?;
    let bits = normalized.to_bits();
    let ascending_key = if (bits >> 63) == 1 {
        !bits
    } else {
        bits ^ (1 << 63)
    };
    Ok(!ascending_key)
}

pub fn compute_run_id(
    schema_id: u32,
    canonical_scenario_bytes: &[u8],
    canonical_config_bytes: &[u8],
    solver_name: &str,
    solver_version: &str,
    seed_root: u64,
) -> String {
    let solver_name = normalize_text_nfc(solver_name);
    let solver_version = normalize_text_nfc(solver_version);

    let mut hasher = Sha256::new();
    hasher.update(frame_bytes(b"gce::run_id/v1"));
    hasher.update(schema_id.to_le_bytes());
    hasher.update(frame_bytes(canonical_scenario_bytes));
    hasher.update(frame_bytes(canonical_config_bytes));
    hasher.update(frame_bytes(solver_name.as_bytes()));
    hasher.update(frame_bytes(solver_version.as_bytes()));
    hasher.update(seed_root.to_le_bytes());

    format!("{:x}", hasher.finalize())
}

pub fn compute_training_eval_replay_identity(
    schema_id: u32,
    canonical_scenario_bytes: &[u8],
    canonical_config_bytes: &[u8],
    seed_root: u64,
    code_commit: &str,
    toolchain_tuple_hash: &str,
    split_manifest_hash: &str,
) -> Result<String> {
    if split_manifest_hash.trim().is_empty() {
        bail!("split_manifest_hash is required for training/eval replay identity");
    }

    let code_commit = normalize_text_nfc(code_commit);
    let toolchain_tuple_hash = normalize_text_nfc(toolchain_tuple_hash);
    let split_manifest_hash = normalize_text_nfc(split_manifest_hash);

    let mut hasher = Sha256::new();
    hasher.update(frame_bytes(b"gce::replay_id/v1"));
    hasher.update(schema_id.to_le_bytes());
    hasher.update(frame_bytes(canonical_scenario_bytes));
    hasher.update(frame_bytes(canonical_config_bytes));
    hasher.update(seed_root.to_le_bytes());
    hasher.update(frame_bytes(code_commit.as_bytes()));
    hasher.update(frame_bytes(toolchain_tuple_hash.as_bytes()));
    hasher.update(frame_bytes(split_manifest_hash.as_bytes()));

    Ok(format!("{:x}", hasher.finalize()))
}

pub fn detect_toolchain_tuple() -> ToolchainTuple {
    ToolchainTuple {
        rustc_version_verbose: command_output("rustc", &["--version", "--verbose"])
            .unwrap_or_else(|_| "unknown".to_string()),
        target_triple: std::env::var("TARGET")
            .ok()
            .or_else(|| option_env!("TARGET").map(ToString::to_string))
            .unwrap_or_else(|| format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)),
        profile_name: option_env!("PROFILE").unwrap_or("unknown").to_string(),
        opt_level: option_env!("OPT_LEVEL").unwrap_or("unknown").to_string(),
        lto: option_env!("CARGO_PROFILE_RELEASE_LTO")
            .or_else(|| option_env!("CARGO_PROFILE_DEV_LTO"))
            .unwrap_or("unknown")
            .to_string(),
        codegen_units: option_env!("CARGO_PROFILE_RELEASE_CODEGEN_UNITS")
            .or_else(|| option_env!("CARGO_PROFILE_DEV_CODEGEN_UNITS"))
            .unwrap_or("unknown")
            .to_string(),
        panic_strategy: option_env!("CARGO_PROFILE_RELEASE_PANIC")
            .or_else(|| option_env!("CARGO_PROFILE_DEV_PANIC"))
            .unwrap_or("unwind")
            .to_string(),
        debug_assertions: cfg!(debug_assertions).to_string(),
        target_cpu: option_env!("CARGO_CFG_TARGET_CPU")
            .unwrap_or("unknown")
            .to_string(),
        target_feature: option_env!("CARGO_CFG_TARGET_FEATURE")
            .unwrap_or("unknown")
            .to_string(),
        linker_version: command_output("cc", &["--version"])
            .unwrap_or_else(|_| "unknown".to_string()),
        dfdx_version: crate_version_from_lock("dfdx").unwrap_or_else(|| "absent".to_string()),
        linear_algebra_backend_version: crate_version_from_lock("nalgebra")
            .unwrap_or_else(|| "absent".to_string()),
    }
}

pub fn toolchain_tuple_hash(toolchain: &ToolchainTuple) -> String {
    let mut hasher = Sha256::new();
    hasher.update(frame_bytes(b"gce::toolchain_tuple/v1"));

    let fields = [
        toolchain.rustc_version_verbose.as_str(),
        toolchain.target_triple.as_str(),
        toolchain.profile_name.as_str(),
        toolchain.opt_level.as_str(),
        toolchain.lto.as_str(),
        toolchain.codegen_units.as_str(),
        toolchain.panic_strategy.as_str(),
        toolchain.debug_assertions.as_str(),
        toolchain.target_cpu.as_str(),
        toolchain.target_feature.as_str(),
        toolchain.linker_version.as_str(),
        toolchain.dfdx_version.as_str(),
        toolchain.linear_algebra_backend_version.as_str(),
    ];

    for field in fields {
        let normalized = normalize_text_nfc(field);
        hasher.update(frame_bytes(normalized.as_bytes()));
    }

    format!("{:x}", hasher.finalize())
}

pub fn host_fingerprint() -> String {
    let host = format!(
        "{}-{}-{}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_string()),
        std::env::var("USER").unwrap_or_else(|_| "unknown".to_string())
    );
    framed_sha256_hex(&[b"gce::host_fingerprint/v1", host.as_bytes()])
}

fn command_output(cmd: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(cmd).args(args).output()?;
    if !out.status.success() {
        bail!("command failed")
    }
    let txt = String::from_utf8(out.stdout)?;
    Ok(normalize_text_nfc(txt.trim()))
}

fn crate_version_from_lock(crate_name: &str) -> Option<String> {
    let content = fs::read_to_string("Cargo.lock").ok()?;
    let mut name_match = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed == format!("name = \"{}\"", crate_name) {
            name_match = true;
            continue;
        }
        if name_match && trimmed.starts_with("version = ") {
            return trimmed
                .strip_prefix("version = \"")
                .and_then(|x| x.strip_suffix('"'))
                .map(|x| x.to_string());
        }
        if trimmed == "[[package]]" {
            name_match = false;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_hash_distinguishes_concatenation_collisions() {
        let a = framed_sha256_hex(&[b"ab", b"c"]);
        let b = framed_sha256_hex(&[b"a", b"bc"]);
        assert_ne!(a, b);
    }

    #[test]
    fn minus_zero_normalizes_to_plus_zero() {
        let a = canonicalize_f64(-0.0).unwrap();
        let b = canonicalize_f64(0.0).unwrap();
        assert_eq!(a.to_bits(), b.to_bits());
    }

    #[test]
    fn unicode_nfc_normalization_matches() {
        let composed = "é";
        let decomposed = "e\u{301}";
        assert_eq!(normalize_text_nfc(composed), normalize_text_nfc(decomposed));
    }

    #[test]
    fn toolchain_hash_is_stable_for_same_input() {
        let tuple = ToolchainTuple {
            rustc_version_verbose: "rustc 1.0".to_string(),
            target_triple: "x86_64-unknown".to_string(),
            profile_name: "release".to_string(),
            opt_level: "3".to_string(),
            lto: "off".to_string(),
            codegen_units: "1".to_string(),
            panic_strategy: "unwind".to_string(),
            debug_assertions: "false".to_string(),
            target_cpu: "native".to_string(),
            target_feature: "sse2".to_string(),
            linker_version: "ld 1".to_string(),
            dfdx_version: "0.0.0".to_string(),
            linear_algebra_backend_version: "0.32.6".to_string(),
        };
        let h1 = toolchain_tuple_hash(&tuple);
        let h2 = toolchain_tuple_hash(&tuple);
        assert_eq!(h1, h2);
    }

    #[test]
    fn replay_identity_requires_split_manifest_hash() {
        let err =
            compute_training_eval_replay_identity(1, b"a", b"b", 1, "c", "d", "").unwrap_err();
        assert!(err.to_string().contains("split_manifest_hash"));
    }
}
