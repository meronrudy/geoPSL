use anyhow::Result;
use clap::{Parser, Subcommand};
use gce_harness::{
    eval_checkpoint, inspect_summary, inspect_train_index, load_run_config_yaml, load_run_record,
    load_scenario, load_train_artifact_index, load_train_config_yaml, run_default_gates, save_json,
    save_run_record_binary, save_scenario_binary, train_policy, validate_mesh, validate_trace,
    GateConfig, Harness, PinnedTuple,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "gce-harness")]
#[command(about = "Reproducible GCE harness CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Run {
        #[arg(long)]
        scenario: PathBuf,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    PackScenario {
        #[arg(long)]
        input_json: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    ExportJson {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    Validate {
        #[arg(long)]
        input: PathBuf,
    },
    Inspect {
        #[arg(long)]
        input: PathBuf,
    },
    Train {
        #[arg(long)]
        scenario: PathBuf,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        train_config: PathBuf,
        #[arg(long)]
        split_manifest_hash: String,
        #[arg(long)]
        output_dir: PathBuf,
    },
    EvalTrain {
        #[arg(long)]
        scenario: PathBuf,
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        split_manifest_hash: String,
        #[arg(long)]
        output: PathBuf,
    },
    InspectTrain {
        #[arg(long)]
        input: PathBuf,
    },
    RunGates {
        #[arg(long)]
        scenario: Option<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        pinned_host_fingerprint: Option<String>,
        #[arg(long)]
        pinned_toolchain_tuple_hash: Option<String>,
        #[arg(long, default_value_t = 3)]
        warm_runs: usize,
        #[arg(long, default_value_t = 9)]
        sample_runs: usize,
        #[arg(long, default_value_t = 2_000_000)]
        micro_threshold_ns: u128,
        #[arg(long, default_value_t = 20_000_000)]
        meso_threshold_ns: u128,
        #[arg(long, default_value_t = 200_000_000)]
        macro_threshold_ns: u128,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run {
            scenario,
            config,
            output,
        } => {
            let scenario = load_scenario(&scenario)?;
            let config = load_run_config_yaml(&config)?;
            let harness = Harness::new();
            let record = harness.run(&scenario, &config)?;
            save_run_record_binary(&output, &record)?;
            println!("{}", inspect_summary(&record));
        }
        Commands::PackScenario { input_json, output } => {
            let scenario = load_scenario(&input_json)?;
            save_scenario_binary(&output, &scenario)?;
            println!("packed {}", output.display());
        }
        Commands::ExportJson { input, output } => {
            let record = load_run_record(&input)?;
            save_json(&output, &record)?;
            println!("exported {}", output.display());
        }
        Commands::Validate { input } => {
            if let Ok(record) = load_run_record(&input) {
                if !record.metrics.invariants_passed {
                    anyhow::bail!(
                        "invalid run record: {:?}",
                        record.metrics.invariant_failures
                    );
                }
                validate_trace(&record.trace)?;
                println!("valid run record {}", input.display());
                return Ok(());
            }
            let scenario = load_scenario(&input)?;
            validate_mesh(&scenario.mesh)?;
            println!("valid scenario {}", input.display());
        }
        Commands::Inspect { input } => {
            let record = load_run_record(&input)?;
            println!("{}", inspect_summary(&record));
        }
        Commands::Train {
            scenario,
            config,
            train_config,
            split_manifest_hash,
            output_dir,
        } => {
            let scenario = load_scenario(&scenario)?;
            let config = load_run_config_yaml(&config)?;
            let train_config = load_train_config_yaml(&train_config)?;
            let harness = Harness::new();
            let index = train_policy(
                &harness,
                &scenario,
                &config,
                &train_config,
                &split_manifest_hash,
                &output_dir,
            )?;
            println!("{}", inspect_train_index(&index));
        }
        Commands::EvalTrain {
            scenario,
            config,
            checkpoint,
            split_manifest_hash,
            output,
        } => {
            let scenario = load_scenario(&scenario)?;
            let config = load_run_config_yaml(&config)?;
            let harness = Harness::new();
            let record = eval_checkpoint(
                &harness,
                &scenario,
                &config,
                &checkpoint,
                &split_manifest_hash,
            )?;
            save_run_record_binary(&output, &record)?;
            println!("{}", inspect_summary(&record));
        }
        Commands::InspectTrain { input } => {
            let index = load_train_artifact_index(&input)?;
            println!("{}", inspect_train_index(&index));
        }
        Commands::RunGates {
            scenario,
            config,
            output,
            pinned_host_fingerprint,
            pinned_toolchain_tuple_hash,
            warm_runs,
            sample_runs,
            micro_threshold_ns,
            meso_threshold_ns,
            macro_threshold_ns,
        } => {
            let harness = Harness::new();
            let scenario = scenario
                .as_ref()
                .map(|path| load_scenario(path.as_path()))
                .transpose()?;
            let config = config
                .as_ref()
                .map(|path| load_run_config_yaml(path.as_path()))
                .transpose()?;

            let pinned = match (pinned_host_fingerprint, pinned_toolchain_tuple_hash) {
                (Some(host), Some(toolchain)) => Some(PinnedTuple {
                    host_fingerprint: host,
                    toolchain_tuple_hash: toolchain,
                }),
                (None, None) => None,
                _ => {
                    anyhow::bail!(
                        "both --pinned-host-fingerprint and --pinned-toolchain-tuple-hash must be set together"
                    )
                }
            };

            let gate_cfg = GateConfig {
                warm_runs,
                sample_runs,
                micro_threshold_ns,
                meso_threshold_ns,
                macro_threshold_ns,
                pinned,
            };

            let report =
                run_default_gates(&harness, scenario.as_ref(), config.as_ref(), &gate_cfg)?;
            save_json(&output, &report)?;

            if report.hard_gates_enforced && !report.overall_passed {
                anyhow::bail!(
                    "benchmark gates failed under pinned tuple; see {}",
                    output.display()
                );
            }

            println!(
                "gates written={} hard_enforced={} overall_passed={}",
                output.display(),
                report.hard_gates_enforced,
                report.overall_passed
            );
        }
    }

    Ok(())
}
