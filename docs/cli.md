# CLI Reference

`gce-harness` is the primary CLI. Commands read/write `.gcebin` and JSON artifacts.

## Run

```bash
cargo run -p gce-harness -- run \
  --scenario path/to/scenario.gcebin \
  --config path/to/config.yaml \
  --output results/run_001.gcebin
```

Produces a `RunRecord` and prints a summary to stdout.

## Pack Scenario

```bash
cargo run -p gce-harness -- pack-scenario \
  --input-json datasets/canonical/v1/simple_tet.json \
  --output datasets/canonical/v1/simple_tet.gcebin
```

Converts a JSON scenario to the canonical binary format.

## Export JSON

```bash
cargo run -p gce-harness -- export-json \
  --input results/run_001.gcebin \
  --output results/run_001.json
```

Exports a binary run record as JSON for inspection.

## Validate

```bash
cargo run -p gce-harness -- validate --input results/run_001.gcebin
```

Validates either a run record or scenario file. For run records it checks invariants and trace ordering.

## Inspect

```bash
cargo run -p gce-harness -- inspect --input results/run_001.gcebin
```

Prints a short human-readable summary for a run record.

## Train

```bash
cargo run -p gce-harness -- train \
  --scenario datasets/canonical/v1/simple_tet.gcebin \
  --config configs/baselines/solver_gd.yaml \
  --train-config configs/baselines/train_gd.yaml \
  --split-manifest-hash split_v1 \
  --output-dir results/train_001
```

Produces a training run directory with checkpoints and a `train_artifact_index.json`.

## Eval Train

```bash
cargo run -p gce-harness -- eval-train \
  --scenario datasets/canonical/v1/simple_tet.gcebin \
  --config configs/baselines/solver_gd.yaml \
  --checkpoint results/train_001/last_checkpoint.json \
  --split-manifest-hash split_v1 \
  --output results/eval_001.gcebin
```

Evaluates a checkpoint and emits a run record.

## Inspect Train

```bash
cargo run -p gce-harness -- inspect-train \
  --input results/train_001/train_artifact_index.json
```

Prints a summary of a training run index.

## Run Gates

```bash
cargo run -p gce-harness -- run-gates \
  --output results/gates_report.json
```

Runs micro/meso/macro performance gates. Use pinned host and toolchain to enforce hard gates in CI:

```bash
cargo run -p gce-harness -- run-gates \
  --output results/gates_report.json \
  --pinned-host-fingerprint "<host>" \
  --pinned-toolchain-tuple-hash "<tuple>"
```
