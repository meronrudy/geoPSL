# GCE Harness Workspace

Reproducible, data-driven harness for Geometry Constraint Engine (GCE) experiments.

## Crates
- `gce-core`: core physics and solver traits.
- `gce-harness`: schemas, deterministic runner, CLI.
- `gce-bench`: criterion micro/overhead/serialization benchmarks.
- `gce-py`: PyO3 typed bindings.

## Canonical artifacts
- Canonical format: `postcard` binary (`.gcebin`).
- Optional mirror: JSON export for inspection.

## Schema compatibility
Current `schema_version` is `1`.
- Readers must reject unknown future versions.
- Migration policy for `v1 -> v2`: provide a dedicated converter in `gce-harness` before changing canonical writers.

## Quickstart
```bash
cargo run -p gce-harness -- pack-scenario \
  --input-json datasets/canonical/v1/simple_tet.json \
  --output datasets/canonical/v1/simple_tet.gcebin

cargo run -p gce-harness -- run \
  --scenario datasets/canonical/v1/simple_tet.gcebin \
  --config configs/baselines/solver_gd.yaml \
  --output results/run_001.gcebin

cargo run -p gce-harness -- export-json \
  --input results/run_001.gcebin \
  --output results/run_001.json

cargo run -p gce-harness -- train \
  --scenario datasets/canonical/v1/simple_tet.gcebin \
  --config configs/baselines/solver_gd.yaml \
  --train-config configs/baselines/train_gd.yaml \
  --split-manifest-hash split_v1 \
  --output-dir results/train_001

cargo run -p gce-harness -- eval-train \
  --scenario datasets/canonical/v1/simple_tet.gcebin \
  --config configs/baselines/solver_gd.yaml \
  --checkpoint results/train_001/last_checkpoint.json \
  --split-manifest-hash split_v1 \
  --output results/eval_001.gcebin

cargo run -p gce-harness -- run-gates \
  --output results/gates_report.json

cargo bench -p gce-bench
```

## Documentation
- `docs/architecture.md` for module and crate responsibilities.
- `docs/data-format.md` for scenario/config/run record schemas.
- `docs/cli.md` for CLI usage and examples.
- `docs/testing.md` for test strategy and commands.
