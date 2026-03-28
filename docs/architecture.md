# Architecture Overview

This workspace is a reproducible harness for running Geometry Constraint Engine (GCE) scenarios with deterministic outputs. The core flow is:

- `Scenario` (mesh + constraints + optional metadata) is the canonical input.
- `RunConfig` defines the solver parameters and execution mode.
- `Harness::run` produces a `RunRecord` containing metrics, trace, and the final physics state.
- Artifacts are stored as `postcard` binary (`.gcebin`) and can be exported to JSON for inspection.

## Crates and Responsibilities

- `gce-core` provides the physics types and a minimal solver interface.
  - `TetMesh` and `PhysicsState` are the shared data containers.
  - `Solver` defines the initialization and step contract.
- `gce-harness` owns schemas, canonicalization, determinism utilities, CLI, training, and gates.
  - Canonicalization normalizes floats and Unicode to make hashing and replay stable.
  - Determinism helpers compute run identifiers and toolchain hashes.
  - The CLI coordinates I/O, validation, training, and gate checks.
- `gce-bench` holds Criterion benchmarks for micro and overhead profiling.
- `gce-py` exposes typed PyO3 bindings to drive the harness from Python.

## Determinism Contracts

Determinism is centered around canonicalized inputs and stable hashing:

- Canonicalization (`Scenario::canonicalized`, `RunConfig::canonicalized`) normalizes Unicode to NFC and rejects non-finite floats.
- Run IDs hash the schema, canonical scenario/config bytes, solver identity, and seed root.
- Training replay IDs add code/toolchain identity and split manifest hashes.

If any canonicalized field changes (including Unicode normalization), the derived hashes and run IDs will change.

## Gates and Performance

Gate checks provide a light performance sanity sweep:

- Micro: a tight solver step loop.
- Meso: a short harness run.
- Macro: a longer harness run.

A pinned host + toolchain tuple enables strict gate enforcement for CI stability. Unpinned runs emit metrics without failing the build.
