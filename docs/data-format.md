# Data Formats

This project uses a canonical binary format for deterministic storage and a JSON mirror for inspection.

## Scenario

`Scenario` is the primary input. Key fields:

- `schema_version`: current schema version (see `gce-harness::SCHEMA_VERSION`).
- `id`, `version`: stable identifiers, NFC-normalized during canonicalization.
- `mesh`: tetrahedral mesh (`vertices`, `indices`).
- `initial_state`: optional `PhysicsStateDto` overrides the implicit initial state.
- `targets`: keyed scalar targets used by constraints or evaluation.
- `constraints`: named constraints with weights and parameter payloads.
- `seed_root`: seed for deterministic run ID and RNG derivations.
- `topology_metadata`, `move_candidates`: optional, canonicalized metadata blobs.
- `train_split_tag`: optional data split tag for training/eval replay.

### Canonicalization Rules

`Scenario::canonicalized` applies:

- Unicode normalization to NFC for all string fields.
- `canonicalize_f64` for all float values; non-finite values are rejected.
- Canonical ordering for JSON-like objects; duplicate keys after NFC normalization are rejected.

## Run Config

`RunConfig` controls solver execution:

- `solver`: solver name (e.g., `gd`).
- `iterations`: number of iterations.
- `dt`: timestep.
- `solver_params`: JSON-like parameter object (e.g., `step_size`).
- `mode`: `canonical` or `bench`.
- `bench_threads`: optional thread override for benchmarks.
- `split_manifest_hash`: optional replay key used by training/eval.

`RunConfig::canonicalized` enforces NFC normalization and finite floats.

## Run Record

`RunRecord` is the result of `Harness::run`:

- Determinism identifiers (`run_id`, `determinism_hash_alg`, `toolchain_tuple_hash`).
- Canonical copies of input metadata (`scenario_id`, `config_hash`, `seed_root`).
- Final state, metrics, trace, and timing breakdowns.

## Binary vs JSON

- Binary format: `postcard` (`.gcebin`).
- JSON: used for human inspection; should round-trip for canonicalized records.

Use the CLI to pack scenarios (`pack-scenario`), validate records (`validate`), and export JSON (`export-json`).
