# Testing Guide

This workspace uses standard Rust tests plus CLI integration tests.

## Unit Tests

Run all unit tests across the workspace:

```bash
cargo test --workspace
```

Run tests for a specific crate:

```bash
cargo test -p gce-harness
cargo test -p gce-core
cargo test -p gce-py
```

## CLI Integration Tests

The harness CLI has integration tests that execute the binary:

```bash
cargo test -p gce-harness --test cli
```

These tests cover `run`, `validate`, `export-json`, `train`, `eval-train`, and `run-gates` against temporary inputs.

## Determinism and Canonicalization

If you are changing the schema or canonicalization rules, run the full workspace test suite and ensure:

- `Scenario` and `RunConfig` canonicalization still round-trips.
- JSON export/import remains lossless for canonicalized run records.
- Training/eval replay identity rejects missing split manifest hashes.

## Tips

- Use `RUST_BACKTRACE=1` for failures.
- Gate tests include timed benchmarks; avoid running them on heavily loaded machines when checking performance thresholds.
