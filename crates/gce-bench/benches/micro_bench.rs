use criterion::{black_box, criterion_group, criterion_main, Criterion};
use gce_core::{GradientDescentSolver, PhysicsState, Solver, TetMesh};
use gce_harness::{
    CanonicalValue, Harness, RunConfig, RunMode, Scenario, TetMeshDto, Vec3, SCHEMA_VERSION,
};
use nalgebra::Vector3;
use std::collections::BTreeMap;

fn bench_solver_step(c: &mut Criterion) {
    let vertices = vec![
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(0.0, 1.0, 0.0),
        Vector3::new(0.0, 0.0, 1.0),
    ];
    let mesh = TetMesh {
        vertices: vertices.clone(),
        indices: vec![[0, 1, 2, 3]],
    };
    let mut state = PhysicsState {
        positions: vertices,
        velocities: vec![Vector3::zeros(); 4],
    };

    let mut solver = GradientDescentSolver::default();
    solver
        .init(&mesh, &state, &serde_json::json!({"step_size": 0.01}))
        .unwrap();

    c.bench_function("gd_step_4verts", |b| {
        b.iter(|| solver.step(black_box(&mut state), black_box(0.01)))
    });
}

fn bench_harness_overhead(c: &mut Criterion) {
    let scenario = Scenario {
        schema_version: SCHEMA_VERSION,
        id: "simple".to_string(),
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
        seed_root: 7,
        topology_metadata: None,
        move_candidates: None,
        train_split_tag: None,
    };
    let config = RunConfig {
        solver: "gd".to_string(),
        iterations: 10,
        dt: 0.01,
        solver_params: CanonicalValue::Object(BTreeMap::from([(
            "step_size".to_string(),
            CanonicalValue::Number(0.01),
        )])),
        mode: RunMode::Canonical,
        bench_threads: None,
        split_manifest_hash: None,
    };
    let harness = Harness::new();

    c.bench_function("harness_run_small", |b| {
        b.iter(|| {
            harness
                .run(black_box(&scenario), black_box(&config))
                .unwrap()
        })
    });
}

fn bench_serialization(c: &mut Criterion) {
    let config = RunConfig {
        solver: "gd".to_string(),
        iterations: 10,
        dt: 0.01,
        solver_params: CanonicalValue::Object(BTreeMap::from([(
            "step_size".to_string(),
            CanonicalValue::Number(0.01),
        )])),
        mode: RunMode::Canonical,
        bench_threads: None,
        split_manifest_hash: None,
    };

    c.bench_function("postcard_runconfig", |b| {
        b.iter(|| {
            let bytes = postcard::to_allocvec(black_box(&config)).unwrap();
            let _: RunConfig = postcard::from_bytes(&bytes).unwrap();
        })
    });
}

criterion_group!(
    benches,
    bench_solver_step,
    bench_harness_overhead,
    bench_serialization
);
criterion_main!(benches);
