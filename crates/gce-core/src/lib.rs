//! Core physics types and solver traits for the GCE harness.
//!
//! This crate provides `TetMesh`, `PhysicsState`, the `Solver` trait, and a
//! simple gradient descent reference implementation used by the harness.

use anyhow::Result;
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq)]
pub struct TetMesh {
    pub vertices: Vec<Vector3<f64>>,
    pub indices: Vec<[usize; 4]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsState {
    pub positions: Vec<Vector3<f64>>,
    pub velocities: Vec<Vector3<f64>>,
}

pub trait Solver {
    fn init(
        &mut self,
        mesh: &TetMesh,
        initial_state: &PhysicsState,
        config: &serde_json::Value,
    ) -> Result<()>;
    fn step(&mut self, state: &mut PhysicsState, dt: f64) -> StepStats;
    fn name(&self) -> &str;
    fn version(&self) -> &str {
        "0.1.0"
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StepStats {
    pub energy: f64,
    pub max_violation: f64,
    pub converged: bool,
}

#[derive(Clone, Debug)]
pub struct GradientDescentSolver {
    step_size: f64,
}

impl Default for GradientDescentSolver {
    fn default() -> Self {
        Self { step_size: 1e-3 }
    }
}

impl Solver for GradientDescentSolver {
    fn init(
        &mut self,
        _mesh: &TetMesh,
        _state: &PhysicsState,
        config: &serde_json::Value,
    ) -> Result<()> {
        if let Some(lr) = config.get("step_size") {
            self.step_size = lr.as_f64().unwrap_or(1e-3);
        }
        Ok(())
    }

    fn step(&mut self, state: &mut PhysicsState, _dt: f64) -> StepStats {
        let mut total_energy = 0.0;
        for pos in &mut state.positions {
            let dist = pos.norm();
            total_energy += dist;
            if dist > 0.0 {
                let grad = pos.normalize();
                *pos -= grad * self.step_size;
            }
        }

        StepStats {
            energy: total_energy,
            max_violation: 0.0,
            converged: total_energy < 1e-4,
        }
    }

    fn name(&self) -> &str {
        "GradientDescent"
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum InvariantError {
    #[error("positions/velocities length mismatch: {positions} vs {velocities}")]
    LengthMismatch { positions: usize, velocities: usize },
    #[error("non-finite value in {field} at index {index}")]
    NonFinite { field: &'static str, index: usize },
}

pub fn check_state_finite(state: &PhysicsState) -> std::result::Result<(), InvariantError> {
    if state.positions.len() != state.velocities.len() {
        return Err(InvariantError::LengthMismatch {
            positions: state.positions.len(),
            velocities: state.velocities.len(),
        });
    }

    for (i, p) in state.positions.iter().enumerate() {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Err(InvariantError::NonFinite {
                field: "positions",
                index: i,
            });
        }
    }
    for (i, v) in state.velocities.iter().enumerate() {
        if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
            return Err(InvariantError::NonFinite {
                field: "velocities",
                index: i,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gd_energy_monotonic_on_simple_case() {
        let vertices = vec![
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 1.0, 1.0),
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

        let mut prev = f64::MAX;
        for _ in 0..10 {
            let s = solver.step(&mut state, 0.01);
            assert!(s.energy <= prev + 1e-9);
            prev = s.energy;
        }
    }

    #[test]
    fn detects_non_finite() {
        let state = PhysicsState {
            positions: vec![Vector3::new(f64::NAN, 0.0, 0.0)],
            velocities: vec![Vector3::zeros()],
        };
        let err = check_state_finite(&state).unwrap_err();
        assert_eq!(
            err,
            InvariantError::NonFinite {
                field: "positions",
                index: 0
            }
        );
    }
}
