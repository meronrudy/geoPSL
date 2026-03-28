use crate::deterministic::{canonical_desc_order_key, canonicalize_score};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum LegalityPredicateCode {
    NonFiniteScore,
    IllegalGeometry,
    ConflictFiltered,
    DegenerateExactZero,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToleranceConfig {
    pub eps_signed_volume: f64,
    pub eps_convexity: f64,
    pub eps_manifold: f64,
}

impl Default for ToleranceConfig {
    fn default() -> Self {
        Self {
            eps_signed_volume: 1e-12,
            eps_convexity: 1e-12,
            eps_manifold: 1e-12,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LegalityReport {
    pub is_legal: bool,
    pub raw_metrics: HashMap<String, f64>,
    pub thresholds: ToleranceConfig,
    pub failed_predicates: Vec<LegalityPredicateCode>,
    pub tolerance_snapshot: ToleranceConfig,
    pub witness_elements: Vec<u64>,
}

impl Default for LegalityReport {
    fn default() -> Self {
        Self {
            is_legal: true,
            raw_metrics: HashMap::new(),
            thresholds: ToleranceConfig::default(),
            failed_predicates: Vec::new(),
            tolerance_snapshot: ToleranceConfig::default(),
            witness_elements: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MoveCandidate {
    pub candidate_id: u64,
    pub deterministic_rank: u64,
    pub score: f64,
    pub conflict_keys: BTreeSet<u64>,
    pub legality: LegalityReport,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GreedyKConfig {
    pub k: usize,
    pub per_component: bool,
    pub experimental_repair: bool,
}

impl Default for GreedyKConfig {
    fn default() -> Self {
        Self {
            k: 8,
            per_component: true,
            experimental_repair: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CandidateExclusion {
    pub candidate_id: u64,
    pub code: LegalityPredicateCode,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SelectionResult {
    pub accepted_candidate_ids: Vec<u64>,
    pub proposed_move_count: usize,
    pub accepted_move_count: usize,
    pub repaired_away_move_count: usize,
    pub excluded: Vec<CandidateExclusion>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SelectionError {
    #[error("E_GK_REPAIR_NONZERO")]
    GreedyRepairNonZero,
}

pub fn select_greedy_k(
    candidates: &[MoveCandidate],
    cfg: &GreedyKConfig,
) -> Result<SelectionResult> {
    let mut excluded = Vec::new();
    let mut legal = Vec::new();

    for candidate in candidates {
        if let Err(_) = canonicalize_score(candidate.score) {
            excluded.push(CandidateExclusion {
                candidate_id: candidate.candidate_id,
                code: LegalityPredicateCode::NonFiniteScore,
            });
            continue;
        }

        if !candidate.legality.is_legal {
            let code = candidate
                .legality
                .failed_predicates
                .first()
                .cloned()
                .unwrap_or(LegalityPredicateCode::IllegalGeometry);
            excluded.push(CandidateExclusion {
                candidate_id: candidate.candidate_id,
                code,
            });
            continue;
        }

        let mut c = candidate.clone();
        c.score = canonicalize_score(c.score)?;
        legal.push(c);
    }

    legal.sort_by_key(|c| c.candidate_id);

    if cfg.k == 0 {
        return Ok(SelectionResult {
            accepted_candidate_ids: Vec::new(),
            proposed_move_count: legal.len(),
            accepted_move_count: 0,
            repaired_away_move_count: 0,
            excluded,
        });
    }

    let components = if cfg.per_component {
        connected_components(&legal)
    } else {
        vec![legal.iter().map(|c| c.candidate_id).collect()]
    };

    let candidate_by_id: HashMap<u64, MoveCandidate> =
        legal.iter().cloned().map(|c| (c.candidate_id, c)).collect();

    let mut accepted = Vec::new();
    let mut used_conflicts: BTreeSet<u64> = BTreeSet::new();

    for component in components {
        let mut local: Vec<MoveCandidate> = component
            .iter()
            .filter_map(|id| candidate_by_id.get(id).cloned())
            .collect();

        local.sort_by(|a, b| {
            let ka = canonical_desc_order_key(a.score).expect("score already finite");
            let kb = canonical_desc_order_key(b.score).expect("score already finite");
            ka.cmp(&kb).then(a.candidate_id.cmp(&b.candidate_id))
        });

        for candidate in local {
            if accepted.len() == cfg.k {
                break;
            }

            if candidate
                .conflict_keys
                .iter()
                .any(|key| used_conflicts.contains(key))
            {
                excluded.push(CandidateExclusion {
                    candidate_id: candidate.candidate_id,
                    code: LegalityPredicateCode::ConflictFiltered,
                });
                continue;
            }

            used_conflicts.extend(candidate.conflict_keys.iter().copied());
            accepted.push(candidate.candidate_id);
        }

        if accepted.len() == cfg.k {
            break;
        }
    }

    let repaired_away_move_count = 0;
    if !cfg.experimental_repair && repaired_away_move_count != 0 {
        return Err(anyhow!(SelectionError::GreedyRepairNonZero));
    }

    Ok(SelectionResult {
        proposed_move_count: legal.len(),
        accepted_move_count: accepted.len(),
        accepted_candidate_ids: accepted,
        repaired_away_move_count,
        excluded,
    })
}

fn connected_components(candidates: &[MoveCandidate]) -> Vec<Vec<u64>> {
    let ids: Vec<u64> = candidates.iter().map(|c| c.candidate_id).collect();
    let mut adj: HashMap<u64, Vec<u64>> = HashMap::new();

    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let a = &candidates[i];
            let b = &candidates[j];
            if !a.conflict_keys.is_disjoint(&b.conflict_keys) {
                adj.entry(a.candidate_id).or_default().push(b.candidate_id);
                adj.entry(b.candidate_id).or_default().push(a.candidate_id);
            }
        }
    }

    let mut visited = HashSet::new();
    let mut components = Vec::new();

    for root in ids {
        if visited.contains(&root) {
            continue;
        }

        let mut queue = VecDeque::new();
        let mut comp = Vec::new();

        visited.insert(root);
        queue.push_back(root);

        while let Some(node) = queue.pop_front() {
            comp.push(node);
            let mut neighbors = adj.get(&node).cloned().unwrap_or_default();
            neighbors.sort_unstable();
            for n in neighbors {
                if visited.insert(n) {
                    queue.push_back(n);
                }
            }
        }

        comp.sort_unstable();
        components.push(comp);
    }

    components
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legal_candidate(id: u64, score: f64, conflicts: &[u64]) -> MoveCandidate {
        MoveCandidate {
            candidate_id: id,
            deterministic_rank: id,
            score,
            conflict_keys: conflicts.iter().copied().collect(),
            legality: LegalityReport::default(),
        }
    }

    #[test]
    fn greedy_k_is_global_across_components() {
        let cands = vec![
            legal_candidate(1, 5.0, &[1]),
            legal_candidate(2, 4.0, &[1]),
            legal_candidate(3, 3.0, &[3]),
            legal_candidate(4, 2.0, &[3]),
        ];

        let out = select_greedy_k(
            &cands,
            &GreedyKConfig {
                k: 1,
                per_component: true,
                experimental_repair: false,
            },
        )
        .unwrap();

        assert_eq!(out.accepted_candidate_ids.len(), 1);
    }

    #[test]
    fn k_zero_returns_empty_without_error() {
        let cands = vec![legal_candidate(1, 1.0, &[1])];
        let out = select_greedy_k(
            &cands,
            &GreedyKConfig {
                k: 0,
                per_component: true,
                experimental_repair: false,
            },
        )
        .unwrap();
        assert!(out.accepted_candidate_ids.is_empty());
    }

    #[test]
    fn non_finite_score_is_excluded() {
        let mut bad = legal_candidate(7, f64::NAN, &[]);
        bad.legality.is_legal = true;
        let out = select_greedy_k(&[bad], &GreedyKConfig::default()).unwrap();
        assert_eq!(out.excluded.len(), 1);
        assert_eq!(out.excluded[0].code, LegalityPredicateCode::NonFiniteScore);
    }

    #[test]
    fn score_ordering_normalizes_negative_zero_and_ties_by_id() {
        let cands = vec![legal_candidate(10, -0.0, &[]), legal_candidate(9, 0.0, &[])];
        let out = select_greedy_k(
            &cands,
            &GreedyKConfig {
                k: 2,
                per_component: false,
                experimental_repair: false,
            },
        )
        .unwrap();

        assert_eq!(out.accepted_candidate_ids, vec![9, 10]);
    }

    #[test]
    fn deterministic_rerun_same_output_order() {
        let cands = vec![
            legal_candidate(3, 0.4, &[1]),
            legal_candidate(2, 0.9, &[2]),
            legal_candidate(1, 0.9, &[3]),
        ];

        let cfg = GreedyKConfig {
            k: 2,
            per_component: true,
            experimental_repair: false,
        };

        let a = select_greedy_k(&cands, &cfg).unwrap();
        let b = select_greedy_k(&cands, &cfg).unwrap();
        assert_eq!(a.accepted_candidate_ids, b.accepted_candidate_ids);
        assert_eq!(a.accepted_candidate_ids, vec![1, 2]);
    }

    #[test]
    fn greedy_mode_repair_count_stays_zero() {
        let cands = vec![legal_candidate(1, 1.0, &[])];
        let out = select_greedy_k(
            &cands,
            &GreedyKConfig {
                k: 1,
                per_component: true,
                experimental_repair: false,
            },
        )
        .unwrap();
        assert_eq!(out.repaired_away_move_count, 0);
    }
}
