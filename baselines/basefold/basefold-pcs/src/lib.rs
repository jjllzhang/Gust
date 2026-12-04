//! BaseFold PCS commit/prove/verify components for finite-field and
//! Galois-ring single-point evaluation targets.

pub mod challenge;
pub mod commit;
pub mod error;
pub mod iopp;
pub mod merkle;
pub mod multilinear;
pub mod proof;
pub mod proof_size;
pub mod prove;
pub mod sumcheck;
pub mod transcript;
pub mod verify;

pub use commit::{
    build_base_commit_artifacts, build_base_commit_artifacts_from_top_oracle,
    build_base_commit_artifacts_from_top_oracle_with_precomputation,
    build_base_commit_artifacts_with_precomputation, build_commit_artifacts,
    build_commit_artifacts_from_top_oracle,
    build_commit_artifacts_from_top_oracle_with_evaluations,
    build_commit_artifacts_from_top_oracle_with_precomputation,
    build_commit_artifacts_with_precomputation, commit, commit_top_oracle,
    BaseFoldPcsBaseCommitArtifacts, BaseFoldPcsCommitArtifacts,
};
pub use error::BaseFoldPcsError;
pub use proof::{BaseFoldPcsEvalOptions, EvalChallengeMode};
pub use prove::{
    prove_eval, prove_eval_base_from_committed_top_oracle,
    prove_eval_base_from_committed_top_oracle_profiled, prove_eval_from_committed_top_oracle,
    prove_eval_from_committed_top_oracle_with_options,
    prove_eval_from_committed_top_oracle_with_options_profiled, prove_eval_with_options,
    BaseFoldPcsProveTimings, ProfiledBaseFoldPcsEvalProof,
};
pub use verify::{verify_eval, verify_eval_with_options};

/// Reports the current implementation milestone for this crate.
pub fn status() -> &'static str {
    "finite-field-and-galois-ring-basefold-pcs-accepted"
}

/// Returns lower-layer statuses for integration checks.
pub fn dependency_statuses() -> (&'static str, &'static str) {
    (basefold_field::status(), basefold_code::status())
}
