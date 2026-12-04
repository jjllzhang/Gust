//! Commit-artifact construction for the compact Phase 4 path.

use std::sync::Arc;

use basefold_code::foldable::{
    codeword_length, encode_foldable, message_length, FoldableCodeParams,
};
use basefold_field::traits::BfElement;

use crate::challenge::{lift_base_slice, ExtensionChallengeField};
use crate::error::BaseFoldPcsError;
use crate::iopp::{
    build_fold_round_precomputation, validate_fold_round_precomputation, FoldRoundPrecomputation,
};
use crate::merkle::{MerkleRoot, MerkleTree};
use crate::multilinear::boolean_eval_table_from_monomial_coeffs;

/// Reusable top-level commit artifacts for base-challenge Phase 4 proofs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseFoldPcsBaseCommitArtifacts<F> {
    pub pi_d: Vec<F>,
    pub merkle_d: MerkleTree,
    pub root_d: MerkleRoot,
    pub base_eval_table: Vec<F>,
    pub fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
}

/// Reusable top-level commit artifacts for extension-challenge Phase 4 proofs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseFoldPcsCommitArtifacts<F, E> {
    pub pi_d: Vec<F>,
    pub merkle_d: MerkleTree,
    pub root_d: MerkleRoot,
    pub base_eval_table: Vec<F>,
    pub fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
    pub extension_lifted_pi_d: Vec<E>,
}

/// Builds the base top-level commit artifacts used by base-challenge proving.
pub fn build_base_commit_artifacts<F>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<BaseFoldPcsBaseCommitArtifacts<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    let fold_round_precomputation = Arc::new(build_fold_round_precomputation(params)?);
    build_base_commit_artifacts_with_precomputation(coefficients, params, fold_round_precomputation)
}

/// Builds base commit artifacts with a caller-prepared fold-round cache.
pub fn build_base_commit_artifacts_with_precomputation<F>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
) -> Result<BaseFoldPcsBaseCommitArtifacts<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    validate_message_length(coefficients, params)?;
    validate_fold_round_precomputation(params, &fold_round_precomputation)?;

    let pi_d = encode_foldable(coefficients, params)?;
    let merkle_d = MerkleTree::build(&pi_d);
    let root_d = merkle_d.root();
    let base_eval_table = boolean_eval_table_from_monomial_coeffs(coefficients)?;

    Ok(BaseFoldPcsBaseCommitArtifacts {
        pi_d,
        merkle_d,
        root_d,
        base_eval_table,
        fold_round_precomputation,
    })
}

/// Builds the top-level commit artifacts used by `prove_eval_from_committed_top_oracle`.
pub fn build_commit_artifacts<F, E>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    extend_base_commit_artifacts(build_base_commit_artifacts(coefficients, params)?)
}

/// Builds extension-capable commit artifacts with a caller-prepared fold-round cache.
pub fn build_commit_artifacts_with_precomputation<F, E>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    extend_base_commit_artifacts(build_base_commit_artifacts_with_precomputation(
        coefficients,
        params,
        fold_round_precomputation,
    )?)
}

/// Builds reusable base commit artifacts from an already measured top oracle commitment.
pub fn build_base_commit_artifacts_from_top_oracle<F>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    pi_d: Vec<F>,
    merkle_d: MerkleTree,
) -> Result<BaseFoldPcsBaseCommitArtifacts<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    let fold_round_precomputation = Arc::new(build_fold_round_precomputation(params)?);
    build_base_commit_artifacts_from_top_oracle_with_precomputation(
        coefficients,
        params,
        pi_d,
        merkle_d,
        fold_round_precomputation,
    )
}

/// Builds base artifacts from a top oracle with a caller-prepared fold-round cache.
pub fn build_base_commit_artifacts_from_top_oracle_with_precomputation<F>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    pi_d: Vec<F>,
    merkle_d: MerkleTree,
    fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
) -> Result<BaseFoldPcsBaseCommitArtifacts<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    validate_message_length(coefficients, params)?;
    validate_top_oracle(params, &pi_d, &merkle_d)?;
    validate_fold_round_precomputation(params, &fold_round_precomputation)?;

    let root_d = merkle_d.root();
    let base_eval_table = boolean_eval_table_from_monomial_coeffs(coefficients)?;

    Ok(BaseFoldPcsBaseCommitArtifacts {
        pi_d,
        merkle_d,
        root_d,
        base_eval_table,
        fold_round_precomputation,
    })
}

fn extend_base_commit_artifacts<F, E>(
    base_artifacts: BaseFoldPcsBaseCommitArtifacts<F>,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let extension_lifted_pi_d = lift_base_slice::<F, E>(&base_artifacts.pi_d);

    Ok(BaseFoldPcsCommitArtifacts {
        pi_d: base_artifacts.pi_d,
        merkle_d: base_artifacts.merkle_d,
        root_d: base_artifacts.root_d,
        base_eval_table: base_artifacts.base_eval_table,
        fold_round_precomputation: base_artifacts.fold_round_precomputation,
        extension_lifted_pi_d,
    })
}

/// Builds reusable commit artifacts from an already measured top oracle commitment.
pub fn build_commit_artifacts_from_top_oracle<F, E>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    pi_d: Vec<F>,
    merkle_d: MerkleTree,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    extend_base_commit_artifacts(build_base_commit_artifacts_from_top_oracle(
        coefficients,
        params,
        pi_d,
        merkle_d,
    )?)
}

/// Builds extension-capable artifacts from a top oracle with a prepared cache.
pub fn build_commit_artifacts_from_top_oracle_with_precomputation<F, E>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
    pi_d: Vec<F>,
    merkle_d: MerkleTree,
    fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    extend_base_commit_artifacts(
        build_base_commit_artifacts_from_top_oracle_with_precomputation(
            coefficients,
            params,
            pi_d,
            merkle_d,
            fold_round_precomputation,
        )?,
    )
}

/// Encodes native monomial coefficients and commits the top oracle.
///
/// Retains the codeword and tree for benchmark Commit/Open phase separation.
/// This does not construct the Boolean evaluation table or lift into the
/// challenge extension.
pub fn commit_top_oracle<F: BfElement>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<(Vec<F>, MerkleTree), BaseFoldPcsError> {
    validate_message_length(coefficients, params)?;
    let pi_d = encode_foldable(coefficients, params)?;
    let merkle_d = MerkleTree::build(&pi_d);
    Ok((pi_d, merkle_d))
}

/// Builds native opening artifacts from the retained top oracle and setup cache.
///
/// For benchmark Open, the caller supplies the owned Boolean evaluation table
/// (in native low-bit order) of the very same polynomial committed in `pi_d`.
/// Only dimensions are checked here; this path does not transform representations
/// or re-encode the witness. The extension lift is part of Open.
pub fn build_commit_artifacts_from_top_oracle_with_evaluations<F, E>(
    params: &FoldableCodeParams<F>,
    pi_d: Vec<F>,
    merkle_d: MerkleTree,
    base_eval_table: Vec<F>,
    fold_round_precomputation: Arc<FoldRoundPrecomputation<F>>,
) -> Result<BaseFoldPcsCommitArtifacts<F, E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let expected = message_length(params)?;
    if base_eval_table.len() != expected {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "Boolean evaluation table",
            expected,
            actual: base_eval_table.len(),
        });
    }
    validate_top_oracle(params, &pi_d, &merkle_d)?;
    validate_fold_round_precomputation(params, &fold_round_precomputation)?;

    extend_base_commit_artifacts(BaseFoldPcsBaseCommitArtifacts {
        pi_d,
        root_d: merkle_d.root(),
        merkle_d,
        base_eval_table,
        fold_round_precomputation,
    })
}

/// Commits one multilinear witness into the top-level Merkle root.
pub fn commit<F: BfElement>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<MerkleRoot, BaseFoldPcsError> {
    let (_, merkle_d) = commit_top_oracle(coefficients, params)?;
    Ok(merkle_d.root())
}

/// Validates that the reusable top commitment matches the claimed witness length.
pub fn validate_commit_artifacts<F, E>(
    artifacts: &BaseFoldPcsCommitArtifacts<F, E>,
    expected_length: usize,
) -> Result<(), BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    validate_top_commitment(
        artifacts.pi_d.len(),
        artifacts.merkle_d.root(),
        artifacts.root_d,
        expected_length,
    )
}

/// Validates that the reusable base top commitment matches the claimed witness length.
pub fn validate_base_commit_artifacts<F>(
    artifacts: &BaseFoldPcsBaseCommitArtifacts<F>,
    expected_length: usize,
) -> Result<(), BaseFoldPcsError>
where
    F: BfElement,
{
    validate_top_commitment(
        artifacts.pi_d.len(),
        artifacts.merkle_d.root(),
        artifacts.root_d,
        expected_length,
    )
}

fn validate_message_length<F>(
    coefficients: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<(), BaseFoldPcsError>
where
    F: BfElement,
{
    let expected_message_length = message_length(params)?;
    if coefficients.len() != expected_message_length {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "coefficients",
            expected: expected_message_length,
            actual: coefficients.len(),
        });
    }
    Ok(())
}

fn validate_top_oracle<F>(
    params: &FoldableCodeParams<F>,
    pi_d: &[F],
    merkle_d: &MerkleTree,
) -> Result<(), BaseFoldPcsError>
where
    F: BfElement,
{
    let expected_codeword_length = codeword_length(params)?;
    if pi_d.len() != expected_codeword_length {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "top oracle",
            expected: expected_codeword_length,
            actual: pi_d.len(),
        });
    }
    if merkle_d.leaf_count() != expected_codeword_length {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "top merkle tree",
            expected: expected_codeword_length,
            actual: merkle_d.leaf_count(),
        });
    }
    Ok(())
}

fn validate_top_commitment(
    actual_length: usize,
    actual_root: MerkleRoot,
    expected_root: MerkleRoot,
    expected_length: usize,
) -> Result<(), BaseFoldPcsError> {
    if actual_length != expected_length {
        return Err(BaseFoldPcsError::InvalidCommitArtifacts {
            message: "commit artifacts top oracle has wrong length",
        });
    }
    if actual_root != expected_root {
        return Err(BaseFoldPcsError::InvalidCommitArtifacts {
            message: "commit artifacts merkle root mismatch",
        });
    }
    Ok(())
}
