//! Compact extension-challenge Phase 4 proving path.

use std::time::{Duration, Instant};

use basefold_code::foldable::{message_length, FoldableCodeParams};
use basefold_field::traits::BfElement;

use crate::challenge::{
    absorb_base_challenge_config, absorb_extension_challenge_config,
    absorb_extension_quadratic_poly, sample_extension_challenge, ExtensionChallengeField,
};
use crate::commit::{
    build_base_commit_artifacts, build_commit_artifacts, validate_base_commit_artifacts,
    validate_commit_artifacts, BaseFoldPcsBaseCommitArtifacts, BaseFoldPcsCommitArtifacts,
};
use crate::error::BaseFoldPcsError;
use crate::iopp::{
    codeword_length_at_level, collect_query_indices_by_tree, make_query_plan, point_dimension,
    prover_commit_round_base_with_precomputation,
    prover_commit_round_extension_with_precomputation, FoldRoundPrecomputation,
};
use crate::merkle::{ExtensionMerkleTree, MerkleTree};
use crate::proof::{BaseFoldPcsEvalOptions, EvalChallengeMode};
use crate::proof::{BaseFoldPcsEvalProof, ExtensionMerkleMultiproof};
use crate::sumcheck::{BaseSumcheckProver, ExtensionSumcheckProver};
use crate::transcript::{HashTranscript, HashTranscriptConfig, TranscriptFieldElement};

fn make_basefold_transcript() -> HashTranscript {
    HashTranscript::new(HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        ..HashTranscriptConfig::default()
    })
}

fn absorb_public_input<F: BfElement>(
    transcript: &mut HashTranscript,
    commitment: crate::merkle::MerkleRoot,
    point: &[F],
    claimed_y: F,
) {
    transcript.absorb_digest(commitment.as_bytes());
    for value in point {
        transcript.absorb_field_element(*value);
    }
    transcript.absorb_field_element(claimed_y);
}

/// Fine-grained timings for the backend PCS proving path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BaseFoldPcsProveTimings {
    pub validation: Duration,
    pub setup: Duration,
    pub sumcheck: Duration,
    pub commit_rounds: Duration,
    pub merkle_build: Duration,
    pub query_plan: Duration,
    pub multiproof_open: Duration,
}

impl BaseFoldPcsProveTimings {
    /// Returns the sum of recorded phases.
    pub fn total(self) -> Duration {
        self.validation
            + self.setup
            + self.sumcheck
            + self.commit_rounds
            + self.merkle_build
            + self.query_plan
            + self.multiproof_open
    }
}

/// Backend PCS proof together with phase timings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfiledBaseFoldPcsEvalProof<F, E> {
    pub proof: BaseFoldPcsEvalProof<F, E>,
    pub timings: BaseFoldPcsProveTimings,
}

struct BaseCommitArtifactsView<'a, F> {
    root_d: crate::merkle::MerkleRoot,
    pi_d: &'a [F],
    merkle_d: &'a MerkleTree,
    base_eval_table: &'a [F],
    fold_round_precomputation: &'a FoldRoundPrecomputation<F>,
}

/// Proves the compact extension-challenge eval claim from a precommitted top oracle.
pub fn prove_eval_from_committed_top_oracle<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsCommitArtifacts<F, E>,
) -> Result<BaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    prove_eval_from_committed_top_oracle_with_options(
        coefficients,
        point,
        claimed_y,
        num_queries,
        params,
        commit_artifacts,
        BaseFoldPcsEvalOptions::default(),
    )
}

/// Proves an eval claim from a precommitted top oracle using explicit eval options.
pub fn prove_eval_from_committed_top_oracle_with_options<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsCommitArtifacts<F, E>,
    options: BaseFoldPcsEvalOptions,
) -> Result<BaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    Ok(prove_eval_from_committed_top_oracle_with_options_profiled(
        coefficients,
        point,
        claimed_y,
        num_queries,
        params,
        commit_artifacts,
        options,
    )?
    .proof)
}

/// Profiles an eval proof from a precommitted top oracle.
pub fn prove_eval_from_committed_top_oracle_with_options_profiled<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsCommitArtifacts<F, E>,
    options: BaseFoldPcsEvalOptions,
) -> Result<ProfiledBaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let mut timings = BaseFoldPcsProveTimings::default();
    let phase_started = Instant::now();
    let expected_point_dimension = point_dimension(params)?;
    if point.len() != expected_point_dimension {
        return Err(BaseFoldPcsError::InvalidDimension {
            what: "point",
            expected: expected_point_dimension,
            actual: point.len(),
        });
    }
    let expected_message_length = message_length(params)?;
    if coefficients.len() != expected_message_length {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "coefficients",
            expected: expected_message_length,
            actual: coefficients.len(),
        });
    }

    validate_commit_artifacts(
        commit_artifacts,
        codeword_length_at_level(params, params.d())?,
    )?;
    timings.validation += phase_started.elapsed();

    if params.d() == 0 {
        let phase_started = Instant::now();
        let mut proof = BaseFoldPcsEvalProof::default();
        proof
            .commitments
            .roots_by_level
            .push(commit_artifacts.root_d);
        proof.pi0_codeword = commit_artifacts.pi_d.clone();
        timings.setup += phase_started.elapsed();
        return Ok(ProfiledBaseFoldPcsEvalProof { proof, timings });
    }

    match options.challenge_mode {
        EvalChallengeMode::Extension => prove_eval_extension_challenge_profiled(
            point,
            claimed_y,
            num_queries,
            params,
            commit_artifacts,
            timings,
        ),
        EvalChallengeMode::Base => prove_eval_base_challenge_profiled(
            point,
            claimed_y,
            num_queries,
            params,
            BaseCommitArtifactsView {
                root_d: commit_artifacts.root_d,
                pi_d: &commit_artifacts.pi_d,
                merkle_d: &commit_artifacts.merkle_d,
                base_eval_table: &commit_artifacts.base_eval_table,
                fold_round_precomputation: &commit_artifacts.fold_round_precomputation,
            },
            timings,
        ),
    }
}

/// Proves a base-challenge eval claim from base-only precommitted top artifacts.
pub fn prove_eval_base_from_committed_top_oracle<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsBaseCommitArtifacts<F>,
) -> Result<BaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    Ok(prove_eval_base_from_committed_top_oracle_profiled(
        coefficients,
        point,
        claimed_y,
        num_queries,
        params,
        commit_artifacts,
    )?
    .proof)
}

/// Profiles a base-challenge eval proof from base-only precommitted top artifacts.
pub fn prove_eval_base_from_committed_top_oracle_profiled<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsBaseCommitArtifacts<F>,
) -> Result<ProfiledBaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let mut timings = BaseFoldPcsProveTimings::default();
    let phase_started = Instant::now();
    let expected_point_dimension = point_dimension(params)?;
    if point.len() != expected_point_dimension {
        return Err(BaseFoldPcsError::InvalidDimension {
            what: "point",
            expected: expected_point_dimension,
            actual: point.len(),
        });
    }
    let expected_message_length = message_length(params)?;
    if coefficients.len() != expected_message_length {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "coefficients",
            expected: expected_message_length,
            actual: coefficients.len(),
        });
    }

    validate_base_commit_artifacts(
        commit_artifacts,
        codeword_length_at_level(params, params.d())?,
    )?;
    timings.validation += phase_started.elapsed();

    if params.d() == 0 {
        let phase_started = Instant::now();
        let mut proof = BaseFoldPcsEvalProof::default();
        proof
            .commitments
            .roots_by_level
            .push(commit_artifacts.root_d);
        proof.pi0_codeword = commit_artifacts.pi_d.clone();
        timings.setup += phase_started.elapsed();
        return Ok(ProfiledBaseFoldPcsEvalProof { proof, timings });
    }

    prove_eval_base_challenge_profiled(
        point,
        claimed_y,
        num_queries,
        params,
        BaseCommitArtifactsView {
            root_d: commit_artifacts.root_d,
            pi_d: &commit_artifacts.pi_d,
            merkle_d: &commit_artifacts.merkle_d,
            base_eval_table: &commit_artifacts.base_eval_table,
            fold_round_precomputation: &commit_artifacts.fold_round_precomputation,
        },
        timings,
    )
}

fn prove_eval_extension_challenge_profiled<F, E>(
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: &BaseFoldPcsCommitArtifacts<F, E>,
    mut timings: BaseFoldPcsProveTimings,
) -> Result<ProfiledBaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let phase_started = Instant::now();
    let mut proof = BaseFoldPcsEvalProof::default();
    proof
        .commitments
        .roots_by_level
        .push(commit_artifacts.root_d);
    proof.extension.has_extension_payload = true;
    proof.extension.roots_by_level = vec![crate::merkle::MerkleRoot::ZERO; params.d()];
    proof.extension.h_by_level = Vec::with_capacity(params.d());
    proof.extension.r_by_level = vec![E::zero(); params.d()];
    proof.extension.query_multiproofs = vec![ExtensionMerkleMultiproof::default(); params.d()];
    proof.query_multiproofs = Vec::new();

    let mut transcript = make_basefold_transcript();
    absorb_public_input(&mut transcript, commit_artifacts.root_d, point, claimed_y);
    absorb_extension_challenge_config::<F, E>(&mut transcript);

    let mut ext_oracles = vec![Vec::new(); params.d()];
    let mut ext_trees = vec![ExtensionMerkleTree::default(); params.d()];
    let mut sumcheck =
        ExtensionSumcheckProver::<F, E>::new(&commit_artifacts.base_eval_table, point)?;
    timings.setup += phase_started.elapsed();

    let phase_started = Instant::now();
    let h_d = sumcheck.current_polynomial()?;
    proof.extension.h_by_level.resize(params.d(), h_d.clone());
    proof.extension.h_by_level[params.d() - 1] = h_d.clone();
    absorb_extension_quadratic_poly::<F, E>(&mut transcript, &h_d);
    timings.sumcheck += phase_started.elapsed();

    for level in (0..params.d()).rev() {
        let challenge = sample_extension_challenge::<F, E>(&transcript, &format!("r/{level}"))?;
        proof.extension.r_by_level[level] = challenge;
        let upper_oracle = if level + 1 == params.d() {
            &commit_artifacts.extension_lifted_pi_d
        } else {
            &ext_oracles[level + 1]
        };
        let phase_started = Instant::now();
        ext_oracles[level] = prover_commit_round_extension_with_precomputation(
            upper_oracle,
            challenge,
            level,
            params,
            Some(&commit_artifacts.fold_round_precomputation),
        )?;
        timings.commit_rounds += phase_started.elapsed();
        let phase_started = Instant::now();
        ext_trees[level] = ExtensionMerkleTree::build::<F, E>(&ext_oracles[level]);
        proof.extension.roots_by_level[level] = ext_trees[level].root();
        transcript.absorb_digest(proof.extension.roots_by_level[level].as_bytes());
        timings.merkle_build += phase_started.elapsed();

        let phase_started = Instant::now();
        sumcheck.receive_challenge(challenge)?;
        if level > 0 {
            let h_i = sumcheck.current_polynomial()?;
            proof.extension.h_by_level[level - 1] = h_i.clone();
            absorb_extension_quadratic_poly::<F, E>(&mut transcript, &h_i);
        }
        timings.sumcheck += phase_started.elapsed();
    }

    proof.extension.pi0_codeword = ext_oracles[0].clone();
    let phase_started = Instant::now();
    proof.extension.msg0_coeffs = sumcheck.current_monomial_coeffs()?;
    timings.sumcheck += phase_started.elapsed();

    let phase_started = Instant::now();
    let n_last = codeword_length_at_level(params, params.d() - 1)?;
    let query_plans = (0..num_queries)
        .map(|query| {
            let mu = transcript.challenge_index(&format!("mu/{query}"), n_last)?;
            make_query_plan(mu, params)
        })
        .collect::<Result<Vec<_>, _>>()?;
    timings.query_plan += phase_started.elapsed();

    if num_queries > 0 {
        let phase_started = Instant::now();
        let requested_indices_by_tree = collect_query_indices_by_tree(&query_plans, params)?;
        let top_opening = commit_artifacts.merkle_d.open_many(
            &commit_artifacts.pi_d,
            &requested_indices_by_tree[params.d()],
        )?;
        proof.extension.base_top_query_multiproof = top_opening;
        for tree_level in 0..params.d() {
            proof.extension.query_multiproofs[tree_level] = ext_trees[tree_level]
                .open_many::<F, E>(
                    &ext_oracles[tree_level],
                    &requested_indices_by_tree[tree_level],
                )?;
        }
        timings.multiproof_open += phase_started.elapsed();
    }

    Ok(ProfiledBaseFoldPcsEvalProof { proof, timings })
}

fn prove_eval_base_challenge_profiled<F, E>(
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    commit_artifacts: BaseCommitArtifactsView<'_, F>,
    mut timings: BaseFoldPcsProveTimings,
) -> Result<ProfiledBaseFoldPcsEvalProof<F, E>, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let phase_started = Instant::now();
    let mut proof = BaseFoldPcsEvalProof::default();
    proof.commitments.roots_by_level = vec![crate::merkle::MerkleRoot::ZERO; params.d() + 1];
    proof.commitments.roots_by_level[params.d()] = commit_artifacts.root_d;
    proof.h_by_level = Vec::with_capacity(params.d());
    proof.query_multiproofs = vec![crate::proof::MerkleMultiproof::default(); params.d() + 1];

    let mut transcript = make_basefold_transcript();
    absorb_public_input(&mut transcript, commit_artifacts.root_d, point, claimed_y);
    absorb_base_challenge_config(&mut transcript);

    let mut oracles = vec![Vec::new(); params.d() + 1];
    let mut trees = vec![MerkleTree::default(); params.d() + 1];
    oracles[params.d()] = commit_artifacts.pi_d.to_vec();
    trees[params.d()] = commit_artifacts.merkle_d.clone();

    let mut sumcheck = BaseSumcheckProver::new(commit_artifacts.base_eval_table.to_vec(), point)?;
    timings.setup += phase_started.elapsed();
    let phase_started = Instant::now();
    let h_d = sumcheck.current_polynomial()?;
    proof.h_by_level.resize(params.d(), h_d.clone());
    proof.h_by_level[params.d() - 1] = h_d.clone();
    transcript.absorb_field_element(h_d.a0);
    transcript.absorb_field_element(h_d.a1);
    transcript.absorb_field_element(h_d.a2);
    timings.sumcheck += phase_started.elapsed();

    for level in (0..params.d()).rev() {
        let challenge = transcript.challenge_field_element::<F>(&format!("r/{level}"));
        let phase_started = Instant::now();
        oracles[level] = prover_commit_round_base_with_precomputation(
            &oracles[level + 1],
            challenge,
            level,
            params,
            Some(commit_artifacts.fold_round_precomputation),
        )?;
        timings.commit_rounds += phase_started.elapsed();
        let phase_started = Instant::now();
        trees[level] = MerkleTree::build(&oracles[level]);
        proof.commitments.roots_by_level[level] = trees[level].root();
        transcript.absorb_digest(proof.commitments.roots_by_level[level].as_bytes());
        timings.merkle_build += phase_started.elapsed();

        let phase_started = Instant::now();
        sumcheck.receive_challenge(challenge)?;
        if level > 0 {
            let h_i = sumcheck.current_polynomial()?;
            proof.h_by_level[level - 1] = h_i.clone();
            transcript.absorb_field_element(h_i.a0);
            transcript.absorb_field_element(h_i.a1);
            transcript.absorb_field_element(h_i.a2);
        }
        timings.sumcheck += phase_started.elapsed();
    }

    proof.pi0_codeword = oracles[0].clone();

    let phase_started = Instant::now();
    let n_last = codeword_length_at_level(params, params.d() - 1)?;
    let query_plans = (0..num_queries)
        .map(|query| {
            let mu = transcript.challenge_index(&format!("mu/{query}"), n_last)?;
            make_query_plan(mu, params)
        })
        .collect::<Result<Vec<_>, _>>()?;
    timings.query_plan += phase_started.elapsed();

    if num_queries > 0 {
        let phase_started = Instant::now();
        let requested_indices_by_tree = collect_query_indices_by_tree(&query_plans, params)?;
        for tree_level in 0..=params.d() {
            proof.query_multiproofs[tree_level] = trees[tree_level]
                .open_many(&oracles[tree_level], &requested_indices_by_tree[tree_level])?;
        }
        timings.multiproof_open += phase_started.elapsed();
    }

    Ok(ProfiledBaseFoldPcsEvalProof { proof, timings })
}

/// Builds the top commit and then proves the compact extension-challenge eval claim.
pub fn prove_eval<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
) -> Result<(crate::merkle::MerkleRoot, BaseFoldPcsEvalProof<F, E>), BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let commit_artifacts = build_commit_artifacts::<F, E>(coefficients, params)?;
    let proof = prove_eval_from_committed_top_oracle(
        coefficients,
        point,
        claimed_y,
        num_queries,
        params,
        &commit_artifacts,
    )?;
    Ok((commit_artifacts.root_d, proof))
}

/// Builds the top commit and proves an eval claim using explicit eval options.
pub fn prove_eval_with_options<F, E>(
    coefficients: &[F],
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    params: &FoldableCodeParams<F>,
    options: BaseFoldPcsEvalOptions,
) -> Result<(crate::merkle::MerkleRoot, BaseFoldPcsEvalProof<F, E>), BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    match options.challenge_mode {
        EvalChallengeMode::Extension => {
            let commit_artifacts = build_commit_artifacts::<F, E>(coefficients, params)?;
            let proof = prove_eval_from_committed_top_oracle_with_options(
                coefficients,
                point,
                claimed_y,
                num_queries,
                params,
                &commit_artifacts,
                options,
            )?;
            Ok((commit_artifacts.root_d, proof))
        }
        EvalChallengeMode::Base => {
            let commit_artifacts = build_base_commit_artifacts::<F>(coefficients, params)?;
            let proof = prove_eval_base_from_committed_top_oracle::<F, E>(
                coefficients,
                point,
                claimed_y,
                num_queries,
                params,
                &commit_artifacts,
            )?;
            Ok((commit_artifacts.root_d, proof))
        }
    }
}
