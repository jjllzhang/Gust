//! Compact extension-challenge Phase 4 verification path.

use std::collections::HashMap;

use basefold_code::foldable::FoldableCodeParams;
use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::challenge::{
    absorb_base_challenge_config, absorb_extension_challenge_config,
    absorb_extension_quadratic_poly, sample_extension_challenge, ExtensionChallengeField,
};
use crate::error::BaseFoldPcsError;
use crate::iopp::{
    codeword_length_at_level, collect_query_indices_by_tree, kappa, make_query_plan,
    point_dimension,
};
use crate::merkle::{
    verify_extension_multiproof, verify_multiproof, ExtensionMerkleTree, MerkleRoot,
};
use crate::proof::{BaseFoldPcsEvalOptions, EvalChallengeMode};
use crate::proof::{BaseFoldPcsEvalProof, ExtensionMerkleMultiproof, MerkleMultiproof};
use crate::sumcheck::{
    check_base_sumcheck_relations, check_extension_sumcheck_relations,
    eval_extension_quadratic_poly,
};
use crate::transcript::{HashTranscript, HashTranscriptConfig, TranscriptFieldElement};

const VERIFY_QUERY_PARALLEL_THRESHOLD: usize = 2;

fn should_parallelize_query_verification(num_queries: usize) -> bool {
    num_queries >= VERIFY_QUERY_PARALLEL_THRESHOLD && rayon::current_num_threads() >= 2
}

fn make_basefold_transcript() -> HashTranscript {
    HashTranscript::new(HashTranscriptConfig {
        domain_separator: "BaseFoldPCS/v1".to_owned(),
        ..HashTranscriptConfig::default()
    })
}

fn absorb_public_input<F: BfElement>(
    transcript: &mut HashTranscript,
    commitment: MerkleRoot,
    point: &[F],
    claimed_y: F,
) {
    transcript.absorb_digest(commitment.as_bytes());
    for value in point {
        transcript.absorb_field_element(*value);
    }
    transcript.absorb_field_element(claimed_y);
}

fn encode_c0_extension<F, E>(
    msg0_coeffs: &[E],
    params: &FoldableCodeParams<F>,
) -> Result<Vec<E>, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    if msg0_coeffs.len() != params.k0() {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "msg0_coeffs",
            expected: params.k0(),
            actual: msg0_coeffs.len(),
        });
    }

    let n0 = codeword_length_at_level(params, 0)?;
    let mut out = vec![E::zero(); n0];
    params.encode_g0_block(msg0_coeffs, &mut out, E::mul_base);
    Ok(out)
}

fn encode_c0_base<F>(
    msg0_coeffs: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<Vec<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    if msg0_coeffs.len() != params.k0() {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "msg0_coeffs",
            expected: params.k0(),
            actual: msg0_coeffs.len(),
        });
    }

    let n0 = codeword_length_at_level(params, 0)?;
    let mut out = vec![F::zero(); n0];
    params.encode_g0_block(msg0_coeffs, &mut out, |x, y| x * y);
    Ok(out)
}

fn decode_c0_base<F>(
    pi0_codeword: &[F],
    params: &FoldableCodeParams<F>,
) -> Result<Option<Vec<F>>, BaseFoldPcsError>
where
    F: BfElement,
{
    let n0 = codeword_length_at_level(params, 0)?;
    if pi0_codeword.len() != n0 {
        return Ok(None);
    }

    let mut rows = (0..n0)
        .map(|column| {
            let mut row = Vec::with_capacity(params.k0() + 1);
            for variable in 0..params.k0() {
                row.push(params.g0()[variable][column]);
            }
            row.push(pi0_codeword[column]);
            row
        })
        .collect::<Vec<_>>();

    let mut pivot_columns = Vec::with_capacity(params.k0());
    let mut pivot_row = 0;
    for column in 0..params.k0() {
        let Some(selected_row) = (pivot_row..n0).find(|&row| rows[row][column].is_unit()) else {
            continue;
        };
        rows.swap(pivot_row, selected_row);
        let inverse = rows[pivot_row][column].inverse_unit().ok_or(
            BaseFoldPcsError::NonInvertibleDenominator {
                level: 0,
                index: column,
            },
        )?;
        for entry in &mut rows[pivot_row][column..=params.k0()] {
            *entry = *entry * inverse;
        }
        for row in 0..n0 {
            if row == pivot_row {
                continue;
            }
            let factor = rows[row][column];
            if factor.is_zero() {
                continue;
            }
            let pivot_tail = rows[pivot_row][column..=params.k0()].to_vec();
            for (entry, pivot_entry) in rows[row][column..=params.k0()]
                .iter_mut()
                .zip(pivot_tail.iter().copied())
            {
                *entry = *entry - (factor * pivot_entry);
            }
        }
        pivot_columns.push(column);
        pivot_row += 1;
        if pivot_row == n0 {
            break;
        }
    }

    for row in rows.iter().take(n0).skip(pivot_row) {
        if row[..params.k0()]
            .iter()
            .copied()
            .all(|entry| entry.is_zero())
            && !row[params.k0()].is_zero()
        {
            return Ok(None);
        }
    }
    if pivot_columns.len() != params.k0() {
        return Ok(None);
    }

    let mut msg0 = vec![F::zero(); params.k0()];
    for (row, column) in pivot_columns.into_iter().enumerate() {
        msg0[column] = rows[row][params.k0()];
    }

    if encode_c0_base(&msg0, params)? == pi0_codeword {
        Ok(Some(msg0))
    } else {
        Ok(None)
    }
}

fn eval_extension_multilinear_monomial_coeffs<F, E>(
    coefficients: &[E],
    point: &[F],
) -> Result<E, BaseFoldPcsError>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let dimension =
        crate::multilinear::log2_exact_power_of_two(coefficients.len(), "coefficients")?;
    if point.len() != dimension {
        return Err(BaseFoldPcsError::InvalidDimension {
            what: "residual point",
            expected: dimension,
            actual: point.len(),
        });
    }

    let mut current = coefficients.to_vec();
    for variable in (0..dimension).rev() {
        let half = current.len() / 2;
        let point_value = E::lift_base(point[variable]);
        let next = (0..half)
            .map(|index| current[index] + (current[index + half] * point_value))
            .collect();
        current = next;
    }
    Ok(current[0])
}

fn prefix_cache(indices: &[usize]) -> Option<HashMap<usize, usize>> {
    let mut positions = HashMap::with_capacity(indices.len());
    for (position, index) in indices.iter().copied().enumerate() {
        if positions.insert(index, position).is_some() {
            return None;
        }
    }
    Some(positions)
}

fn find_base_value<'a, F: BfElement>(
    cache: &'a HashMap<usize, usize>,
    proof: &'a MerkleMultiproof<F>,
    index: usize,
) -> Option<&'a F> {
    cache
        .get(&index)
        .and_then(|position| proof.values.get(*position))
}

fn find_extension_value<'a, E: BfElement>(
    cache: &'a HashMap<usize, usize>,
    proof: &'a ExtensionMerkleMultiproof<E>,
    index: usize,
) -> Option<&'a E> {
    cache
        .get(&index)
        .and_then(|position| proof.values.get(*position))
}

fn codeword_lengths_by_level<F: BfElement>(
    params: &FoldableCodeParams<F>,
) -> Result<Vec<usize>, BaseFoldPcsError> {
    (0..=params.d())
        .map(|level| codeword_length_at_level(params, level))
        .collect()
}

#[derive(Debug)]
enum BaseVerifierInvDenoms<F> {
    Uniform(F),
    Queried(HashMap<usize, F>),
}

impl<F: Copy> BaseVerifierInvDenoms<F> {
    fn get(&self, index: usize) -> Option<F> {
        match self {
            Self::Uniform(inv_denom) => Some(*inv_denom),
            Self::Queried(inv_denoms) => inv_denoms.get(&index).copied(),
        }
    }
}

fn build_base_verifier_inv_denoms<F: BfElement>(
    params: &FoldableCodeParams<F>,
    query_plans: &[crate::iopp::IoppQueryPlan],
) -> Result<Vec<BaseVerifierInvDenoms<F>>, BaseFoldPcsError> {
    let zeta_minus_one = params.zeta() - F::one();
    let level_results = (0..params.d())
        .into_par_iter()
        .map(|level| {
            build_base_verifier_level_inv_denoms(params, query_plans, level, zeta_minus_one)
        })
        .collect::<Vec<_>>();
    level_results.into_iter().collect()
}

fn build_base_verifier_level_inv_denoms<F: BfElement>(
    params: &FoldableCodeParams<F>,
    query_plans: &[crate::iopp::IoppQueryPlan],
    level: usize,
    zeta_minus_one: F,
) -> Result<BaseVerifierInvDenoms<F>, BaseFoldPcsError> {
    let expected = codeword_length_at_level(params, level)?;
    let twist = &params.diag_t()[level];
    if twist.len() != expected {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "diag_t level",
            expected,
            actual: twist.len(),
        });
    }

    let mut queried = query_plans
        .iter()
        .map(|plan| {
            plan.mu_by_level
                .get(level)
                .copied()
                .ok_or(BaseFoldPcsError::InvalidLength {
                    what: "query plan levels",
                    expected: params.d(),
                    actual: plan.mu_by_level.len(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    queried.sort_unstable();
    queried.dedup();

    if queried.is_empty() {
        return Ok(BaseVerifierInvDenoms::Queried(HashMap::new()));
    }

    let mut denominators = queried
        .iter()
        .copied()
        .map(|index| {
            twist
                .get(index)
                .copied()
                .map(|twist_value| zeta_minus_one * twist_value)
                .ok_or(BaseFoldPcsError::InvalidLength {
                    what: "query fold index",
                    expected,
                    actual: index,
                })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let first_denom = denominators[0];
    if denominators
        .iter()
        .skip(1)
        .copied()
        .all(|denom| denom == first_denom)
    {
        let inv_denom =
            first_denom
                .inverse_unit()
                .ok_or(BaseFoldPcsError::NonInvertibleDenominator {
                    level,
                    index: queried[0],
                })?;
        return Ok(BaseVerifierInvDenoms::Uniform(inv_denom));
    }

    if let Err(offset) = crate::iopp::batch_invert_units_in_place(&mut denominators) {
        return Err(BaseFoldPcsError::NonInvertibleDenominator {
            level,
            index: queried[offset],
        });
    }
    Ok(BaseVerifierInvDenoms::Queried(
        queried.into_iter().zip(denominators).collect(),
    ))
}

fn compact_root_count_matches(
    commitment: MerkleRoot,
    proof: &BaseFoldPcsEvalProof<impl BfElement, impl BfElement>,
    depth: usize,
) -> bool {
    match proof.commitments.roots_by_level.len() {
        0 => false,
        1 => proof.commitments.roots_by_level[0] == commitment,
        count if count == depth + 1 => proof.commitments.roots_by_level[depth] == commitment,
        _ => false,
    }
}

/// Verifies the compact extension-challenge eval proof.
pub fn verify_eval<F, E>(
    commitment: MerkleRoot,
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    proof: &BaseFoldPcsEvalProof<F, E>,
    params: &FoldableCodeParams<F>,
) -> Result<bool, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    verify_eval_with_options(
        commitment,
        point,
        claimed_y,
        num_queries,
        proof,
        params,
        BaseFoldPcsEvalOptions::default(),
    )
}

/// Verifies an eval proof using explicit eval options.
pub fn verify_eval_with_options<F, E>(
    commitment: MerkleRoot,
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    proof: &BaseFoldPcsEvalProof<F, E>,
    params: &FoldableCodeParams<F>,
    options: BaseFoldPcsEvalOptions,
) -> Result<bool, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    let kappa = kappa(params)?;
    let expected_point_dimension = point_dimension(params)?;
    if point.len() != expected_point_dimension {
        return Err(BaseFoldPcsError::InvalidDimension {
            what: "point",
            expected: expected_point_dimension,
            actual: point.len(),
        });
    }

    if params.d() == 0 {
        if proof.extension.has_extension_payload
            || !proof.h_by_level.is_empty()
            || !proof.query_multiproofs.is_empty()
            || proof.pi0_codeword.len() != codeword_length_at_level(params, 0)?
            || !compact_root_count_matches(commitment, proof, params.d())
        {
            return Ok(false);
        }

        if crate::merkle::commit_oracle(&proof.pi0_codeword) != commitment {
            return Ok(false);
        }

        let Some(msg0) = decode_c0_base(&proof.pi0_codeword, params)? else {
            return Ok(false);
        };

        return Ok(
            crate::multilinear::eval_multilinear_monomial_coeffs(&msg0, point)? == claimed_y,
        );
    }

    match options.challenge_mode {
        EvalChallengeMode::Extension => verify_eval_extension_challenge(
            commitment,
            point,
            claimed_y,
            num_queries,
            proof,
            params,
            kappa,
        ),
        EvalChallengeMode::Base => verify_eval_base_challenge(
            commitment,
            point,
            claimed_y,
            num_queries,
            proof,
            params,
            kappa,
        ),
    }
}

fn verify_eval_extension_challenge<F, E>(
    commitment: MerkleRoot,
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    proof: &BaseFoldPcsEvalProof<F, E>,
    params: &FoldableCodeParams<F>,
    kappa: usize,
) -> Result<bool, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    if !proof.extension.has_extension_payload
        || !proof.query_multiproofs.is_empty()
        || proof.extension.roots_by_level.len() != params.d()
        || proof.extension.h_by_level.len() != params.d()
        || proof.extension.msg0_coeffs.len() != params.k0()
        || proof.extension.pi0_codeword.len() != codeword_length_at_level(params, 0)?
        || proof.extension.query_multiproofs.len() != params.d()
    {
        return Ok(false);
    }

    if !compact_root_count_matches(commitment, proof, params.d()) {
        return Ok(false);
    }

    let mut transcript = make_basefold_transcript();
    absorb_public_input(&mut transcript, commitment, point, claimed_y);
    absorb_extension_challenge_config::<F, E>(&mut transcript);
    absorb_extension_quadratic_poly::<F, E>(
        &mut transcript,
        &proof.extension.h_by_level[params.d() - 1],
    );

    let mut challenges = vec![E::zero(); params.d()];
    for level in (0..params.d()).rev() {
        let challenge = sample_extension_challenge::<F, E>(&transcript, &format!("r/{level}"))?;
        if !proof.extension.r_by_level.is_empty()
            && proof.extension.r_by_level.len() == params.d()
            && proof.extension.r_by_level[level] != challenge
        {
            return Ok(false);
        }
        challenges[level] = challenge;
        transcript.absorb_digest(proof.extension.roots_by_level[level].as_bytes());
        if level > 0 {
            absorb_extension_quadratic_poly::<F, E>(
                &mut transcript,
                &proof.extension.h_by_level[level - 1],
            );
        }
    }

    if !check_extension_sumcheck_relations(&proof.extension.h_by_level, &challenges, claimed_y) {
        return Ok(false);
    }

    let h1_r0 = eval_extension_quadratic_poly(&proof.extension.h_by_level[0], challenges[0]);
    if E::lift_base(claimed_y) * E::one() != E::lift_base(claimed_y) {
        return Ok(false);
    }
    let suffix_eq = challenges
        .iter()
        .enumerate()
        .fold(E::one(), |acc, (index, challenge)| {
            let z_i = point[kappa + index];
            acc * (E::lift_base(z_i) * *challenge
                + (E::lift_base(F::one() - z_i) * (E::one() - *challenge)))
        });
    let residual_eval =
        eval_extension_multilinear_monomial_coeffs(&proof.extension.msg0_coeffs, &point[..kappa])?;
    if suffix_eq * residual_eval != h1_r0 {
        return Ok(false);
    }

    let expected_pi0 = encode_c0_extension(&proof.extension.msg0_coeffs, params)?;
    if expected_pi0 != proof.extension.pi0_codeword {
        return Ok(false);
    }
    if ExtensionMerkleTree::build::<F, E>(&proof.extension.pi0_codeword).root()
        != proof.extension.roots_by_level[0]
    {
        return Ok(false);
    }

    let n_last = codeword_length_at_level(params, params.d() - 1)?;
    let query_plans = (0..num_queries)
        .map(|query| {
            let mu = transcript.challenge_index(&format!("mu/{query}"), n_last)?;
            make_query_plan(mu, params)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let codeword_lengths = codeword_lengths_by_level(params)?;
    let requested_indices_by_tree = collect_query_indices_by_tree(&query_plans, params)?;

    if num_queries > 0
        && !verify_multiproof(
            commitment,
            codeword_lengths[params.d()],
            &requested_indices_by_tree[params.d()],
            &proof.extension.base_top_query_multiproof,
        )
    {
        return Ok(false);
    }

    let top_positions = prefix_cache(&requested_indices_by_tree[params.d()]).ok_or(
        BaseFoldPcsError::InvalidCommitArtifacts {
            message: "duplicate top query indices",
        },
    )?;
    let mut extension_positions = Vec::with_capacity(params.d());
    for (tree_level, expected_indices) in requested_indices_by_tree
        .iter()
        .enumerate()
        .take(params.d())
    {
        if !verify_extension_multiproof::<F, E>(
            proof.extension.roots_by_level[tree_level],
            codeword_lengths[tree_level],
            expected_indices,
            &proof.extension.query_multiproofs[tree_level],
        ) {
            return Ok(false);
        }
        extension_positions.push(prefix_cache(expected_indices).ok_or(
            BaseFoldPcsError::InvalidCommitArtifacts {
                message: "duplicate extension query indices",
            },
        )?);
    }

    let verify_query_plan = |plan: &crate::iopp::IoppQueryPlan| {
        let top_level = params.d() - 1;
        let mu_top = plan.mu_by_level[top_level];
        let n_top = codeword_lengths[top_level];
        let left_top = match find_base_value(
            &top_positions,
            &proof.extension.base_top_query_multiproof,
            mu_top,
        ) {
            Some(value) => E::lift_base(*value),
            None => return false,
        };
        let right_top = match find_base_value(
            &top_positions,
            &proof.extension.base_top_query_multiproof,
            mu_top + n_top,
        ) {
            Some(value) => E::lift_base(*value),
            None => return false,
        };

        for level in (0..params.d()).rev() {
            let mu_i = plan.mu_by_level[level];
            let n_i = codeword_lengths[level];
            if mu_i >= n_i {
                return false;
            }

            let folded_proof = &proof.extension.query_multiproofs[level];
            let folded_positions = &extension_positions[level];
            let folded_value =
                match find_extension_value(folded_positions, folded_proof, mu_i).copied() {
                    Some(value) => value,
                    None => return false,
                };

            let (left_value, right_value) = if level == params.d() - 1 {
                (left_top, right_top)
            } else {
                let next_proof = &proof.extension.query_multiproofs[level + 1];
                let next_positions = &extension_positions[level + 1];
                let left = match find_extension_value(next_positions, next_proof, mu_i).copied() {
                    Some(value) => value,
                    None => return false,
                };
                let right =
                    match find_extension_value(next_positions, next_proof, mu_i + n_i).copied() {
                        Some(value) => value,
                        None => return false,
                    };
                (left, right)
            };

            let x_left = params.diag_t()[level][mu_i];
            let x_right = params.zeta() * x_left;
            let expected_folded = match crate::iopp::eval_line_at_extension(
                challenges[level],
                x_left,
                left_value,
                x_right,
                right_value,
            ) {
                Some(value) => value,
                None => return false,
            };
            if expected_folded != folded_value {
                return false;
            }

            if level > 0 {
                let n_prev = codeword_lengths[level - 1];
                let mu_prev = plan.mu_by_level[level - 1];
                let left_carry = mu_prev;
                let right_carry = mu_prev + n_prev;
                if mu_i != left_carry && mu_i != right_carry {
                    return false;
                }
                let next_value = match find_extension_value(
                    folded_positions,
                    folded_proof,
                    if mu_i == left_carry {
                        left_carry
                    } else {
                        right_carry
                    },
                )
                .copied()
                {
                    Some(value) => value,
                    None => return false,
                };
                if next_value != folded_value {
                    return false;
                }
            } else if folded_value != proof.extension.pi0_codeword[mu_i] {
                return false;
            }
        }
        true
    };

    let queries_ok = if should_parallelize_query_verification(query_plans.len()) {
        query_plans.par_iter().all(verify_query_plan)
    } else {
        query_plans.iter().all(verify_query_plan)
    };
    if !queries_ok {
        return Ok(false);
    }

    Ok(true)
}

fn verify_eval_base_challenge<F, E>(
    commitment: MerkleRoot,
    point: &[F],
    claimed_y: F,
    num_queries: usize,
    proof: &BaseFoldPcsEvalProof<F, E>,
    params: &FoldableCodeParams<F>,
    kappa: usize,
) -> Result<bool, BaseFoldPcsError>
where
    F: BfElement + TranscriptFieldElement,
    E: ExtensionChallengeField<F>,
{
    if proof.extension.has_extension_payload
        || !proof.extension.roots_by_level.is_empty()
        || !proof.extension.h_by_level.is_empty()
        || !proof.extension.r_by_level.is_empty()
        || !proof.extension.msg0_coeffs.is_empty()
        || !proof.extension.pi0_codeword.is_empty()
        || !proof.extension.query_multiproofs.is_empty()
        || proof.h_by_level.len() != params.d()
        || proof.pi0_codeword.len() != codeword_length_at_level(params, 0)?
        || proof.query_multiproofs.len() != params.d() + 1
        || proof.commitments.roots_by_level.len() != params.d() + 1
        || proof.commitments.roots_by_level[params.d()] != commitment
    {
        return Ok(false);
    }

    let mut transcript = make_basefold_transcript();
    absorb_public_input(&mut transcript, commitment, point, claimed_y);
    absorb_base_challenge_config(&mut transcript);
    transcript.absorb_field_element(proof.h_by_level[params.d() - 1].a0);
    transcript.absorb_field_element(proof.h_by_level[params.d() - 1].a1);
    transcript.absorb_field_element(proof.h_by_level[params.d() - 1].a2);

    let mut challenges = vec![F::zero(); params.d()];
    for level in (0..params.d()).rev() {
        let challenge = transcript.challenge_field_element::<F>(&format!("r/{level}"));
        challenges[level] = challenge;
        transcript.absorb_digest(proof.commitments.roots_by_level[level].as_bytes());
        if level > 0 {
            transcript.absorb_field_element(proof.h_by_level[level - 1].a0);
            transcript.absorb_field_element(proof.h_by_level[level - 1].a1);
            transcript.absorb_field_element(proof.h_by_level[level - 1].a2);
        }
    }

    if !check_base_sumcheck_relations(&proof.h_by_level, &challenges, claimed_y) {
        return Ok(false);
    }

    let h1_r0 = proof.h_by_level[0].eval(challenges[0]);
    let suffix_eq = challenges
        .iter()
        .enumerate()
        .fold(F::one(), |acc, (index, challenge)| {
            let z_i = point[kappa + index];
            acc * ((z_i * *challenge) + ((F::one() - z_i) * (F::one() - *challenge)))
        });
    let Some(msg0) = decode_c0_base(&proof.pi0_codeword, params)? else {
        return Ok(false);
    };
    let residual_eval =
        crate::multilinear::eval_multilinear_monomial_coeffs(&msg0, &point[..kappa])?;
    if suffix_eq * residual_eval != h1_r0 {
        return Ok(false);
    }

    let expected_pi0 = encode_c0_base(&msg0, params)?;
    if expected_pi0 != proof.pi0_codeword {
        return Ok(false);
    }
    if crate::merkle::commit_oracle(&proof.pi0_codeword) != proof.commitments.roots_by_level[0] {
        return Ok(false);
    }

    let n_last = codeword_length_at_level(params, params.d() - 1)?;
    let query_plans = (0..num_queries)
        .map(|query| {
            let mu = transcript.challenge_index(&format!("mu/{query}"), n_last)?;
            make_query_plan(mu, params)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let codeword_lengths = codeword_lengths_by_level(params)?;
    let verifier_inv_denoms = build_base_verifier_inv_denoms(params, &query_plans)?;
    let requested_indices_by_tree = collect_query_indices_by_tree(&query_plans, params)?;

    let mut positions_by_tree = Vec::with_capacity(params.d() + 1);
    for (tree_level, expected_indices) in requested_indices_by_tree.iter().enumerate() {
        if !verify_multiproof(
            proof.commitments.roots_by_level[tree_level],
            codeword_lengths[tree_level],
            expected_indices,
            &proof.query_multiproofs[tree_level],
        ) {
            return Ok(false);
        }
        positions_by_tree.push(prefix_cache(expected_indices).ok_or(
            BaseFoldPcsError::InvalidCommitArtifacts {
                message: "duplicate base query indices",
            },
        )?);
    }

    let verify_query_plan = |plan: &crate::iopp::IoppQueryPlan| {
        for level in (0..params.d()).rev() {
            let mu_i = plan.mu_by_level[level];
            let n_i = codeword_lengths[level];
            if mu_i >= n_i {
                return false;
            }

            let folded_proof = &proof.query_multiproofs[level];
            let folded_positions = &positions_by_tree[level];
            let folded_value = match find_base_value(folded_positions, folded_proof, mu_i).copied()
            {
                Some(value) => value,
                None => return false,
            };

            let next_proof = &proof.query_multiproofs[level + 1];
            let next_positions = &positions_by_tree[level + 1];
            let left_value = match find_base_value(next_positions, next_proof, mu_i).copied() {
                Some(value) => value,
                None => return false,
            };
            let right_value = match find_base_value(next_positions, next_proof, mu_i + n_i).copied()
            {
                Some(value) => value,
                None => return false,
            };

            let x_left = params.diag_t()[level][mu_i];
            let inv_denom = match verifier_inv_denoms[level].get(mu_i) {
                Some(inv_denom) => inv_denom,
                None => return false,
            };
            let expected_folded = crate::iopp::eval_line_at_base_with_inv_denom(
                challenges[level],
                x_left,
                left_value,
                right_value,
                inv_denom,
            );
            if expected_folded != folded_value {
                return false;
            }

            if level > 0 {
                let n_prev = codeword_lengths[level - 1];
                let mu_prev = plan.mu_by_level[level - 1];
                let left_carry = mu_prev;
                let right_carry = mu_prev + n_prev;
                if mu_i != left_carry && mu_i != right_carry {
                    return false;
                }
                let next_value = match find_base_value(
                    folded_positions,
                    folded_proof,
                    if mu_i == left_carry {
                        left_carry
                    } else {
                        right_carry
                    },
                )
                .copied()
                {
                    Some(value) => value,
                    None => return false,
                };
                if next_value != folded_value {
                    return false;
                }
            } else if folded_value != proof.pi0_codeword[mu_i] {
                return false;
            }
        }
        true
    };

    let queries_ok = if should_parallelize_query_verification(query_plans.len()) {
        query_plans.par_iter().all(verify_query_plan)
    } else {
        query_plans.iter().all(verify_query_plan)
    };
    if !queries_ok {
        return Ok(false);
    }

    Ok(true)
}

#[cfg(all(test, feature = "non-prime"))]
mod tests {
    use basefold_code::foldable::{build_foldable_params, FoldableError};
    use basefold_field::traits::BfRingElement;
    use basefold_field::BinaryTowerField64;

    use super::*;

    #[test]
    fn base_verifier_cache_should_deduplicate_only_queried_nonuniform_indices() {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params(
            4,
            1,
            2,
            zeta,
            vec![vec![
                BinaryTowerField64::one(),
                zeta,
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
            ]],
            vec![
                vec![
                    BinaryTowerField64::one(),
                    zeta,
                    BinaryTowerField64::from_raw(3),
                    BinaryTowerField64::from_raw(5),
                ],
                vec![BinaryTowerField64::one(); 8],
            ],
        )
        .expect("params");
        let query_plans = vec![
            crate::iopp::IoppQueryPlan {
                initial_mu: 1,
                mu_by_level: vec![1, 1],
            },
            crate::iopp::IoppQueryPlan {
                initial_mu: 3,
                mu_by_level: vec![2, 3],
            },
            crate::iopp::IoppQueryPlan {
                initial_mu: 1,
                mu_by_level: vec![1, 1],
            },
        ];

        let cache = build_base_verifier_inv_denoms(&params, &query_plans).expect("cache");

        match &cache[0] {
            BaseVerifierInvDenoms::Queried(inv_denoms) => {
                assert_eq!(inv_denoms.len(), 2);
                for index in [1, 2] {
                    let expected = ((zeta - BinaryTowerField64::one()) * params.diag_t()[0][index])
                        .inverse_unit()
                        .expect("inverse");
                    assert_eq!(inv_denoms.get(&index), Some(&expected));
                }
            }
            BaseVerifierInvDenoms::Uniform(_) => panic!("nonuniform level should use query cache"),
        }
        assert!(matches!(cache[1], BaseVerifierInvDenoms::Uniform(_)));

        let one_position_cache = build_base_verifier_inv_denoms(
            &params,
            &[crate::iopp::IoppQueryPlan {
                initial_mu: 2,
                mu_by_level: vec![2, 3],
            }],
        )
        .expect("one-position cache");
        assert!(matches!(
            one_position_cache[0],
            BaseVerifierInvDenoms::Uniform(_)
        ));
    }

    #[test]
    fn params_should_report_original_nonunit_query_index_at_setup() {
        // This twist would invalidate the verifier denominator at query index 2.
        // Reject it before it can reach any prover or verifier.
        let zeta = BinaryTowerField64::generator();
        let error = build_foldable_params(
            4,
            1,
            1,
            zeta,
            vec![vec![
                BinaryTowerField64::one(),
                zeta,
                BinaryTowerField64::one(),
                BinaryTowerField64::one(),
            ]],
            vec![vec![
                BinaryTowerField64::one(),
                zeta,
                BinaryTowerField64::zero(),
                BinaryTowerField64::from_raw(5),
            ]],
        )
        .expect_err("nonunit twist should fail");

        assert_eq!(
            error,
            FoldableError::InvalidDiagTEntry { level: 0, index: 2 }
        );
    }
}
