//! IOPP helpers shared by the compact BaseFold PCS paths.

use basefold_code::foldable::FoldableCodeParams;
use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::challenge::ExtensionChallengeField;
use crate::error::BaseFoldPcsError;
use crate::multilinear::log2_exact_power_of_two;

/// Query schedule for one BaseFold IOPP repetition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoppQueryPlan {
    pub initial_mu: usize,
    pub mu_by_level: Vec<usize>,
}

/// Denominator inverses reused by base- and extension-challenge fold rounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldRoundPrecomputation<F> {
    pub levels: Vec<FoldRoundLevelPrecomputation<F>>,
}

/// Denominator inverses for one folding level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FoldRoundLevelPrecomputation<F> {
    Uniform { inv_denom: F },
    PerIndex { inv_denoms: Vec<F> },
}

/// Backward-compatible name for the reusable fold-round cache.
pub type ExtensionCommitRoundPrecomputation<F> = FoldRoundPrecomputation<F>;

/// Backward-compatible name for one level of the reusable fold-round cache.
pub type ExtensionCommitRoundLevelPrecomputation<F> = FoldRoundLevelPrecomputation<F>;

/// Replaces a slice of units with their inverses using one inversion.
///
/// Returns the first non-unit index so callers can preserve protocol-level
/// error locations. The prefix and suffix products are valid for fields and
/// commutative rings because every accepted input is a unit.
pub(crate) fn batch_invert_units_in_place<F: BfElement>(values: &mut [F]) -> Result<(), usize> {
    if values.is_empty() {
        return Ok(());
    }
    if let Some(index) = values.iter().position(|value| !value.is_unit()) {
        return Err(index);
    }
    if values.len() == 1 {
        values[0] = values[0].inverse_unit().ok_or(0_usize)?;
        return Ok(());
    }

    let mut prefixes = Vec::with_capacity(values.len());
    let mut product = F::one();
    for value in values.iter().copied() {
        prefixes.push(product);
        product = product * value;
    }

    let mut inverse_product = product.inverse_unit().ok_or_else(|| {
        values
            .iter()
            .position(|value| value.inverse_unit().is_none())
            .unwrap_or(0)
    })?;
    for index in (0..values.len()).rev() {
        let value = values[index];
        values[index] = inverse_product * prefixes[index];
        inverse_product = inverse_product * value;
    }
    Ok(())
}

fn checked_pow2(exponent: usize) -> Result<usize, BaseFoldPcsError> {
    if exponent >= usize::BITS as usize {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "pow2 exponent",
            expected: usize::BITS as usize - 1,
            actual: exponent,
        });
    }
    Ok(1_usize << exponent)
}

/// Returns `k_i = k0 * 2^i`.
pub fn message_length_at_level<F: BfElement>(
    params: &FoldableCodeParams<F>,
    level: usize,
) -> Result<usize, BaseFoldPcsError> {
    let pow2 = checked_pow2(level)?;
    params
        .k0()
        .checked_mul(pow2)
        .ok_or(BaseFoldPcsError::InvalidLength {
            what: "message length",
            expected: 0,
            actual: params.k0(),
        })
}

/// Returns `n_i = c * k_i`.
pub fn codeword_length_at_level<F: BfElement>(
    params: &FoldableCodeParams<F>,
    level: usize,
) -> Result<usize, BaseFoldPcsError> {
    params
        .c()
        .checked_mul(message_length_at_level(params, level)?)
        .ok_or(BaseFoldPcsError::InvalidLength {
            what: "codeword length",
            expected: 0,
            actual: params.c(),
        })
}

/// Returns `kappa = log2(k0)`, the number of variables in the base code.
pub fn kappa<F: BfElement>(params: &FoldableCodeParams<F>) -> Result<usize, BaseFoldPcsError> {
    log2_exact_power_of_two(params.k0(), "params.k0")
}

/// Returns the point dimension `d + kappa`.
pub fn point_dimension<F: BfElement>(
    params: &FoldableCodeParams<F>,
) -> Result<usize, BaseFoldPcsError> {
    Ok(params.d() + kappa(params)?)
}

/// Builds the query-carry schedule from one sampled `mu`.
pub fn make_query_plan<F: BfElement>(
    initial_mu: usize,
    params: &FoldableCodeParams<F>,
) -> Result<IoppQueryPlan, BaseFoldPcsError> {
    let mut plan = IoppQueryPlan {
        initial_mu,
        mu_by_level: vec![0; params.d()],
    };
    if params.d() == 0 {
        return Ok(plan);
    }

    let n_last = codeword_length_at_level(params, params.d() - 1)?;
    if initial_mu >= n_last {
        return Err(BaseFoldPcsError::MerkleIndexOutOfRange {
            leaf_count: n_last,
            index: initial_mu,
        });
    }

    let mut mu = initial_mu;
    for level in (0..params.d()).rev() {
        plan.mu_by_level[level] = mu;
        if level > 0 {
            let n_prev = codeword_length_at_level(params, level - 1)?;
            if mu >= n_prev {
                mu -= n_prev;
            }
        }
    }

    Ok(plan)
}

/// Collects the deduplicated query indices per tree.
pub fn collect_query_indices_by_tree<F: BfElement>(
    query_plans: &[IoppQueryPlan],
    params: &FoldableCodeParams<F>,
) -> Result<Vec<Vec<usize>>, BaseFoldPcsError> {
    let mut requested = vec![Vec::new(); params.d() + 1];
    for plan in query_plans {
        for level in 0..params.d() {
            let mu = plan.mu_by_level[level];
            let n_i = codeword_length_at_level(params, level)?;
            requested[level].push(mu);
            requested[level + 1].push(mu);
            requested[level + 1].push(mu + n_i);
        }
    }
    for indices in &mut requested {
        indices.sort_unstable();
        indices.dedup();
    }
    Ok(requested)
}

fn build_fold_round_level_precomputation<F>(
    params: &FoldableCodeParams<F>,
    level_i: usize,
    n_i: usize,
) -> Result<FoldRoundLevelPrecomputation<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    let twist = &params.diag_t()[level_i];
    if twist.len() != n_i {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "diag_t level",
            expected: n_i,
            actual: twist.len(),
        });
    }
    if n_i == 0 {
        return Ok(FoldRoundLevelPrecomputation::PerIndex {
            inv_denoms: Vec::new(),
        });
    }

    let zeta_minus_one = params.zeta() - F::one();
    if let Some(first_twist) = params.uniform_twist(level_i) {
        let inv_denom = (zeta_minus_one * first_twist).inverse_unit().ok_or(
            BaseFoldPcsError::NonInvertibleDenominator {
                level: level_i,
                index: 0,
            },
        )?;
        return Ok(FoldRoundLevelPrecomputation::Uniform { inv_denom });
    }

    // At campaign sizes, write the cache directly in chunks, with no full
    // intermediate Result vector and just one inverse per chunk.
    const CHUNK: usize = 2048;
    let mut inv_denoms = vec![F::zero(); n_i];
    let bad_index = inv_denoms
        .par_chunks_mut(CHUNK)
        .zip(twist.par_chunks(CHUNK))
        .enumerate()
        .find_map_first(|(chunk, (denoms, twists))| {
            for (dst, &t) in denoms.iter_mut().zip(twists) {
                *dst = zeta_minus_one * t;
            }
            batch_invert_units_in_place(denoms)
                .err()
                .map(|index| chunk * CHUNK + index)
        });
    if let Some(index) = bad_index {
        return Err(BaseFoldPcsError::NonInvertibleDenominator {
            level: level_i,
            index,
        });
    }

    Ok(FoldRoundLevelPrecomputation::PerIndex { inv_denoms })
}

/// Builds the reusable denominator-inverse cache for all fold rounds.
pub fn build_fold_round_precomputation<F>(
    params: &FoldableCodeParams<F>,
) -> Result<FoldRoundPrecomputation<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    let mut levels = Vec::with_capacity(params.d());
    for level in 0..params.d() {
        let n_i = codeword_length_at_level(params, level)?;
        levels.push(build_fold_round_level_precomputation(params, level, n_i)?);
    }
    Ok(FoldRoundPrecomputation { levels })
}

/// Backward-compatible builder for the reusable fold-round cache.
pub fn build_extension_commit_round_precomputation<F>(
    params: &FoldableCodeParams<F>,
) -> Result<ExtensionCommitRoundPrecomputation<F>, BaseFoldPcsError>
where
    F: BfElement,
{
    build_fold_round_precomputation(params)
}

/// Validates that a fold-round cache has the shape required by `params`.
pub fn validate_fold_round_precomputation<F>(
    params: &FoldableCodeParams<F>,
    precomputation: &FoldRoundPrecomputation<F>,
) -> Result<(), BaseFoldPcsError>
where
    F: BfElement,
{
    if precomputation.levels.len() != params.d() {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "fold-round precomputation levels",
            expected: params.d(),
            actual: precomputation.levels.len(),
        });
    }
    for (level, level_precomputation) in precomputation.levels.iter().enumerate() {
        let expected = codeword_length_at_level(params, level)?;
        match level_precomputation {
            FoldRoundLevelPrecomputation::Uniform { .. } => {
                if params.uniform_twist(level).is_none() {
                    return Err(BaseFoldPcsError::InvalidCommitArtifacts {
                        message: "uniform fold-round cache used for nonuniform twists",
                    });
                }
            }
            FoldRoundLevelPrecomputation::PerIndex { inv_denoms }
                if inv_denoms.len() != expected =>
            {
                return Err(BaseFoldPcsError::InvalidLength {
                    what: "fold-round inverse denominators",
                    expected,
                    actual: inv_denoms.len(),
                });
            }
            FoldRoundLevelPrecomputation::PerIndex { .. } => {}
        }
    }
    Ok(())
}

/// Evaluates the degree-1 interpolant over the extension challenge field.
pub fn eval_line_at_extension<F, E>(x: E, x_left: F, y_left: E, x_right: F, y_right: E) -> Option<E>
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let denominator = (x_right - x_left).inverse_unit()?;
    Some(eval_line_at_extension_with_inv_denom(
        x,
        x_left,
        y_left,
        y_right,
        denominator,
    ))
}

#[inline]
fn extension_line_lambda<F, E>(x: E, x_left: F, inv_denom: F) -> E
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    (x - E::lift_base(x_left)).mul_base(inv_denom)
}

#[inline]
fn eval_line_at_extension_with_lambda<E>(y_left: E, y_right: E, lambda: E) -> E
where
    E: BfElement,
{
    y_left + ((y_right - y_left) * lambda)
}

#[inline]
fn eval_line_at_base_with_lambda<F>(y_left: F, y_right: F, lambda: F) -> F
where
    F: BfElement,
{
    y_left + ((y_right - y_left) * lambda)
}

/// Evaluates the degree-1 extension interpolant with a precomputed denominator inverse.
pub fn eval_line_at_extension_with_inv_denom<F, E>(
    x: E,
    x_left: F,
    y_left: E,
    y_right: E,
    inv_denom: F,
) -> E
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    let lambda = extension_line_lambda(x, x_left, inv_denom);
    eval_line_at_extension_with_lambda(y_left, y_right, lambda)
}

/// Evaluates the degree-1 interpolant over the base challenge field.
pub fn eval_line_at_base<F: BfElement>(
    x: F,
    x_left: F,
    y_left: F,
    x_right: F,
    y_right: F,
) -> Option<F> {
    let denominator = (x_right - x_left).inverse_unit()?;
    Some(eval_line_at_base_with_inv_denom(
        x,
        x_left,
        y_left,
        y_right,
        denominator,
    ))
}

/// Evaluates the base-field line with a caller-provided denominator inverse.
pub fn eval_line_at_base_with_inv_denom<F: BfElement>(
    x: F,
    x_left: F,
    y_left: F,
    y_right: F,
    inv_denom: F,
) -> F {
    let delta_x = x - x_left;
    let slope = (y_right - y_left) * inv_denom;
    y_left + (delta_x * slope)
}

/// Computes one extension folding round `pi_{i+1} -> pi_i`.
pub fn prover_commit_round_extension<F, E>(
    upper_oracle: &[E],
    alpha_i: E,
    level_i: usize,
    params: &FoldableCodeParams<F>,
) -> Result<Vec<E>, BaseFoldPcsError>
where
    F: BfElement + Send + Sync,
    E: ExtensionChallengeField<F> + Send + Sync,
{
    prover_commit_round_extension_with_precomputation(upper_oracle, alpha_i, level_i, params, None)
}

pub(crate) fn prover_commit_round_extension_with_precomputation<F, E>(
    upper_oracle: &[E],
    alpha_i: E,
    level_i: usize,
    params: &FoldableCodeParams<F>,
    precomputation: Option<&FoldRoundPrecomputation<F>>,
) -> Result<Vec<E>, BaseFoldPcsError>
where
    F: BfElement + Send + Sync,
    E: ExtensionChallengeField<F> + Send + Sync,
{
    let n_i = codeword_length_at_level(params, level_i)?;
    if upper_oracle.len() != 2 * n_i {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "upper oracle",
            expected: 2 * n_i,
            actual: upper_oracle.len(),
        });
    }

    if n_i == 0 {
        return Ok(Vec::new());
    }

    let twist = &params.diag_t()[level_i];
    if twist.len() != n_i {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "diag_t level",
            expected: n_i,
            actual: twist.len(),
        });
    }
    let owned_level_precomputation;
    let level_precomputation = if let Some(precomputation) = precomputation {
        validate_fold_round_precomputation(params, precomputation)?;
        &precomputation.levels[level_i]
    } else {
        owned_level_precomputation = build_fold_round_level_precomputation(params, level_i, n_i)?;
        &owned_level_precomputation
    };
    let (left, right) = upper_oracle.split_at(n_i);
    match level_precomputation {
        FoldRoundLevelPrecomputation::Uniform { inv_denom } => {
            let lambda = extension_line_lambda(alpha_i, twist[0], *inv_denom);
            Ok(left
                .par_iter()
                .copied()
                .zip(right.par_iter().copied())
                .map(|(y_left, y_right)| {
                    eval_line_at_extension_with_lambda(y_left, y_right, lambda)
                })
                .collect())
        }
        FoldRoundLevelPrecomputation::PerIndex { inv_denoms } => Ok(twist
            .par_iter()
            .copied()
            .zip(inv_denoms.par_iter().copied())
            .zip(left.par_iter().copied())
            .zip(right.par_iter().copied())
            .map(|(((x_left, inv_denom), y_left), y_right)| {
                eval_line_at_extension_with_inv_denom(alpha_i, x_left, y_left, y_right, inv_denom)
            })
            .collect()),
    }
}

/// Computes one base-field folding round `pi_{i+1} -> pi_i`.
pub fn prover_commit_round_base<F>(
    upper_oracle: &[F],
    alpha_i: F,
    level_i: usize,
    params: &FoldableCodeParams<F>,
) -> Result<Vec<F>, BaseFoldPcsError>
where
    F: BfElement + Send + Sync,
{
    prover_commit_round_base_with_precomputation(upper_oracle, alpha_i, level_i, params, None)
}

pub(crate) fn prover_commit_round_base_with_precomputation<F>(
    upper_oracle: &[F],
    alpha_i: F,
    level_i: usize,
    params: &FoldableCodeParams<F>,
    precomputation: Option<&FoldRoundPrecomputation<F>>,
) -> Result<Vec<F>, BaseFoldPcsError>
where
    F: BfElement + Send + Sync,
{
    let n_i = codeword_length_at_level(params, level_i)?;
    if upper_oracle.len() != 2 * n_i {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "upper oracle",
            expected: 2 * n_i,
            actual: upper_oracle.len(),
        });
    }

    let twist = &params.diag_t()[level_i];
    if twist.len() != n_i {
        return Err(BaseFoldPcsError::InvalidLength {
            what: "diag_t level",
            expected: n_i,
            actual: twist.len(),
        });
    }
    if n_i == 0 {
        return Ok(Vec::new());
    }

    let owned_level_precomputation;
    let level_precomputation = if let Some(precomputation) = precomputation {
        validate_fold_round_precomputation(params, precomputation)?;
        &precomputation.levels[level_i]
    } else {
        owned_level_precomputation = build_fold_round_level_precomputation(params, level_i, n_i)?;
        &owned_level_precomputation
    };
    let (left, right) = upper_oracle.split_at(n_i);
    match level_precomputation {
        FoldRoundLevelPrecomputation::Uniform { inv_denom } => {
            let lambda = (alpha_i - twist[0]) * *inv_denom;
            Ok(left
                .par_iter()
                .copied()
                .zip(right.par_iter().copied())
                .map(|(y_left, y_right)| eval_line_at_base_with_lambda(y_left, y_right, lambda))
                .collect())
        }
        FoldRoundLevelPrecomputation::PerIndex { inv_denoms } => Ok(twist
            .par_iter()
            .copied()
            .zip(inv_denoms.par_iter().copied())
            .zip(left.par_iter().copied())
            .zip(right.par_iter().copied())
            .map(|(((x_left, inv_denom), y_left), y_right)| {
                eval_line_at_base_with_inv_denom(alpha_i, x_left, y_left, y_right, inv_denom)
            })
            .collect()),
    }
}

#[cfg(all(test, feature = "non-prime"))]
mod tests {
    use basefold_code::foldable::{build_foldable_params, build_foldable_params_k0_eq1};
    use basefold_field::traits::BfRingElement;
    use basefold_field::{
        BinaryTower64QuarticExtension, BinaryTowerField64, GaloisRing2kBinary162,
    };

    use super::*;

    fn ext3(raw: u64) -> BinaryTower64QuarticExtension {
        BinaryTower64QuarticExtension::new(
            BinaryTowerField64::from_raw(raw),
            BinaryTowerField64::from_raw(raw + 1),
            BinaryTowerField64::from_raw(raw + 2),
            BinaryTowerField64::from_raw(raw + 3),
        )
    }

    #[test]
    fn batch_inversion_should_match_individual_binary_field_inverses() {
        let mut values = vec![
            BinaryTowerField64::one(),
            BinaryTowerField64::generator(),
            BinaryTowerField64::from_raw(3),
            BinaryTowerField64::from_raw(5),
        ];
        let expected = values
            .iter()
            .copied()
            .map(|value| value.inverse_unit().expect("unit"))
            .collect::<Vec<_>>();

        batch_invert_units_in_place(&mut values).expect("batch inversion");

        assert_eq!(values, expected);
    }

    #[test]
    fn batch_inversion_should_accept_empty_input() {
        let mut values = Vec::<BinaryTowerField64>::new();

        batch_invert_units_in_place(&mut values).expect("empty batch");

        assert!(values.is_empty());
    }

    #[test]
    fn batch_inversion_should_support_single_unit() {
        let value = BinaryTowerField64::generator();
        let mut values = vec![value];

        batch_invert_units_in_place(&mut values).expect("single inverse");

        assert_eq!(values[0], value.inverse_unit().expect("unit"));
    }

    #[test]
    fn batch_inversion_should_match_individual_galois_ring_inverses() {
        type Gr162 = GaloisRing2kBinary162<16>;

        let generator = Gr162::generator();
        let mut values = vec![
            Gr162::one(),
            generator,
            generator + Gr162::one(),
            (generator * generator) + Gr162::one(),
        ];
        let expected = values
            .iter()
            .copied()
            .map(|value| value.inverse_unit().expect("unit"))
            .collect::<Vec<_>>();

        batch_invert_units_in_place(&mut values).expect("batch inversion");

        assert_eq!(values, expected);
    }

    #[test]
    fn batch_inversion_should_report_first_nonunit_index() {
        let mut values = vec![
            BinaryTowerField64::one(),
            BinaryTowerField64::generator(),
            BinaryTowerField64::zero(),
            BinaryTowerField64::from_raw(5),
        ];

        let error = batch_invert_units_in_place(&mut values).expect_err("zero is not a unit");

        assert_eq!(error, 2);
    }

    #[test]
    fn extension_commit_round_precomputation_should_compress_all_equal_twists() {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params_k0_eq1(4, 2, zeta).expect("params");

        let precomputation =
            build_extension_commit_round_precomputation(&params).expect("precomputation");

        assert_eq!(precomputation.levels.len(), 2);
        let expected_inv_denom = (zeta - BinaryTowerField64::one())
            .inverse_unit()
            .expect("inverse");
        for level in precomputation.levels {
            assert_eq!(
                level,
                ExtensionCommitRoundLevelPrecomputation::Uniform {
                    inv_denom: expected_inv_denom
                }
            );
        }
    }

    #[test]
    fn extension_commit_round_precomputation_should_support_nonuniform_twists() {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params(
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
                BinaryTowerField64::from_raw(3),
                BinaryTowerField64::from_raw(5),
            ]],
        )
        .expect("params");
        let n_i = codeword_length_at_level(&params, 0).expect("n_i");
        let upper_oracle = (1..=2 * n_i as u64).map(ext3).collect::<Vec<_>>();
        let alpha = BinaryTower64QuarticExtension::new(
            BinaryTowerField64::from_raw(7),
            BinaryTowerField64::one(),
            BinaryTowerField64::from_raw(11),
            BinaryTowerField64::from_raw(13),
        );
        let precomputation =
            build_extension_commit_round_precomputation(&params).expect("precomputation");

        match &precomputation.levels[0] {
            ExtensionCommitRoundLevelPrecomputation::PerIndex { inv_denoms } => {
                assert_eq!(inv_denoms.len(), n_i);
            }
            ExtensionCommitRoundLevelPrecomputation::Uniform { .. } => {
                panic!("nonuniform twists should keep one inverse per index");
            }
        }

        let uniform_params = build_foldable_params_k0_eq1(4, 1, zeta).expect("uniform params");
        let uniform_cache =
            build_extension_commit_round_precomputation(&uniform_params).expect("uniform cache");
        assert_eq!(
            validate_fold_round_precomputation(&params, &uniform_cache),
            Err(BaseFoldPcsError::InvalidCommitArtifacts {
                message: "uniform fold-round cache used for nonuniform twists",
            })
        );

        let (left, right) = upper_oracle.split_at(n_i);
        let expected = params.diag_t()[0]
            .iter()
            .copied()
            .enumerate()
            .map(|(index, x_left)| {
                eval_line_at_extension(alpha, x_left, left[index], zeta * x_left, right[index])
                    .expect("line eval")
            })
            .collect::<Vec<_>>();
        let actual = prover_commit_round_extension_with_precomputation(
            &upper_oracle,
            alpha,
            0,
            &params,
            Some(&precomputation),
        )
        .expect("round");

        assert_eq!(actual, expected);
    }

    #[test]
    fn base_commit_round_precomputation_should_match_reference_for_nonuniform_twists() {
        let zeta = BinaryTowerField64::generator();
        let params = build_foldable_params(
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
                BinaryTowerField64::from_raw(3),
                BinaryTowerField64::from_raw(5),
            ]],
        )
        .expect("params");
        let n_i = codeword_length_at_level(&params, 0).expect("n_i");
        let upper_oracle = (1..=2 * n_i as u64)
            .map(BinaryTowerField64::from_raw)
            .collect::<Vec<_>>();
        let alpha = BinaryTowerField64::from_raw(7);
        let precomputation = build_fold_round_precomputation(&params).expect("precomputation");

        let (left, right) = upper_oracle.split_at(n_i);
        let expected = params.diag_t()[0]
            .iter()
            .copied()
            .enumerate()
            .map(|(index, x_left)| {
                eval_line_at_base(alpha, x_left, left[index], zeta * x_left, right[index])
                    .expect("line eval")
            })
            .collect::<Vec<_>>();
        let actual = prover_commit_round_base_with_precomputation(
            &upper_oracle,
            alpha,
            0,
            &params,
            Some(&precomputation),
        )
        .expect("round");

        assert_eq!(actual, expected);
    }

    #[test]
    fn fold_round_should_reject_mismatched_precomputation_shape() {
        let params =
            build_foldable_params_k0_eq1(4, 1, BinaryTowerField64::generator()).expect("params");
        let upper_oracle = vec![BinaryTowerField64::one(); 8];
        let precomputation = FoldRoundPrecomputation { levels: Vec::new() };

        let error = prover_commit_round_base_with_precomputation(
            &upper_oracle,
            BinaryTowerField64::one(),
            0,
            &params,
            Some(&precomputation),
        )
        .expect_err("mismatched cache should fail");

        assert_eq!(
            error,
            BaseFoldPcsError::InvalidLength {
                what: "fold-round precomputation levels",
                expected: 1,
                actual: 0,
            }
        );
    }
}
