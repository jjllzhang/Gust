//! Multilinear helpers shared by the Phase 4 prove/verify path.

use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::error::BaseFoldPcsError;

/// Returns `true` when `value` is a power of two.
pub fn is_power_of_two(value: usize) -> bool {
    value.is_power_of_two()
}

/// Returns `log2(value)` when `value` is an exact power of two.
pub fn log2_exact_power_of_two(
    value: usize,
    what: &'static str,
) -> Result<usize, BaseFoldPcsError> {
    if !is_power_of_two(value) {
        return Err(BaseFoldPcsError::InvalidPowerOfTwo {
            what,
            actual: value,
        });
    }
    Ok(value.trailing_zeros() as usize)
}

/// Evaluates a multilinear polynomial given by monomial coefficients.
pub fn eval_multilinear_monomial_coeffs<F: BfElement + Send + Sync>(
    coefficients: &[F],
    point: &[F],
) -> Result<F, BaseFoldPcsError> {
    let dimension = log2_exact_power_of_two(coefficients.len(), "coefficients")?;
    if point.len() != dimension {
        return Err(BaseFoldPcsError::InvalidDimension {
            what: "point",
            expected: dimension,
            actual: point.len(),
        });
    }

    let mut current = coefficients.to_vec();
    for variable in (0..dimension).rev() {
        let half = current.len() / 2;
        let point_value = point[variable];
        current = (0..half)
            .into_par_iter()
            .map(|index| current[index] + (current[index + half] * point_value))
            .collect();
    }

    Ok(current[0])
}

/// Returns the one-variable equality factor.
pub fn eq_factor<F: BfElement>(z_i: F, x_i: F) -> F {
    (z_i * x_i) + ((F::one() - z_i) * (F::one() - x_i))
}

/// Builds the Boolean-hypercube evaluation table from monomial coefficients.
pub fn boolean_eval_table_from_monomial_coeffs<F: BfElement + Send + Sync>(
    coefficients: &[F],
) -> Result<Vec<F>, BaseFoldPcsError> {
    let dimension = log2_exact_power_of_two(coefficients.len(), "coefficients")?;
    let mut eval = coefficients.to_vec();
    for bit in 0..dimension {
        let step = 1_usize << bit;
        let block_len = step * 2;
        eval.par_chunks_mut(block_len).for_each(|chunk| {
            let (left, right) = chunk.split_at_mut(step);
            for (right_slot, left_value) in right.iter_mut().zip(left.iter().copied()) {
                *right_slot = *right_slot + left_value;
            }
        });
    }
    Ok(eval)
}

/// Recovers monomial coefficients from a Boolean-hypercube evaluation table.
pub fn monomial_coeffs_from_boolean_eval_table<F: BfElement + Send + Sync>(
    table: &[F],
) -> Result<Vec<F>, BaseFoldPcsError> {
    let dimension = log2_exact_power_of_two(table.len(), "evaluation table")?;
    let mut coefficients = table.to_vec();
    for bit in 0..dimension {
        let step = 1_usize << bit;
        let block_len = step * 2;
        coefficients.par_chunks_mut(block_len).for_each(|chunk| {
            let (left, right) = chunk.split_at_mut(step);
            for (right_slot, left_value) in right.iter_mut().zip(left.iter().copied()) {
                *right_slot = *right_slot - left_value;
            }
        });
    }
    Ok(coefficients)
}
