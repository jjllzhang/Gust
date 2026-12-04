//! Extension-side sumcheck for the compact Phase 4 path.

use basefold_field::traits::BfElement;
use rayon::prelude::*;

use crate::challenge::{lift_base_slice, ExtensionChallengeField};
use crate::error::BaseFoldPcsError;
use crate::multilinear::{eq_factor, monomial_coeffs_from_boolean_eval_table};
use crate::proof::{ExtensionQuadraticPoly, QuadraticPoly};

fn precompute_prefix_eq_by_vars<F: BfElement>(point: &[F]) -> Vec<Vec<F>> {
    if point.is_empty() {
        return Vec::new();
    }

    let mut tables = vec![vec![F::one()]];
    for variable in 1..point.len() {
        let z = point[variable - 1];
        let factor0 = F::one() - z;
        let factor1 = z;
        let previous = &tables[variable - 1];
        let mut current = vec![F::zero(); previous.len() * 2];
        for (mask, base) in previous.iter().copied().enumerate() {
            current[mask] = base * factor0;
            current[mask + previous.len()] = base * factor1;
        }
        tables.push(current);
    }
    tables
}

/// Extension challenge sumcheck prover for the compact path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionSumcheckProver<F, E> {
    z: Vec<F>,
    cur_k: usize,
    f_eval_table: Vec<E>,
    prefix_eq_by_vars: Vec<Vec<F>>,
    suffix_eq_prod: E,
}

/// Base-field challenge sumcheck prover for the non-extension path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseSumcheckProver<F> {
    z: Vec<F>,
    cur_k: usize,
    f_eval_table: Vec<F>,
    prefix_eq_by_vars: Vec<Vec<F>>,
    suffix_eq_prod: F,
}

impl<F> BaseSumcheckProver<F>
where
    F: BfElement + Send + Sync,
{
    /// Builds the prover from the base-field Boolean evaluation table of `f`.
    pub fn new(base_eval_table: Vec<F>, z: &[F]) -> Result<Self, BaseFoldPcsError> {
        let dimension = crate::multilinear::log2_exact_power_of_two(
            base_eval_table.len(),
            "sumcheck evaluation table",
        )?;
        if z.len() != dimension {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck point",
                expected: dimension,
                actual: z.len(),
            });
        }

        Ok(Self {
            z: z.to_vec(),
            cur_k: dimension,
            f_eval_table: base_eval_table,
            prefix_eq_by_vars: precompute_prefix_eq_by_vars(z),
            suffix_eq_prod: F::one(),
        })
    }

    /// Returns the current degree-2 sumcheck polynomial.
    pub fn current_polynomial(&self) -> Result<QuadraticPoly<F>, BaseFoldPcsError> {
        if self.cur_k == 0 {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck remaining vars",
                expected: 1,
                actual: 0,
            });
        }

        let half = 1_usize << (self.cur_k - 1);
        if self.f_eval_table.len() != (1_usize << self.cur_k) {
            return Err(BaseFoldPcsError::InvalidLength {
                what: "sumcheck state",
                expected: 1_usize << self.cur_k,
                actual: self.f_eval_table.len(),
            });
        }

        let prefix = &self.prefix_eq_by_vars[self.cur_k - 1];
        let z_k = self.z[self.cur_k - 1];
        let factor0 = F::one() - z_k;
        let delta_factor = z_k - factor0;

        let (f0_values, f1_values) = self.f_eval_table.split_at(half);
        let (sum_f0, sum_delta_f) = (0..half)
            .into_par_iter()
            .map(|mask| {
                let f0 = f0_values[mask];
                let delta_f = f1_values[mask] - f0;
                (f0 * prefix[mask], delta_f * prefix[mask])
            })
            .reduce(
                || (F::zero(), F::zero()),
                |(left_f0, left_delta), (right_f0, right_delta)| {
                    (left_f0 + right_f0, left_delta + right_delta)
                },
            );

        let scaled_sum_f0 = self.suffix_eq_prod * sum_f0;
        let scaled_sum_delta_f = self.suffix_eq_prod * sum_delta_f;
        Ok(QuadraticPoly {
            a0: scaled_sum_f0 * factor0,
            a1: (scaled_sum_f0 * delta_factor) + (scaled_sum_delta_f * factor0),
            a2: scaled_sum_delta_f * delta_factor,
        })
    }

    /// Applies the verifier challenge for the current variable.
    pub fn receive_challenge(&mut self, challenge: F) -> Result<(), BaseFoldPcsError> {
        if self.cur_k == 0 {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck remaining vars",
                expected: 1,
                actual: 0,
            });
        }

        let z_i = self.z[self.cur_k - 1];
        let eq = eq_factor(z_i, F::zero()) + (challenge * (z_i - (F::one() - z_i)));
        self.suffix_eq_prod = self.suffix_eq_prod * eq;

        let half = self.f_eval_table.len() / 2;
        let (left, right) = self.f_eval_table.split_at_mut(half);
        left.par_iter_mut()
            .zip(right.par_iter().copied())
            .for_each(|(f0_slot, f1)| {
                let f0 = *f0_slot;
                *f0_slot = f0 + ((f1 - f0) * challenge);
            });
        self.f_eval_table.truncate(half);
        self.cur_k -= 1;
        Ok(())
    }

    /// Returns the remaining monomial coefficients after all received challenges.
    pub fn current_monomial_coeffs(&self) -> Result<Vec<F>, BaseFoldPcsError> {
        monomial_coeffs_from_boolean_eval_table(&self.f_eval_table)
    }
}

impl<F, E> ExtensionSumcheckProver<F, E>
where
    F: BfElement + Send + Sync,
    E: ExtensionChallengeField<F> + Send + Sync,
{
    /// Builds the prover from the base-ring Boolean evaluation table of `f`.
    pub fn new(base_eval_table: &[F], z: &[F]) -> Result<Self, BaseFoldPcsError> {
        let dimension = crate::multilinear::log2_exact_power_of_two(
            base_eval_table.len(),
            "sumcheck evaluation table",
        )?;
        if z.len() != dimension {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck point",
                expected: dimension,
                actual: z.len(),
            });
        }

        Ok(Self {
            z: z.to_vec(),
            cur_k: dimension,
            f_eval_table: lift_base_slice::<F, E>(base_eval_table),
            prefix_eq_by_vars: precompute_prefix_eq_by_vars(z),
            suffix_eq_prod: E::one(),
        })
    }

    /// Returns the number of variables that remain unfixed.
    pub const fn remaining_vars(&self) -> usize {
        self.cur_k
    }

    /// Returns the current degree-2 sumcheck polynomial.
    pub fn current_polynomial(&self) -> Result<ExtensionQuadraticPoly<E>, BaseFoldPcsError> {
        if self.cur_k == 0 {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck remaining vars",
                expected: 1,
                actual: 0,
            });
        }

        let half = 1_usize << (self.cur_k - 1);
        if self.f_eval_table.len() != (1_usize << self.cur_k) {
            return Err(BaseFoldPcsError::InvalidLength {
                what: "sumcheck state",
                expected: 1_usize << self.cur_k,
                actual: self.f_eval_table.len(),
            });
        }

        let prefix = &self.prefix_eq_by_vars[self.cur_k - 1];
        let z_k = self.z[self.cur_k - 1];
        let factor0 = F::one() - z_k;
        let delta_factor = z_k - factor0;

        let (f0_values, f1_values) = self.f_eval_table.split_at(half);
        let (sum_f0, sum_delta_f) = (0..half)
            .into_par_iter()
            .map(|mask| {
                let f0 = f0_values[mask];
                let delta_f = f1_values[mask] - f0;
                (f0.mul_base(prefix[mask]), delta_f.mul_base(prefix[mask]))
            })
            .reduce(
                || (E::zero(), E::zero()),
                |(left_f0, left_delta), (right_f0, right_delta)| {
                    (left_f0 + right_f0, left_delta + right_delta)
                },
            );

        let scaled_sum_f0 = self.suffix_eq_prod * sum_f0;
        let scaled_sum_delta_f = self.suffix_eq_prod * sum_delta_f;
        Ok(ExtensionQuadraticPoly {
            a0: scaled_sum_f0.mul_base(factor0),
            a1: scaled_sum_f0.mul_base(delta_factor) + scaled_sum_delta_f.mul_base(factor0),
            a2: scaled_sum_delta_f.mul_base(delta_factor),
        })
    }

    /// Applies the verifier challenge for the current variable.
    pub fn receive_challenge(&mut self, challenge: E) -> Result<(), BaseFoldPcsError> {
        if self.cur_k == 0 {
            return Err(BaseFoldPcsError::InvalidDimension {
                what: "sumcheck remaining vars",
                expected: 1,
                actual: 0,
            });
        }

        let z_i = self.z[self.cur_k - 1];
        let eq =
            E::lift_base(eq_factor(z_i, F::zero())) + challenge.mul_base(z_i - (F::one() - z_i));
        self.suffix_eq_prod = self.suffix_eq_prod * eq;

        let half = self.f_eval_table.len() / 2;
        let (left, right) = self.f_eval_table.split_at_mut(half);
        left.par_iter_mut()
            .zip(right.par_iter().copied())
            .for_each(|(f0_slot, f1)| {
                let f0 = *f0_slot;
                *f0_slot = f0 + ((f1 - f0) * challenge);
            });
        self.f_eval_table.truncate(half);
        self.cur_k -= 1;
        Ok(())
    }

    /// Returns the remaining monomial coefficients after all received challenges.
    pub fn current_monomial_coeffs(&self) -> Result<Vec<E>, BaseFoldPcsError> {
        monomial_coeffs_from_boolean_eval_table(&self.f_eval_table)
    }
}

/// Evaluates a degree-2 extension polynomial.
pub fn eval_extension_quadratic_poly<E: basefold_field::traits::BfElement>(
    polynomial: &ExtensionQuadraticPoly<E>,
    point: E,
) -> E {
    polynomial.a0 + ((polynomial.a1 + (polynomial.a2 * point)) * point)
}

/// Checks the extension sumcheck recursion.
pub fn check_extension_sumcheck_relations<F, E>(
    polynomials: &[ExtensionQuadraticPoly<E>],
    challenges: &[E],
    claimed_y: F,
) -> bool
where
    F: BfElement,
    E: ExtensionChallengeField<F>,
{
    if polynomials.len() != challenges.len() {
        return false;
    }
    if polynomials.is_empty() {
        return true;
    }

    let zero = E::zero();
    let one = E::one();
    if eval_extension_quadratic_poly(polynomials.last().expect("non-empty"), zero)
        + eval_extension_quadratic_poly(polynomials.last().expect("non-empty"), one)
        != E::lift_base(claimed_y)
    {
        return false;
    }

    for level in 1..polynomials.len() {
        let lhs = eval_extension_quadratic_poly(&polynomials[level - 1], zero)
            + eval_extension_quadratic_poly(&polynomials[level - 1], one);
        let rhs = eval_extension_quadratic_poly(&polynomials[level], challenges[level]);
        if lhs != rhs {
            return false;
        }
    }

    true
}

/// Checks the base-field sumcheck recursion.
pub fn check_base_sumcheck_relations<F>(
    polynomials: &[QuadraticPoly<F>],
    challenges: &[F],
    claimed_y: F,
) -> bool
where
    F: BfElement,
{
    if polynomials.len() != challenges.len() {
        return false;
    }
    if polynomials.is_empty() {
        return true;
    }

    let zero = F::zero();
    let one = F::one();
    if polynomials.last().expect("non-empty").eval(zero)
        + polynomials.last().expect("non-empty").eval(one)
        != claimed_y
    {
        return false;
    }

    for level in 1..polynomials.len() {
        let lhs = polynomials[level - 1].eval(zero) + polynomials[level - 1].eval(one);
        let rhs = polynomials[level].eval(challenges[level]);
        if lhs != rhs {
            return false;
        }
    }

    true
}
