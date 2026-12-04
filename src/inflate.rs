use p3_field::{Algebra, Field};
use p3_matrix::{Matrix, dense::RowMajorMatrix};
use rayon::prelude::*;

use crate::fields::{Sample, read_u64, setup_tape};

/// Systematic inflation. Each appended column occupies `weight` contiguous entries.
pub struct SparseParity<F> {
    n: usize,
    weight: usize,
    supports: Vec<u32>,
    coefficients: Vec<F>,
}

impl<F: Sample> SparseParity<F> {
    pub fn new(n: usize, height: usize, weight: usize, stage: usize, seed: &[u8; 32]) -> Self {
        assert!(n.is_power_of_two() && u32::try_from(n - 1).is_ok());
        assert!(height.is_power_of_two() && height >= n);
        let extra = height - n;
        assert!(if extra == 0 {
            weight == 0
        } else {
            stage > 0 && (1..=n).contains(&weight)
        });
        let mut supports = vec![0; extra * weight];
        let mut coefficients = F::zero_vec(extra * weight);
        if extra != 0 {
            supports
                .par_chunks_exact_mut(weight)
                .zip(coefficients.par_chunks_exact_mut(weight))
                .enumerate()
                .for_each(|(i, (support, coefficients))| {
                    let mut tape = setup_tape(seed, b"parity", stage, n + i);
                    for j in 0..weight {
                        support[j] = loop {
                            let r = (read_u64(&mut tape) & (n as u64 - 1)) as u32;
                            if !support[..j].contains(&r) {
                                break r;
                            }
                        };
                    }
                    // Draw independently from the full field, including zero.
                    for c in coefficients {
                        *c = F::sample(&mut tape);
                    }
                });
        }
        Self {
            n,
            weight,
            supports,
            coefficients,
        }
    }

    pub(crate) fn table_bytes(&self) -> usize {
        size_of_val(self.supports.as_slice()) + size_of_val(self.coefficients.as_slice())
    }

    pub fn height(&self) -> usize {
        self.n + self.supports.len().checked_div(self.weight).unwrap_or(0)
    }

    /// Expand one inflated generator column into native column terms.
    pub fn column_terms(&self, address: usize) -> impl Iterator<Item = (usize, F)> + '_ {
        assert!(address < self.height());
        let systematic = (address < self.n).then_some((address, F::ONE));
        let start = address.saturating_sub(self.n) * self.weight;
        let end = start + if systematic.is_some() { 0 } else { self.weight };
        systematic.into_iter().chain(
            self.supports[start..end]
                .iter()
                .zip(&self.coefficients[start..end])
                .map(|(&r, &c)| (r as usize, c)),
        )
    }

    /// Append parity rows in place, leaving the native prefix unchanged.
    pub fn fill_parity<E: Field + Algebra<F>>(&self, matrix: &mut RowMajorMatrix<E>) {
        assert_eq!(matrix.height(), self.n);
        if self.supports.is_empty() {
            return;
        }
        let width = matrix.width;
        matrix.values.resize(self.height() * width, E::ZERO);
        let (native, parity) = matrix.values.split_at_mut(self.n * width);
        parity
            .par_chunks_exact_mut(width)
            .zip(self.supports.par_chunks_exact(self.weight))
            .zip(self.coefficients.par_chunks_exact(self.weight))
            .for_each(|((row, support), coefficients)| {
                for (&r, &c) in support.iter().zip(coefficients) {
                    let source = &native[r as usize * width..][..width];
                    for (output, &input) in row.iter_mut().zip(source) {
                        *output += input * c;
                    }
                }
            });
    }
}
