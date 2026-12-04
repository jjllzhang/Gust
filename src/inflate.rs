use p3_binary_field::{BinaryField128, Ghash128, TowerLevel, poly_basis};
use p3_field::{Algebra, Field, PackedValue, PrimeCharacteristicRing};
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

type Packed = <Ghash128 as Field>::Packing;

impl SparseParity<BinaryField128> {
    pub(crate) fn fill_bf128(&self, matrix: &mut RowMajorMatrix<BinaryField128>) {
        assert_eq!(matrix.height(), self.n);
        if self.supports.is_empty() {
            return;
        }
        if !poly_basis::HAS_HARDWARE_CLMUL || Packed::WIDTH == 1 || self.weight > 32 {
            return self.fill_parity(matrix);
        }
        match matrix.width {
            4 => self.fill_polynomial::<4>(matrix),
            8 => self.fill_polynomial::<8>(matrix),
            16 => self.fill_polynomial::<16>(matrix),
            32 => self.fill_polynomial::<32>(matrix),
            _ => self.fill_parity(matrix),
        }
    }

    fn fill_polynomial<const W: usize>(&self, matrix: &mut RowMajorMatrix<BinaryField128>) {
        // The native rows are local to this in-progress tree. Convert in place while
        // they are read repeatedly; neither a duplicate codeword nor a second setup
        // table is needed. Restore every native word before any caller can hash it.
        let native_len = matrix.values.len();
        let total = self.height() * W;
        matrix.values.reserve_exact(total - native_len);
        let ptr = matrix.values.as_mut_ptr();
        // SAFETY: reserve_exact covers total elements. The two slices are disjoint;
        // only the original prefix is initialized. The vector is not used while
        // the slices below are live.
        let (native, parity) = unsafe {
            (
                std::slice::from_raw_parts_mut(ptr, native_len),
                std::slice::from_raw_parts_mut(
                    ptr.add(native_len).cast::<std::mem::MaybeUninit<_>>(),
                    total - native_len,
                ),
            )
        };
        let native = BinaryField128::as_repr_slice_mut(native);
        const BASIS_CHUNK: usize = 1 << 14;
        native
            .par_chunks_mut(BASIS_CHUNK)
            .for_each(poly_basis::from_tower_slice);
        let native_view: &[u128] = native;
        let w = self.weight;
        const BLOCK: usize = 64;
        parity
            .par_chunks_mut(W * BLOCK)
            .zip(self.supports.par_chunks(w * BLOCK))
            .zip(BinaryField128::as_repr_slice(&self.coefficients).par_chunks(w * BLOCK))
            // Keep only Vec headers in Rayon frames, not two large arrays.
            // Reuse directly heap-allocated scratch across blocks in each job.
            .with_min_len(16)
            .for_each_init(
                || (vec![0u128; BLOCK * w], vec![0u128; BLOCK * W]),
                |(coeff, values), ((out, supports), coefficients)| {
                    let rows = out.len() / W;
                    debug_assert_eq!(out.len(), rows * W);
                    debug_assert_eq!(supports.len(), rows * w);
                    debug_assert_eq!(coefficients.len(), rows * w);
                    let coeff = &mut coeff[..rows * w];
                    let values = &mut values[..rows * W];
                    coeff.copy_from_slice(coefficients);
                    poly_basis::from_tower_slice(coeff);

                    // Only the active prefixes are converted or copied. Overwrite
                    // every active lane even for the final partial block.
                    for ((row, support), coeff) in values
                        .chunks_exact_mut(W)
                        .zip(supports.chunks_exact(w))
                        .zip(coeff.chunks_exact(w))
                    {
                        row.copy_from_slice(&polynomial_row::<W>(native_view, support, coeff));
                    }
                    poly_basis::to_tower_slice(values);
                    for (dst, &value) in out.iter_mut().zip(values.iter()) {
                        dst.write(BinaryField128::from_repr(value));
                    }
                },
            );
        native
            .par_chunks_mut(BASIS_CHUNK)
            .for_each(poly_basis::to_tower_slice);
        // SAFETY: parity is an exact partition of the spare output prefix, with
        // one fully initialized W-element result per support/coefficients row.
        unsafe { matrix.values.set_len(total) };
    }
}

#[inline]
fn polynomial_row<const W: usize>(
    native: &[u128],
    support: &[u32],
    coefficients: &[u128],
) -> [u128; W] {
    let mut sums = [Packed::ZERO; W];
    let sums = &mut sums[..W / Packed::WIDTH];
    for (&row, &c) in support.iter().zip(coefficients) {
        let start = row as usize * W;
        let source = &native[start..start + W];
        let scalar = Packed::broadcast(Ghash128::from_repr(c));
        for (acc, src) in sums.iter_mut().zip(source.chunks_exact(Packed::WIDTH)) {
            *acc += Packed::from_fn(|i| Ghash128::from_repr(src[i])) * scalar;
        }
    }
    std::array::from_fn(|i| sums[i / Packed::WIDTH].extract(i % Packed::WIDTH).to_repr())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf128_parity_matches_naive() {
        let mut tape =
            blake3::Hasher::new_derive_key("Gust BF128 sparse parity test").finalize_xof();
        // n=32, height=2048 gives 31 whole blocks then a short block;
        // this covers scratch reuse across blocks in indexed Rayon jobs.
        for (n, height, w) in [
            (32, 32, 0),
            (32, 128, 16),
            (32, 2048, 16),
            (32, 128, 20),
            (64, 128, 33),
        ] {
            let mut parity = SparseParity::<BinaryField128>::new(n, height, w, 1, &[19; 32]);
            if let Some(x) = parity.coefficients.first_mut() {
                *x = BinaryField128::ZERO;
            }
            for width in [2, 4, 8, 16, 32] {
                let values = (0..n * width)
                    .map(|_| BinaryField128::sample(&mut tape))
                    .collect();
                let mut actual = RowMajorMatrix::new(values, width);
                let mut expected = actual.clone();
                parity.fill_bf128(&mut actual);
                parity.fill_parity(&mut expected);
                assert_eq!(actual.values, expected.values);
            }
        }
    }
}
