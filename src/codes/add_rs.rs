//! Additive RS in the LCH basis on the nested binary-tower Cantor domains.
//!
//! S_j(x) = (x^2 + x) composed j times is the monic subspace polynomial
//! for the first j basis vectors; S_j(beta_j) = 1. The coefficient at
//! index v multiplies the product of S_j(x) over the set bits of v.

use p3_binary_field::TowerLevel;
use p3_field::{Algebra, Field};
use rayon::prelude::*;

pub(super) struct AddRs<F> {
    // Byte lookup tables for the linear map from Cantor indices to F.
    points: Vec<[F; 256]>,
}

impl<F: TowerLevel> AddRs<F> {
    pub(super) fn new(log_n: usize) -> Self {
        let points = (0..log_n.div_ceil(8))
            .map(|byte| {
                let mut table = [F::ZERO; 256];
                for i in 1usize..256 {
                    let bit = 8 * byte + i.trailing_zeros() as usize;
                    let x = if bit < log_n {
                        F::cantor_basis(bit)
                    } else {
                        F::ZERO
                    };
                    table[i] = table[i & (i - 1)] + x;
                }
                table
            })
            .collect();
        Self { points }
    }
}

impl<F: Field> AddRs<F> {
    pub(super) fn table_bytes(&self) -> usize {
        size_of_val(self.points.as_slice())
    }

    fn point(&self, mut address: usize) -> F {
        let mut x = F::ZERO;
        for table in &self.points {
            x += table[address & 255];
            address >>= 8;
            if address == 0 {
                break;
            }
        }
        debug_assert_eq!(address, 0);
        x
    }

    /// In-place forward or transpose butterfly with interleaved messages.
    /// Forward starts from zero-padded LCH coefficients; both use natural order.
    pub(super) fn transform<
        E: Field + Algebra<F>,
        const W: usize,
        const P: bool,
        const ADJOINT: bool,
    >(
        &self,
        buf: &mut [E],
    ) {
        let bits = (buf.len() / W).ilog2() as usize;
        for step in 0..bits {
            let j = if ADJOINT { step } else { bits - 1 - step };
            let size = W << (j + 1);
            let stage = |(i, block): (usize, &mut [E])| {
                let t = self.point(i << 1); // S_j at the start of the affine block.
                let (lo, hi) = block.split_at_mut(size / 2);
                let pair = |(a, b): (&mut E, &mut E)| butterfly::<_, _, ADJOINT>(a, b, t);
                if P && size >= 16384 {
                    lo.par_iter_mut().zip(hi).with_min_len(2048).for_each(pair);
                } else {
                    lo.iter_mut().zip(hi).for_each(pair);
                }
            };
            if P {
                buf.par_chunks_exact_mut(size).enumerate().for_each(stage);
            } else {
                buf.chunks_exact_mut(size).enumerate().for_each(stage);
            }
        }
    }

    pub(super) fn decompose<E: Field + Algebra<F>>(&self, word: &[E], bits: usize, out: &mut [E]) {
        let width = 1 << bits;
        // S_bits erases the low Cantor digits. Each consecutive width-sized
        // block is one affine fiber. Invert just its local butterflies.
        out.par_chunks_exact_mut(width)
            .zip(word.par_chunks_exact(width))
            .enumerate()
            .for_each(|(h, (row, fiber))| {
                row.copy_from_slice(fiber);
                for j in 0..bits {
                    for (i, block) in row.chunks_exact_mut(2 << j).enumerate() {
                        let t = self.point((h << (bits - j)) | (i << 1));
                        let (lo, hi) = block.split_at_mut(1 << j);
                        for (a, b) in lo.iter_mut().zip(hi) {
                            *b += *a;
                            *a += *b * t;
                        }
                    }
                }
            });
    }

    pub(super) fn lanes(&self, address: usize, bits: usize) -> Vec<F> {
        let mut values = Vec::with_capacity(1 << bits);
        values.push(F::ONE);
        for j in 0..bits {
            let t = self.point(address >> j);
            for i in 0..values.len() {
                values.push(values[i] * t);
            }
        }
        values
    }

    pub(super) fn contract<E: Field + Algebra<F>>(
        &self,
        address: usize,
        alpha: &[E],
    ) -> (usize, E) {
        let factor = alpha.iter().enumerate().fold(E::ONE, |f, (j, &a)| {
            f * (E::ONE - a + a * self.point(address >> j))
        });
        (address >> alpha.len(), factor)
    }
}

fn butterfly<F: Field, E: Field + Algebra<F>, const ADJOINT: bool>(a: &mut E, b: &mut E, t: F) {
    if ADJOINT {
        *a += *b;
        *b += *a * t;
    } else {
        *a += *b * t;
        *b += *a;
    }
}

#[cfg(test)]
mod tests {
    use p3_binary_field::{BinaryField64 as F, BinaryField128 as E};
    use p3_field::{PrimeCharacteristicRing, RawDataSerializable};
    use p3_matrix::Matrix;

    use super::*;
    use crate::{codes::Code, fields::Sample};

    fn point<F: TowerLevel>(a: usize) -> F {
        (0..7)
            .filter(|&j| a >> j & 1 == 1)
            .map(F::cantor_basis)
            .sum()
    }

    // Evaluate the subspace polynomials from their zero sets, independently
    // of the Cantor deletion and butterfly identities used in the encoder.
    fn basis(v: usize, x: F) -> F {
        (0..6)
            .filter(|&j| v >> j & 1 == 1)
            .map(|j| (0..1 << j).map(|i| x - point::<F>(i)).product::<F>())
            .product()
    }

    #[test]
    fn add_rs_operators_match_naive() {
        assert_eq!((F::NUM_BYTES, E::NUM_BYTES), (8, 16));
        let mut rng = blake3::Hasher::new_derive_key("Gust Add-RS operator test").finalize_xof();
        let k = 64;
        let code = Code::add_rs(k);
        let message: Vec<_> = (0..k).map(|_| F::sample(&mut rng)).collect();
        let full = code.encode(message.clone());
        let extended = code.encode(message.iter().copied().map(E::from).collect());
        assert_eq!(
            full.iter().copied().map(E::from).collect::<Vec<_>>(),
            extended
        );
        let y: Vec<_> = (0..2 * k).map(|_| E::sample(&mut rng)).collect();
        let mut adjoint = vec![E::ZERO; k];
        for a in 0..2 * k {
            let x = point::<F>(a);
            assert_eq!(point::<E>(a), E::from(x));
            let col: Vec<_> = (0..k).map(|v| basis(v, x)).collect();
            assert_eq!(col, code.column(a));
            assert_eq!(
                full[a],
                message.iter().zip(&col).map(|(&m, &c)| m * c).sum()
            );
            for (b, &c) in adjoint.iter_mut().zip(&col) {
                *b += y[a] * c;
            }
        }
        assert_eq!(adjoint, code.transpose_encode(y));
        for bits in 1..=5 {
            let rows = 1 << bits;
            let child = code.child(bits);
            let alpha: Vec<_> = (0..bits).map(|_| E::sample(&mut rng)).collect();
            let w = crate::beep::eq_table::<_, false>(&alpha);
            let decomposed = code.decompose(&extended, bits);
            assert_eq!(
                (decomposed.height(), decomposed.width()),
                (child.length(), rows)
            );
            assert_eq!(
                decomposed.values,
                child
                    .encode_rows(message.iter().copied().map(E::from).collect(), rows)
                    .values
            );
            for a in 0..2 * k {
                let (h, factor) = code.contract_column(a, &alpha, &w);
                let col = code.column(a);
                assert_eq!(h, a / rows);
                for (coeffs, c) in col.chunks_exact(rows).zip(child.column(h)) {
                    assert_eq!(
                        w.iter().zip(coeffs).map(|(&w, &x)| w * x).sum::<E>(),
                        factor * c
                    );
                }
            }
        }
    }
}
