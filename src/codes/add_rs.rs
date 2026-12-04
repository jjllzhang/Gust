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

    /// The first half-rate butterfly maps (a, 0) to (a, a). Initialize those
    /// two cosets directly, so the retained input is never copied or zeroed
    /// serially and no butterfly reads the padded zeros.
    pub(super) fn encode_half_rate<E: Field + Algebra<F>, const W: usize>(
        &self,
        msg: &[E],
    ) -> Vec<E> {
        let len = msg.len();
        let mut word = Vec::with_capacity(2 * len);
        let (lo, hi) = word.spare_capacity_mut()[..2 * len].split_at_mut(len);
        const GRAIN: usize = 4096;
        lo.par_chunks_mut(GRAIN)
            .zip(hi.par_chunks_mut(GRAIN))
            .zip(msg.par_chunks(GRAIN))
            .for_each(|((lo, hi), src)| {
                for ((lo, hi), &src) in lo.iter_mut().zip(hi).zip(src) {
                    lo.write(src);
                    hi.write(src);
                }
            });
        // SAFETY: The parallel traversal above initialized every slot in the
        // exact 2*len prefix. E is Copy; unwinding before here leaves length zero.
        unsafe { word.set_len(2 * len) };
        self.transform_from::<E, W, true, false>(&mut word, 1);
        word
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
        self.transform_from::<E, W, P, ADJOINT>(buf, 0);
    }

    fn transform_from<E: Field + Algebra<F>, const W: usize, const P: bool, const ADJOINT: bool>(
        &self,
        buf: &mut [E],
        skip_levels: usize,
    ) {
        let bits = (buf.len() / W).ilog2() as usize;
        for step in skip_levels..bits {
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
    fn basis<F: TowerLevel>(v: usize, x: F) -> F {
        (0..6)
            .filter(|&j| v >> j & 1 == 1)
            .map(|j| (0..1 << j).map(|i| x - point::<F>(i)).product::<F>())
            .product()
    }

    #[test]
    fn add_rs128_operators_match_naive() {
        let mut tape =
            blake3::Hasher::new_derive_key("Gust BF128 Add-RS operator test").finalize_xof();
        let (k, lanes) = (64, 4);
        let code = Code::add_rs(k);
        let message: Vec<_> = (0..k * lanes).map(|_| E::sample(&mut tape)).collect();
        assert!(
            message
                .iter()
                .any(|x| <E as p3_field::ExtensionField<F>>::as_base(x).is_none())
        );
        let word = code.encode_rows(message.clone(), lanes);
        assert_eq!(
            code.encode_add_rs_commit(&message, lanes).values,
            word.values
        );
        // The accelerated BF128 domain embeds Gust's BF64 Cantor domain, including
        // every direction needed by the largest benchmark first tree.
        for bit in 0..25 {
            assert_eq!(E::cantor_basis(bit), E::from(F::cantor_basis(bit)));
        }
        let y: Vec<_> = (0..2 * k).map(|_| E::sample(&mut tape)).collect();
        let mut adjoint = vec![E::ZERO; k];
        for (h, &y) in y.iter().enumerate() {
            let x = point::<E>(h);
            let column: Vec<_> = (0..k).map(|v| basis(v, x)).collect();
            for u in 0..lanes {
                let want: E = column
                    .iter()
                    .enumerate()
                    .map(|(v, &c)| message[lanes * v + u] * c)
                    .sum();
                assert_eq!(word.values[lanes * h + u], want);
            }
            for (acc, c) in adjoint.iter_mut().zip(column) {
                *acc += y * c;
            }
        }
        assert_eq!(code.transpose_encode(y), adjoint);

        let alpha: Vec<_> = (0..2).map(|_| E::sample(&mut tape)).collect();
        let weights = crate::beep::eq_table::<_, false>(&alpha);
        let fold = |row: &[E]| row.iter().zip(&weights).map(|(&x, &w)| x * w).sum::<E>();
        let folded: Vec<_> = word.values.chunks_exact(lanes).map(fold).collect();
        let child = code.child(2);
        let child_coeffs = message.chunks_exact(lanes).map(fold).collect();
        assert_eq!(
            code.decompose(&folded, 2).values,
            child.encode_rows(child_coeffs, lanes).values
        );
    }

    #[test]
    fn add_rs128_commit_interleaves_match_native() {
        let mut tape = blake3::Hasher::new_derive_key("Gust Add-RS interleaves").finalize_xof();
        // Cover every supported interleave and a one-row message (no remaining FFT stages).
        for k in [1, 64] {
            let code = Code::add_rs(k);
            let native = AddRs::<F>::new(k.ilog2() as usize + 1);
            for rows in [2, 4, 8, 16, 32] {
                let message: Vec<_> = (0..k * rows).map(|_| E::sample(&mut tape)).collect();
                let want = code.encode_rows(message.clone(), rows);
                let got = code.encode_add_rs_commit(&message, rows);
                assert_eq!(got.width, want.width);
                assert_eq!(got.values, want.values);
                let fallback = match rows {
                    2 => native.encode_half_rate::<_, 2>(&message),
                    4 => native.encode_half_rate::<_, 4>(&message),
                    8 => native.encode_half_rate::<_, 8>(&message),
                    16 => native.encode_half_rate::<_, 16>(&message),
                    32 => native.encode_half_rate::<_, 32>(&message),
                    _ => unreachable!(),
                };
                assert_eq!(fallback, want.values);
            }
        }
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
