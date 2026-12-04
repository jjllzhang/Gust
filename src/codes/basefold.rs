//! BaseFold butterflies with Gust's low-bit-first message order.

use std::sync::Arc;

use p3_field::{Algebra, Field, batch_multiplicative_inverse_map};
use rayon::prelude::*;

use crate::basefold::EXPANSION;

pub(super) struct BaseFold<F> {
    k0: usize,
    parity_transposed: Arc<[F]>,
    levels: Vec<Level<F>>,
}

struct Level<F> {
    twists: Vec<F>,
    inv_twice_twists: Vec<F>,
}

impl<F: Field> BaseFold<F> {
    pub(super) fn new(k0: usize, parity_transposed: Arc<[F]>, diagonals: Vec<Vec<F>>) -> Self {
        assert!(k0.is_power_of_two());
        assert_eq!(parity_transposed.len(), k0 * k0);
        let levels = diagonals
            .into_iter()
            .enumerate()
            .map(|(level, twists)| {
                assert_eq!(twists.len(), (EXPANSION * k0) << level);
                let mut inv_twice_twists = F::zero_vec(twists.len());
                batch_multiplicative_inverse_map(&twists, |t| t.double(), &mut inv_twice_twists);
                Level {
                    twists,
                    inv_twice_twists,
                }
            })
            .collect();
        Self {
            k0,
            parity_transposed,
            levels,
        }
    }

    pub(super) fn seed_dimension(&self) -> usize {
        self.k0
    }

    pub(super) fn table_bytes(&self) -> usize {
        size_of_val(self.parity_transposed.as_ref())
            + self
                .levels
                .iter()
                .map(|level| {
                    size_of_val(level.twists.as_slice())
                        + size_of_val(level.inv_twice_twists.as_slice())
                })
                .sum::<usize>()
    }

    fn levels(&self, k: usize) -> &[Level<F>] {
        assert!(k >= self.k0 && k.is_power_of_two());
        &self.levels[..(k.ilog2() - self.k0.ilog2()) as usize]
    }

    pub(super) fn encode<E: Field + Algebra<F>, const W: usize, const PARALLEL: bool>(
        &self,
        msg: &[E],
        k: usize,
    ) -> Vec<E> {
        let levels = self.levels(k);
        let mut word = vec![E::ZERO; EXPANSION * k * W];
        let bits = k.ilog2() as usize;
        let k0 = self.k0;
        // Full message-bit reversal, including the seed coordinates. The
        // systematic prefix doubles as the contiguous input for parity.
        let seed_block = |(i, block): (usize, &mut [E])| {
            let (systematic, parity) = block.split_at_mut(k0 * W);
            for (a, slot) in systematic.chunks_exact_mut(W).enumerate() {
                let start = reverse_bits(i * k0 + a, bits) * W;
                slot.copy_from_slice(&msg[start..][..W]);
            }
            for (slot, column) in parity
                .chunks_exact_mut(W)
                .zip(self.parity_transposed.chunks_exact(k0))
            {
                let mut sum = [E::ZERO; W];
                for (input, &coeff) in systematic.chunks_exact(W).zip(column) {
                    for (dst, &x) in sum.iter_mut().zip(input) {
                        *dst += x * coeff;
                    }
                }
                slot.copy_from_slice(&sum);
            }
        };
        if PARALLEL {
            word.par_chunks_exact_mut(EXPANSION * k0 * W)
                .enumerate()
                .for_each(seed_block);
        } else {
            word.chunks_exact_mut(EXPANSION * k0 * W)
                .enumerate()
                .for_each(seed_block);
        }
        for level in levels {
            mix::<F, E, W, false, PARALLEL>(&mut word, &level.twists);
        }
        word
    }

    pub(super) fn transpose<E: Field + Algebra<F>>(&self, mut y: Vec<E>, k: usize) -> Vec<E> {
        let levels = self.levels(k);
        for level in levels.iter().rev() {
            mix::<F, E, 1, true, true>(&mut y, &level.twists);
        }
        let k0 = self.k0;
        y.par_chunks_exact_mut(EXPANSION * k0).for_each(|block| {
            let (systematic, parity) = block.split_at_mut(k0);
            for (&x, column) in parity.iter().zip(self.parity_transposed.chunks_exact(k0)) {
                for (z, &p) in systematic.iter_mut().zip(column) {
                    *z += x * p;
                }
            }
        });
        (0..k)
            .into_par_iter()
            .map(|i| {
                let native = reverse_bits(i, k.ilog2() as usize);
                y[(native / k0) * EXPANSION * k0 + native % k0]
            })
            .collect()
    }

    pub(super) fn decompose<E: Field + Algebra<F>>(
        &self,
        word: &[E],
        k: usize,
        bits: usize,
        values: &mut [E],
    ) {
        let rows = 1 << bits;
        let child_len = word.len() / rows;
        let half = F::TWO.inverse();
        values
            .par_chunks_exact_mut(rows)
            .enumerate()
            .for_each(|(h, row)| {
                let mut storage = [E::ZERO; 32];
                let fiber = &mut storage[..rows];
                for (s, value) in fiber.iter_mut().enumerate() {
                    *value = word[h + s * child_len];
                }
                for (r, level) in self.levels(k).iter().rev().take(bits).enumerate() {
                    let width = rows >> (r + 1);
                    for block in fiber.chunks_exact_mut(2 * width) {
                        let (plus, minus) = block.split_at_mut(width);
                        for (s, (p, m)) in plus.iter_mut().zip(minus).enumerate() {
                            let (a, b) = (*p, *m);
                            *p = (a + b) * half;
                            *m = (a - b) * level.inv_twice_twists[h + s * child_len];
                        }
                    }
                }
                // Inversion writes b0 first as the high lane bit; Gust needs it low.
                for (i, x) in row.iter_mut().enumerate() {
                    *x = fiber[reverse_bits(i, bits)];
                }
            });
    }

    pub(super) fn column(&self, k: usize, mut address: usize) -> Vec<F> {
        let factors: Vec<_> = self
            .levels(k)
            .iter()
            .rev()
            .map(|level| level.column_factor(&mut address))
            .collect();
        let k0 = self.k0;
        let bits = k0.ilog2() as usize;
        let mut column = if address < k0 {
            let mut unit = vec![F::ZERO; k0];
            unit[reverse_bits(address, bits)] = F::ONE;
            unit
        } else {
            let parity = &self.parity_transposed[(address - k0) * k0..][..k0];
            (0..k0).map(|i| parity[reverse_bits(i, bits)]).collect()
        };
        for t in factors.into_iter().rev() {
            column = column.into_iter().flat_map(|c| [c, c * t]).collect();
        }
        column
    }

    pub(super) fn split_column(
        &self,
        k: usize,
        mut address: usize,
        bits: usize,
    ) -> (usize, Vec<F>) {
        let mut lanes = Vec::with_capacity(1 << bits);
        lanes.push(F::ONE);
        for level in self.levels(k).iter().rev().take(bits) {
            let t = level.column_factor(&mut address);
            for i in 0..lanes.len() {
                lanes.push(lanes[i] * t);
            }
        }
        (address, lanes)
    }

    pub(super) fn contract<E: Field + Algebra<F>>(
        &self,
        k: usize,
        mut address: usize,
        alpha: &[E],
    ) -> (usize, E) {
        let factor = self
            .levels(k)
            .iter()
            .rev()
            .zip(alpha)
            .fold(E::ONE, |acc, (level, &a)| {
                let t = level.column_factor(&mut address);
                acc * (E::ONE - a + a * t)
            });
        (address, factor)
    }
}

impl<F: Field> Level<F> {
    fn column_factor(&self, address: &mut usize) -> F {
        let n = self.twists.len();
        let minus = *address >= n;
        *address %= n;
        let t = self.twists[*address];
        if minus { -t } else { t }
    }
}

fn reverse_bits(i: usize, bits: usize) -> usize {
    // Avoid a full-width shift for a one-symbol word.
    if bits == 0 {
        0
    } else {
        i.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

fn mix<
    F: Field,
    E: Field + Algebra<F>,
    const W: usize,
    const TRANSPOSE: bool,
    const PARALLEL: bool,
>(
    word: &mut [E],
    twists: &[F],
) {
    let plane = twists.len() * W;
    let mix_range = |ts: &[F], left: &mut [E], right: &mut [E]| {
        for ((a, b), &t) in left
            .chunks_exact_mut(W)
            .zip(right.chunks_exact_mut(W))
            .zip(ts)
        {
            for (u, v) in a.iter_mut().zip(b) {
                if TRANSPOSE {
                    let diff = *u - *v;
                    *u += *v;
                    *v = diff * t;
                } else {
                    let tv = *v * t;
                    *v = *u - tv;
                    *u += tv;
                }
            }
        }
    };
    let mix_block = |block: &mut [E]| {
        let (left, right) = block.split_at_mut(plane);
        if PARALLEL {
            // The final level has only one block; split that block into fibers too.
            const CHUNK: usize = 256;
            twists
                .par_chunks(CHUNK)
                .zip(left.par_chunks_mut(CHUNK * W))
                .zip(right.par_chunks_mut(CHUNK * W))
                .for_each(|((ts, a), b)| mix_range(ts, a, b));
        } else {
            mix_range(twists, left, right);
        }
    };
    if PARALLEL {
        word.par_chunks_exact_mut(2 * plane).for_each(mix_block);
    } else {
        word.chunks_exact_mut(2 * plane).for_each(mix_block);
    }
}
