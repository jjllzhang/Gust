//! Rate-half chains with radix-eight Pascal levels and a QA or RS bottom.

use hyperfold_pcs::{
    base_code::{qa_scaled_units, wht_in_place},
    matrix_h::LocalMatrix,
    params::{HyperFoldConfig, diagonal_forward},
};
use p3_field::{Algebra, Field, batch_multiplicative_inverse};
use rayon::prelude::*;

use crate::fields::{Sample, sample_nonzero, setup_tape};

const R: usize = 8;
type Diagonal<F> = [F; R - 1];

struct Level<F> {
    forward: Vec<Diagonal<F>>,
    inverse: Vec<Diagonal<F>>,
}

pub(super) struct P8Qa<F> {
    mixer: LocalMatrix<F>,
    seed: Bottom<F>,
    seed_k: usize,
    levels: Vec<Level<F>>,
}

enum Bottom<F> {
    Qa { scaled: Vec<F>, gs: Vec<F> },
    Rs { twiddles: Vec<F> },
}

impl<F: Field> Bottom<F> {
    fn qa(scaled: Vec<F>) -> Self {
        let mut gs = scaled.clone();
        wht_in_place(&mut gs);
        Self::Qa { scaled, gs }
    }
}

impl<F: Sample> P8Qa<F> {
    pub(super) fn new(k: usize, seed_k: usize, seed: &[u8; 32]) -> Self {
        assert!(seed_k.is_power_of_two() && k >= seed_k && k.is_power_of_two());
        assert!((k.ilog2() - seed_k.ilog2()).is_multiple_of(3));
        let divisor = F::from_usize(seed_k).inverse();
        let scaled: Vec<F> = (0..seed_k)
            .map(|u| sample_nonzero::<F>(&mut setup_tape(seed, b"p8qa-base", 0, u)) * divisor)
            .collect();
        Self::with_diagonals(k, seed_k, Bottom::qa(scaled), |level, stride| {
            (0..stride)
                .into_par_iter()
                .map(|h| {
                    let mut tape = setup_tape(seed, b"p8qa-diagonal", level, h);
                    std::array::from_fn(|_| sample_nonzero(&mut tape))
                })
                .collect()
        })
    }

    pub(super) fn paired(config: HyperFoldConfig, seed: &[u8; 32], fft_root: Option<F>) -> Self {
        let seed_k = config.k0();
        let bottom = match fft_root {
            Some(root) => Bottom::Rs {
                twiddles: root.powers().take(seed_k).collect(),
            },
            None => Bottom::qa(qa_scaled_units(config, seed, F::sample)),
        };
        // Gust commits the interleaved CHILD encodings of the native top
        // transform. HyperFold applies the final local Pascal mixer to them.
        Self::with_diagonals(
            1 << config.log_k(config.depth() - 1),
            seed_k,
            bottom,
            |j, stride| {
                assert_eq!(stride, config.n(j));
                let forward = diagonal_forward(config, j + 1, seed, F::sample);
                forward
                    .chunks_exact(R - 1)
                    .map(|d| d.try_into().unwrap())
                    .collect()
            },
        )
    }

    fn with_diagonals(
        k: usize,
        seed_k: usize,
        seed: Bottom<F>,
        forward: impl Fn(usize, usize) -> Vec<Diagonal<F>>,
    ) -> Self {
        let mut levels = Vec::new();
        let mut stride = 2 * seed_k;
        while stride < 2 * k {
            let forward = forward(levels.len(), stride);
            let inverse = forward
                .par_chunks(2048)
                .flat_map_iter(|chunk| {
                    let mut inverses =
                        batch_multiplicative_inverse(chunk.as_flattened()).into_iter();
                    (0..chunk.len()).map(move |_| std::array::from_fn(|_| inverses.next().unwrap()))
                })
                .collect();
            levels.push(Level { forward, inverse });
            stride *= R;
        }
        Self {
            mixer: LocalMatrix::new(R),
            seed,
            seed_k,
            levels,
        }
    }
}

impl<F: Field> P8Qa<F> {
    pub(super) fn seed_dimension(&self) -> usize {
        self.seed_k
    }

    pub(super) fn table_bytes(&self) -> usize {
        let bottom = match &self.seed {
            Bottom::Qa { scaled, gs } => {
                size_of_val(scaled.as_slice()) + size_of_val(gs.as_slice())
            }
            Bottom::Rs { twiddles } => size_of_val(twiddles.as_slice()),
        };
        bottom
            + size_of_val(self.mixer.matrix.as_slice())
            + size_of_val(self.mixer.inverse.as_slice())
            + self
                .levels
                .iter()
                .map(|l| size_of_val(l.forward.as_slice()) + size_of_val(l.inverse.as_slice()))
                .sum::<usize>()
    }

    fn levels(&self, k: usize) -> &[Level<F>] {
        &self.levels[..((k.ilog2() - self.seed_dimension().ilog2()) / 3) as usize]
    }

    pub(super) fn encode<E: Field + Algebra<F>, const W: usize, const PARALLEL: bool>(
        &self,
        msg: &[E],
        k: usize,
    ) -> Vec<E> {
        let seed_k = self.seed_dimension();
        let levels = self.levels(k);
        let blocks = k / seed_k;
        let mut word = E::zero_vec(2 * k * W);
        let seed_block = |(i, block): (usize, &mut [E])| {
            // Reverse only the recursive digits, not the index within the QA block.
            let lane = reverse_octal(i, levels.len());
            let (systematic, parity) = block.split_at_mut(seed_k * W);
            for (v, row) in systematic.chunks_exact_mut(W).enumerate() {
                row.copy_from_slice(&msg[(v * blocks + lane) * W..][..W]);
            }
            match &self.seed {
                Bottom::Qa { scaled, .. } => {
                    parity.copy_from_slice(systematic);
                    qa_parity::<F, E, W>(parity, scaled);
                }
                Bottom::Rs { twiddles } => seed_fft::<F, E, W>(block, twiddles),
            }
        };
        if PARALLEL {
            word.par_chunks_exact_mut(2 * seed_k * W)
                .enumerate()
                .for_each(seed_block);
        } else {
            word.chunks_exact_mut(2 * seed_k * W)
                .enumerate()
                .for_each(seed_block);
        }
        for level in levels {
            mix::<F, E, W, false, PARALLEL>(&mut word, &level.forward);
        }
        word
    }

    pub(super) fn transpose<E: Field + Algebra<F>>(&self, mut y: Vec<E>, k: usize) -> Vec<E> {
        let levels = self.levels(k);
        let seed_k = self.seed_dimension();
        let blocks = k / seed_k;
        for level in levels.iter().rev() {
            mix::<F, E, 1, true, true>(&mut y, &level.forward);
        }
        y.par_chunks_exact_mut(2 * seed_k)
            .for_each(|block| match &self.seed {
                Bottom::Qa { scaled, .. } => {
                    let (systematic, parity) = block.split_at_mut(seed_k);
                    qa_parity::<F, E, 1>(parity, scaled);
                    for (x, p) in systematic.iter_mut().zip(parity) {
                        *x += *p;
                    }
                }
                Bottom::Rs { twiddles } => seed_fft::<F, E, 1>(block, twiddles),
            });
        (0..k)
            .into_par_iter()
            .map(|i| {
                let lane = reverse_octal(i % blocks, levels.len());
                y[lane * 2 * seed_k + i / blocks]
            })
            .collect()
    }

    pub(super) fn decompose<E: Field + Algebra<F>>(&self, word: &[E], k: usize, out: &mut [E]) {
        let level = self.levels(k).last().unwrap();
        let stride = level.inverse.len();
        out.par_chunks_exact_mut(R)
            .enumerate()
            .for_each(|(h, row)| {
                let mut fiber = std::array::from_fn(|s| word[h + s * stride]);
                self.mixer.unscale_inverse(&mut fiber, &level.inverse[h]);
                row.copy_from_slice(&fiber);
            });
    }

    pub(super) fn column(&self, k: usize, mut address: usize) -> Vec<F> {
        let factors: Vec<_> = self
            .levels(k)
            .iter()
            .rev()
            .map(|level| self.column_factor(level, &mut address))
            .collect();
        let seed_k = self.seed_dimension();
        let mut col = match &self.seed {
            Bottom::Qa { .. } if address < seed_k => {
                let mut col = F::zero_vec(seed_k);
                col[address] = F::ONE;
                col
            }
            Bottom::Qa { gs, .. } => (0..seed_k).map(|v| gs[(address - seed_k) ^ v]).collect(),
            Bottom::Rs { twiddles } => twiddles[1]
                .exp_u64(address as u64)
                .powers()
                .take(seed_k)
                .collect(),
        };
        for factor in factors.into_iter().rev() {
            col = col
                .into_iter()
                .flat_map(|c| factor.map(|f| c * f))
                .collect();
        }
        col
    }

    pub(super) fn split_column(&self, k: usize, mut address: usize) -> (usize, Vec<F>) {
        let coeffs = self.column_factor(self.levels(k).last().unwrap(), &mut address);
        (address, coeffs.to_vec())
    }

    pub(super) fn contract<E: Field + Algebra<F>>(
        &self,
        k: usize,
        mut address: usize,
        row_weights: &[E; R],
    ) -> (usize, E) {
        let level = self.levels(k).last().unwrap();
        let coeffs = self.column_factor(level, &mut address);
        (
            address,
            row_weights.iter().zip(coeffs).map(|(&a, b)| a * b).sum(),
        )
    }

    fn column_factor(&self, level: &Level<F>, address: &mut usize) -> [F; R] {
        let stride = level.forward.len();
        let s = *address / stride;
        *address %= stride;
        let d = &level.forward[*address];
        std::array::from_fn(|b| {
            self.mixer.matrix[s * R + b] * if b == 0 { F::ONE } else { d[b - 1] }
        })
    }
}

// The native Goldilocks RS seed uses coefficient messages and natural
// subgroup evaluations. The DFT is symmetric, so the adjoint uses it too.
fn seed_fft<F: Field, E: Field + Algebra<F>, const W: usize>(buf: &mut [E], twiddles: &[F]) {
    let n = buf.len() / W;
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.ilog2());
        if i < j {
            for u in 0..W {
                buf.swap(i * W + u, j * W + u);
            }
        }
    }
    for half in (0..n.ilog2()).map(|b| 1 << b) {
        for block in buf.chunks_exact_mut(2 * half * W) {
            let (lo, hi) = block.split_at_mut(half * W);
            for (i, (lo, hi)) in lo
                .chunks_exact_mut(W)
                .zip(hi.chunks_exact_mut(W))
                .enumerate()
            {
                let t = twiddles[i * n / (2 * half)];
                for (a, b) in lo.iter_mut().zip(hi) {
                    let rhs = *b * t;
                    *b = *a - rhs;
                    *a += rhs;
                }
            }
        }
    }
}

fn reverse_octal(mut i: usize, digits: usize) -> usize {
    let mut rev = 0;
    for _ in 0..digits {
        rev = (rev << 3) | (i & 7);
        i >>= 3;
    }
    rev
}

fn qa_parity<F: Field, E: Field + Algebra<F>, const W: usize>(buf: &mut [E], scaled: &[F]) {
    wht_width::<E, W>(buf);
    for (row, &scale) in buf.chunks_exact_mut(W).zip(scaled) {
        for x in row {
            *x *= scale;
        }
    }
    wht_width::<E, W>(buf);
}

fn wht_width<E: Field, const W: usize>(buf: &mut [E]) {
    if W == 1 {
        wht_in_place(buf);
        return;
    }
    let mut half = W;
    while half < buf.len() {
        for block in buf.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (x, y) in lo.iter_mut().zip(hi) {
                let a = *x;
                *x += *y;
                *y = a - *y;
            }
        }
        half *= 2;
    }
}

// The Pascal upper/lower circuit from HyperFold's LocalMatrix::forward,
// separated from diagonal scaling so the adjoint uses the same unscaled map.
fn pascal<E: Field>(x: &mut [E; R]) {
    for stage in (0..R - 1).rev() {
        for j in stage + 1..R {
            x[j - 1] += x[j];
        }
    }
    for stage in 0..R - 1 {
        for j in (stage + 1..R).rev() {
            x[j] += x[j - 1];
        }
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
    diags: &[Diagonal<F>],
) {
    let plane = diags.len() * W;
    let group = |block: &mut [E]| {
        let mut chunks = block.chunks_exact_mut(plane);
        let lanes = std::array::from_fn(|_| chunks.next().unwrap());
        mix_group::<F, E, W, TRANSPOSE, PARALLEL>(lanes, diags);
    };
    if PARALLEL {
        word.par_chunks_exact_mut(R * plane).for_each(group);
    } else {
        word.chunks_exact_mut(R * plane).for_each(group);
    }
}

fn mix_group<
    F: Field,
    E: Field + Algebra<F>,
    const W: usize,
    const TRANSPOSE: bool,
    const PARALLEL: bool,
>(
    mut lanes: [&mut [E]; R],
    diags: &[Diagonal<F>],
) {
    if PARALLEL && diags.len() * W > 4096 {
        let mid = diags.len() / 2;
        let mut lo: [&mut [E]; R] = std::array::from_fn(|_| &mut [] as &mut [E]);
        let mut hi: [&mut [E]; R] = std::array::from_fn(|_| &mut [] as &mut [E]);
        for (i, lane) in lanes.into_iter().enumerate() {
            (lo[i], hi[i]) = lane.split_at_mut(mid * W);
        }
        rayon::join(
            || mix_group::<F, E, W, TRANSPOSE, PARALLEL>(lo, &diags[..mid]),
            || mix_group::<F, E, W, TRANSPOSE, PARALLEL>(hi, &diags[mid..]),
        );
    } else {
        for (h, d) in diags.iter().enumerate() {
            for u in 0..W {
                let off = h * W + u;
                let mut x = std::array::from_fn(|s| lanes[s][off]);
                if !TRANSPOSE {
                    scale(&mut x, d);
                }
                pascal(&mut x);
                if TRANSPOSE {
                    scale(&mut x, d);
                }
                for (lane, v) in lanes.iter_mut().zip(x) {
                    lane[off] = v;
                }
            }
        }
    }
}

fn scale<F: Field, E: Field + Algebra<F>>(x: &mut [E; R], d: &Diagonal<F>) {
    for (v, &s) in x[1..].iter_mut().zip(d) {
        *v *= s;
    }
}
