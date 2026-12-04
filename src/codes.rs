//! Natural-coordinate base codes for Gust's low-bit-first interleave.

use std::{borrow::Cow, sync::Arc};

use hyperfold_pcs::params::{BaseCodeKind, BaseFieldKind, HyperFoldConfig};
use p3_binary_dft::{AdditiveNtt, PolyBasisNtt};
use p3_binary_field::{BinaryField64, BinaryField128, poly_basis};
use p3_dft::{Radix2DitParallel, TwoAdicSubgroupDft};
use p3_field::{Algebra, BasedVectorSpace, Field, TwoAdicField};
use p3_matrix::{
    Matrix,
    dense::{RowMajorMatrix, RowMajorMatrixView},
};
use rayon::prelude::*;

use crate::fields::{Goldilocks, Mersenne127, Sample};

mod add_rs;
mod basefold;
#[cfg(test)]
mod hfc_tests;
mod p8_qa;
use add_rs::AddRs;
use basefold::BaseFold;
use p8_qa::P8Qa;

type Dft<F> = fn(&Radix2DitParallel<F>, RowMajorMatrix<F>) -> RowMajorMatrix<F>;

enum Family<F> {
    Rs {
        root: fn(usize) -> F,
        fft: Radix2DitParallel<F>,
        dft: Dft<F>,
    },
    AddRs(AddRs<F>),
    P8Qa(P8Qa<F>),
    BaseFold(BaseFold<F>),
}

/// A view of one dimension in a shared native code chain.
pub struct Code<F> {
    k: usize,
    family: Arc<Family<F>>,
}

impl Code<Goldilocks> {
    pub fn hfc_rs(config: HyperFoldConfig, seed: &[u8; 32]) -> Self {
        assert_eq!(
            (config.base_field, config.backend),
            (BaseFieldKind::Goldilocks, BaseCodeKind::Rs)
        );
        Self::paired_hfc(
            config,
            seed,
            Some(Goldilocks::two_adic_generator(config.n(0).ilog2() as usize)),
        )
    }

    pub fn rs(k: usize) -> Self {
        assert!(k.is_power_of_two() && (k.ilog2() as usize) < Goldilocks::TWO_ADICITY);
        Self {
            k,
            family: Arc::new(Family::Rs {
                root: |n| Goldilocks::two_adic_generator(n.ilog2() as usize),
                fft: Radix2DitParallel::default(),
                dft: |fft, values| fft.dft_batch(values).to_row_major_matrix(),
            }),
        }
    }
}

impl Code<BinaryField64> {
    pub fn add_rs(k: usize) -> Self {
        assert!(k.is_power_of_two());
        Self {
            k,
            family: Arc::new(Family::AddRs(AddRs::new(k.ilog2() as usize + 1))),
        }
    }

    /// The unshifted initial half-rate encoding, borrowing the witness for later openings.
    pub(crate) fn encode_add_rs_commit(
        &self,
        message: &[BinaryField128],
        rows: usize,
    ) -> RowMajorMatrix<BinaryField128> {
        let Family::AddRs(code) = self.family.as_ref() else {
            unreachable!("only installed by BF128 Add-RS setup");
        };
        assert!([2, 4, 8, 16, 32].contains(&rows));
        assert_eq!(message.len(), self.k * rows);
        if poly_basis::HAS_HARDWARE_CLMUL {
            // The pinned NTT uses the same ordered Cantor basis in the compatible
            // BF128 tower. Its normalized W_j are (x^2+x)^j under composition,
            // so these are precisely Gust's LCH coefficients, not point values.
            // One padding bit, unchanged row-major interleave, natural addresses.
            // The NTT fuses the first padded group, uses polynomial coordinates
            // inside cache tiles, and restores tower words before Merkle hashing.
            return PolyBasisNtt.ntt_batch_borrowed(RowMajorMatrixView::new(message, rows), 1);
        }
        let values = match rows {
            2 => code.encode_half_rate::<_, 2>(message),
            4 => code.encode_half_rate::<_, 4>(message),
            8 => code.encode_half_rate::<_, 8>(message),
            16 => code.encode_half_rate::<_, 16>(message),
            32 => code.encode_half_rate::<_, 32>(message),
            _ => unreachable!("unsupported interleave width {rows}"),
        };
        RowMajorMatrix::new(values, rows)
    }
}

impl Code<Mersenne127> {
    pub fn hfc_qa(config: HyperFoldConfig, seed: &[u8; 32]) -> Self {
        assert_eq!(
            (config.base_field, config.backend),
            (BaseFieldKind::M127, BaseCodeKind::Qa)
        );
        Self::paired_hfc(config, seed, None)
    }
}

impl<F: Sample> Code<F> {
    fn paired_hfc(config: HyperFoldConfig, seed: &[u8; 32], root: Option<F>) -> Self {
        config.validate().unwrap();
        assert_eq!((config.mu0, config.r, config.c), (8, 8, 2));
        Self {
            k: 1 << config.log_k(config.depth() - 1),
            family: Arc::new(Family::P8Qa(P8Qa::paired(config, seed, root))),
        }
    }

    pub fn p8qa(k: usize, seed_k: usize, seed: &[u8; 32]) -> Self {
        Self {
            k,
            family: Arc::new(Family::P8Qa(P8Qa::new(k, seed_k, seed))),
        }
    }
}

impl<F: Field> Code<F> {
    pub(crate) fn basefold(k0: usize, parity: Arc<[F]>, diagonals: Vec<Vec<F>>) -> Self {
        Self {
            k: k0 << diagonals.len(),
            family: Arc::new(Family::BaseFold(BaseFold::new(k0, parity, diagonals))),
        }
    }

    pub fn dimension(&self) -> usize {
        self.k
    }

    pub fn length(&self) -> usize {
        2 * self.k
    }

    /// Bytes of the materialized native setup, counted once for the shared chain.
    pub(crate) fn table_bytes(&self) -> usize {
        match self.family.as_ref() {
            Family::Rs { .. } => 0,
            Family::AddRs(code) => code.table_bytes(),
            Family::BaseFold(code) => code.table_bytes(),
            Family::P8Qa(code) => code.table_bytes(),
        }
    }

    pub fn child(&self, bits: usize) -> Self {
        Self {
            k: self.child_dimension(bits),
            family: Arc::clone(&self.family),
        }
    }

    fn child_dimension(&self, bits: usize) -> usize {
        assert!((1..=5).contains(&bits));
        let k = self.k >> bits;
        assert!(k > 0);
        match self.family.as_ref() {
            Family::P8Qa(code) => assert!(bits == 3 && k >= code.seed_dimension()),
            Family::BaseFold(code) => assert!(k >= code.seed_dimension()),
            Family::Rs { .. } | Family::AddRs(_) => {}
        }
        k
    }

    /// Interpret `msg[rows*v + u]` as coefficient `v` in interleave lane `u`.
    pub fn encode_rows<E: Field + Algebra<F> + BasedVectorSpace<F>>(
        &self,
        msg: Vec<E>,
        rows: usize,
    ) -> RowMajorMatrix<E> {
        self.encode_interleave(Cow::Owned(msg), rows)
    }

    pub(crate) fn encode_rows_borrowed<E: Field + Algebra<F> + BasedVectorSpace<F>>(
        &self,
        msg: &[E],
        rows: usize,
    ) -> RowMajorMatrix<E> {
        self.encode_interleave(Cow::Borrowed(msg), rows)
    }

    fn encode_interleave<E: Field + Algebra<F> + BasedVectorSpace<F>>(
        &self,
        msg: Cow<'_, [E]>,
        rows: usize,
    ) -> RowMajorMatrix<E> {
        let values = match rows {
            2 => self.encode_width::<E, 2>(msg),
            4 => self.encode_width::<E, 4>(msg),
            8 => self.encode_width::<E, 8>(msg),
            16 => self.encode_width::<E, 16>(msg),
            32 => self.encode_width::<E, 32>(msg),
            _ => panic!("unsupported interleave width {rows}"),
        };
        RowMajorMatrix::new(values, rows)
    }

    pub fn encode<E: Field + Algebra<F> + BasedVectorSpace<F>>(&self, msg: Vec<E>) -> Vec<E> {
        self.encode_width::<E, 1>(Cow::Owned(msg))
    }

    fn encode_width<E: Field + Algebra<F> + BasedVectorSpace<F>, const W: usize>(
        &self,
        msg: Cow<'_, [E]>,
    ) -> Vec<E> {
        assert_eq!(msg.len(), self.k * W);
        match self.family.as_ref() {
            Family::Rs { fft, dft, .. } => {
                let mut work = msg.into_owned();
                work.resize(self.length() * W, E::ZERO);
                rs_transform(work, W, fft, *dft)
            }
            Family::AddRs(code) => {
                let mut work = msg.into_owned();
                work.resize(self.length() * W, E::ZERO);
                code.transform::<E, W, true, false>(&mut work);
                work
            }
            Family::P8Qa(code) => code.encode::<E, W, true>(&msg, self.k),
            Family::BaseFold(code) => code.encode::<E, W, true>(&msg, self.k),
        }
    }

    /// Encode the verifier's small terminal word without invoking Rayon.
    pub(crate) fn encode_terminal<E: Field + Algebra<F>>(&self, msg: &[E]) -> Vec<E> {
        assert_eq!(msg.len(), self.k);
        match self.family.as_ref() {
            Family::Rs { root, .. } => {
                let n = self.length();
                let mut word = vec![E::ZERO; n];
                for (v, &x) in msg.iter().enumerate() {
                    word[v.reverse_bits() >> (usize::BITS - n.ilog2())] = x;
                }
                let twiddles: Vec<_> = root(n).powers().take(n / 2).collect();
                dit_fft(&mut word, &twiddles);
                word
            }
            Family::AddRs(code) => {
                let mut word = msg.to_vec();
                word.resize(self.length(), E::ZERO);
                code.transform::<E, 1, false, false>(&mut word);
                word
            }
            Family::P8Qa(code) => code.encode::<E, 1, false>(msg, self.k),
            Family::BaseFold(code) => code.encode::<E, 1, false>(msg, self.k),
        }
    }

    /// Invert native fibers into the child's low-bit lanes. Excludes appended parity.
    pub fn decompose<E: Field + Algebra<F>>(&self, word: &[E], bits: usize) -> RowMajorMatrix<E> {
        assert_eq!(word.len(), self.length());
        self.child_dimension(bits);
        let rows = 1 << bits;
        let child_len = self.length() / rows;
        let mut values = vec![E::ZERO; word.len()];
        match self.family.as_ref() {
            Family::Rs { root, .. } => {
                let g_inv = root(word.len()).inverse();
                let zeta_inv = g_inv.exp_u64(child_len as u64);
                let twiddles: Vec<F> = zeta_inv.powers().take(rows / 2).collect();
                let scale = F::from_usize(rows).inverse();
                const FIBERS_PER_CHUNK: usize = 256;
                values
                    .par_chunks_mut(FIBERS_PER_CHUNK * rows)
                    .enumerate()
                    .for_each(|(chunk, chunk_rows)| {
                        let start = chunk * FIBERS_PER_CHUNK;
                        let mut x_inv = g_inv.exp_u64(start as u64);
                        for (i, row) in chunk_rows.chunks_exact_mut(rows).enumerate() {
                            let h = start + i;
                            for (idx, val) in row.iter_mut().enumerate() {
                                let s = idx.reverse_bits() >> (usize::BITS as usize - bits);
                                *val = word[h + s * child_len];
                            }
                            dit_fft(row, &twiddles);
                            let mut factor = scale;
                            for val in row {
                                *val *= factor;
                                factor *= x_inv;
                            }
                            x_inv *= g_inv;
                        }
                    });
            }
            Family::AddRs(code) => code.decompose(word, bits, &mut values),
            Family::P8Qa(code) => code.decompose(word, self.k, &mut values),
            Family::BaseFold(code) => code.decompose(word, self.k, bits, &mut values),
        }
        RowMajorMatrix::new(values, rows)
    }

    /// Multiply a native codeword-space vector by the transposed encoding map.
    pub fn transpose_encode<E: Field + Algebra<F> + BasedVectorSpace<F>>(
        &self,
        y: Vec<E>,
    ) -> Vec<E> {
        assert_eq!(y.len(), self.length());
        match self.family.as_ref() {
            Family::Rs { fft, dft, .. } => {
                let mut weights = rs_transform(y, 1, fft, *dft);
                weights.truncate(self.k);
                weights
            }
            Family::AddRs(code) => {
                let mut y = y;
                if y.len() < 4096 {
                    code.transform::<E, 1, false, true>(&mut y);
                } else {
                    code.transform::<E, 1, true, true>(&mut y);
                }
                y.truncate(self.k);
                y
            }
            Family::P8Qa(code) => code.transpose(y, self.k),
            Family::BaseFold(code) => code.transpose(y, self.k),
        }
    }

    /// Dense native generator column, in message order.
    pub fn column(&self, address: usize) -> Vec<F> {
        assert!(address < self.length());
        match self.family.as_ref() {
            Family::Rs { root, .. } => root(self.length())
                .exp_u64(address as u64)
                .powers()
                .take(self.k)
                .collect(),
            Family::AddRs(code) => code.lanes(address, self.k.ilog2() as usize),
            Family::BaseFold(code) => code.column(self.k, address),
            Family::P8Qa(code) => code.column(self.k, address),
        }
    }

    /// The column at (u, v), indexed by rows * v + u, is
    /// lane[u] * child.column(child_address)[v].
    pub(crate) fn split_column(&self, address: usize, bits: usize) -> (usize, Vec<F>) {
        assert!(address < self.length());
        let child_len = 2 * self.child_dimension(bits);
        match self.family.as_ref() {
            Family::Rs { root, .. } => (
                address % child_len,
                root(self.length())
                    .exp_u64(address as u64)
                    .powers()
                    .take(1 << bits)
                    .collect(),
            ),
            Family::AddRs(code) => (address >> bits, code.lanes(address, bits)),
            Family::BaseFold(code) => code.split_column(self.k, address, bits),
            Family::P8Qa(code) => code.split_column(self.k, address),
        }
    }

    /// The folded column is `factor * child.column(address_in_child)`.
    /// `row_weights` is the low-bit-first equality table for `alpha`.
    pub fn contract_column<E: Field + Algebra<F>>(
        &self,
        address: usize,
        alpha: &[E],
        row_weights: &[E],
    ) -> (usize, E) {
        assert!(address < self.length());
        let child_len = 2 * self.child_dimension(alpha.len());
        match self.family.as_ref() {
            Family::AddRs(code) => code.contract(address, alpha),
            Family::BaseFold(code) => code.contract(self.k, address, alpha),
            Family::Rs { root, .. } => {
                let mut power = root(self.length()).exp_u64(address as u64);
                let mut factor = E::ONE;
                for &a in alpha {
                    factor *= E::ONE - a + a * power;
                    power = power.square();
                }
                (address % child_len, factor)
            }
            Family::P8Qa(code) => code.contract(self.k, address, row_weights.try_into().unwrap()),
        }
    }
}

fn rs_transform<F: Field, E: Field + BasedVectorSpace<F>>(
    values: Vec<E>,
    width: usize,
    fft: &Radix2DitParallel<F>,
    dft: Dft<F>,
) -> Vec<E> {
    let base = RowMajorMatrix::new(E::flatten_to_base(values), width * E::DIMENSION);
    E::reconstitute_from_base(dft(fft, base).values)
}

// Bit-reversed input, natural output. Inverse fibers pass inverse twiddles.
fn dit_fft<F: Field, E: Field + Algebra<F>>(row: &mut [E], twiddles: &[F]) {
    let n = row.len();
    for layer in 1..=n.ilog2() {
        let width = 1 << layer;
        for block in row.chunks_exact_mut(width) {
            let (left, right) = block.split_at_mut(width / 2);
            for (i, (a, b)) in left.iter_mut().zip(right).enumerate() {
                let rhs = *b * twiddles[i * (n / width)];
                *b = *a - rhs;
                *a += rhs;
            }
        }
    }
}
